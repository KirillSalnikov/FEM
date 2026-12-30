#pragma once
#include "plan.hpp"
#include "../far_field.cuh"
#ifdef __CUDACC__
#include <cufft.h>
#endif

namespace eik::tm {
template <class T> struct Complex {
    T r, i;
    EHD static Complex of(Z z) { return {T(z.r), T(z.i)}; }
    EHD Z wide() const { return {double(r), double(i)}; }
    EHD Complex conj() const { return {r, -i}; }
    EHD Complex operator*(T x) const { return {r * x, i * x}; }
    EHD Complex operator*(Complex x) const { return {r * x.r - i * x.i, r * x.i + i * x.r}; }
    EHD Complex operator+(Complex x) const { return {r + x.r, i + x.i}; }
};
template <class T> struct Polar {
    Complex<T> p, s;
    EHD static Polar of(Pair q) { return {Complex<T>::of(q.p), Complex<T>::of(q.s)}; }
    EHD Polar conj() const { return {p.conj(), s.conj()}; }
    EHD Polar operator*(Complex<T> z) const { return {p * z, s * z}; }
    EHD Polar operator*(T r) const { return {p * r, s * r}; }
    EHD Polar operator+(Polar v) const { return {p + v.p, s + v.s}; }
    EHD Complex<T> dot(Polar v) const { return p * v.p + s * v.s; }
};
template <class Job> inline void dispatch(Device& d, int n, Job job) {
    if (d.cpu) {
#pragma omp parallel for schedule(static) if (n > 128)
        for (int i = 0; i < n; ++i) job(i);
    } else
        d.run(n, job);
}
// Generate a bounded set of meridians at a time. In particular a large
// input order should not allocate two additional full tables in host RAM.
template <class T>
inline void basis(Buffer<Polar<T>>& dest, int L, const std::vector<double>& theta,
                  const std::vector<double>& weights = {}, const int* order = nullptr) {
    const int cols = size(L), n = int(theta.size());
    dest.resize(size_t(n) * cols);
    const int span = std::min(n, std::max(1, int((64u << 20) / sizeof(Polar<T>) / cols)));
    std::vector<Polar<T>> chunk(dest.dev.cpu ? 0 : size_t(span) * cols);
    for (int start = 0; start < n; start += span) {
        int count = std::min(n - start, span);
        Polar<T>* output = dest.dev.cpu ? dest.p + start * cols : chunk.data();
#pragma omp parallel if (count > 4)
        {
            std::vector<Pair> b(cols);
#pragma omp for schedule(static)
            for (int j = 0; j < count; ++j) {
                meridian(theta[start + j], L, b.data());
                double scale = weights.empty() ? 1. : weights[start + j];
                for (int k = 0; k < cols; k++)
                    output[j * cols + k] = Polar<T>::of(b[order ? order[k] : k] * scale);
            }
        }
#ifdef __CUDACC__
        if (!dest.dev.cpu)
            CUDA_OK(cudaMemcpy(dest.p + start * cols, output, size_t(count) * cols * sizeof(Polar<T>),
                               cudaMemcpyHostToDevice));
#endif
    }
}

inline int cells(int64_t n) {
    if (n < 1 || n > INT_MAX)
        throw std::runtime_error("T workspace exceeds the index limit, reduce the orders or batch");
    return int(n);
}
struct RepeatGrid {
    const Detector* grid;
    Detector* dest;
    int width;
    EHD void operator()(int i) const { dest[i] = grid[i % width]; }
};
// Four contiguous FFTs per ring, one per complex Jones component.
template <class T> struct PackGrid {
    const Jones* field;
    Complex<T>* data;
    int len;
    EHD void operator()(int i) const {
        const auto& j = field[i];
        int offset = (i / len) * 4 * len + i % len;
        data[offset] = Complex<T>::of(j.a);
        data[offset + len] = Complex<T>::of(j.b);
        data[offset + 2 * len] = Complex<T>::of(j.c);
        data[offset + 3 * len] = Complex<T>::of(j.d);
    }
};
template <class T> class Fourier {
    Device& d;
    int len;
    std::vector<Complex<T>> roots;
#ifdef __CUDACC__
    int cached = 0;
    cufftHandle handle{};
    static void check(cufftResult e) {
        if (e != CUFFT_SUCCESS) throw std::runtime_error("cuFFT error " + std::to_string(int(e)));
    }
#endif
  public:
    Buffer<Complex<T>> output;
    Fourier(Device& d, int len) : d(d), len(len), roots(len), output(d) {
        for (int j = 0; j < len; j++) roots[j] = Complex<T>::of(cis(-2. * pi * j / len));
    }
    Fourier(const Fourier&) = delete;
    ~Fourier() {
#ifdef __CUDACC__
        if (cached) cufftDestroy(handle);
#endif
    }
    void apply(const Jones* input, int rings) {
        output.resize(cells(4LL * rings * len));
        if (input) dispatch(d, cells(int64_t(rings) * len), PackGrid<T>{input, output.p, len});
        if (d.cpu) {
            // The CPU reference uses a direct DFT, with no external library.
#pragma omp parallel
            {
                std::vector<Complex<T>> work(len);
#pragma omp for schedule(static)
                for (int r = 0; r < 4 * rings; r++) {
                    auto* z = output.p + r * len;
                    for (int j = 0; j < len; j++) {
                        Complex<T> sum{};
                        for (int k = 0, p = 0; k < len; k++) {
                            sum = sum + z[k] * roots[p];
                            p += j;
                            if (p >= len) p -= len;
                        }
                        work[j] = sum;
                    }
                    std::copy(work.begin(), work.end(), z);
                }
            }
        }
#ifdef __CUDACC__
        else {
            if (cached != rings) {
                if (cached) check(cufftDestroy(handle));
                cached = 0;
                check(cufftPlan1d(&handle, len, sizeof(T) == 4 ? CUFFT_C2C : CUFFT_Z2Z, 4 * rings));
                cached = rings;
            }
            if constexpr (sizeof(T) == 4) {
                auto q = reinterpret_cast<cufftComplex*>(output.p);
                check(cufftExecC2C(handle, q, q, CUFFT_FORWARD));
            } else {
                auto q = reinterpret_cast<cufftDoubleComplex*>(output.p);
                check(cufftExecZ2Z(handle, q, q, CUFFT_FORWARD));
            }
        }
#endif
    }
};
template <class T> struct Outgoing {
    const Complex<T>* fft;
    const Polar<T>* y;
    const ModeKey* key;
    Polar<T>* wave;
    int total, first, rows, rings;
    EHD void operator()(int i) const {
        int u = i % rows, pose = i / rows;
        int m = key[u].m, n = 2 * rings;
        int az = m < 0 ? m + n : m;
        Polar<T> a{};
        for (int j = 0; j < rings; ++j) {
            int p = (pose * rings + j) * 4 * n + az;
            auto b = y[j * rows + u].conj();
            a.p = a.p + fft[p] * b.p + fft[p + 2 * n] * b.s;
            a.s = a.s + fft[p + n] * b.p + fft[p + 3 * n] * b.s;
        }
        wave[u * total + first + pose] = a;
    }
};
// Perform one azimuth transform per (outgoing mode, incident order).
// A reflection reverses m and the incident s axis in the meridional frame.
template <class T> struct IncidentFourier {
    const Polar<T>* wave;
    const ModeKey* keys;
    const Band* bands;
    const Complex<T>* phase;
    Polar<T>* dest;
    int mu, az, order;
    bool mirror;
    EHD void operator()(int i) const {
        Band b = bands[i / mu];
        ModeKey row = keys[b.row];
        int ring = i % mu;
        int off = (b.row * mu + ring) * az, rev = (row.reflected() * mu + ring) * az;
        Polar<T> a{};
        for (int j = 0; j < az; ++j) {
            Complex<T> z = phase[(b.m + order) * az + j];
            a = a + wave[off + j] * z;
            if (mirror) {
                auto q = wave[rev + j] * (z.conj() * T(row.sign()));
                a.p = a.p + q.p * T(-1);
                a.s = a.s + q.s;
            }
        }
        dest[i] = a;
    }
};
// A tile keeps all lanes on a common incident order and output row.
// Weights, azimuth periods and the factor i/(2 lambda) are already in y.
template <class T> struct IncidentPolar {
    const Polar<T>* waves;
    const Polar<T>* y;
    const Band* bands;
    const Tile* tiles;
    Complex<T>* dest;
    int mu, cols;
    bool add;
    EHD void operator()(int i) const {
        const auto tile = tiles[i / 32];
        const auto band = bands[tile.band];
        const int j = tile.offset + i % 32;
        if (j >= band.n) return;
        int k = band.col + j;
        Complex<T> v{};
        for (int r = 0; r < mu; ++r) v = v + waves[tile.band * mu + r].dot(y[r * cols + k]);
        int p = band.first + j;
        dest[p] = add ? dest[p] + v : v;
    }
};
} // namespace eik::tm
