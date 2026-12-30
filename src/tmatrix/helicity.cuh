#pragma once
#include "kernels.cuh"
#ifdef __CUDACC__
#include <cublas_v2.h>
#endif
namespace eik::tm {
// The meridian carries the factor (-i)^l.
template <class T> EHD Complex<T> degreePhase(int l) {
    switch (l & 3) {
    case 0:
        return {1, 0};
    case 1:
        return {0, -1};
    case 2:
        return {-1, 0};
    default:
        return {0, 1};
    }
}
// Each spin basis vector is a real pair (x,z) times a phase.
// Combine the two polarizations so that only real harmonics remain.
template <class T> struct OutgoingSpin {
    const Polar<T>* coeff;
    Complex<T>* pairs;
    int m, first, count, width;
    EHD void operator()(int i) const {
        int q = i % width, col = i / width, l = col + first;
        int k = ModeKey{l, m, 0}.id();
        auto a = coeff[k * width + q], b = coeff[(k + 1) * width + q];
        auto w = degreePhase<T>(l);
        for (int r = 0; r < 2; ++r) {
            auto v = a + b * T(r ? -1 : 1);
            for (int j = 0; j < 2; ++j) {
                Complex<T> z{0, T(j ? -1 : 1)};
                pairs[((r * count + col) * 2 + j) * width + q] = w * (v.p + v.s * z);
            }
        }
    }
};
template <class T> struct RealMeridian {
    const Polar<T>* det;
    T* data;
    int m, first, count, rows, angles;
    EHD void operator()(int i) const {
        int l = first + i % count;
        int id = (i / count) * rows + ModeKey{l, m, 0}.id();
        auto a = det[id];
        auto p = degreePhase<T>(l).conj();
        T x = (a.p * p).r, z = (a.s * p).i;
        data[i] = x + z;
        data[i + count * angles] = x - z;
    }
};
template <class T> struct CoherenceSidebands {
    const Complex<T>* minus;
    const Complex<T>* plus;
    const double* weights;
    Mueller* out;
    int angles, width, nb, groups;
    bool mirror;
    // A frequency h receives sigma=-1 at m=h+1 and sigma=+1 at m=h-1.
    // Recombine these channels BEFORE taking the outer product.
    EHD Jones jones(int a, int q) const {
        Z p1{}, s1{}, p2{}, s2{};
        int stride = angles * 2 * width, loc = a * 2 * width + q;
        if (minus) {
            p1 = minus[loc].wide();
            s1 = minus[loc + stride].wide();
        }
        if (plus) {
            p2 = plus[loc + width].wide();
            s2 = plus[loc + width + stride].wide();
        }
        return {((p1 + s1) + (p2 + s2)) * .25, ((p2 + s2) - (p1 + s1)) * Z{0., .25},
                ((p1 - s1) + (p2 - s2)) * Z{0., .25}, ((p1 - s1) - (p2 - s2)) * .25};
    }
    EHD void operator()(int i) const {
#ifdef __CUDA_ARCH__
        int a = i / (groups * 32), q = i % (groups * 32);
        Mueller v{};
        if (q < width) {
            v = Mueller::from(jones(a, q));
            double w = weights[q / nb] * (mirror && q % nb != 0 ? 2. : 1.);
            for (int j = 0; j < 16; ++j) v.m[j] *= w;
        }
        for (int j = 0; j < 16; ++j) {
            double t = v.m[j];
#pragma unroll
            for (int k = 16; k; k /= 2) t += __shfl_down_sync(0xffffffffu, t, k);
            if (!(q & 31)) atomicAdd(out[a].m + j, t);
        }
#else
        (void)i;
#endif
    }
};
#ifdef __CUDACC__
class Blas {
    cublasHandle_t h = nullptr;
    void init() {
        if (h) return;
        ok(cublasCreate(&h));
        // Products stay in the requested precision even on hardware with TF32.
#if CUDART_VERSION >= 11000
        ok(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
#endif
    }

  public:
    Blas() = default;
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    ~Blas() {
        if (h) cublasDestroy(h);
    }
    static void ok(cublasStatus_t status) {
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("BLAS failed with status " + std::to_string(int(status)));
    }
    template <class T>
    void rotate(int L, int polar, int nb, int stride, const Polar<T>* x, const T* rotation, Polar<T>* y) {
        static_assert(sizeof(Polar<T>) == 4 * sizeof(T));
        init();
        const T alpha = 1, beta = 0;
        // Real and imaginary parts of both columns rotate by the same real d.
        // For one inclination the two adjacent polarizations also share a GEMM.
        for (int l = 1; l <= L; ++l) {
            int n = 2 * l + 1;
            int sets = polar > 1 ? 2 : 1, rows = 8 * nb / sets, ld = 8 * polar * nb;
            for (int p = 0; p < sets; ++p) {
                auto offset = 1LL * (2 * (l * l - 1) + p) * polar * nb;
                const T* A = reinterpret_cast<const T*>(x + offset);
                const T* B = rotation + dStart(l);
                T* C = reinterpret_cast<T*>(y + offset);
                if constexpr (sizeof(T) == 4)
                    ok(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, rows, n, n, &alpha, A, ld,
                                                 4 * nb, B, n, stride, &beta, C, ld, 4 * nb, polar));
                else
                    ok(cublasDgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, rows, n, n, &alpha, A, ld,
                                                 4 * nb, B, n, stride, &beta, C, ld, 4 * nb, polar));
            }
        }
    }
    void project(int ld, int L, int no, int poses, const Polar<float>* x, const float* weights,
                 Polar<float>* y) {
        init();
        int n = 16 * poses;
        const float alpha = 1, beta = 0;
        // Batched real products; high orders need fewer degrees.
        for (int i = 0; i <= L; i += 64) {
            int count = std::min(L + 1 - i, 64), degrees = i ? ((L - i + 32) & ~31) : ld;
            const float* p = reinterpret_cast<const float*>(x) + size_t(i) * no * n;
            const float* w = weights + size_t(i) * no * ld;
            float* q = reinterpret_cast<float*>(y) + size_t(i) * ld * n;
            ok(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, n, degrees, no, &alpha, p, n, no * n, w,
                                         ld, no * ld, &beta, q, n, ld * n, count));
        }
    }
    template <class T> void pair(int n, int a, int r, const T* x, const T* y, T* z) {
        init();
        static_assert(sizeof(Complex<T>) == 2 * sizeof(T));
        // Two batches for x+z and x-z, each with both circular channels.
        T alpha = 1, beta = 0;
        if constexpr (sizeof(T) == 4)
            ok(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, a, r, &alpha, x, n, n * r, y, r,
                                         r * a, &beta, z, n, n * a, 2));
        else
            ok(cublasDgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, a, r, &alpha, x, n, n * r, y, r,
                                         r * a, &beta, z, n, n * a, 2));
    }
};
template <class T> struct BatchCoherence {
    Blas blas;
    bool run(Device& d, const Polar<T>* coeff, const Polar<T>* det, const double* weights, Mueller* out,
             int L, int rows, int width, int nb, int angles, bool mirror) {
        // At most the current and two preceding m values are live.
        size_t pairs = size_t(L) * 4 * width, table = 2ull * L * angles, ring = 4ull * width * angles;
        size_t scratch = (pairs + 3 * ring) * sizeof(Complex<T>) + table * sizeof(T);
        if (L < 12 || scratch > std::min<size_t>(d.budget - d.reserved, size_t(1024) << 20)) return false;
        Buffer<Complex<T>> x(d, pairs), z(d, 3 * ring);
        Buffer<T> y(d, table);
        int groups = (width + 31) / 32;
        const auto at = [&](int m) -> Complex<T>* {
            return m < -L || m > L ? nullptr : z.p + ((m + L) % 3) * ring;
        };
        for (int m = -L; m <= L + 2; ++m) {
            if (m <= L) {
                int start = std::max(1, abs(m)), count = L - start + 1;
                d.run(count * width, OutgoingSpin<T>{coeff, x.p, m, start, count, width});
                d.run(count * angles, RealMeridian<T>{det, y.p, m, start, count, rows, angles});
                blas.pair(4 * width, angles, count, reinterpret_cast<T*>(x.p), y.p,
                          reinterpret_cast<T*>(at(m)));
            }
            d.run(angles * groups * 32,
                  CoherenceSidebands<T>{at(m), at(m - 2), weights, out, angles, width, nb, groups, mirror});
        }
        return true;
    }
};
#endif
} // namespace eik::tm
