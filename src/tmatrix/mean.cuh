#pragma once
#include "kernels.cuh"
#include "rotation.hpp"
#include "helicity.cuh"
#include "../multilevel.hpp"

namespace eik::tm {
struct Timing {
    double field = 0., projectOut = 0., projectIn = 0., mean = 0., nodal = 0., save = 0.;
    int batch = 0, front = 0, slab = 0, meanSlab = 0;
    int ringParts = 0, polarParts = 0;
};
template <class T> struct Matrix {
    Device& device;
    const Plan& plan;
    Layout layout;
    Buffer<ModeKey> keys;
    Buffer<Band> bands;
    Buffer<Complex<T>> value;
    Matrix(Device& d, const Plan& p, bool construct = true)
        : device(d), plan(p), layout(p, construct),
          keys(d, size(construct ? std::max(p.rin, p.rout) : p.rout)), bands(d, layout.bands.size()),
          value(d, layout.count) {
        keys.set(modes(construct ? std::max(p.rin, p.rout) : p.rout).data());
        if (!construct) return;
        bands.set(layout.bands.data());
    }
};

// B_out(s) T B_in(d)^* in a frame co-rotating with the incident azimuth.
// Each column labels a Fourier frequency m_out - m_in. Different columns
// are mutually orthogonal in the isotropic average, but the contributions
// belonging to one column must be added coherently.
template <class T> struct Illumination {
    const ModeKey* key;
    const Row* rows;
    const Band* bands;
    const Complex<T>* value;
    const Polar<T>* y;
    Polar<T>* dest;
    int width, nb, rot, cols;
    bool mirror;
    int start = 0, stepOrder = 1;
    EHD Polar<T> sum(int i, int lane, int step) const {
        int u = i / width, q = i % width;
        int order = (start + (q % nb) * stepOrder) * rot;
        auto k = key[u];
        bool flip = mirror && k.m < 0;
        int need = flip ? order - k.m : k.m - order;
        Row row = rows[flip ? k.reflected() : u];
        Polar<T> a{};
        if (row.n) {
            int slot;
            if (stepOrder == 1) {
                int offset = need - bands[row.first].m;
                if (offset < 0 || offset % rot != 0) return a;
                slot = offset / rot;
            } else {
                // Reflection stores the rows for negative m_out at
                // positive m_out, with the opposite frequency sign.
                int lo = 0, hi = row.n;
                while (lo < hi) {
                    int mid = (lo + hi) / 2;
                    if (bands[row.first + mid].m < need)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                slot = lo;
                if (slot < row.n && bands[row.first + slot].m != need) return a;
            }
            if (slot < row.n) {
                Band b = bands[row.first + slot];
                // Reflection followed by the mode sign acts on every
                // meridian as diag(-1,1), independently of degree, m and
                // polarization. Use the same packed band for both signs.
                int off = (q / nb) * cols + b.col;
                for (int j = lane; j < b.n; j += step) a = a + y[off + j].conj() * value[b.first + j];
                if (flip) {
                    a.p = a.p * T(-k.sign());
                    a.s = a.s * T(k.sign());
                }
            }
        }
        return a;
    }
    EHD void operator()(int i) const { dest[i] = sum(i, 0, 1); }
};
// A warp reads consecutive degrees of the same (row,m_in) band, including
// the corresponding azimuth-zero input harmonics in their packed order.
#ifdef __CUDACC__
template <class T> struct BandSum {
    Illumination<T> input;
    EHD void operator()(int idx) const {
#ifdef __CUDA_ARCH__
        int lane = idx & 31, i = idx / 32;
        Polar<T> a = input.sum(i, lane, 32);
#pragma unroll
        for (int s = 16; s; s /= 2) {
            a.p.r += __shfl_down_sync(0xffffffffu, a.p.r, s);
            a.p.i += __shfl_down_sync(0xffffffffu, a.p.i, s);
            a.s.r += __shfl_down_sync(0xffffffffu, a.s.r, s);
            a.s.i += __shfl_down_sync(0xffffffffu, a.s.i, s);
        }
        if (!lane) input.dest[i] = a;
#else
        (void)idx;
#endif
    }
};
#endif
// Apply d^l(beta)^T separately to the two polarizations.
template <class T> struct Rotate {
    const ModeKey* key;
    const T* table;
    const Polar<T>* wave;
    Polar<T>* coeff;
    int stride, width, nb;
    EHD void operator()(int i) const {
        int u = i / width, q = i % width;
        auto k = key[u];
        int n = 2 * k.l + 1, first = u - 2 * (k.m + k.l);
        const T* a = table + (q / nb) * stride + dStart(k.l) + k.m + k.l;
        Polar<T> z{};
        for (int j = 0; j < n; j++) z = z + wave[(first + 2 * j) * width + q] * T(a[j * n]);
        coeff[i] = z;
    }
};
template <class T> struct Parseval {
    const Polar<T>* coeff;
    const Polar<T>* y;
    const double* weights;
    Mueller* result;
    int L, rows, width, nb;
    bool mirror;
    // The scattering-plane rotation splits into helicities +/-1.
    // The two parts can share a frequency h, even when their m differ.
    EHD Jones term(int a, int h, int q) const {
        Jones v{};
        for (int sigma = -1; sigma <= 1; sigma += 2) {
            const int m = h - sigma, start = m == 0 ? 1 : abs(m);
            Polar<T> f{};
            for (int l = start; l <= L; l++) {
                int k = ModeKey{l, m, 0}.id();
                for (int p = 0; p < 2; p++) {
                    auto x = coeff[(k + p) * width + q];
                    f = f + y[a * rows + k + p] * (x.p + x.s * Complex<T>{0, T(-sigma)});
                }
            }
            v.a = v.a + f.p.wide() * .5;
            v.b = v.b + f.p.wide() * Z{0., .5 * sigma};
            v.c = v.c + f.s.wide() * .5;
            v.d = v.d + f.s.wide() * Z{0., .5 * sigma};
        }
        return v;
    }
    EHD void add(Mueller& sum, int a, int h, int q) const {
        Mueller f = Mueller::from(term(a, h, q));
        double w = weights[q / nb] * (mirror && q % nb != 0 ? 2. : 1.);
        for (int i = 0; i < 16; ++i) sum.m[i] += f.m[i] * w;
    }
    EHD void operator()(int i) const {
        int a = (i / 128) / (2 * L + 3), h = (i / 128) % (2 * L + 3) - L - 1;
        Mueller sum{};
        for (int q = i % 128; q < width; q += 128) add(sum, a, h, q);
#ifdef __CUDA_ARCH__
        for (int j = 0; j < 16; ++j) {
            double x = sum.m[j];
            for (int k = 16; k; k /= 2) x += __shfl_down_sync(0xffffffff, x, k);
            if (i % 32 == 0) atomicAdd(result[a].m + j, x);
        }
#else
        for (int j = 0; j < 16; ++j) result[a].m[j] += sum.m[j];
#endif
    }
};
// Reusable last two rotations. For a finite matrix each channel is one
// incident Fourier order difference. For the nodal check each channel is
// one original incident azimuth, with its discrete quadrature weight.
template <class T> struct RollAverage {
    Device& d;
    const Plan& p;
    int L, rows, angles, stride;
    Buffer<Polar<T>> det, coeff;
    Buffer<T> rotation;
    Buffer<double> weights;
    Buffer<Inclination> args;
    Buffer<double> logfac;
    Buffer<Mueller> result;
#ifdef __CUDACC__
    BatchCoherence<T> dense;
#endif
    RollAverage(Device& d, const Plan& p, const Config& c)
        : d(d), p(p), L(p.rout), rows(size(L)), angles(int(c.theta.size())), stride(dStart(L + 1)), det(d),
          coeff(d), rotation(d), weights(d), args(d), logfac(d, d.cpu ? 0 : 2 * L + 1), result(d, angles) {
        cells(int64_t(angles) * rows);
        std::vector<double> grid;
        for (double a : c.theta) grid.push_back(a * pi / 180.);
        basis(det, L, grid);
        if (!d.cpu) logfac.set(logFactorials(2 * L).data());
        result.clear();
    }
    int capacity(int nb, int polar, size_t extra) const {
        size_t per = size_t(rows) * nb * 2 * sizeof(Polar<T>) + stride * sizeof(T) + sizeof(double) +
                     sizeof(Inclination) + extra;
        size_t cap = std::min(d.budget - d.reserved, size_t(d.cpu ? 512 : 2048) << 20);
        size_t slab = std::min<size_t>(
            {size_t(polar), cap / per, size_t(INT_MAX / nb / rows), size_t(INT_MAX / stride)});
        if (!slab) throw std::runtime_error("insufficient memory for the analytic mean");
        return int(slab);
    }
    void add(const ModeKey* key, const Polar<T>* waves, int nb, const std::vector<double>& beta,
             const std::vector<double>& w, bool mirror) {
        int n = int(beta.size()), width = n * nb;
        rotation.resize(size_t(n) * stride);
        weights.resize(n);
        coeff.resize(size_t(rows) * width);
        if (d.cpu) {
            // Keep the spin-1/2 recursion as an independent host reference.
            if constexpr (std::is_same_v<T, double>) {
#pragma omp parallel for schedule(static) if (n > 1)
                for (int j = 0; j < n; ++j) wigner(beta[j], L, rotation.p + j * stride);
            } else
                throw std::logic_error("host rotations require FP64");
        } else {
            // Only the inclinations travel over PCIe. Generate the matrices
            // in FP64 on the GPU, rounding once for single-precision storage.
            std::vector<Inclination> input;
            input.reserve(n);
            for (double angle : beta) input.push_back(Inclination::at(angle));
            args.resize(n);
            args.set(input.data());
            d.run(cells(int64_t(n) * (2 * L + 1) * (L + 1)),
                  Develop<T>{args.p, logfac.p, rotation.p, L, stride});
        }
        weights.set(w.data());
#ifdef __CUDACC__
        if (!d.cpu && L >= 24 && width <= INT_MAX / 8)
            dense.blas.rotate(L, n, nb, stride, waves, rotation.p, coeff.p);
        else
#endif
            dispatch(d, rows * width, Rotate<T>{key, rotation.p, waves, coeff.p, stride, width, nb});
#ifdef __CUDACC__
        if (!d.cpu && dense.run(d, coeff.p, det.p, weights.p, result.p, L, rows, width, nb, angles, mirror))
            return;
#endif
        Parseval<T> sum{coeff.p, det.p, weights.p, result.p, L, rows, width, nb, mirror};
        if (d.cpu) {
#pragma omp parallel for schedule(static)
            for (int a = 0; a < angles; ++a)
                for (int h = -L - 1; h <= L + 1; h++)
                    for (int q = 0; q < width; q++) sum.add(result.p[a], a, h, q);
        } else
            d.run(cells(128LL * angles * (2 * L + 3)), sum);
    }
};
template <class T>
void average(const Matrix<T>& m, const Config& c, Timing& times, std::vector<Mueller>& output) {
    auto start = Clock::now();
    const Plan& p = m.plan;
    Device& d = m.device;
    int rows = size(p.rout), cols = size(p.rin);
    int nb = p.channels();
    Rule rule(p.polar * (p.horizontal ? 2 : 1));
    Buffer<Polar<T>> inc(d);
    Buffer<Row> index(d, rows);
    index.set(m.layout.rows.data());
    RollAverage<T> sum(d, p, c);
    int slab = sum.capacity(nb, p.polar, size_t(cols) * sizeof(Polar<T>));
    times.meanSlab = slab;
    Buffer<Polar<T>> waves(d, size_t(rows) * nb * slab);
    double units = c.dimensionless ? 2. * pi : c.lambda;
    for (int base = 0; base < p.polar; base += slab) {
        int n = std::min(p.polar - base, slab), width = n * nb;
        std::vector<double> beta(rule.angle.begin() + base, rule.angle.begin() + base + n), w(n);
        basis(inc, p.rin, beta, {}, m.layout.columns.data());
        Illumination<T> job{m.keys.p, index.p, m.bands.p,  m.value.p,
                            inc.p,    waves.p, width,      nb,
                            p.rot,    cols,    p.vertical, p.part - (p.vertical ? 0 : p.span),
                            p.parts};
#ifdef __CUDACC__
        if (!d.cpu && p.rin >= 48 && rows * width <= INT_MAX / 32)
            d.run(32 * rows * width, BandSum<T>{job});
        else
#endif
            dispatch(d, rows * width, job);
        for (int j = 0; j < n; ++j) w[j] = rule.weight[base + j] * (p.horizontal ? 4. : 2.) * units * units;
        // In the reflected half spectrum only the zero frequency is unique.
        // For a group starting above zero, double every weight.
        if (p.vertical && p.part)
            for (auto& x : w) x *= 2.;
        sum.add(m.keys.p, waves.p, nb, beta, w, p.vertical && !p.part);
    }
    sum.result.get(output.data(), sum.angles);
    times.mean += ms(start);
}
// Transform only the outgoing argument before squaring the field.
// There is no incident band limit in this diagnostic. The same incoming
// nodes were already traced during projection, so no additional beam
// transport or aperture integrations are necessary.
template <class T> struct Align {
    Polar<T>* waves;
    const ModeKey* keys;
    const Complex<T>* phase;
    int width, nb, half;
    EHD void operator()(int i) const {
        int m = keys[i / width].m;
        waves[i] = waves[i] * phase[(half + m) * nb + (i % width) % nb];
    }
};
} // namespace eik::tm
