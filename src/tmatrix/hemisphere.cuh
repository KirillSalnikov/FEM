#pragma once
#include "project.cuh"
#ifdef __CUDACC__
namespace eik::tm {
// One real polar table serves four channels. For positive m,
// W-(l,m,t)=(-1)^(l+m) W+(l,m,pi-t). For negative m, the two
// weights swap and acquire (-1)^(|m|+1). The body need not be symmetric.
struct PolarWeights {
    const Complex<float>* weights;
    float* dest;
    int L, no, ld;
    EHD void operator()(int i) const {
        int u = i % ld, t = i / ld;
        int m = t / no, j = t % no;
        int l = (m ? m : 1) + u;
        int pairs = L * (L + 2);
        dest[i] = l <= L ? weights[j * pairs + l * l + l - 1 + m].r : 0.f;
    }
};
struct PolarOperand {
    const Complex<float>* fft;
    Polar<float>* data;
    int L, no, poses;
    EHD void operator()(int i) const {
        int m = i % (L + 1), n = 2 * no;
        int j = (i / (L + 1)) % no, pose = i / (L + 1) / no;
        int ref = no - 1 - j, base = (pose * no + j) * 4 * n;
        for (int q = 0; q < 2; ++q) {
            int b = base + ((q && m) ? n - m : m);
            auto A = fft[b], B = fft[b + n], C = fft[b + 2 * n], D = fft[b + 3 * n];
            Polar<float> plus{{A.r + C.i, A.i - C.r}, {B.r + D.i, B.i - D.r}};
            Polar<float> minus{{A.r - C.i, A.i + C.r}, {B.r - D.i, B.i + D.r}};
            int pos = (m * no * poses + pose) * 4 + 2 * q;
            data[pos + 4 * poses * (q ? ref : j)] = plus;
            data[pos + 1 + 4 * poses * (q ? j : ref)] = minus;
        }
    }
};
struct PolarExport {
    const Polar<float>* product;
    const ModeKey* key;
    Polar<float>* waves;
    int ld, total, first, poses;
    EHD void operator()(int i) const {
        int pose = i % poses, u = i / poses;
        auto k = key[2 * u];
        int m = abs(k.m);
        int l0 = m ? m : 1;
        int pos = ((m * ld + k.l - l0) * poses + pose) * 4 + (k.m < 0 ? 2 : 0);
        auto plus = product[pos], minus = product[pos + 1];
        float parity = ((k.l + m) & 1) ? -1.f : 1.f;
        if (k.m < 0)
            plus = plus * parity;
        else
            minus = minus * parity;
        auto f = degreePhase<float>(k.l).conj() * (k.m < 0 && !(m & 1) ? -.5f : .5f);
        int col = 2 * u * total + first + pose;
        waves[col] = (plus + minus) * f;
        waves[col + total] = (plus + minus * (-1.f)) * f;
    }
};
struct PolarProjection {
    Device& d;
    Blas blas;
    Buffer<float> table;
    Buffer<Polar<float>> operand, product;
    int L = 0, no = 0, ld = 0;
    explicit PolarProjection(Device& dev) : d(dev), table(d), operand(d), product(d) {}
    void init(int limit, int polar, int batch, Buffer<Complex<float>>& input) {
        L = limit;
        no = polar;
        ld = (L + 31) & ~31;
        if (L < 64) return;
        long long a = 1LL * (L + 1) * ld * no, b = 4LL * (L + 1) * no * batch, c = 4LL * (L + 1) * ld * batch;
        if (a > INT_MAX || b > INT_MAX || c > INT_MAX ||
            ((a + 4 * b + 4 * c) * sizeof(float)) > (d.budget - d.reserved) / 4)
            return;
        table.resize(a);
        d.run(table.size, PolarWeights{input.p, table.p, L, no, ld});
        input.release();
        operand.resize(b);
        product.resize(c);
    }
    void apply(int chunk, const Complex<float>* fft, const ModeKey* key, Polar<float>* out, int poses,
               int first) {
        d.run((L + 1) * no * chunk, PolarOperand{fft, operand.p, L, no, chunk});
        blas.project(ld, L, no, chunk, operand.p, table.p, product.p);
        int pairs = L * (L + 2);
        d.run(pairs * chunk, PolarExport{product.p, key, out, ld, poses, first, chunk});
    }
};
} // namespace eik::tm
#endif
