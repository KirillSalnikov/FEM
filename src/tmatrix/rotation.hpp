#pragma once
#include "harmonics.hpp"

namespace eik::tm {
// Polar inclinations of the incidence quadrature, in radians. Keep
// pole cases separate from the logarithmic boundary values.
struct Inclination {
    double cosine, logCos, logSin;
    int pole;
    static Inclination at(double beta) {
        double c = cos(.5 * beta), s = sin(.5 * beta);
        if (s == 0.) return {1., 0., 0., 1};
        if (beta == pi || c == 0.) return {-1., 0., 0., -1};
        return {cos(beta), log2(c), log2(s), 0};
    }
};
inline std::vector<double> logFactorials(int limit) {
    std::vector<double> w(limit + 1);
    for (int j = 2; j <= limit; ++j) w[j] = w[j - 1] + std::log2(double(j));
    return w;
}

// A column in degree l at fixed magnetic indices (m,n). Multiplication
// by d^1_00 couples consecutive degrees. For m >= |n| the starting
// element at l=m is just one binomial term. Every symmetry orbit has
// exactly one such pair, so the four stores never race with another job.
template <class T> struct Develop {
    const Inclination* angles;
    const double* logfac;
    T* table;
    int L, stride;
    EHD static void put(T* data, int l, int m, int n, T z) {
        const int pitch = 2 * l + 1;
        T* mid = data + dStart(l) + l * (pitch + 1);
        const T t = ((m - n) & 1) ? -z : z;
        mid[m * pitch + n] = z;
        if (m != n) mid[n * pitch + m] = t;
        if (m != -n) mid[-n * pitch - m] = z;
        if (m != n && m != -n) mid[-m * pitch - n] = t;
    }
    EHD void operator()(int job) const {
        const int w = 2 * L + 1;
        const int n = job % w - L, m = job / w % (L + 1);
        if (m < abs(n)) return;
        const int block = job / (w * (L + 1));
        const auto angle = angles[block];
        T* data = table + block * stride;
        if (angle.pole) {
            for (int l = hi(m, 1); l <= L; ++l) {
                T z = angle.pole > 0 ? T(m == n) : T(m == -n ? ((l + m) & 1 ? -1 : 1) : 0);
                put(data, l, m, n, z);
            }
            return;
        }
        int a = m + n, b = m - n;
        double exponent = .5 * (logfac[2 * m] - logfac[a] - logfac[b]) + a * angle.logCos + b * angle.logSin;
        // A seed near a pole can underflow even if a later degree has
        // significant weight. Rescale both terms by exact powers of two.
        int scale = exponent < -450. ? int(floor(-exponent / 450.)) * 450 : 0;
        double v = exp2(exponent + scale);
        if (b & 1) v = -v;
        double old = 0., rad = 0.;
        if (m)
            put(data, m, m, n, T(scale ? ldexp(v, -scale) : v));
        else {
            old = 1.;
            v = angle.cosine;
            rad = 1.;
            put(data, 1, 0, 0, T(v));
        }
        for (int l = hi(1, m) + 1; l <= L; ++l) {
            const double den = sqrt(double(l * l - m * m) * double(l * l - n * n));
            const double next = ((2 * l - 1) * (l * angle.cosine - m * n / double(l - 1)) * v -
                                 double(l) / (l - 1) * rad * old) /
                                den;
            old = v;
            v = next;
            rad = den;
            if (scale && fabs(v) > 1.) {
                v *= 0x1p-450;
                old *= 0x1p-450;
                scale -= 450;
            }
            put(data, l, m, n, T(scale ? ldexp(v, -scale) : v));
        }
    }
};
} // namespace eik::tm
