#pragma once
#include "../optics.hpp"
#include <vector>

// Far-field vector spherical harmonics with exp(-i omega t). Both
// projections use unit-norm tangential functions. Rows are (theta,phi),
// columns are p=0,1. The input and output grids may have different orders.
namespace eik::tm {
struct ModeKey {
    int l, m, p;
    EHD int id() const { return 2 * (l * l + l - 1 + m) + p; }
    EHD int reflected() const { return id() - 4 * m; }
    EHD int horizontal() const { return (l + m + p) & 1; }
    EHD int sign() const { return ((m + p) & 1) ? -1 : 1; }
};
inline int size(int order) {
    return 2 * order * (order + 2);
}
inline std::vector<ModeKey> modes(int order) {
    std::vector<ModeKey> keys;
    keys.reserve(size(order));
    for (int l = 1; l <= order; ++l)
        for (int m = -l; m <= l; ++m)
            for (int p = 0; p < 2; ++p) keys.push_back({l, m, p});
    return keys;
}
struct Rule {
    std::vector<double> angle, weight;
    explicit Rule(int n) : angle(n), weight(n) {
        // Newton iteration for the positive roots of P_n. Store the
        // negative half first to match Light's incident hemisphere.
        for (int j = 0; j < (n + 1) / 2; ++j) {
            double x = cos(pi * (j + .75) / (n + .5)), d = 0.;
            for (int i = 0; i < 60; i++) {
                double a = 1., b = x;
                for (int l = 2; l <= n; l++) {
                    double y = ((2 * l - 1) * x * b - (l - 1) * a) / l;
                    a = b;
                    b = y;
                }
                d = n * (a - x * b) / (1. - x * x);
                double dx = b / d;
                x -= dx;
                if (fabs(dx) < 2.e-16) break;
            }
            if (j == n - 1 - j) x = 0.;
            angle[j] = acos(-x);
            angle[n - 1 - j] = acos(x);
            weight[j] = weight[n - 1 - j] = 2. / ((1. - x * x) * d * d);
        }
    }
};
struct Pair {
    Z p, s;
    EHD Pair operator*(Z value) const { return {p * value, s * value}; }
    EHD Pair operator*(double value) const { return {p * value, s * value}; }
    EHD Pair operator+(Pair q) const { return {p + q.p, s + q.s}; }
    EHD Pair conj() const { return {p.conj(), s.conj()}; }
};
inline Z phase(int l) {
    static constexpr Z values[4] = {{1., 0.}, {0., -1.}, {-1., 0.}, {0., 1.}};
    return values[l % 4];
}
// Legendre function and its polar derivative, evaluated together. Avoid
// large unnormalized factorials and removable singularities at both poles.
inline void meridian(double theta, int L, Pair* out) {
    const double c = cos(theta), s = sin(theta);
    double diag = 1. / sqrt(4. * pi), deriv = 0.;
    for (int m = 0; m <= L; ++m) {
        if (m) {
            const double a = -sqrt((2. * m + 1.) / (2. * m));
            deriv = a * (s * deriv + c * diag);
            diag = a * s * diag;
        }
        double y = diag, dy = deriv, prev = 0., dprev = 0., inverse = 0.;
        for (int l = m; l <= L; l++) {
            if (l > m) {
                double a = sqrt((4. * l * l - 1.) / (double(l) * l - m * m));
                double f = a * (c * y - inverse * prev);
                double df = a * (c * dy - s * y - inverse * dprev);
                prev = y;
                dprev = dy;
                y = f;
                dy = df;
                inverse = 1. / a;
            }
            if (!l) continue;
            double q = fabs(s) < 1.e-12 ? (m == 1 ? c * dy : 0.) : y / s;
            Z w = phase(l) * (1. / sqrt(l * (l + 1.)));
            for (int sign = 1; sign >= (m ? -1 : 1); sign -= 2) {
                const int order = sign * m;
                double r = sign < 0 && (m & 1) ? -1. : 1.;
                int k = ModeKey{l, order, 0}.id();
                double x = -order * q * r, z = -dy * r;
                out[k] = {w * x, w * Z{0., z}};
                out[k + 1] = {w * z, w * Z{0., x}};
            }
        }
    }
}
inline std::vector<Pair> table(int L, const std::vector<double>& angles, const std::vector<double>& w = {}) {
    std::vector<Pair> result(angles.size() * size(L));
#pragma omp parallel for schedule(static) if (angles.size() > 8)
    for (int j = 0; j < int(angles.size()); j++) {
        auto* p = result.data() + size(L) * j;
        meridian(angles[j], L, p);
        if (!w.empty())
            for (int k = 0; k < size(L); ++k) p[k] = p[k] * w[j];
    }
    return result;
}
// All integer spins 1,...,l-1, in ascending m order at each degree.
EHD int dStart(int l) {
    return l * (4 * l * l - 1) / 3 - 1;
}
// Tensor each spin with spin 1/2 and retain its maximal spin component.
// Normalized binomial factors keep all intermediates bounded by one.
inline void wigner(double theta, int L, double* dst) {
    const double c = cos(theta * .5), s = sin(theta * .5);
    int w = 2 * L + 1;
    std::vector<double> a(w * w), b(w * w), root(w);
    a[0] = 1.;
    for (int i = 0; i < w; i++) root[i] = sqrt(double(i));
    for (int n = 1; n < w; n++) {
        const double inv = 1. / n;
        for (int i = 0; i <= n; ++i) {
            const double p = root[n - i], q = root[i];
            for (int j = 0; j <= n; ++j) {
                double x = 0., y = 0.;
                if (i < n) {
                    if (j < n) x += p * c * a[i * w + j];
                    if (j) y += p * s * a[i * w + j - 1];
                }
                if (i) {
                    if (j < n) x -= q * s * a[(i - 1) * w + j];
                    if (j) y += q * c * a[(i - 1) * w + j - 1];
                }
                b[i * w + j] = (root[n - j] * x + root[j] * y) * inv;
            }
        }
        a.swap(b);
        if (!(n & 1))
            for (int i = 0; i <= n; i++) std::copy_n(&a[i * w], n + 1, dst + dStart(n / 2) + i * (n + 1));
    }
}
} // namespace eik::tm
