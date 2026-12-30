#include "diffraction.hpp"
#include <iostream>
#include <complex>
#include <stdexcept>
using namespace eik;
using C = std::complex<long double>;
static C interval(C z) {
    if (abs(z) > 0.1L) return (exp(z) - 1.L) / z;
    C sum = 1.L, t = 1.L;
    for (int i = 1; i < 20; ++i) {
        t *= z / (i + 1.L);
        sum += t;
    }
    return sum;
}
static void check(bool valid, const char* what) {
    if (!valid) throw std::runtime_error(what);
}
// Compare an independent product rule on a triangle, including paths
// whose shortest point is away from the aperture phase origin.
static void triangle() {
    Mask m{};
    m.full(true);
    for (Line l : {Line{.05, .07, .2}, Line{-.4, .1, .4}, Line{-.38, -.16, .411}, Line{0., 0., .5}}) {
        for (double k : {.01, 2., 12., 32.}) {
            double u = .966 * k, v = -.32 * k;
            Z q = dampedAperture(m, u, v, l, k);
            // 192 x 192 composite Simpson in x and y/(1-x).
            const int N = 192;
            C fine{}, coarse{};
            auto weight = [](int j, int n) { return j == 0 || j == n ? 1. : j % 2 ? 4. : 2.; };
            for (int i = 0; i <= N; ++i) {
                double x = double(i) / N;
                for (int j = 0; j <= N; ++j) {
                    double y = double(j) / N * (1. - x);
                    C a = std::exp(C(-k * l({x, y}), u * x + v * y)) * (1.L - x);
                    fine += a * static_cast<long double>(weight(i, N) * weight(j, N));
                    if (i % 2 == 0 && j % 2 == 0)
                        coarse += a * static_cast<long double>(weight(i / 2, N / 2) * weight(j / 2, N / 2));
                }
            }
            C ref = (16.L * fine - 4.L * coarse) / (15.L * 9.L * N * N);
            check(abs(C(q.r, q.i) - ref) < 1.e-8L, "triangle quadrature");
            std::swap(m.v[1], m.v[2]);
            Z rev = dampedAperture(m, u, v, l, k);
            std::swap(m.v[1], m.v[2]);
            check((q + rev).sq() < 1.e-25, "contour orientation");
        }
    }
}
static void transfer() {
    Shape s(1.3116, .7, .8);
    int paths = 0;
    for (const auto& a : s.f)
        for (const auto& b : s.f) {
            Vec x = a.point(.2, .3), y = b.point(.25, .55);
            if (norm2(x - y) < 1.e-14) continue;
            Vec d = unit(y - x);
            if (fabs(dot(a.n, d)) < .1) continue;
            Line l{.06, .07, .4};
            for (double slope : {.1, 0.}) {
                auto h = carryLoss(l, a, b, d, slope);
                for (UV target : {UV{.25, .55}, UV{.251, .553}, UV{.245, .555}}) {
                    Vec p = b.point(target.x, target.y);
                    double dist = dot(p - a.a, a.n) / dot(a.n, d);
                    auto origin = a.project(p - d * dist);
                    check(fabs(h(target) - l(origin) - dist * slope) < 1.e-12, "material path");
                    ++paths;
                }
            }
        }
    check(paths > 1200, "too few slanted path tests");
}
int main() {
    triangle();
    transfer();
    Mask m{};
    m.full(false);
    double maxErr = 0.;
    const double n = 1.3116;
    for (double kappa : {1.e-15, .0001, .02, 1.3, 10.}) {
        auto r = lossyInterface(n, kappa, 1., false);
        double value = ((n - 1.) * (n - 1.) + kappa * kappa) / ((n + 1.) * (n + 1.) + kappa * kappa);
        check(fabs(r.rp.sq() - value) < 1.e-14 && fabs(r.rs.sq() - value) < 1.e-14, "normal Fresnel");
        for (double c : {1., .75, .3, .001, 1.e-8}) {
            double s2 = 1. - c * c;
            auto f = lossyInterface(n, kappa, c, false), g = lossyInterface(n, kappa, c, true);
            Z q = passiveRoot(n, kappa, c);
            check(q.i > 0. && q.r > 0. &&
                      (q * q - Z{n * n - kappa * kappa - s2, 2. * n * kappa}).sq() < 1.e-24,
                  "passive root");
            check((f.rp + g.rp).sq() == 0. && (f.rs + g.rs).sq() == 0. &&
                      (f.rp * f.rp + f.tp * g.tp - Z{1., 0.}).sq() < 1.e-27 &&
                      (f.rs * f.rs + f.ts * g.ts - Z{1., 0.}).sq() < 1.e-27,
                  "Fresnel reciprocity");
        }
    }
    for (double a : {0., 1.e-14, 1.e-9, 1.e-4, .08, 1.56, 99., 1.e4})
        for (double b : {0., 1.e-12, .075, 2.4, 11., 1.e3})
            for (double u : {0., 1.e-13, 1.e-4, .042, 1., 10., 1.e3})
                for (double v : {0., 1.e-8, .013, 1., -9., 47.}) {
                    Z q = dampedAperture(m, u, v, {a, b, .01}, 1.);
                    C exact = std::exp(-.01L) * interval({-a, u}) * interval({-b, v});
                    double err = abs(C(q.r, q.i) - exact);
                    if (err > maxErr) maxErr = err;
                    check(err < 1.e-12, "rectangular aperture");
                }
    std::cout << "Passive Fresnel and rectangular aperture, worst " << maxErr << "\n";
}
