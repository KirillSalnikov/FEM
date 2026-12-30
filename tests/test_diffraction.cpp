#include "diffraction.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using namespace eik;

static double sinc(double x) {
    return x == 0. ? 1. : sin(x) / x;
}
static Z transform(const Mask& m, double u, double v) {
    return aperture(m, u, v) * cis(u * m.v[0].x + v * m.v[0].y) * (signed_area(m) < 0. ? -1. : 1.);
}
// Independent tensor-product Gauss-Legendre rule on a triangle, using
// a Duffy transform of [0,1]^2. Build the nodes once on the CPU.
struct Gauss {
    static constexpr int n = 48;
    double x[n], w[n];
    Gauss() {
        for (int i = 0; i < n; ++i) {
            double z = cos(pi * (i + .75) / (n + .5)), derivative = 0;
            for (int j = 0; j < 20; ++j) {
                double a = 1., b = z;
                for (int l = 2; l <= n; ++l) {
                    double c = ((2 * l - 1) * z * b - (l - 1) * a) / l;
                    a = b;
                    b = c;
                }
                derivative = n * (a - z * b) / (1. - z * z);
                z -= b / derivative;
                if (fabs(b / derivative) < 2.e-16) break;
            }
            x[i] = (1. + z) * .5;
            w[i] = 1. / ((1. - z * z) * derivative * derivative);
        }
    }
    Z integrate(const Mask& m, double u, double v) const {
        Z sum{};
        const UV a = m.v[0];
        for (int t = 1; t + 1 < m.n; ++t) {
            UV b = m.v[t], c = m.v[t + 1];
            double d = fabs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) {
                    double l = x[i], h = x[j] * (1. - l);
                    double p = a.x * (1. - l - h) + b.x * l + c.x * h;
                    double q = a.y * (1. - l - h) + b.y * l + c.y * h;
                    sum = sum + cis(u * p + v * q) * (w[i] * w[j] * (1. - l) * d);
                }
        }
        return sum;
    }
};
static double apertures() {
    Mask m{};
    m.full(0);
    double error = 0.;
    for (double u : {0., 1.e-16, 1.e-8, 1.e-3, .0101, 1., 2. * pi, 88., 1.e4})
        for (double v : {0., 1.e-8, -.25, 1.3, 1.e3}) {
            Z exact = cis(.5 * (u + v)) * (sinc(.5 * u) * sinc(.5 * v));
            for (int i = 0; i < 2; ++i) {
                std::reverse(m.v, m.v + m.n);
                error = std::max(error, sqrt((transform(m, u, v) - exact).sq()));
            }
        }
    Gauss g;
    std::mt19937_64 rnd(345);
    std::uniform_real_distribution<double> h(-1., 1.);
    for (int r = 0; r < 120; ++r) {
        m.full(r % 2);
        m.crop({h(rnd), h(rnd), .4});
        m.crop({h(rnd), h(rnd), .3});
        if (!m.good()) continue;
        if (r % 3 == 0) std::reverse(m.v, m.v + m.n);
        double u = 35. * h(rnd), v = 35. * h(rnd);
        error = std::max(error, sqrt((transform(m, u, v) - g.integrate(m, u, v)).sq()));
    }
    return error;
}
// A whole plane wave on a closed surface has no radiated field. Include
// tangent walls explicitly, independent of the matched-index CLI shortcut.
static double closed() {
    double err = 0.;
    for (double mu : {0., .8, .99})
        for (double beta : {0., .7, .5 * pi}) {
            Shape shape(1., .7, mu);
            Light l(beta, .13);
            for (double kH : {.1, 50., 642., 1320.})
                for (double angle : {0., .0001, .1, 1.1, pi / 2., pi}) {
                    Detector o = Detector::make(l, angle, .41);
                    Jones total{};
                    for (const auto& f : shape.f) {
                        Mask m{};
                        m.full(f.tri);
                        Source s{{}, l.d, 0., f.area * (1. + f.tri), 0, 0};
                        s.current.add(f.n, l.d, 1., incident(l));
                        total = total + radiate(f, m, s, o, kH);
                    }
                    err = std::max(err, sqrt(total.sq()));
                }
        }
    return err;
}
static double stokes() {
    Jones j{{.4, .2}, {-.7, .53}, {-.9, -.6}, {.21, .33}};
    auto m = Mueller::from(j);
    double err = 0.;
    auto vector = [](Z p, Z s, double* a) {
        a[0] = p.sq() + s.sq();
        a[1] = p.sq() - s.sq();
        a[2] = -2. * (p * s.conj()).r;
        a[3] = 2. * (p * s.conj()).i;
    };
    for (int k = 0; k < 8; ++k) {
        Z p{1. + k, .71}, s{1. - k, .62 * k};
        double x[4], y[4];
        vector(p, s, x);
        vector(j.a * p + j.b * s, j.c * p + j.d * s, y);
        for (int i = 0; i < 4; ++i) {
            double z = 0.;
            for (int r = 0; r < 4; ++r) z += m.m[4 * i + r] * x[r];
            err = std::max(err, fabs(y[i] - z));
        }
    }
    return err;
}
// Rotate the scattering plane explicitly. At the backward pole the
// output p vector reverses, so the two basis rotations have equal signs.
static double poles() {
    Jones j{{.4, .2}, {-.7, .53}, {-.9, -.6}, {.21, .33}};
    auto rotation = [](double t) { return Jones{{cos(t), 0}, {-sin(t), 0}, {sin(t), 0}, {cos(t), 0}}; };
    Jones mirror{{1., 0}, {}, {}, {-1., 0}};
    double worst = 0.;
    for (bool paired : {true, false})
        for (double angle : {0., 180.}) {
            auto analytic = Mueller::from(j);
            analytic.isotropic_symmetry(angle, paired);
            Mueller explicit_sum{};
            for (int p = 0; p < 16; ++p) {
                double t = 2. * pi * p / 16;
                Jones a = rotation(angle == 0. ? -t : t) * j * rotation(t);
                for (Jones q : {a, paired ? mirror * a * mirror : a}) {
                    const auto m = Mueller::from(q);
                    for (int k = 0; k < 16; ++k) explicit_sum.m[k] += m.m[k] / 32.;
                }
            }
            for (int k = 0; k < 16; ++k) worst = std::max(worst, fabs(analytic.m[k] - explicit_sum.m[k]));
        }
    return worst;
}
int main() {
    double a = apertures(), c = closed(), s = stokes(), p = poles();
    std::cout << "aperture error " << a << " closed surface " << c << " Stokes " << s << " poles " << p
              << "\n";
    if (!(a < 5.e-13 && c < 2.e-12 && s < 2.e-13 && p < 1.e-13))
        throw std::runtime_error("diffraction regression");
}
