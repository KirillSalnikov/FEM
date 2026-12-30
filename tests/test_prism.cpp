#include "lattice.hpp"
#include <iostream>

using namespace eik;
static void check(bool valid, const char* text) {
    if (!valid) throw std::runtime_error(text);
}
int main() {
    for (double ka : {20., 200., 500., 760., 1000., 2000., 7000., 10000.}) {
        auto body = Dimensions::scice(ka, .532);
        const double ratio = body.diameter / body.height;
        Shape prism(1.3116, ratio, 0., true);
        check(fabs(2 * pi / .532 * body.height * prism.req / ka - 1.) < 2.e-15, "volume radius");
        check(fabs(ka < 501. ? ratio - .7 : body.diameter / sqrt(body.height) - 6.96) < 2.e-14, "column law");
        for (int cap : {0, 12}) {
            const auto& f = prism.f[cap];
            Mask m;
            sunlight(prism, cap, -f.n, m);
            check(m.n == 6 && fabs(m.area() - .75) < 1.e-14, "hexagonal support");
            check(fabs(f.jacobian() * m.area() - f.area) < 1.e-14, "cap Jacobian");
            check(fabs(8. * f.area / (3. * sqrt(3.) * ratio * ratio) - 1.) < 1.e-14, "cap physical area");
            for (int i = 0; i < 6; i++) check(f.inside(m.v[i]), "vertices");
            check(!f.inside({.01, .99}), "rectangle corner");
            push(f, prism.f[12 - cap], -f.n, 1., m);
            check(m.n == 6 && fabs(m.area() - .75) < 1.e-14, "opposite cap");
        }
    }
    // Change of variables in the observation azimuth. Check the
    // normalization and low cyclic moments, including the case n^2<1.5
    // where both changes of longitudinal momentum can be present.
    double worst = 0.;
    constexpr int n = 131072;
    for (double index : {1.12, 1.3116, 1.7})
        for (double beta : {.8, 1.35})
            for (double theta : {.3, 1.5, 2.1, pi}) {
                Light l(beta, .18);
                AzimuthProposal p{1.05e5, .074, index};
                double sum = 0., x = 0., y = 0., x2 = 0., xy = 0.;
                for (int j = 0; j < n; j++) {
                    double a = 2 * pi * (j + .37) / n, c = cos(a), s = sin(a);
                    double w = p(l, cos(theta), sin(theta), c, s);
                    check(w > 0. && w < 10. && fabs(c * c + s * s - 1.) < 5.e-14, "azimuth weight or norm");
                    sum += w;
                    x += c * w;
                    y += s * w;
                    x2 += c * c * w;
                    xy += c * s * w;
                }
                worst = std::max(
                    {worst, fabs(sum / n - 1.), fabs(x / n), fabs(y / n), fabs(x2 / n - .5), fabs(xy / n)});
            }
    std::cout << "prism azimuth weighted moment error " << worst << '\n';
    check(worst < 4.e-4, "biased azimuth rule");
    // Extending the rank-one rule keeps every node up to 2^16 and
    // separates the generators after that prefix.
    Lattice base(373, .01, 64, false, false);
    Lattice extended(373, .01, 64, false, false, true);
    for (unsigned i : {0u, 1u, 549u, 65535u, 65536u}) {
        Light d(0., 0.), e(0., 0.);
        Rotation p, q;
        base.sample(d, p, i, 2);
        extended.sample(e, q, i, 2);
        check((norm2(d.d - e.d) == 0. && p.c == q.c && p.s == q.s) == (i < 65536u),
              "extended lattice prefix");
    }
    // Project the known sphere measure onto a single wall's tangent
    // rectangle. The change of variables contributes 1/(q.n).
    for (double theta : {25., 70., 120., 180.}) {
        auto g = MirrorControl::prism(3357., .4128, 1.3116, theta);
        check(g.gain > 0. && g.mean > 0., "inactive mirror control");
        double chord = 1. / g.inverseChord;
        double sample = 0.;
        constexpr int perSide = 256;
        const double du = 8. * pi / (g.a * perSide), dv = 8. * pi / (g.b * perSide);
        for (int i = 0; i < perSide; ++i)
            for (int j = 0; j < perSide; ++j) {
                double u = (i + .5 - perSide * .5) * du, v = (j + .5 - perSide * .5) * dv;
                double y = sqrt(1. - u * u - v * v);
                Vec q{u, y, v};
                Vec s = frame(q).p * sqrt(std::max(0., 1. - chord * chord * .25));
                sample += g.spike(s - q * (chord * .5), s + q * (chord * .5)) / y;
            }
        check(fabs(6. * sample * du * dv / (4. * pi * g.mean) - 1.) < 2.e-8, "analytic mirror average");
    }
    check(MirrorControl::prism(100., .4, 1.3116, 0.).gain == 0., "forward mirror cutoff");
    Lattice rule(777, .01, 64, false, false);
    rule.focusBackscatter(50000., .08);
    double mass = 0., z2 = 0.;
    for (int k = 0; k < shifts; k++)
        for (int i = 0; i < 16384; i++) {
            Light l(0., 0.);
            Rotation r;
            rule.sample(l, r, i, k);
            mass += r.weight;
            z2 += r.weight * l.d.z * l.d.z;
        }
    check(fabs(mass / n - 1.) < .003 && fabs(z2 / n - 1. / 3.) < .003, "backscatter Haar moments");
}
