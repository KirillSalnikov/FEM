#include "multilevel.hpp"
#include <iostream>

using namespace eik;
using pairs::PairMean;

struct Node {
    double t, w;
};
// Independent reference for the complete box, including its rotation
// into the physical frame. The production formula uses no 3-D grid.
static std::vector<Node> gauss(int n) {
    std::vector<Node> rule;
    for (int i = 1; i <= n; ++i) {
        double x = cos(pi * (i - .25) / (n + .5)), der = 0.;
        for (int z = 0; z < 12; ++z) {
            double a = 0., b = 1.;
            for (int j = 1; j <= n; ++j) {
                double c = ((2 * j - 1) * x * b - (j - 1) * a) / j;
                a = b;
                b = c;
            }
            der = n * (x * b - a) / (x * x - 1.);
            double u = x - b / der;
            if (fabs(u - x) < 1.e-16) break;
            x = u;
        }
        rule.push_back({x, 2. / ((1. - x * x) * der * der)});
    }
    return rule;
}
static void check(bool ok, const char* text) {
    if (!ok) throw std::runtime_error(text);
}
static double box(int type, double degrees) {
    bool cap = type == 1, turn = type == 2;
    constexpr int bins = 9, index = 4;
    double h = sin(degrees * pi / 360.), c = cos(degrees * pi / 360.);
    double kW = 257., kH = 3780.;
    std::vector<Packet> cells(bins * 7);
    RingTable tab{bins, kW * h, kH * h, .5 / h, cells.data(),
                  bins, bins,   kW,     .5 / c, fmin(4. * pi, .36 * kW * c)};
    double offset = 0.;
    if (type >= 3) {
        tab.strips = 2;
        tab.wallY = 20. * pi;
        offset = (type % 2 == 1 ? 1. : -1.) * (type < 5 ? 8. * pi : 16. * pi);
    }
    Packet& bin = cells[bins * type + index];
    bin.keep({.79, .9, 31., {{.7, .1}, {-.21, .17}, {.36, .1}, {.01, -.5}}, .17, -.41});
    bin.keep({.17, .92, -17., {{-.11, .8}, {.26, -.1}, {.2, .1}, {.3, .4}}, -.6, .27});
    bin.keep({.031, .003, 1., {{.2, -.08}, {-.15, .6}, {.27, .1}, {-.28, .81}}, .24, .19});
    double step = (cap ? pi / 6. : pi * .5) / bins;
    double L = 4. * pi, Ly = turn ? tab.limitY : L;
    Mueller exact = PairMean::cell(bin, step, Ly);
    auto integrated = PairMean::ring(tab);
    double factor =
        turn ? 6. / (4. * pi * kW * kW * c * bins)
             : (cap ? 2. / (4. * pi * tab.a * tab.a * bins) : 6. / (4. * pi * tab.a * tab.b * bins));
    Mueller ref{};
    int sample = 0;
    auto sym = [&](Vec v) {
        int j = sample % 6, s = sample / 6 % 2 ? -1 : 1, t = sample / 12 % 2 ? -1 : 1;
        double co = cos(j * pi / 3.), sn = sin(j * pi / 3.);
        if (cap || turn)
            v.y *= s;
        else
            v.x *= s;
        return Vec{co * v.x - sn * v.y, co * v.y + sn * v.x, t * v.z};
    };
    auto r = gauss(40);
    for (auto z : gauss(12)) {
        double psi = step * (index + .5 + .5 * z.t);
        Vec n = cap ? Vec{0., 0., 1.} : turn ? Vec{1., 0., 0.} : Vec{0., 1., 0.};
        Vec p0 = cap    ? Vec{cos(psi), sin(psi), 0.}
                 : turn ? Vec{0., -cos(psi), sin(psi)}
                        : Vec{cos(psi), 0., sin(psi)};
        for (auto x : r)
            for (auto y : r) {
                double u = x.t * L / (turn ? kW : tab.a), v = y.t * Ly /
                                                              (turn  ? kW * c
                                                               : cap ? tab.a
                                                                     : tab.b);
                v += offset / tab.b;
                double den = sqrt(1. - u * u - v * v);
                Vec q = cap    ? p0 * u + cross(n, p0) * v + n * den
                        : turn ? n * den + p0 * u - Vec{0., sin(psi), cos(psi)} * v
                               : Vec{u, den, v};
                Vec p = p0 - (n + q) * (dot(q, p0) / (1. + den));
                Vec ray = turn ? p * h - q * c : p * c - q * h;
                Vec s = turn ? -ray - q * (2. * c) : ray + q * (2. * h);
                Jones J{};
                double jac = 0.;
                ++sample;
                bool hit =
                    turn ? tab.turnSample(sym(ray), sym(s), J, jac) : tab.sample(sym(ray), sym(s), J, jac);
                check(hit, "lost a rotation of a pilot patch");
                auto m = Mueller::from(J);
                for (int j = 0; j < 16; ++j) ref.m[j] += m.m[j] * x.w * y.w * z.w * L * Ly * .5 * jac / den;
            }
    }
    double err = 0.;
    for (int j = 0; j < 16; ++j) {
        err = std::max(err, fabs(exact.m[j] - ref.m[j]) / exact.m[0]);
        err = std::max(err, fabs(integrated.m[j] / factor - ref.m[j]) / exact.m[0]);
    }
    check(err < 1.e-9, "pair mean differs from explicit 3D quadrature");
    return err;
}
static double polar_box(double degrees) {
    constexpr int bins = 9, index = 4;
    double h = sin(degrees * pi / 360.), c = degrees == 180. ? 0. : cos(degrees * pi / 360.);
    double kW = 257., kH = 3780.;
    std::vector<Packet> cells(bins);
    RingTable tab{0, kW * h, kH * h, .5 / h, cells.data(), 0, bins, kW, c > 0 ? .5 / c : 0., 0.};
    tab.polar = true;
    tab.polarW = kW * c;
    tab.polarLimit = c == 0. ? pi * .5 : fmin(pi * .5, 4. * pi / tab.polarW);
    Packet& bin = cells[index];
    bin.keep({.79, .9, 31., {{.7, .1}, {-.21, .17}, {.36, .1}, {.01, -.5}}, .17, -.41});
    bin.keep({.17, .92, -17., {{-.11, .8}, {.26, -.1}, {.2, .1}, {.3, .4}}, -.6, .27});
    bin.keep({.031, .003, 1., {{.2, -.08}, {-.15, .6}, {.27, .1}, {-.28, .81}}, .24, .19});
    double step = .5 * pi / bins, L = 4. * pi, A = tab.polarLimit;
    auto exact = PairMean::polarCell(bin, step, A, tab.polarW);
    auto integrated = PairMean::ring(tab);
    double factor = 6. / (4. * pi * kW * bins);
    Mueller ref{};
    int sample = 0;
    auto r = gauss(40);
    for (auto psiNode : gauss(14)) {
        double psi = step * (index + .5 + .5 * psiNode.t);
        for (auto x : r)
            for (auto delta : r) {
                int k = sample % 3;
                Vec n = k == 0 ? Vec{1., 0., 0.} : Vec{.5, k == 1 ? sqrt(.75) : -sqrt(.75), 0.};
                if (c && (sample / 3) % 2) n = -n;
                double sy = (sample / 6) % 2 ? -1. : 1., sz = (sample / 12) % 2 ? -1. : 1.;
                ++sample;
                Vec t = Vec{n.y, -n.x, 0.} * sy, z{0., 0., sz};
                Vec e = t * cos(psi) + z * sin(psi), f = z * cos(psi) - t * sin(psi);
                double alpha = delta.t * A;
                double u = -x.t * L / kW, rho = sqrt(1. - u * u);
                Vec q = e * rho + n * u, p = (n * rho - e * u) * cos(alpha) - f * sin(alpha);
                Vec d = q * h - p * c, s = -q * h - p * c;
                Jones wave{};
                check(tab.polarSample(d, s, k, wave), "polar chart misses its own beam");
                auto m = Mueller::from(wave);
                for (int j = 0; j < 16; ++j) ref.m[j] += m.m[j] * psiNode.w * x.w * delta.w * .5 * L * A;
            }
    }
    double err = 0.;
    for (int j = 0; j < 16; ++j) {
        err = std::max(err, fabs(exact.m[j] - ref.m[j]) / exact.m[0]);
        err = std::max(err, fabs(integrated.m[j] / factor - ref.m[j]) / exact.m[0]);
    }
    check(err < 1.e-9, "polar interference harmonics");
    return err;
}
// Independently construct rotations from the two projected coordinates
// and the spin. The tilted chart depends on the spin itself. Its shear
// must leave the Haar Jacobian unchanged. Include a mirror of the frame.
static double facetBox(bool oblique, int sign) {
    constexpr int bins = 7, index = 5;
    const Vec n = unit(Vec{.4, -.23, -.88}), u = unit(cross(n, Vec{.81, .06, .47})),
              v = cross(n, u) * double(sign);
    double L = 4. * pi, step = 2. * pi / bins;
    SlabChart t{n, u, v, 93., 76., 0., .5, 0, bins};
    t.bound = sqrt(1. - L * L * (1. / (t.sx * t.sx) + 1. / (t.sy * t.sy)));
    if (oblique) {
        t.oblique = .34;
        t.z0 = .609;
        t.z1 = .273;
    }
    std::vector<Packet> values(bins);
    auto& row = values[index];
    row.keep({.79, .9, 31., {{.7, .1}, {-.21, .17}, {.36, .1}, {.01, -.5}}, .17, -.41});
    row.keep({.17, .92, -17., {{-.11, .8}, {.26, -.1}, {.2, .1}, {.3, -.6}}, -.22, .35});
    const auto exact = PairMean::cell(row, step);
    const auto grid = gauss(40);
    Mueller ref{};
    for (auto z : grid) {
        double psi = step * (index + .5 * (1. + z.t)), a = cos(psi), b = sin(psi);
        double sb = oblique ? sqrt((t.z0 - t.oblique * t.z1 * a * a) / (1. - t.z1 * a * a)) : 0.;
        double cb = sqrt(1. - sb * sb);
        Vec center = n * cb + u * sb, e = u * cb - n * sb;
        for (auto x : grid)
            for (auto y : grid) {
                double X = L * x.t / t.sx, Y = L * y.t / t.sy, D = sqrt(1. - X * X - Y * Y);
                Vec q = center * D + e * X + v * Y, p;
                if (oblique) {
                    Vec v1 = unit(n * (-dot(q, u)) + u * dot(q, n));
                    Vec v2 = unit(v - q * dot(v, q));
                    p = v1 * a + v2 * b;
                } else {
                    // Transport by Rodrigues' formula around the shortest arc.
                    Vec w = cross(n, q), p0 = u * a + v * b;
                    p = p0 + cross(w, p0) + cross(w, cross(w, p0)) * (1. / (1. + D));
                }
                Jones field{}, alt{};
                double jac = 0., extra;
                check(t.sample(q, p * .25, values.data(), field, jac, alt, extra) && extra == 0.,
                      "facet box lost a rotation");
                auto m = Mueller::from(field);
                double weight = x.w * y.w * z.w * L * L * .5 * jac / (D * t.mass);
                for (int j = 0; j < 16; ++j) ref.m[j] += weight * m.m[j];
            }
    }
    double err = 0.;
    for (int j = 0; j < 16; ++j) err = std::max(err, fabs(exact.m[j] - ref.m[j]));
    check(err < 1.e-9, "tilted or flat Haar integral");
    return err;
}
static void snellClosure() {
    int valid = 0;
    for (double mu : {.2, .5, .8, .99})
        for (double D : {.25, .7, 1.3})
            for (double ri : {1.01, 1.2, 1.3116, 1.6}) {
                Shape shape(ri, D, mu);
                pairs::SlabPilot pilot{};
                pilot.n = shape.f[8].n;
                pilot.tilt = 16;
                Vec m = shape.f[16].n, u = -unit(m - pilot.n * dot(m, pilot.n)), v = cross(pilot.n, u);
                for (double theta : {90., 112., 135., 157., 179., 180.}) {
                    double h = sin(theta * pi / 360.), c = cos(theta * pi / 360.);
                    SlabChart t{};
                    if (!pilot.configure(t, shape, h, c)) continue;
                    for (int j = 0; j < 21; ++j) {
                        double psi = 2. * pi * j / 21., sb, cb;
                        if (!t.centre(cos(psi) * cos(psi), sb, cb)) continue;
                        Vec q = pilot.n * cb + u * sb, p = (u * cb - pilot.n * sb) * cos(psi) + v * sin(psi);
                        Vec d = p * c - q * h, out = p * c + q * h;
                        if (dot(d, pilot.n) >= 0. || dot(out, pilot.n) <= 0.) continue;
                        // Refraction at a flat interface conserves tangential
                        // wavevector. Test without reusing the transport code.
                        auto refract = [&](Vec w, double side) {
                            Vec tangent = w - pilot.n * dot(w, pilot.n);
                            return tangent + pilot.n * (side * sqrt(ri * ri - norm2(tangent)));
                        };
                        Vec incident = refract(d, -1.), reflected = incident - m * (2. * dot(incident, m));
                        check(norm2(reflected - refract(out, 1.)) < 1.e-21, "oblique Snell return");
                        ++valid;
                    }
                }
            }
    check(valid > 500, "too few tests of the oblique path");
}
// An arbitrary rotation or reflection of the entire chart must not alter
// its integral. Sample both storage pages and the polar degeneracy.
static double cornerBox(double K, int parity) {
    constexpr int bins = 9, index = 7;
    const Vec n = unit(Vec{.3, -.17, .72}), u = unit(cross(n, Vec{-.3, .4, .01})),
              v = cross(n, u) * double(parity);
    const double L = K > 0. ? fmin(4. * pi / K, pi * .5) : pi, step = 2. * pi / bins;
    SlabChart t{n, u, v, 192., K, L, .25, 0, bins};
    t.turn = true;
    t.pages = 2;
    std::vector<Packet> values(2 * bins);
    MeshPacket row{};
    for (int j = 0; j < 11; ++j) {
        double g = 1. / (1 + j);
        Jones A{{.5, .1}, {-.21, .17 * g}, {.36 * g, .12}, {-.05, -.4}};
        row.keep({.1 + .08 * j, .08 + .034 * j, 2.4 * j, A * cis(4.7 * j) * Z{g, 0.}, .035 * j, -.021 * j});
    }
    for (int j = 0; j < row.n; ++j) values[2 * index + j / Packet::limit].keep(row.entries[j]);
    Mueller ref{};
    auto exact = PairMean::polarCell(row, step, L, K);
    auto grid = gauss(40);
    for (auto psi : grid) {
        double z = step * (index + .5 * (1. + psi.t));
        Vec e = u * cos(z) + v * sin(z), f = v * cos(z) - u * sin(z);
        for (auto x : grid) {
            double k = 4. * pi * x.t / t.sx, b = sqrt(1. - k * k);
            Vec q = e * b + n * k;
            for (auto roll : grid) {
                double a = L * roll.t;
                Vec p = ((n * b - e * k) * cos(a) - f * sin(a)) * (K > 0. ? .17 : 0.);
                Jones wave{}, alt{};
                double weight, extra;
                check(t.sample(q, p, values.data(), wave, weight, alt, extra) && extra == 0.,
                      "half-turn missed its own ray");
                auto m = Mueller::from(wave);
                double w = (.5 * psi.w) * (4. * pi * x.w) * (L * roll.w) * weight / t.mass;
                for (int l = 0; l < 16; ++l) ref.m[l] += w * m.m[l];
                if (K > 0.)
                    check(!t.sample(q, -p, values.data(), wave, weight, alt, extra),
                          "two copies of the same roll");
            }
        }
    }
    double err = 0.;
    for (int j = 0; j < 16; ++j) err = fmax(err, fabs(exact.m[j] - ref.m[j]));
    check(err < 1.e-9, "mesh half-turn integral");
    return err;
}
// Independent SO(3) quadrature across *all* transverse intervals,
// including the two tapered ends. Each knot has a different packet.
// Using the Mueller matrix of a linearly interpolated Jones amplitude
// instead of the two weighted Mueller responses fails this test.
static double fanBox(int sign) {
    constexpr int bins = 8, index = 3, knots = 5;
    const Vec n = unit(Vec{.4, -.23, -.88}), u = unit(cross(n, Vec{.81, .06, .47})),
              v = cross(n, u) * double(sign);
    double L = 4. * pi, step = 2. * pi / bins, dx = 2. * L / (knots + 1.);
    SlabChart t{n, u, v, 127., 151., 0., .25, 0, bins};
    t.pages = 2;
    t.slices = knots;
    t.bound = sqrt(1. - L * L * (1. / (t.sx * t.sx) + 1. / (t.sy * t.sy)));
    std::vector<Packet> values(bins * knots * 2);
    Mueller exact{}, ref{};
    for (int k = 0; k < knots; ++k) {
        MeshPacket row{};
        for (int i = 0; i < 10; ++i) {
            double b = 1. / (i + 1.);
            Jones A{{.7, .1}, {-.21, .17}, {.36, .1}, {.01, -.5}};
            A.b.r += .14 * i;
            A.d.i += .13 * k;
            row.keep(
                {0., .4 + .04 * i, 2. * i - k, A * (cis(.4 * k * i) * b), .17 * i - .38 * k, -.41 + .09 * i});
        }
        for (int i = 0; i < row.n; ++i)
            values[(index * knots + k) * 2 + i / Packet::limit].keep(row.entries[i]);
        auto z = PairMean::cell(row, step, L, knots);
        for (int j = 0; j < 16; ++j) exact.m[j] += z.m[j];
    }
    const auto xy = gauss(24), zgrid = gauss(18), ygrid = gauss(40);
    for (auto z : zgrid) {
        double psi = step * (index + .5 * (1. + z.t));
        Vec p0 = u * cos(psi) + v * sin(psi);
        for (int k = 0; k <= knots; ++k)
            for (auto x : xy)
                for (auto y : ygrid) {
                    double X = (dx * (k + .5 * (1. + x.t)) - L) / t.sx, Y = L * y.t / t.sy;
                    double D = sqrt(1. - X * X - Y * Y);
                    Vec q = n * D + u * X + v * Y;
                    Vec w = cross(n, q);
                    Vec p = p0 + cross(w, p0) + cross(w, cross(w, p0)) * (1. / (1. + D));
                    Jones a{}, b{};
                    double wa = 0., wb = 0.;
                    check(t.sample(q, p, values.data(), a, wa, b, wb), "transverse cell rejected");
                    auto ma = Mueller::from(a), mb = Mueller::from(b);
                    double weight = .25 * z.w * x.w * y.w * dx * L / (D * t.mass);
                    for (int j = 0; j < 16; ++j) ref.m[j] += weight * (wa * ma.m[j] + wb * mb.m[j]);
                }
    }
    double err = 0.;
    for (int j = 0; j < 16; ++j) err = std::max(err, fabs(exact.m[j] - ref.m[j]));
    check(err < 1.e-9, "transverse interference integral");
    return err;
}
int main() {
    double worst = 0.;
    // Verify taper, one empty width, rapid phase and the asymptotic
    // branch of Si independently from the packet example.
    snellClosure();
    for (int sign : {-1, 1}) worst = std::max(worst, fanBox(sign));
    for (int sign : {-1, 1})
        for (double K : {0., .02, 2., 18.7}) worst = std::max(worst, cornerBox(K, sign));
    for (int sign : {-1, 1})
        for (bool oblique : {true, false}) worst = std::max(worst, facetBox(oblique, sign));
    auto nodes = gauss(64);
    for (double a : {0., .001, .8, 2.1})
        for (double b : {.7, 1., 2.})
            for (double d : {0., .01, -.9, 3.8, 53., 154.}) {
                double L = 4. * pi, integral = 0.;
                int n = 1 + int((fabs(d) + a + b) * L / 28.);
                for (int j = 0; j < n; ++j)
                    for (auto x : nodes) {
                        double y = L * (j + .5 * (1. + x.t)) / n;
                        integral += L / n * x.w * cos(d * y) * specSinc(a * y) * specSinc(b * y);
                    }
                double err = fabs(PairMean::overlap(a, b, d) - integral);
                check(err < 2.e-10, "sinc overlap");
                worst = std::max(worst, err);
            }
    for (int type = 0; type < 7; ++type)
        for (double angle : {128., 179.9}) worst = std::max(worst, box(type, angle));
    for (double deg : {175., 177.8, 179.1, 179.9, 179.999, 180.}) worst = std::max(worst, polar_box(deg));
    std::cout << "Interference cells and sinc overlaps: " << worst << "\n";
}
