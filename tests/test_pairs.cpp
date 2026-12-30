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
    std::vector<Packet> cells(bins * 3);
    RingTable tab{bins, kW * h, kH * h, .5 / h, cells.data(),
                  bins, bins,   kW,     .5 / c, fmin(4. * pi, .36 * kW * c)};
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
int main() {
    double worst = 0.;
    // Verify taper, one empty width, rapid phase and the asymptotic
    // branch of Si independently from the packet example.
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
    for (int type = 0; type < 3; ++type)
        for (double angle : {128., 179.9}) worst = std::max(worst, box(type, angle));
    for (double deg : {175., 177.8, 179.1, 179.9, 179.999, 180.}) worst = std::max(worst, polar_box(deg));
    std::cout << "Interference cells and sinc overlaps: " << worst << "\n";
}
