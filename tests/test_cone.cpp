#include "cone.hpp"
#include "optics.hpp"
#include <iostream>
#include <stdexcept>
using namespace eik;
static void check(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
}
// Verify against the vector Snell law, independently of the scalar
// root in sideCritical. Only directions are needed in this test.
// The prism clips the physical contribution in the full solver.
static void criticalPath(double n, double c) {
    const Shape shape(n, .7, 0., true);
    double z0 = sideCritical(n, c);
    for (double dz : {-1.e-7, 1.e-7}) {
        double z = z0 + dz;
        Vec d{-c, -sqrt(1. - c * c - z * z), z};
        Branch b[2];
        check(split(shape.facet(6), d, n, b) == 2, "entry");
        int paths = split(shape.facet(10), b[1].d, n, b);
        check(paths == (dz < 0. ? 2 : 1), "critical point on the side");
        split(shape.facet(0), b[0].d, n, b);
        check(split(shape.facet(8), b[0].d, n, b) == 2, "exit");
        Vec expected{d.x, -d.y, -d.z};
        check(norm2(expected - b[1].d) < 1.e-23, "half-turn carrier");
    }
}
// Four branches with s_z=d_z. Trace both reflection parities by
// alternating the entrance and exit facets. No path is presumed visible.
static void wedgeCarriers(double n, double theta, double fraction) {
    const Shape shape(n, .7, 0., true);
    double c = cos(theta * pi / 360.), x = fraction * c;
    ConeDensity::Curve t(c, x, 500., n * n);
    for (int j = 0; j < 4; ++j) {
        double a = (t.prism[j].centre - 1.) * pi / 6.;
        auto d = Light(acos(x), -a).d;
        int from = j % 2 ? 7 : 8;
        Branch b[2];
        check(split(shape.facet(from), d, n, b) == 2, "wedge entry");
        check(split(shape.facet(11), b[1].d, n, b) >= 1, "wedge reflection");
        check(split(shape.facet(15 - from), b[0].d, n, b) == 2, "wedge exit");
        check(!b[1].ice && fabs(d.z - b[1].d.z) < 1.e-13 &&
                  fabs(dot(d, b[1].d) - cos(theta * pi / 180.)) < 1.e-12,
              "wedge carrier");
    }
}
static void moments(double kH, double diameter, double n, const std::vector<double>& theta) {
    ConeDensity cone;
    cone.setup(kH, diameter, n, theta);
    constexpr int N = 262144;
    double m[5]{};
    for (int j = 0; j < N; ++j) {
        double u = double(j) / N, v = double((uint32_t(j) * uint32_t(99071)) & (N - 1)) / N;
        double w = cone.apply(u, v);
        check(u >= 0. && u <= 1. && v >= 0. && v <= 1. && w > 0. && w < 4.2, "invalid weighted sample");
        m[0] += w;
        m[1] += w * u;
        m[2] += w * v;
        m[3] += w * u * v;
        m[4] += w * cos(4. * pi * v);
    }
    const double exact[] = {1., .5, .5, .25, 0.};
    for (int j = 0; j < 5; ++j)
        check(fabs(m[j] / N - exact[j]) < .006, "cone changed the integration measure");
}
int main() {
    for (double n : {1.15, 1.20, 1.26, 1.3116, 1.34, 1.38, 1.48})
        for (double theta : {175., 178., 179.5, 179.9, 179.99, 179.999})
            for (int s : {-1, 1}) criticalPath(n, s * cos(theta * pi / 360.));
    for (double n : {1.20, 1.26, 1.3116, 1.34, 1.38})
        for (double theta : {175., 179.1, 179.999})
            for (double f : {0., .4, .975}) wedgeCarriers(n, theta, f);
    ConeDensity proposal;
    proposal.setup(1.e6, .05, 1.3116, {175., 179.999});
    for (double a : {0., proposal.equator, 1.})
        for (double b : {0., 1.}) {
            double u = a, v = b;
            double w = proposal.apply(u, v);
            check(w > 0. && w < 4.2 && u >= 0. && u <= 1. && v >= 0. && v <= 1., "endpoint");
        }
    proposal.setup(500., .7, 1.2, {172., 180.});
    double u = .123, v = .25;
    check(proposal.apply(u, v) == 1. && u == .123 && v == .25, "empty cone must use unit weight");
    moments(106171., .07341, 1.3116, {0., 174., 175., 176., 179.9, 179.995, 180.});
    moments(3357., .4128, 1.38, {179.5});
    std::vector<double> grid;
    for (int j = 0; j <= 50; ++j) grid.push_back(175. + j * .1);
    moments(170., .7, 1.2, grid);
    std::cout << "Side reflection and cone density checks passed\n";
}
