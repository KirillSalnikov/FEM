#include "mirror.hpp"
#include "tmatrix/harmonics.hpp"
#include <iostream>

using namespace eik;
static void check(bool valid, const char* text) {
    if (!valid) throw std::runtime_error(text);
}

// Integrate the norm of the existing complex contour integral, independent
// of MirrorFacet::shape. Use two Gauss rules. For triangles, put the three
// ordered vertex phases at 0 <= t <= w <= 8 pi, then permute them.
static void areaIntegral(bool tri) {
    Face f{};
    f.n = {0, 0, 1};
    f.u = {1., .1, 0.};
    f.v = {.2, .75, 0.};
    f.hull = true;
    f.tri = tri;
    const double jac = sqrt(norm2(cross(f.u, f.v)));
    f.area = jac / (1 + tri);
    std::vector<MirrorFacet> active;
    const double kh = 350., theta = 85., h = sin(theta * pi / 360.), scale = 2. * kh * h;
    auto d = MirrorControl::mesh(kh, {f}, 1.3116, theta, active);
    check(d.count == 1 && d.facets == active.data(), "missing specular feature");
    Mask mask;
    mask.full(tri);
    tm::Rule nodes(56);
    double mass = 0., worst = 0.;
    const double edge = 8. * pi;
    for (size_t i = 0; i < nodes.angle.size(); ++i) {
        double w = edge * .5 * (1 + cos(nodes.angle[i]));
        double upper = tri ? w : edge;
        for (size_t j = 0; j < nodes.angle.size(); ++j) {
            double t = upper * .5 * (1 + cos(nodes.angle[j]));
            double value = aperture(mask, t, w).sq() * (tri ? 4. : 1.);
            mass += value * (edge * upper * .25) * nodes.weight[i] * nodes.weight[j];
            for (auto v : {UV{t, w}, UV{w, t}, UV{-t, w - t}, UV{-w, t - w}, UV{w - t, -t}, UV{t - w, -w}}) {
                double direct = aperture(mask, v.x, v.y).sq() * (tri ? 4. : 1.);
                worst = std::max(worst, fabs(direct - MirrorFacet::shape(v.x, v.y, tri)));
            }
        }
    }
    const double avg = (tri ? 6 : 4) * mass * f.area * f.area / (4. * pi * scale * scale * jac);
    check(worst < 2.e-11 && fabs(avg / d.mean - 1.) < 2.e-12, "wrong specular lobe integral");
    check(d.facets[0].spike({0., 0., 1.}) == f.area * f.area, "normalization at mirror direction");
    check(!MirrorControl::mesh(kh, {f}, 1.3116, .01, active).count, "overlapping tangent domain");
    f.subdivided = true;
    check(!MirrorControl::mesh(kh, {f}, 1.3116, theta, active).count, "included an asymmetric subdivision");
    f.subdivided = false;
    f.hull = false;
    check(!MirrorControl::mesh(kh, {f}, 1.3116, theta, active).count, "included an occluded face");
}
int main() {
    areaIntegral(true);
    areaIntegral(false);
}
