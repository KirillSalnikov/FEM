#pragma once
#include "diffraction.hpp"

namespace eik {
// An analytically integrable control variate for the six specular wall
// lobes. This acts on Mueller elements AFTER all exit fields interfere.
// No geometrical path is removed. Angles in this constructor are degrees.
struct MirrorControl {
    double a, b, inverseChord, gain, intensity, polarization, coherence, mean;
    static MirrorControl prism(double kH, double ratio, double index, double theta) {
        const double h = sin(theta * pi / 360.), width = .5 * ratio;
        double b = kH * h, a = b * width;
        // |u|,|v| < .3 keeps the six rectangles on the sphere disjoint.
        if (std::min(a, b) < 4. * pi / .3) return {};
        double ct = sqrt(1. - (1. - h * h) / (index * index));
        double p = (index * h - ct) / (index * h + ct), s = (h - index * ct) / (h + index * ct);
        // In tangent coordinates (u,v), (q.n) dOmega = du dv. The
        // integral of sinc^2(t) over [-4 pi,4 pi] is twice Si(8 pi).
        constexpr double si = 1.5311312849906658;
        double mean = 6. / (4. * pi) * 4. * si * si / (a * b);
        return {a,     b,   .5 / h, 4. * h * h * width * width, .5 * (p * p + s * s), .5 * (p * p - s * s),
                p * s, mean};
    }
    EHD static double sinc(double x) { return fabs(x) < 1.e-5 ? 1. - x * x / 6. : sin(x) / x; }
    EHD double spike(Vec d, Vec s) const {
        // q is uniform on the sphere under Haar rotation at fixed theta.
        // Locate the nearest normal at pi/6 + j*pi/3 by its tangent.
        Vec q = (s - d) * inverseChord;
        double v = q.z * b;
        if (fabs(v) >= 4. * pi) return 0.;
        double x = fabs(q.x);
        double u = fmin(x, fabs(.5 * x - .86602540378443864676 * fabs(q.y)));
        double t = u * a;
        if (t >= 4. * pi) return 0.;
        double g = sinc(t) * sinc(v);
        return g * g * sqrt(fmax(0., 1. - u * u - q.z * q.z));
    }
    EHD void correct(Mueller& m, double value) const {
        const double w = gain * value;
        m.m[0] += intensity * w;
        m.m[5] += intensity * w;
        m.m[1] += polarization * w;
        m.m[4] += polarization * w;
        m.m[10] += coherence * w;
        m.m[15] += coherence * w;
    }
};
} // namespace eik
