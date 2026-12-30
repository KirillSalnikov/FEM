#pragma once
#include "model.hpp"

namespace eik {
// At the backscatter pole, two reflections from perpendicular faces
// return every incident ray in a plane. Resolve the three coordinate
// planes of an orthogonal assembly without excluding other directions.
struct PlaneDensity {
    static constexpr double mix = .20;
    double width = 0., share = 0.;
    static bool supports(const Domain& d) {
        double n = d.gammaRange * (4. / pi);
        return (d.cosineRange == 1. || d.cosineRange == 2.) && n >= 1. - 1.e-12 &&
               fabs(n - nearbyint(n)) < 1.e-12;
    }
    void setup(double ka) {
        width = fmax(1.e-6, fmin(1., .5 / ka));
        share = mix / (3. * atan(1. / width));
    }
    template <class Cumulative> static double inverse(double hi, double q, const Cumulative& residual) {
        double lo = 0.;
        if (q <= lo || q >= hi) return q;
        for (int i = 0; i < 50; ++i) {
            double value, slope;
            residual(q, value, slope);
            if (fabs(value) < 1.e-14) break;
            if (value < 0.)
                lo = q;
            else
                hi = q;
            double m = q - value / slope;
            if (m == q) break;
            q = m > lo && m < hi ? m : .5 * (lo + hi);
        }
        return q;
    }
    // Both angular CDFs are elementary. First sample |cos(beta)|,
    // preserving the half space. Given beta, each quadrant has the
    // same azimuthal law, symmetric about its middle. The returned
    // weight divides by the full joint density exactly once.
    double apply(double& u, double& v, const Domain& domain) const {
        constexpr double base = 1. - mix;
        double s = width, k = share;
        const double incident = 1. - u * domain.cosineRange;
        auto radial = [s](double z) { return sqrt(s * s + (1. - z) * (1. + z)); };
        auto polar = [&](double z, double& value, double& slope) {
            double b = radial(z);
            value = base * z + k * (atan(z / s) + 2. * atan2(z, b)) - fabs(incident);
            slope = base + k * (s / (s * s + z * z) + 2. / b);
        };
        double z = inverse(1., fabs(incident), polar);
        double b = radial(z), w = base + k * s / (s * s + z * z), marginal = w + 2. * k / b;
        const double span = pi * .5;
        double gamma = v * domain.gammaRange;
        double offset = span * floor(gamma / span);
        double target = gamma - offset;
        auto azimuth = [&](double t, double& value, double& slope) {
            double sn = sin(t), cs = cos(t);
            value = w * t + k / b * (atan2(b * sn, s * cs) + atan2(s * sn, b * cs)) - target * marginal;
            slope =
                w +
                k * s * (1. / (b * b * sn * sn + s * s * cs * cs) + 1. / (b * b * cs * cs + s * s * sn * sn));
        };
        double t = inverse(span, target, azimuth);
        double error, density;
        azimuth(t, error, density);
        u = (1. - copysign(z, incident)) / domain.cosineRange;
        v = fmin(1., (offset + t) / domain.gammaRange);
        return 1. / density;
    }
};
} // namespace eik
