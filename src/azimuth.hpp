#pragma once
#include "model.hpp"

namespace eik {
// An unbiased change of variables for an extruded solid. We use the
// directions of the central rays to propose azimuths. Diffraction and
// interference are still evaluated over the entire circle.
struct AzimuthProposal {
    double kH, diameter, n;
    struct Pair {
        double x, y, a, weight, range;
        EHD double density(double c, double s, bool fast = false) const {
#ifdef __CUDA_ARCH__
            if (fast) {
                float dx = c - x, u = s - y, v = s + y, q = a;
                float r = 1 - q * q;
                float b = 4 * q * q + r * dx * dx;
                return float(2 * a * weight) * (__frcp_rn(b + r * u * u) + __frcp_rn(b + r * v * v));
            }
#else
            (void)fast;
#endif
            // Sum of the two wrapped Cauchy densities, each with half
            // the mass. Chord lengths remain accurate at very small a.
            double base = 4. * a * a + (1. - a * a) * (c - x) * (c - x);
            double p = base + (1. - a * a) * (s - y) * (s - y);
            double m = base + (1. - a * a) * (s + y) * (s + y);
            return 2. * a * weight * (1. / p + 1. / m);
        }
    };
    // At fixed incidence and theta all azimuths share this mixture.
    // Keep angles and the near-peak chord difference in double precision.
    struct Distribution {
        Pair lobes[6];
        int count;
        double sum, offset;
        EHD void setup(const AzimuthProposal& config, const Light& sun, double ct, double st, double start) {
            count = 0;
            sum = 0;
            offset = start;
            // With the incident basis in Light, s_z = ca + cb*cos(phi).
            if (config.kH == 0.) return;
            double ca = sun.d.z * ct, cb = sun.axes.p.z * st;
            if (fabs(cb) < 1.e-10) return;
            // The side wall conserves p_z. Cap reflection changes its sign
            // and refraction across a cap changes p_z^2 by +/- (n^2-1).
            // Each magnitude may have either sign after internal reflections.
            const double z = sun.d.z;
            for (int q = 0; q < 6; q++) {
                double z2 =
                    z * z + (q < 2 ? 0. : (q < 4 ? 1. - config.n * config.n : config.n * config.n - 1.));
                if (z2 < 0. || z2 > 1.) continue;
                const double target = (q % 2 ? 1. : -1.) * sqrt(z2);
                const double t = (target - ca) / cb;
                // Widths in longitudinal momentum are proportional to
                // 1/(config.kH) on a side wall and 1/(kD) on a cap.
                const double dz = q < 2 ? 4. / config.kH : 5. / (config.kH * config.diameter);
                const double w = fabs(dz / cb);
                if (fabs(t) > 1. + 4. * w || w > .75) continue;
                const double x = fmax(-1., fmin(1., t)), y = sqrt(fmax(0., 1. - x * x));
                const double a = fmin(1., .5 * w / sqrt(y * y + .5 * w));
                if (!(a > 1.e-14)) continue;
                const double weight = q == 0 ? .55 : (q == 1 ? .2 : .12);
                lobes[count++] = {x, y, a, weight, 2. / weight};
                sum += weight;
            }
        }
        EHD double draw(double u, double& c, double& s, bool fast = false) const {
            if (!count) return 1.;
            // Positive uniform component guarantees support away from all lobes.
            constexpr double base = .20;
            u = (u >= 1. ? u - 1. : u) * (base + sum);
            Pair choice{1., 0., 1., 1., 2.};
            double f = u / base;
            u -= base;
            for (int j = 0; j < count; j++) {
                auto v = lobes[j];
                if (u >= 0. && u < v.weight) {
                    f = u * v.range;
                    if (f >= 1.) {
                        f -= 1.;
                        v.y = -v.y;
                    }
                    choice = v;
                }
                u -= v.weight;
            }
            // tan(delta/2) = a tan(pi(f-1/2)) avoids an inverse tangent
            // when forming the sampled (cos(phi), sin(phi)).
            double sh, ch;
#ifdef __CUDA_ARCH__
            sincospi(f - .5, &sh, &ch);
            sh *= choice.a;
#else
            sh = sin(pi * (f - .5)) * choice.a;
            ch = cos(pi * (f - .5));
#endif
            double norm = 1. / (sh * sh + ch * ch);
            double r = (ch * ch - sh * sh) * norm, i = 2. * sh * ch * norm;
            c = choice.x * r - choice.y * i;
            s = choice.y * r + choice.x * i;
            double p = base;
            for (int j = 0; j < count; j++) p += lobes[j].density(c, s, fast);
            return (base + sum) / p;
        }
    };
    EHD double operator()(const Light& sun, double ct, double st, double& c, double& s) const {
        Distribution distribution;
        distribution.setup(*this, sun, ct, st, 0.);
        return distribution.draw(.5 + atan2(s, c) / (2. * pi), c, s);
    }
};
} // namespace eik
