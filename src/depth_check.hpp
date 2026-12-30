#pragma once
#include "lattice.hpp"

namespace eik {
// A paired comparison on a new set of random shifts. The original
// diagram is the fixed normalisation, never the source of the shifts.
// Both a bright forward peak and a near-zero signed element are handled
// without dividing by the latter. The ratio contrast is first order.
struct DepthContrast {
    double change = 0., radius = 0.;
    int element = 0;
    bool ratio = false;
    double bound() const { return change + radius; }
    static DepthContrast paired(const Mueller& base, const Replicas& a, const Replicas& b, int count) {
        DepthContrast peak;
        if (!(base.m[0] > 0. && std::isfinite(base.m[0])))
            throw std::runtime_error("depth check requires finite positive M11 at each angle");
        for (int j = 0; j < 16; ++j) {
            for (int ratio = 0; ratio <= 1; ++ratio) {
                double coefficient = ratio ? base.m[j] / base.m[0] : 0.;
                double mean = 0., sum = 0.;
                for (int r = 0; r < shifts; ++r) {
                    const double v =
                        (b[r].m[j] - a[r].m[j] - coefficient * (b[r].m[0] - a[r].m[0])) / (count * base.m[0]);
                    const double d = v - mean;
                    mean += d / (r + 1.);
                    sum += d * (v - mean);
                }
                // Student t_{0.975,7}. Pointwise, not simultaneous.
                double spread = 2.3646242516 * sqrt(sum / (shifts * (shifts - 1.)));
                DepthContrast z{fabs(mean), spread, j, bool(ratio)};
                if (!std::isfinite(z.bound())) throw std::runtime_error("nonfinite depth contrast");
                if (z.bound() > peak.bound()) peak = z;
            }
        }
        return peak;
    }
};
struct DepthTrial {
    int from, to;
    std::vector<DepthContrast> rows;
};
} // namespace eik
