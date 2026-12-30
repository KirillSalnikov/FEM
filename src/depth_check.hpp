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
// Require the entire remaining tail to be consistent, not just
// the two values nearest to the proposed cut. A suggestion is never
// an acceptance of a diagram computed at a shallower depth.
struct DepthTail {
    int depth, farther;
    double upper;
    int from, to;
    bool supported(int last) const { return farther >= 2 && last >= depth + std::max(2, (depth + 1) / 2); }
    static std::vector<DepthTail> bounds(const std::vector<int>& grid,
                                         const std::vector<DepthTrial>& trials) {
        std::vector<DepthTail> out;
        for (size_t i = 0; i + 1 < grid.size(); ++i) {
            DepthTail q{grid[i], int(grid.size() - i - 1), 0., grid[i], grid[i + 1]};
            for (const auto& t : trials)
                if (t.from >= q.depth) {
                    for (const auto& e : t.rows)
                        if (e.bound() > q.upper) {
                            q.upper = e.bound();
                            q.from = t.from;
                            q.to = t.to;
                        }
                }
            out.push_back(q);
        }
        return out;
    }
};
} // namespace eik
