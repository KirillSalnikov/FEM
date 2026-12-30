#pragma once
#include "average.cuh"
#include "owen.hpp"
#include "cone.hpp"
#include "plane_density.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

namespace eik {
constexpr int shifts = 8;
// With --lattice mbs --sampling hollow --seed 0, these offsets
// reproduce the rank1-v1 proposal of MBS-fast. No fields are imported.
inline constexpr uint32_t initialShift[shifts] = {11, 23, 37, 53, 71, 89, 107, 131};
struct Peak {
    double center, width, base, norm;
    Peak(double c, double w) : center(c), width(w), base(primitive(0)), norm(1. / (primitive(1) - base)) {}
    double primitive(double x) const {
        double d = x - center;
        return d / sqrt(width * width + d * d);
    }
    double cdf(double x) const { return (primitive(x) - base) * norm; }
    double pdf(double x) const {
        double d = x - center;
        double q = width * width + d * d;
        return width * width * norm / (q * sqrt(q));
    }
};
// The uniform part keeps the density positive outside the two focused
// regions. Return the density at the inverse CDF, not the CDF itself.
struct Proposal {
    double s;
    Peak spot, band, orbit{.5, .04};
    double density(double x) const {
        double d = 1 + s - x;
        return s * (1 + s) / (d * d);
    }
    double invert(double& t, double edge, double mass, double tail, double echo = 0.) const {
        const double base = 1. - edge - mass - tail - echo;
        const bool lobes = mass != 0. || tail != 0. || echo != 0.;
        const auto cdf = [&](double x) {
            if (!lobes) return x * (base + edge * s / (1. + s - x));
            return x * (base + edge * s / (1 + s - x)) + mass * spot.cdf(x) + tail * band.cdf(x) +
                   (echo ? echo * orbit.cdf(x) : 0.);
        };
        const auto pdf = [&](double x) {
            return base + edge * density(x) + mass * spot.pdf(x) + tail * band.pdf(x) +
                   (echo ? echo * orbit.pdf(x) : 0.);
        };
        // At the backscatter pole F(x)=x[(1-edge)+edge*s/(1+s-x)].
        // Invert it using the smaller root without subtractive cancellation.
        double z = 1. - edge + s;
        double x = 2. * t * (1. + s) / (z + t + sqrt((z - t) * (z - t) + 4. * s * edge * t));
        if (lobes) {
            // Additional lobes in the hollow prism. A few safeguarded
            // Newton steps usually suffice. We verify the cell below.
            double lo = 0., hi = 1.;
            for (int i = 0; i < 12; ++i) {
                double f = cdf(x);
                if (f < t)
                    lo = x;
                else
                    hi = x;
                double next = x + (t - f) / pdf(x);
                if (fabs(next - x) < 3.e-16) break;
                x = (next > lo && next < hi) ? next : .5 * (lo + hi);
            }
        }
        // Keep the 50-bit bisection grid used by saved plans. A candidate
        // is accepted only if its endpoints bracket t under the same CDF.
        constexpr double cell = 0x1p-50;
        double lo = std::clamp(floor(x / cell) * cell, 0., 1. - cell);
        if (lo > 0. && cdf(lo) >= t)
            lo -= cell;
        else if (lo < 1. - cell && cdf(lo + cell) < t)
            lo += cell;
        if ((lo > 0. && cdf(lo) >= t) || (lo < 1. - cell && cdf(lo + cell) < t)) {
            double hi = 1.;
            lo = 0.;
            for (int i = 0; i < 50; ++i) {
                double mid = .5 * (lo + hi);
                if (cdf(mid) < t)
                    lo = mid;
                else
                    hi = mid;
            }
        }
        t = lo + .5 * cell;
        return lobes ? pdf(t) : base + edge * density(t);
    }
};
class Lattice {
    PlaneDensity planes;
    uint32_t offset[shifts][3];
    int bits = 0;
    bool focused;
    bool sideNormal = false;
    double returnMass = 0.;
    ConeDensity cone;
    // The balanced generating vector was selected using the shortest
    // dual vectors of dyadic rules, before comparing the optical output.
    // Extended changes only bits above bit 15, so all prefixes up to
    // 65536 are identical. Its upper digits avoid a short fixed dual
    // vector (-792,-5,1) of the original rule for larger budgets.
    uint32_t g2, g3;
    bool owen;
    uint32_t seedOffset;
    Proposal x, y;
    Domain domain;

  public:
    Lattice(uint32_t seed, double s, int phi, bool hollow, bool mbs, bool extended = false,
            Domain domain = {}, bool sobol = false)
        : focused(hollow), g2(mbs ? 96202023u : (extended ? 18290377u : 5833u)),
          g3(mbs ? 235359721u : (extended ? 44397829u : 29957u)), owen(sobol), seedOffset(seed),
          x{s, {.6475, .0199}, {.8056, .1422}}, y{3 * s, {.5326, .0535}, {.7438, .2525}}, domain(domain) {
        for (int i = 0; i < shifts; ++i) {
            std::mt19937 rnd(initialShift[i] + seed);
            for (auto& q : offset[i]) q = rnd();
        }
        while ((1 << bits) < phi) ++bits;
    }
    // Common antipodal eigenvector of three 37-reflection itineraries
    // through the upper and lower pits. Snell's law maps the internal
    // slope to external incidence on a vertical side. Finite path
    // support is resolved by the original clipping kernels, as usual.
    static double orbitCosine(double D, double mu, double n) {
        const double a = sqrt(3.) * D;
        return n * a / std::hypot(4. * mu, a);
    }
    void focusOrbit(double D, double mu, double n) {
        const double z = orbitCosine(D, mu, n);
        if (!focused || !(mu > 0. && z >= 0. && z < 1.) || domain.cosineRange != 1. ||
            fabs(domain.gammaRange - pi / 6.) > 1e-12)
            throw std::invalid_argument("return sampling requires an accessible hollow-column axis");
        const double sb = sqrt(1. - z * z);
        // A 1/38 radian angular width, mapped to (1-cos(beta),gamma/(pi/6)).
        // Bound both widths at grazing or near-axial incidence.
        returnMass = .15;
        x.orbit = Peak{1. - z, std::max(1.e-6, sb / 38.)};
        y.orbit = Peak{1., std::min(1., 1. / (38. * sb * domain.gammaRange))};
    }
    void focusPlanes(double ka) { planes.setup(ka); }
    // At exact backscatter the outgoing azimuth cannot change the
    // observation direction. Concentrate incident azimuths near a side
    // normal and give a separate joint channel to horizontal incidence.
    void focusBackscatter(double kH, double diameter) {
        sideNormal = true;
        x.s = 2. / kH;
        y.s = 10. / (kH * diameter);
    }
    void focusCone(double kH, double diameter, double index, const std::vector<double>& theta) {
        cone.setup(kH, diameter, index, theta);
    }
    void sample(Light& l, Rotation& a, unsigned i, int rep) const {
        double u, v;
        uint32_t w;
        if (owen) {
            auto node = Owen::point(i, initialShift[rep] + seedOffset);
            u = node[0] * 0x1p-32;
            v = node[1] * 0x1p-32;
            w = node[2];
        } else {
            // Bit-reversed indices make every dyadic prefix a shifted lattice.
            uint32_t j = 0;
            for (uint32_t mask = 0x80000000u; i; i >>= 1, mask >>= 1)
                if (i & 1u) j |= mask;
            u = uint32_t(offset[rep][0] + j) * 0x1p-32;
            v = uint32_t(offset[rep][1] + g2 * j) * 0x1p-32;
            w = offset[rep][2] + g3 * j;
            if (bits) w = (w >> bits) | (w << (32 - bits));
        }
        double weight = 1.;
        if (planes.width > 0.)
            weight = planes.apply(u, v, domain);
        else if (cone.n)
            weight = cone.apply(u, v);
        else if (sideNormal) {
            double px = x.invert(u, .055, 0., 0.);
            double py = y.invert(v, (.52 + .045 * x.density(u)) / px, 0., 0.);
            weight = 1. / (px * py);
        } else if (focused) {
            double px = x.invert(u, .045, .07, .15, returnMass);
            double py =
                y.invert(v, (.015 + .03 * x.density(u)) / px, .07 * x.spot.pdf(u) / px,
                         .15 * x.band.pdf(u) / px, returnMass ? returnMass * x.orbit.pdf(u) / px : 0.);
            weight = 1. / (px * py);
        }
        double t = 2. * pi * (w * 0x1p-32);
        l = Light(acos(1 - u * domain.cosineRange), v * domain.gammaRange);
        a = {cos(t), sin(t), weight, rep};
    }
};
using Replicas = std::array<Mueller, shifts>;
struct Precision {
    // All quantities are ratios, not percentages. "scaled" divides
    // elementwise half widths by the mean M11. "ratio" also propagates
    // the uncertainty of the denominator in the normalized elements.
    Mueller mean{};
    double scaled = 0., ratio = 0.;
    int worst = 0;
    double error() const { return std::max(scaled, ratio); }
};
inline Precision estimate(const Replicas& data) {
    Precision e;
    for (const auto& z : data)
        for (int j = 0; j < 16; ++j) {
            if (!std::isfinite(z.m[j])) throw std::runtime_error("nonfinite replica");
            e.mean.m[j] += z.m[j] / shifts;
        }
    const auto& m = e.mean.m;
    if (!(m[0] > 0.) || !std::isfinite(m[0])) {
        e.scaled = std::numeric_limits<double>::infinity();
        return e;
    }
    // Student t(.975,7) for 8 independent shifts. This is a pointwise
    // statistical diagnostic, not a simultaneous or deterministic bound.
    const double factor = 2.3646242516 / (sqrt(shifts * (shifts - 1.)) * m[0]);
    for (int j = 0; j < 16; ++j) {
        double var = 0, relative = 0;
        for (const auto& z : data) {
            double a = z.m[j] - m[j], b = a - m[j] / m[0] * (z.m[0] - m[0]);
            var += a * a;
            relative += b * b;
        }
        const double s = factor * sqrt(var), r = factor * sqrt(relative);
        if (std::max(s, r) > e.error()) e.worst = j;
        e.scaled = std::max(e.scaled, s);
        e.ratio = std::max(e.ratio, r);
    }
    return e;
}
// Keep running sums only at powers of two. The optional fourth level
// restores weak paths filtered from the third. Each difference uses
// identical light directions, scattering planes and importance weights.
struct Record {
    std::map<int, Replicas> prefix[4];
    int count(int level) const { return prefix[level].empty() ? 0 : prefix[level].rbegin()->first; }
    void append(int level, int n, const Mueller* batch, int stride, double theta, bool mirror = true) {
        const int old = count(level);
        auto& next = prefix[level][n];
        if (old) next = prefix[level].at(old);
        for (int k = 0; k < shifts; ++k) {
            Mueller m = batch[k * stride];
            m.isotropic_symmetry(theta, mirror);
            for (int j = 0; j < 16; ++j) next[k].m[j] += m.m[j];
        }
    }
    Replicas term(int level, int requested = 0) const {
        int n = requested ? requested : count(level);
        const auto& positive = prefix[level].at(n);
        const Replicas* negative = nullptr;
        if (level) {
            int lower = (level == 2 && !count(1)) ? 0 : level - 1;
            negative = &prefix[lower].at(n);
        }
        Replicas out{};
        for (int k = 0; k < shifts; ++k)
            for (int j = 0; j < 16; ++j)
                out[k].m[j] = (positive[k].m[j] - (negative ? (*negative)[k].m[j] : 0.)) / n;
        return out;
    }
    Replicas result(int middle = 0) const {
        auto out = term(0);
        for (int level = 1; level < 4; ++level)
            if (count(level)) {
                auto correction = term(level, level == 1 ? middle : 0);
                for (int k = 0; k < shifts; ++k)
                    for (int j = 0; j < 16; ++j) out[k].m[j] += correction[k].m[j];
            }
        return out;
    }
};
} // namespace eik
