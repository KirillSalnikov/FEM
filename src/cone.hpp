#pragma once
#include "model.hpp"
#include <algorithm>
#include <vector>

namespace eik {
// For a central half-turn about a horizontal axis, c=cos(theta/2).
// The two signs are the two neighboring entrance facets. At the side
// reflection, sqrt(n^2-1)=sqrt(r^2-c^2)+(r-c)/sqrt(3), with r the
// horizontal projection of the incident direction. The cap has a
// separate critical cosine. These centres guide sampling only.
inline double sideCritical(double n, double c) {
    double a = sqrt(fmax(0., n * n - 1.));
    double b = sqrt(3.) * a + c;
    double r = .5 * (sqrt(3. * b * b + 6. * c * c) - b);
    return sqrt(fmax(0., 1. - r * r));
}
// Analytic mixture in x=cos(beta), y=1-gamma/(pi/6). The input is
// uniform on the D6h domain. Each peak has finite support [0,1] and
// is normalized even if it is centred at an endpoint.
struct ConeDensity {
    static constexpr int limit = 16;
    struct Line {
        double centre, width, left, inv;
        Line() = default;
        Line(double c, double w)
            : centre(c), width(w), left(c / (w + c)), inv(1. / (left + (1. - c) / (w + (1. - c)))) {}
        double pdf(double x) const {
            double q = width + fabs(x - centre);
            return inv * width / (q * q);
        }
        double quantile(double t) const {
            double r = t / inv - left;
            return fmin(1., fmax(0., centre + width * r / (1. - fabs(r))));
        }
    };
    Line critical{}, rim[limit]{}, turning{};
    double n2 = 1., cross = 0., lens = 0.;
    double equator = 0., eps = 0., span[limit]{}, radius[limit]{};
    int n = 0;
    double horizontal = .10, side = .58, criticalMass = .55, kd = 1.;
    static constexpr double angle = 175.;
    // Every level and every new prefix use the original requested grid.
    // Updating the density from the rows still active would spoil pairing.
    void setup(double kH, double D, double index, const std::vector<double>& theta) {
        *this = ConeDensity{};
        kd = kH * D;
        std::vector<double> angles;
        for (auto t : theta)
            if (t >= angle && t < 180.) angles.push_back(cos(t * pi / 360.));
        if (angles.empty()) return;
        n = std::min(int(angles.size()), limit);
        double hwidth = fmin(1., fmax(1.e-10, 16. / kH));
        for (int j = 0; j < n; ++j) {
            auto k = n == 1 ? 0 : (j * (angles.size() - 1) + (n - 1) / 2) / (n - 1);
            rim[j] = Line(angles[k], hwidth);
        }
        double a = sideCritical(index, angles[0]), b = sideCritical(index, -angles[0]);
        double cap = sqrt(fmax(0., index * index - 1.));
        if (cap < fmin(a, b) || a * b == 0.) criticalMass *= .4;
        if (angles[0] * kd < 10.) horizontal = .04;
        critical = Line(.5 * (a + b), .065 + .5 * fabs(a - b));
        n2 = index * index;
        if (index > 1. && index < sqrt(3.)) {
            // At the fold of a 60-degree wedge the horizontal relative
            // index is sqrt(3). Most paths are on its illuminated side.
            double xc = sqrt(fmax(0., .5 * (3. - n2)));
            turning = Line(fmax(.0, xc - .035), .05);
            double focus = fmax(0., fmin(1., (1. / D - 2.5) / 6.));
            cross = .13 * focus;
            lens = .045 * focus;
            equator = .065 * focus;
            eps = fmax(1.e-10, 2. / kH);
            for (int j = 0; j < n; ++j) {
                span[j] = atan2(rim[j].centre, eps);
                radius[j] = hypot(rim[j].centre, eps);
            }
        }
    }
    // At exact backscatter the two possible reflection parities
    // fold onto one curve on the D6h domain. cos(i+j)=(5-3*nu^2)/4.
    Line wedge(double r) const {
        double c = fmax(-1., fmin(1., .5 - .75 * (n2 - 1.) / fmax(r * r, 1e-30)));
        double a = 1. - fabs(2. - 3. * acos(c) / pi);
        double width = 10. / (fmax(kd * (pi / 6.) * r, 1.e-10) * (.55 + sqrt(fmax(0., 1. - c * c))));
        return Line(fmax(0., a), fmin(1., fmax(1.e-10, width)));
    }
    // Side-to-side refraction with s_z=d_z. At fixed x=|d_z|
    // the horizontal deviation from retroreflection is +/-delta.
    struct Curve {
        Line wall, prism[4];
        Curve(double c, double x, double kd, double n2) {
            double r2 = 1. - x * x, r = sqrt(r2), nu2 = (n2 - x * x) / r2;
            double delta = 2. * asin(fmin(1., sqrt(fmax(0., c * c - x * x)) / r));
            double width = fmax(1.e-10, 1. / fmax(1., kd * r * (pi / 6.)));
            wall = Line(delta * 3. / pi, fmin(1., 5. * width));
            int i = 0;
            for (double h : {-delta, delta}) {
                double d = cos(pi / 3. + h);
                double U = acos(fmin(1., fmax(-1., (1. + .5 * d - .75 * nu2) / (.5 + d))));
                for (int dir : {-1, 1}) {
                    double centre = 1. - fabs(2. - 3. * (U + dir * h) / pi);
                    prism[i++] = Line(fmax(0., centre), fmin(1., (dir < 0 ? 3. : 6.) * width));
                }
            }
        }
        double pdf(double y) const {
            double t = wall.pdf(y);
            for (auto& q : prism) t += q.pdf(y);
            return .2 * t;
        }
        double draw(double t) const {
            int i = std::clamp(int(t * 5), 0, 4);
            return (i == 4 ? wall : prism[i]).quantile(t * 5 - i);
        }
    };
    // A uniform component covers all other paths. Select one component
    // with an interval of a lattice coordinate. Evaluate the full mixture
    // density at the resulting point, including overlaps between peaks.
    double apply(double& u, double& v) const {
        // Select the equatorial family with one part of u. On the
        // complement use the conditional side/axis proposal.
        if (!n) return 1.;
        double t = (1. - u) / (1. - equator), z = 1. - v;
        double s = 1. - cross - lens, raw = s * (1. - horizontal - side), h = s * horizontal;
        double top = s * side * criticalMass, rest = s * side - top;
        double broad = lens + .45 * cross, flat = raw + rest + .55 * cross;
        double x, y;
        int chosen = -1;
        if (t >= 1. && equator > 0.) {
            double id = n * u / equator;
            chosen = std::clamp(int(id), 0, n - 1);
            x = fmin(rim[chosen].centre, radius[chosen] * sin(span[chosen] * (id - chosen)));
        } else if (t < flat)
            x = t / flat;
        else if (t < flat + broad)
            x = turning.quantile((t - flat) / broad);
        else if (t < 1. - h)
            x = critical.quantile((t - flat - broad) / top);
        else {
            double id = n * (u - equator) / ((1. - equator) * h);
            int j = std::clamp(int(id), 0, n - 1);
            x = rim[j].quantile(id - j);
        }
        Line turn[limit];
        double r = sqrt(fmax(0., 1. - x * x));
        double g = cross > 0. ? turning.pdf(x) : 0.;
        double qx = raw + lens * g, qw = cross * (.55 + .45 * g);
        for (int j = 0; j < n; ++j) {
            double c = rim[j].centre;
            qx += h / n * rim[j].pdf(x);
            double a = asin(fmin(.5, c / fmax(1.e-15, r)));
            double width = fmax(1.e-10, 6. / fmax(6., kd * (pi / 6.) * r * cos(a)));
            turn[j] = Line(a * (6. / pi), width);
        }
        double qy = rest + top * critical.pdf(x);
        auto beam = wedge(r);
        double sum = qx + qy + qw;
        if (chosen >= 0)
            y = Curve(rim[chosen].centre, x, kd, n2).draw(z);
        else if (z * sum < qx)
            y = z * sum / qx;
        else if (z * sum < qx + qw)
            y = beam.quantile((z * sum - qx) / qw);
        else {
            double id = n * v * sum / qy;
            int j = std::clamp(int(id), 0, n - 1);
            y = turn[j].quantile(id - j);
        }
        double p = qx + qw * beam.pdf(y);
        for (int j = 0; j < n; ++j) p += qy / n * turn[j].pdf(y);
        p *= 1. - equator;
        if (equator > 0.) {
            for (int j = 0; j < n; ++j) {
                double c = rim[j].centre;
                if (x > c) continue;
                double prob = 1. / (span[j] * sqrt(fmax(0., c * c - x * x) + eps * eps));
                p += equator * prob * Curve(c, x, kd, n2).pdf(y) / n;
            }
        }
        u = 1. - x;
        v = 1. - y;
        return 1. / p;
    }
};
} // namespace eik
