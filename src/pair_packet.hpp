#pragma once
#include "diffraction.hpp"
namespace eik {
EHD double specSinc(double x) {
    return fabs(x) < 1.e-5 ? 1. - x * x / 6. : sin(x) / x;
}
// A local plane-wave phase times a separable aperture. The three
// detunings are coordinates of a *control* on the rotation group.
// The production transport and diffraction still evaluate the full field.
struct Echo {
    double u, v, omega;
    Jones A;
    double xi, eta;
    EHD Jones eval(double x, double y, double t) const {
        return A * (cis(omega * t + xi * x + eta * y) * (specSinc(x * u) * specSinc(y * v)));
    }
};
template <int Limit> struct EchoPacket {
    static constexpr int limit = Limit;
    int n = 0;
    Echo entries[limit];
    // Rank only the pilot amplitudes, never the physical rays. The
    // residual from any ray outside this list is still sampled.
    void keep(Echo e) {
        int i = n;
        if (i == limit && e.A.sq() <= entries[i - 1].A.sq()) return;
        if (i == limit)
            --i;
        else
            ++n;
        for (; i > 0 && e.A.sq() > entries[i - 1].A.sq(); --i) entries[i] = entries[i - 1];
        entries[i] = e;
    }
    EHD Jones field(double x, double y, double t) const {
        Jones a{};
        for (int i = 0; i < n; ++i) a = a + entries[i].eval(x, y, t);
        return a;
    }
};
using Packet = EchoPacket<8>;
using MeshPacket = EchoPacket<16>;
EHD Jones rollJones(Jones A, double c, double s) {
    const Jones R{{c, 0.}, {s, 0.}, {-s, 0.}, {c, 0.}};
    return R * A * R;
}
// A chart of the direction q = (s-d)/(2 sin(theta/2)) near an arbitrary
// reflecting plane. Transport the bisector p back to its central normal.
struct SlabChart {
    Vec n, u, v;
    double sx, sy, bound, mass;
    int offset, count;
    // Internal reflection from an oblique plane and return through
    // the same entrance. cos(beta) n + sin(beta) u is the central q.
    // beta depends on the roll of the scattering plane.
    double oblique = 0., z0 = 0., z1 = 0.;
    bool turn = false;
    int pages = 1, slices = 1;
    EHD Jones fieldAt(const Packet* data, int j, double x, double y, double t) const {
        auto aim = data + offset + j * pages;
        Jones out = aim->field(x, y, t);
        if (pages == 2) out = out + aim[1].field(x, y, t);
        return out;
    }
    EHD bool centre(double ca2, double& sn, double& cs) const {
        double e = 1. - z1 * ca2;
        double t = (z0 - oblique * z1 * ca2) / e;
        sn = sqrt(fmin(1., fmax(0., t)));
        cs = sqrt(fmax(0., 1. - sn * sn));
        return t >= 0. && t <= 1.;
    }
    EHD bool sample(Vec q, Vec p, const Packet* data, Jones& field, double& jac, Jones& alt,
                    double& jac2) const {
        jac2 = 0.;
        double g = dot(q, n);
        if (turn) {
            double x = sx * g;
            if (fabs(x) >= 4. * pi) return false;
            double a = dot(q, u), b = dot(q, v);
            double alpha = 0.;
            if (sy > 0.) {
                if (dot(p, n) < 0.) return false;
                alpha = atan2(b * dot(p, u) - a * dot(p, v), dot(p, n));
                if (fabs(alpha) > bound) return false;
            }
            double psi = atan2(b, a);
            if (psi < 0.) psi += 2. * pi;
            double step = 2. * pi / count;
            int k = lo(int(psi / step), count - 1);
            auto t = fieldAt(data, k, x, sy * alpha, psi - (k + .5) * step);
            field = sy > 0. ? rollJones(t, cos(alpha), sin(alpha)) : t;
            jac = mass;
            return true;
        }
        if (oblique > 0.) {
            double Y = dot(q, v), y = sy * Y;
            if (fabs(y) >= 4. * pi) return false;
            double X = dot(q, u), ca = g * dot(p, u) - X * dot(p, n), sa = dot(p, v);
            double b, a;
            centre((ca * ca) / fmax(ca * ca + sa * sa, 1.e-100), b, a);
            double den = g * a + X * b;
            if (den < bound - 1.e-10) return false;
            double x = sx * (X * a - g * b);
            if (fabs(x) >= 4. * pi) return false;
            double psi = atan2(sa, ca);
            if (psi < 0.) psi += 2. * pi;
            double step = 2. * pi / count;
            int j = lo(int(psi / step), count - 1);
            field = fieldAt(data, j, x, y, psi - step * (j + .5));
            jac = den * mass;
            return true;
        }
        if (g < bound - 1.e-10) return false;
        double x = sx * dot(q, u), y = sy * dot(q, v);
        if (fabs(x) >= 4. * pi || fabs(y) >= 4. * pi) return false;
        p = p - (n + q) * (dot(n, p) / (1. + g));
        double psi = atan2(dot(p, v), dot(p, u));
        if (psi < 0.) psi += 2. * pi;
        double step = 2. * pi / count;
        int j = lo(int(psi / step), count - 1);
        // Interpolate Mueller responses of neighbouring knots.
        // Never add fields from different incident directions.
        // At both endpoints of the support the response is zero.
        if (slices > 1) {
            double dx = 8. * pi / (slices + 1.);
            double fi = (x + 4. * pi) / dx;
            int k = lo(slices, int(fi));
            double f = fmin(1., fmax(0., fi - k));
            jac = g * mass * (1. - f);
            field = k == 0 ? Jones{} : fieldAt(data, j * slices + k - 1, dx * f, y, psi - step * (j + .5));
            if (k < slices) {
                jac2 = g * mass * f;
                alt = fieldAt(data, j * slices + k, dx * (f - 1.), y, psi - step * (j + .5));
            }
            return true;
        }
        field = fieldAt(data, j, x, y, psi - step * (j + .5));
        jac = g * mass;
        return true;
    }
};
// One angular row. First the six walls, then both end faces,
// then directions related by a half-turn about a horizontal axis.
// All reductions here act on the known D6h symmetry of the pilot.
struct RingTable {
    int bins;
    double a, b, ih;
    const Packet* packets;
    int caps = 0;
    int turns = 0;
    double kW = 0., ic = 0., limitY = 0.;
    bool polar = false;
    double polarLimit = 0., polarW = 0., wallY = 4. * pi;
    int strips = 0;
    EHD static Jones rotate(Jones A, double c, double s) { return rollJones(A, c, s); }
    EHD bool polarSample(Vec d, Vec s, int index, Jones& field) const {
        constexpr double z = .86602540378443864676;
        Vec n = index == 0 ? Vec{1., 0., 0.} : Vec{.5, index == 1 ? z : -z, 0.};
        Vec q = (d - s) * ih;
        double u = dot(q, n);
        if (fabs(u) * kW >= 4. * pi) return false;
        Vec p = -(s + d);
        if (ic > 0. && dot(p, n) < 0.) {
            n = -n;
            u = -u;
        }
        Vec v{n.y, -n.x, 0.};
        double a = dot(v, q), b = q.z;
        double alpha = 0.;
        if (ic > 0.) {
            double sn = fabs(b) * dot(v, p) * (a < 0. ? -1. : 1.) - fabs(a) * p.z * (b < 0. ? -1. : 1.);
            alpha = atan2(sn, dot(p, n));
            if (fabs(alpha) > polarLimit) return false;
        }
        double psi = atan2(fabs(b), fabs(a));
        double step = pi * .5 / turns;
        int j = lo(int(psi / step), turns - 1);
        auto A = packets[bins + caps + j].field(-kW * u, polarW * alpha, psi - step * (j + .5));
        field = ic > 0. ? rotate(A, cos(alpha), sin(alpha)) : A;
        return true;
    }
    // A half-turn about n puts -(s+d) along n. Diagonalise the
    // two tangent detunings with the pulled-back direction of d-s.
    EHD bool turnSample(Vec d, Vec s, Jones& field, double& jac) const {
        Vec q = -(s + d) * ic;
        double X = fabs(q.x), Y = fabs(q.y);
        double t = fabs(.5 * Y - .86602540378443864676 * X);
        double u = fmin(Y, t);
        double A = 4. * pi / kW, B = limitY * (2. * ic) / kW;
        if (u * u + q.z * q.z > A * A + B * B) return false;
        Vec n = (Y < t) ? Vec{copysign(1., q.x), 0., 0.}
                        : Vec{copysign(.5, q.x), copysign(.86602540378443864676, q.y), 0.};
        double den = dot(q, n);
        Vec ray = d - s;
        Vec p = ray - (n + q) * (dot(n, ray) / (1. + den));
        Vec v{n.y, -n.x, 0.};
        double q1 = dot(q, v) * (dot(p, v) < 0. ? -1. : 1.);
        double q2 = p.z < 0. ? -q.z : q.z;
        double a = fabs(dot(p, v)), b = fabs(p.z);
        double scale = kW / sqrt(a * a + b * b);
        double x = (a * q1 + b * q2) * scale;
        double y = (b * q1 - a * q2) * scale * (.5 / ic);
        if (fabs(x) >= 4. * pi || fabs(y) >= limitY) return false;
        double psi = atan2(b, a), step = .5 * pi / turns;
        int j = lo(int(psi / step), turns - 1);
        field = packets[bins + caps + j].field(x, y, psi - step * (j + .5));
        jac = den;
        return true;
    }
    // Use the reduced pi/6 sector of a hexagonal cap.
    EHD bool capSample(Vec d, Vec s, Jones& field, double& jac) const {
        Vec q = (s - d) * ih;
        if ((q.x * q.x + q.y * q.y) * a * a >= 32. * pi * pi) return false;
        Vec n{0., 0., copysign(1., q.z)};
        double den = fabs(q.z), h = .5 / ih;
        Vec ray = d + q * h;
        Vec p = ray - (n + q) * (dot(n, ray) / (1. + den));
        double psi = atan2(p.y, p.x);
        double angle = psi - (pi / 3.) * nearbyint(psi / (pi / 3.));
        double r = hypot(p.x, p.y);
        if (!r) return false;
        double x = a * (p.x * q.x + p.y * q.y) / r, y = a * (p.x * q.y - p.y * q.x) / r;
        if (fabs(x) >= 4. * pi || fabs(y) >= 4. * pi) return false;
        if (angle < 0.) y = -y;
        psi = fabs(angle);
        double step = pi / 6. / caps;
        int j = lo(int(psi / step), caps - 1);
        field = packets[bins + j].field(x, y, psi - step * (j + .5));
        jac = den;
        return true;
    }
    // For ordinary specular reflection q=(s-d)/(2 sin(theta/2)).
    // Parallel transport its orthogonal bisector to the nearest
    // facet normal, folding the two signs into the local coordinates.
    EHD bool sample(Vec d, Vec s, Jones& field, double& jac) const {
        Vec q = (s - d) * ih;
        double y = q.z * b;
        if (fabs(y) >= wallY) return caps && capSample(d, s, field, jac);
        double X = fabs(q.x), Y = fabs(q.y);
        double t = fabs(.5 * X - .86602540378443864676 * Y);
        double u = fmin(X, t), x = u * a;
        if (x >= 4. * pi) return false;
        double den = sqrt(fmax(0., 1. - u * u - q.z * q.z));
        Vec n = (X < t) ? Vec{0., copysign(1., q.y), 0.}
                        : Vec{copysign(.86602540378443864676, q.x), copysign(.5, q.y), 0.};
        double h = .5 / ih;
        Vec ray = d + q * h;
        Vec p = ray - (n + q) * (dot(n, ray) / (1. + den));
        Vec v{n.y, -n.x, 0.};
        x = a * dot(q, v) * (dot(p, v) < 0. ? -1. : 1.);
        if (p.z < 0.) y = -y;
        double psi = atan2(fabs(p.z), hypot(p.x, p.y));
        double step = pi * .5 / bins;
        int j = lo(int(psi / step), bins - 1);
        if (strips && fabs(y) >= 4. * pi) {
            double w = (wallY - 4. * pi) / strips;
            int k = lo(int((fabs(y) - 4. * pi) / w), strips - 1);
            int sign = int(y < 0.);
            y -= copysign(4. * pi + (k + .5) * w, y);
            field =
                packets[bins + caps + turns + (2 * k + sign) * bins + j].field(x, y, psi - step * (j + .5));
        } else
            field = packets[j].field(x, y, psi - step * (j + .5));
        jac = den;
        return true;
    }
};
} // namespace eik
