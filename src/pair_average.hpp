#pragma once
#include "cli.hpp"
#include "prism.cuh"
#include "far_field.cuh"
#include "mirror.hpp"
#include "visibility.hpp"
#include <chrono>
#include <omp.h>
namespace eik {
namespace pairs {
// Reverse ray from an interior point of the exit aperture. Recover
// the incident point and reject ambiguous paths by direction and delay.
inline bool incidentPoint(const Shape& shape, const Source& s, Vec d, Vec exit, int depth, Vec& from) {
    int face = s.face;
    auto& f = shape.facet(face);
    Branch path[2];
    if (split(f, -s.carrier, shape.n, path) != 2) return false;
    auto matches = [&](Branch b, double optical) {
        return norm2(b.d + d) < 1.e-18 && fabs(b.optical + optical - s.delay) < 1.e-8;
    };
    if (matches(path[0], 0.)) {
        from = exit;
        return true;
    }
    double tau = path[1].optical;
    Vec ray = path[1].d;
    for (int j = 0; j < depth; ++j) {
        int next = shape.next(exit, ray, face, true, &from);
        if (next < 0) return false;
        int n = split(shape.facet(next), ray, shape.n, path);
        if (n == 2 && matches(path[1], tau)) return true;
        if (!n) return false;
        tau += path[0].optical;
        exit = from;
        ray = path[0].d;
        face = next;
    }
    return false;
}
// Rectangle width with the same second central moment along a.
// Triangle fan integration also gives the area centroid of the patch.
inline double equivalent(const Mask& p, const Face& f, Vec a, Vec& X) {
    auto pt = f.point(p.v[0].x, p.v[0].y);
    double sum = 0., s = 0., w = 0.;
    X = {};
    for (int k = 1; k + 1 < p.n; ++k) {
        Vec v = f.point(p.v[k].x, p.v[k].y) - pt, r = f.point(p.v[k + 1].x, p.v[k + 1].y) - pt;
        double q = dot(cross(v, r), f.n);
        X = X + (v + r) * (q / 3.);
        double u = dot(a, v), t = dot(a, r);
        s += q * (u + t) / 3.;
        w += q * (u * u + u * t + t * t) / 6.;
        sum += q;
    }
    if (!sum) return 0.;
    X = pt + X * (1. / sum);
    s /= sum;
    return sqrt(12. * fmax(0., w / sum - s * s));
}
enum class Family { Wall, Cap, Turn };
// For a stationary optical path the first variation is determined by
// the two endpoints: kH (dd.I - ds.X). The coordinates below convert
// these three derivatives to a rotation t and two local aperture units.
// At a half-turn, the two transverse coordinates must be rotated as
// theta approaches pi, otherwise both probe the same long dimension.
inline Echo model(Family family, const Mask& patch, const Face& f, const Source& s, const Shape& shape,
                  const Light& L, const Detector& det, double h, double c, double psi, double width,
                  double kH, int depth) {
    Vec exit{}, entry{}, z{0., 0., 1.};
    double x = cos(psi), y = sin(psi);
    Echo e{};
    double dist = sqrt(3.) * width;
    if (family == Family::Wall) {
        double xl = 10., xh = -10., zl = 10., zh = -10.;
        double rx = c * x / h, rz = c * y / h;
        for (int l = 0; l < patch.n; ++l) {
            auto v = f.point(patch.v[l].x, patch.v[l].y);
            exit = exit + v;
            double u = v.x - rx * v.y;
            double t = fabs(f.n.z) > .5 ? v.z - rz * v.y : v.z;
            xl = fmin(xl, u);
            xh = fmax(xh, u);
            zl = fmin(zl, t);
            zh = fmax(zh, t);
        }
        exit = exit * (1. / patch.n);
        if (!incidentPoint(shape, s, L.d, exit, depth, entry)) return {};
        e.u = (xh - xl) / width;
        e.v = zh - zl;
        e.omega = c * kH * ((exit.x - entry.x) * y - (exit.z - entry.z) * x);
        e.xi = (-(exit.x + entry.x) + rx * (exit.y - entry.y)) / width;
        e.eta = -(exit.z + entry.z) + rz * (exit.y - entry.y);
    } else if (family == Family::Cap) {
        Vec a{x, y, 0.}, b{-y, x, 0.};
        e.u = equivalent(patch, f, a - z * (c / h), exit) / width;
        e.v = equivalent(patch, f, b, exit) / width;
        if (!incidentPoint(shape, s, L.d, exit, depth, entry)) return {};
        e.omega = c * kH * dot(entry - exit, b);
        e.xi = (-dot(exit + entry, a) + (c / h) * (exit.z - entry.z)) / width;
        e.eta = -dot(exit + entry, b) / width;
        dist = 1.;
    } else {
        Vec a{0., -x, y}, b{0., y, x}, axis{1., 0., 0.};
        e.u = equivalent(patch, f, a * h - axis * c, exit) / width;
        e.v = equivalent(patch, f, b, exit) / width;
        if (!incidentPoint(shape, s, L.d, exit, depth, entry)) return {};
        e.omega = c * kH * dot(entry + exit, b);
        e.xi = (-c * (exit.x + entry.x) - h * dot(a, entry - exit)) / width;
        e.eta = dot(b, entry - exit) / width;
    }
    const Jones R{{det.cp, 0.}, {-det.sp, 0.}, {det.sp, 0.}, {det.cp, 0.}};
    const double area = s.jac * signed_area(patch);
    e.A = s.current.project(det.axes) * R * (cis(kH * (s.delay + dist * h)) * area);
    return e;
}
// At the centre of each bin, trace all illuminated faces. Keep the
// paths returning to the same direction even when they exit through
// different panels. The common phase reference cancels in each pair.
inline void trace(Packet* rows, Family family, double theta, int bins, const Shape& shape, double width,
                  double kH, int depth, double tau, double flux, double aperture, Device& dev,
                  Buffer<Mode>& data) {
    double h = sin(theta * pi / 360.), c = cos(theta * pi / 360.);
    if (family == Family::Turn) std::swap(h, c);
    double step = (family == Family::Cap ? pi / 6. : pi * .5) / bins;
    const int block = depth < 10 ? 256 : depth < 24 ? 64 : 16;
    for (int b = 0; b < bins; b += block) {
        int count = std::min(bins - b, block);
        std::vector<Light> lights;
        lights.reserve(count);
        for (int j = 0; j < count; ++j) {
            double psi = (b + j + .5) * step;
            if (family == Family::Wall)
                lights.emplace_back(acos(-c * sin(psi)), atan2(h, c * cos(psi)));
            else if (family == Family::Cap)
                lights.emplace_back(acos(h), -psi);
            else
                lights.emplace_back(acos(-c * sin(psi)), atan2(c * cos(psi), -h));
        }
        Transport tr;
        bool hollow = shape.mu > 0.;
        int m = hollow ? propagate(dev, &shape, lights.data(), count, depth, tau, true, data, tr, flux)
                       : prism(dev, &shape, lights.data(), count, depth, tau, data, tr, flux, aperture);
        FarField field(dev, &shape, data, m, count, tr.lastDirect, aperture, !hollow, lights.data());
        for (int i = 0; i < count; ++i) {
            const auto& L = lights[i];
            auto& row = rows[b + i];
            double psi = (b + i + .5) * step;
            Vec e{h * cos(psi), c, h * sin(psi)};
            if (family == Family::Cap) e = {h * cos(psi), h * sin(psi), c};
            if (family == Family::Turn) e = {-c, h * cos(psi), -h * sin(psi)};
            auto view = Detector::make(L, theta * pi / 180., atan2(dot(e, L.axes.s), dot(e, L.axes.p)));
            for (int j = field.begin[i]; j < field.begin[i + 1]; ++j) {
                const auto& s = field.src.p[j];
                if (s.shadow) continue;
                Vec mismatch = s.carrier - view.d;
                // Detuned waves can still overlap the directly reflected
                // beam. The opposing cavities leave the x component intact.
                // Keep a finite strip in kH times the z detuning. The
                // complete diffraction calculation has no such restriction.
                bool echo = hollow && family == Family::Wall && s.face == 7 && fabs(mismatch.x) < 1.e-10 &&
                            fabs(mismatch.z) * kH < 6. * pi && norm2(mismatch) > 1.e-19;
                if (!echo && norm2(mismatch) > 1.e-19) continue;
                auto result = model(family, field.rows[s.index].support, shape.facet(s.face), s, shape, L,
                                    view, h, c, psi, width, kH, depth);
                if (echo && result.A.sq() > 0.) {
                    auto& patch = field.rows[s.index].support;
                    const auto& f = shape.facet(s.face);
                    const Jones R{{view.cp, 0.}, {-view.sp, 0.}, {view.sp, 0.}, {view.cp, 0.}};
                    result.A = radiate(f, patch, s, view, kH) * R * cis(kH * sqrt(3.) * width * h);
                    Vec p{};
                    result.u = equivalent(patch, f, Vec{1., 0., 0.}, p) / width;
                    // At coincidence the variation of tangential phase
                    // mismatch along z starts at second order. The ordinary
                    // wall width narrows too fast for this family.
                    result.v = 1. / sqrt(kH);
                }
                if (result.A.sq() > 0.) row.keep(result);
            }
        }
    }
}
// Side -> two walls of opposing cavities -> same side. For the wall
// whose outward normal is y, the two mirrors rotate the refracted
// wavevector in the yz plane. Its x component is unchanged. The ordinary
// specular chart handles |kH h q_z|<4*pi including coherent interference.
// Treat the outer lobes separately because the vertical first derivative
// of the direction error vanishes at the central double reflection.
inline void wedgeStrip(Packet& row, const Shape& shape, double kH, double h, double c, double psi, double V,
                       double aperture) {
    constexpr int side = 7;
    const auto& wall = shape.f[side];
    double k = dot(shape.f[1].n, wall.n);
    int first = k * k > .5 ? 17 : 1, second = 18 - first;
    double x = cos(psi), y = sin(psi), N = sqrt(1. - V * V);
    Vec X{1., 0., 0.}, q{0., N, V}, U{0., -V, N}, p = X * x + U * y;
    Vec d = p * c - q * h, out = p * c + q * h;
    if (d.y >= -1.e-10 || out.y <= 1.e-10) return;
    Vec sPol = unit(cross(p, q));
    Frame incident{p * h + q * c, sPol};
    Detector detector{out, {q * c - p * h, sPol}, 1., 0.};
    Branch a[2], b[2], e[2], f[2];
    if (split(wall, d, shape.n, a) < 2 || split(shape.f[first], a[1].d, shape.n, b) < 1 ||
        split(shape.f[second], b[0].d, shape.n, e) < 1 || split(wall, e[0].d, shape.n, f) < 2)
        return;
    if (!b[0].ice || !e[0].ice || f[1].ice || fabs(f[1].d.z - out.z) * kH > 20. * pi) return;
    Vec A = a[1].d, B = b[0].d, E = e[0].d;
    if (dot(A, shape.f[first].n) <= 1.e-10 || dot(B, shape.f[second].n) <= 1.e-10 || E.y <= 1.e-10) return;
    Jones J = f[1].F * e[0].F * b[0].F * a[1].F * change(frame(d), incident);
    double delay = a[1].optical + b[0].optical + e[0].optical + f[1].optical;
    Currents cur{};
    cur.add(wall.n, f[1].d, 1., J);
    Vec du = -((wall.n + q) * x + X * (V * y)) * (1. / (1. + N));
    double W = sqrt(norm2(wall.u));
    auto receive = [&](const Mask& m) {
        double area = m.area() * wall.jacobian();
        if (area * area * J.sq() * (1. + out.y * out.y) < aperture * aperture) return;
        Vec exit{};
        Echo r{};
        r.u = equivalent(m, wall, X, exit) / W;
        if (!(r.u > 0.)) return;
        auto at = [&](Vec v, Vec w, int i) {
            const auto& plane = shape.f[i];
            return v - w * (dot(v - plane.a, plane.n) / dot(w, plane.n));
        };
        Vec entry = at(at(at(exit, E, second), B, first), A, side);
        Vec diff = entry - exit, both = entry + exit;
        r.xi = (c * dot(diff, du) - h * both.x) / (h * W);
        r.eta = (-h * dot(both, U) - c * y * dot(diff, q)) / (h * N);
        r.omega = kH * c * dot(diff, U * x - X * y);
        Source source{cur, f[1].d, delay, copysign(wall.jacobian(), signed_area(m)), side, 0};
        r.A = radiate(wall, m, source, detector, kH);
        if (r.A.sq() > 0.) row.keep(r);
    };
    auto walk = [&](auto& self, const Mask& m, int j) -> void {
        if (j >= 3) {
            receive(m);
            return;
        }
        const int ij[] = {side, first, second, side};
        Vec ray[] = {A, B, E};
        Visibility::Difference result;
        visible(shape, m, ij[j], ij[j + 1], ray[j], true, result);
        check_front(0, result.n > 7);
        for (int i = 0; i < result.n; ++i) {
            auto& part = result.fragments[i];
            check_front(0, part.n > Mask::limit);
            if (part.good()) self(self, part, j + 1);
        }
    };
    Mask input{};
    input.full(false);
    walk(walk, input, 0);
}
inline void wedgeTable(Packet* out, const RingTable& tab, const Shape& shape, double kH, double deg,
                       double aperture) {
    double h = sin(deg * pi / 360.), c = cos(deg * pi / 360.), step = pi * .5 / tab.bins;
    double width = (tab.wallY - 4. * pi) / tab.strips;
    for (int i = 0; i < tab.strips; ++i)
        for (int side = 0; side < 2; ++side) {
            double V = (side ? -1 : 1) * (4. * pi + (i + .5) * width) / tab.b;
            for (int j = 0; j < tab.bins; ++j)
                wedgeStrip(out[(2 * i + side) * tab.bins + j], shape, kH, h, c, (j + .5) * step, V, aperture);
        }
}
// Haar integrals on each box in (x,y,t). See docs/pairs.md.
// Integrate the cross terms at their difference frequencies.
// The positive abscissae and weights below are a 28-point
// Gauss-Legendre rule mapped to [0,1].
struct PairMean {
    static constexpr double node[28] = {
        0.0017787512130227889, 0.0093484173145636507, 0.022870359685530917, 0.042183486803933967,
        0.067053738712802513,  0.097179314541410433,  0.13219456099318411,  0.17167445298056749,
        0.21513976409429914,   0.26206288752244089,   0.31187424195546065,  0.36396918618241098,
        0.41771535893330963,   0.47246035505798284,   0.52753964494201711,  0.58228464106669042,
        0.63603081381758897,   0.68812575804453935,   0.73793711247755911,  0.78486023590570086,
        0.82832554701943251,   0.86780543900681595,   0.90282068545858962,  0.93294626128719749,
        0.95781651319606609,   0.97712964031446914,   0.99065158268543629,  0.99822124878697727};
    static constexpr double weight[28] = {
        0.0045621412965473687, 0.010566056296386081, 0.016450713891152265, 0.022136467379501996,
        0.027553672837858392,  0.032636461983499836, 0.037323107117284329, 0.041556708614450467,
        0.045285872196516412,  0.048465328998964913, 0.051056483789030292, 0.053027882961423134,
        0.054355596129147012,  0.055023506508237549, 0.055023506508237549, 0.054355596129147012,
        0.053027882961423134,  0.051056483789030292, 0.048465328998964913, 0.045285872196516412,
        0.041556708614450467,  0.037323107117284329, 0.032636461983499836, 0.027553672837858392,
        0.022136467379501996,  0.016450713891152265, 0.010566056296386081, 0.0045621412965473687};
    // Even primitive K(z)=z Si(z)+cos(z)-1. Above 43, use the
    // asymptotic expansion stopped before its terms begin to grow.
    static double primitive(double z) {
        z = fabs(z);
        if (z > 43.) {
            double x = 1. / z, f = 0., g = 0., a = 1.;
            for (int k = 1; k < 42; k += 2) {
                f += a;
                a *= k * x;
                g += a;
                a *= -(k + 1) * x;
            }
            return z * .5 * pi - 1. - cos(z) * (f - 1.) - sin(z) * g;
        }
        double si = 0.;
        if (z > 25.) {
            for (int k = 0; k < 28; ++k)
                si += weight[k] * (specSinc(.5 * z * node[k]) + specSinc(.5 * z * (1. + node[k]))) * .5;
        } else {
            for (int k = 0; k < 28; ++k) si += weight[k] * specSinc(z * node[k]);
        }
        double s = sin(.5 * z);
        return z * z * si - 2. * s * s;
    }
    // Integral of cos(delta*x) sinc(a*x) sinc(b*x) over [-L,L].
    // Use a direct rule for narrow apertures to avoid cancellation.
    static double overlap(double a, double b, double delta = 0., double L = 4. * pi) {
        if (a * b < 1.e-2) {
            double panels = ceil((fabs(delta) + a + b) * L / 24.);
            if (!(panels <= 16384.))
                throw std::runtime_error("pilot frequencies too high, omit --pair-control");
            int parts = std::max(1, int(panels));
            double r = 0.;
            for (int t = 0; t < parts; ++t)
                for (int k = 0; k < 28; ++k) {
                    double x = (t + node[k]) * L / parts;
                    r += weight[k] * specSinc(a * x) * specSinc(b * x) * cos(delta * x);
                }
            return r * (2. * L / parts);
        }
        if (fabs(delta) < 1.e-12) return (primitive(L * (a + b)) - primitive(L * (a - b))) / (L * a * b);
        return (primitive(L * (delta + a + b)) + primitive(L * (delta - a - b)) -
                primitive(L * (delta + a - b)) - primitive(L * (delta - a + b))) /
               (2. * L * a * b);
    }
    template <int N>
    static Mueller cell(const EchoPacket<N>& t, double step, double Ly = 4. * pi, int slices = 1) {
        double dx = 8. * pi / (slices + 1.);
        Mueller e{};
        Mueller diag[N]{};
        for (int i = 0; i < t.n; ++i) {
            auto& a = t.entries[i];
            diag[i] = Mueller::from(a.A);
            double h = (slices == 1 ? overlap(a.u, a.u) : dx) * overlap(a.v, a.v, 0., Ly);
            for (int k = 0; k < 16; ++k) e.m[k] += diag[i].m[k] * h;
            for (int j = 0; j < i; ++j) {
                auto& b = t.entries[j];
                // Each shifted packet has a triangular weight in x.
                // Its Fourier transform is dx*sinc^2(dx*delta/2).
                double delta = a.xi - b.xi;
                double x;
                if (slices > 1) {
                    double phi = specSinc(.5 * dx * delta);
                    x = dx * phi * phi;
                } else
                    x = overlap(a.u, b.u, delta);
                double w =
                    specSinc(.5 * (a.omega - b.omega) * step) * x * overlap(a.v, b.v, a.eta - b.eta, Ly);
                auto cross = Mueller::from(a.A + b.A);
                for (int k = 0; k < 16; ++k) e.m[k] += w * (cross.m[k] - diag[i].m[k] - diag[j].m[k]);
            }
        }
        return e;
    }
    // The scattering plane rolls about q. The Mueller product of a pair
    // has five harmonics (0, +-2 and +-4). Integrate each at its shifted
    // frequency, then sum the five exact trigonometric coefficients.
    template <int N> static Mueller polarCell(const EchoPacket<N>& t, double step, double L, double K) {
        Mueller out{};
        constexpr int count = 5;
        for (int i = 0; i < t.n; ++i) {
            const auto& a = t.entries[i];
            for (int j = 0; j <= i; ++j) {
                const auto& b = t.entries[j];
                double outer =
                    specSinc(.5 * (a.omega - b.omega) * step) * overlap(a.u, b.u, a.xi - b.xi) / count;
                auto inner = [&](int m) {
                    if (K == 0. && m != 0) return 0.;
                    return overlap(a.v * K, b.v * K, (a.eta - b.eta) * K + m, L);
                };
                double I = inner(0), plus2 = inner(2), minus2 = inner(-2), plus4 = inner(4),
                       minus4 = inner(-4);
                for (int l = 0; l < count; ++l) {
                    double x = K == 0. ? 0. : pi * l / count;
                    double wc = outer * (I + (minus2 + plus2) * cos(2 * x) + (minus4 + plus4) * cos(4 * x));
                    double ws = outer * ((minus2 - plus2) * sin(2 * x) + (minus4 - plus4) * sin(4 * x));
                    auto A = RingTable::rotate(a.A, cos(x), sin(x));
                    auto ma = Mueller::from(A);
                    if (i == j) {
                        for (int k = 0; k < 16; ++k) out.m[k] += wc * ma.m[k];
                        continue;
                    }
                    auto B = RingTable::rotate(b.A, cos(x), sin(x));
                    auto mb = Mueller::from(B), mc = Mueller::from(A + B),
                         ms = Mueller::from(A * Z{0., 1.} + B);
                    for (int k = 0; k < 16; ++k) {
                        double sum = ma.m[k] + mb.m[k];
                        out.m[k] += wc * (mc.m[k] - sum) + ws * (ms.m[k] - sum);
                    }
                }
            }
        }
        return out;
    }
    static Mueller ring(const RingTable& tab) {
        double step = .5 * pi / std::max(tab.bins, 1);
        Mueller m{};
        for (int j = 0; j < tab.bins; ++j) {
            auto e = cell(tab.packets[j], step, tab.strips ? 4. * pi : tab.wallY);
            if (tab.strips)
                for (int s = 0; s < 2 * tab.strips; ++s) {
                    auto t = cell(tab.packets[tab.bins + tab.caps + tab.turns + s * tab.bins + j], step,
                                  .5 * (tab.wallY - 4. * pi) / tab.strips);
                    for (int k = 0; k < 16; ++k) e.m[k] += t.m[k];
                }
            for (int k = 0; k < 16; ++k) m.m[k] += e.m[k];
        }
        if (tab.bins)
            for (double& x : m.m) x *= 6. / (4. * pi * tab.a * tab.b * tab.bins);
        if (tab.caps > 0) {
            double w = 2. / (4. * pi * tab.a * tab.a * tab.caps);
            for (int j = 0; j < tab.caps; ++j) {
                auto e = cell(tab.packets[j + tab.bins], pi / (6. * tab.caps));
                for (int k = 0; k < 16; ++k) m.m[k] += w * e.m[k];
            }
        }
        if (tab.polar) {
            double w = 6. / (4. * pi * tab.kW * tab.turns);
            for (int j = 0; j < tab.turns; ++j) {
                auto e = polarCell(tab.packets[j + tab.bins + tab.caps], pi * .5 / tab.turns, tab.polarLimit,
                                   tab.polarW);
                for (int k = 0; k < 16; ++k) m.m[k] += w * e.m[k];
            }
        } else if (tab.turns > 0) {
            double w = 6. / (4. * pi * tab.kW * tab.kW * (.5 / tab.ic) * tab.turns);
            for (int j = 0; j < tab.turns; ++j) {
                auto e = cell(tab.packets[j + tab.bins + tab.caps], pi * .5 / tab.turns, tab.limitY);
                for (int k = 0; k < 16; ++k) m.m[k] += w * e.m[k];
            }
        }
        return m;
    }
};
} // namespace pairs
#include "facet_pairs.hpp"
// Pilot tables are independent of the production shifts. Both the
// subtracted field and the exact expectation refer to this same table.
struct PairControl {
    Buffer<Packet> rays;
    pairs::FacetControl tilted;
    std::vector<MirrorControl> controls;
    double setupMs = 0.;
    PairControl(const Config& c, Device& dev, const Shape& shape, double kH, bool fine = false)
        : rays(dev), tilted(dev) {
        if (!c.pairBins || (fine && c.pairFineDepth < 0)) return;
        auto start = std::chrono::steady_clock::now();
        int n = c.pairBins, nc = c.mu > 0. ? 0 : std::max(n / 3, 8);
        const int depth = fine ? c.pairFineDepth : c.pairDepth;
        double flux = fine ? (c.three ? c.midFlux : c.minFlux) : c.coarseFlux;
        double aperture = fine ? (c.three ? c.midAperture : c.minAperture) : c.coarseAperture;
        if (c.mesh.present()) {
            controls.resize(c.theta.size());
            tilted.setup(controls, c, shape, kH, dev, depth, flux, aperture);
            setupMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            return;
        }
        std::vector<size_t> first;
        size_t count = 0;
        for (double theta : c.theta) {
            auto cv = MirrorControl::prism(kH, c.diameter, c.n, theta);
            first.push_back(count);
            // The pole has no azimuth. Its Stokes rotation is integrated
            // separately. Keep the ordinary control there.
            if (cv.gain > 0. && (theta < 180. - 1.e-7 || (theta == 180. && c.coneFocus))) {
                bool pole = theta >= 180. - 1.e-7;
                cv.echo = {pole ? 0 : n, cv.a, cv.b, cv.inverseChord, nullptr, pole ? 0 : nc};
                if (c.mu > 0. && !pole && depth >= 3 && cv.b * .22 > 4. * pi) {
                    double cs = cos(theta * pi / 360.);
                    double g = shape.f[1].n.z;
                    double matching = fabs(1. - 2. * g * g) * shape.n;
                    // At theta*=2 acos(m |cos(2 alpha)|) the direct and
                    // double reflections coincide. Add a guard region
                    // for the slope at the edge and finite diffraction.
                    if (cs + .5 * .22 * .22 + 4. * pi / kH > matching) {
                        cv.echo.wallY = .22 * cv.b;
                        cv.echo.strips = 5;
                        count += 2 * n * cv.echo.strips;
                    }
                }
                if (!pole) count += n + nc;
                if (theta >= 120.) {
                    double kW = kH * c.diameter * .5, cs = cos(theta * pi / 360.);
                    cv.echo.turns = n;
                    cv.echo.kW = kW;
                    cv.echo.ic = pole ? 0. : .5 / cs;
                    if (c.coneFocus && theta >= 175.) {
                        cv.echo.polar = true;
                        cv.echo.polarW = pole ? 0. : kW * cs;
                        cv.echo.polarLimit = pole ? pi * .5 : fmin(pi * .5, 4. * pi / (kW * cs));
                    }
                    cv.echo.limitY = fmin(4. * pi, .36 * kW * cs);
                    count += n;
                }
            }
            controls.push_back(cv);
        }
        if (!count) {
            if (c.mu > 0.) tilted.setup(controls, c, shape, kH, dev, depth, flux, aperture);
            setupMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            return;
        }
        if (count > (size_t(1) << 21) || count > dev.budget / (4 * sizeof(Packet)))
            throw std::runtime_error("pair pilot exceeds memory budget, reduce --pair-control");
        std::vector<Packet> entries(count);
        std::exception_ptr error;
#pragma omp parallel num_threads(std::min(16, omp_get_max_threads()))
        {
            Device host(true);
            Buffer<Mode> data(host);
#pragma omp for schedule(dynamic)
            for (int i = 0; i < int(c.theta.size()); ++i)
                if (controls[i].echo.bins || controls[i].echo.turns) try {
                        auto& cv = controls[i];
                        auto dst = entries.data() + first[i];
                        auto solve = [&](Packet* row, pairs::Family family, int size) {
                            pairs::trace(row, family, c.theta[i], size, shape, c.diameter * .5, kH, depth,
                                         c.tau, flux, aperture, host, data);
                        };
                        if (cv.echo.bins) {
                            solve(dst, pairs::Family::Wall, n);
                            if (nc) solve(dst + n, pairs::Family::Cap, nc);
                        }
                        if (cv.echo.turns) solve(dst + cv.echo.bins + cv.echo.caps, pairs::Family::Turn, n);
                        if (cv.echo.strips)
                            pairs::wedgeTable(dst + cv.echo.bins + cv.echo.caps + cv.echo.turns, cv.echo,
                                              shape, kH, c.theta[i], aperture);
                        cv.echo.packets = dst;
                        cv.expectation = pairs::PairMean::ring(cv.echo);
                    } catch (...) {
#pragma omp critical
                        { error = std::current_exception(); }
                    }
        }
        if (error) std::rethrow_exception(error);
        rays.resize(entries.size());
        rays.set(entries.data());
        for (size_t i = 0; i < controls.size(); ++i)
            if (controls[i].echo.bins || controls[i].echo.turns) controls[i].echo.packets = rays.p + first[i];
        if (c.mu > 0.) tilted.setup(controls, c, shape, kH, dev, depth, flux, aperture);
        setupMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
};

} // namespace eik
