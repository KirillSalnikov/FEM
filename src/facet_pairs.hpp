#pragma once
// Included after the box integral in pair_average.hpp.
#include "ray_fans.hpp"
namespace pairs {
struct SlabPilot {
    Vec n, u, v;
    std::vector<int> faces;
    std::vector<SlabChart> orbit;
    double width, height, area;
    int tilt = -1;
    int turn = 0;
    bool reverseSymmetry = false;
    FanPaths fan;
    // A perpendicular pair of planes rotates directions by pi around
    // their intersection. Opposite axes specify the same rotation.
    static void axes(std::vector<SlabPilot>& out, const Mesh& mesh, const Shape& s) {
        if (out.empty() || !mesh.present() || s.count > 256) return;
        size_t first = out.size();
        for (int i = 0; i < s.count; ++i) {
            const auto& a = s.facet(i);
            for (int j = i + 1; j < s.count; ++j) {
                const auto& b = s.facet(j);
                if (a.solid != b.solid || fabs(dot(a.n, b.n)) > 1.e-10) continue;
                Vec axis = unit(cross(a.n, b.n));
                bool duplicate = false;
                for (size_t k = first; k < out.size() && !duplicate; ++k)
                    for (auto& t : out[k].orbit)
                        if (norm2(cross(t.n, axis)) < 1.e-19) {
                            duplicate = true;
                            break;
                        }
                if (duplicate || out.size() >= first + 16) continue;
                SlabPilot r{};
                r.n = axis;
                r.u = a.n;
                r.v = cross(axis, a.n);
                r.turn = 1;
                // Only the width of the control depends on this scale.
                // Each echo has its own two projected aperture moments.
                for (int l = 0; l < s.count; ++l) {
                    auto& f = s.facet(l);
                    if (f.solid != a.solid || fabs(dot(f.n, axis)) > 1.e-10) continue;
                    Mask m{};
                    m.fullFace(f, s.rims);
                    Vec P{};
                    r.width = fmax(r.width, equivalent(m, f, axis, P));
                }
                r.height = r.width;
                if (!(r.width > 0.)) continue;
                int mult = 0;
                const auto& frame = out.front();
                for (auto& image : frame.orbit) {
                    auto op = [&](Vec w) {
                        return image.n * dot(w, frame.n) + image.u * dot(w, frame.u) +
                               image.v * dot(w, frame.v);
                    };
                    SlabChart t{op(r.n), op(r.u), op(r.v), 0., 0., 0., 1., 0, 0};
                    if (norm2(cross(t.n, axis)) < 1.e-19) {
                        ++mult;
                        if (dot(t.n, axis) < 0.) r.reverseSymmetry = true;
                    }
                    r.orbit.push_back(t);
                }
                if (!mult) throw std::runtime_error("missing identity in mesh symmetries");
                for (auto& t : r.orbit) t.mass = 1. / mult;
                out.push_back(std::move(r));
            }
        }
        // Each side represents half the roll. Exactly at the pole a
        // single copy suffices, as its rotation has no preferred sign.
        size_t end = out.size();
        for (size_t i = first; i < end; ++i) {
            if (out[i].reverseSymmetry) continue;
            auto r = out[i];
            r.n = -r.n;
            r.v = -r.v;
            r.turn = -1;
            for (auto& t : r.orbit) {
                t.n = -t.n;
                t.v = -t.v;
            }
            out.push_back(std::move(r));
        }
    }
    // Trace an entire coincident family in a single central incidence.
    // The true field contains every beam at the requested solver depth.
    // Here retain only rays with both the direction and first variation
    // of the assumed reflection (or half-turn) in this chart.
    void aligned(MeshPacket& row, const Mesh& mesh, const Shape& shape, double kH, double h, double c,
                 double psi, int depth, double tau, double flux, double aperture, double x0 = 0.,
                 int slices = 1) const {
        Vec e = u * cos(psi) + v * sin(psi), f = v * cos(psi) - u * sin(psi);
        Vec p = turn ? n : e, q = turn ? e : n, sy = cross(p, q);
        // The shifted knot follows the same parallel transport of p
        // used by SlabChart::sample. q=(x,0,r) in the (u,v,n) frame.
        double x = slices > 1 ? x0 / (kH * h * width) : 0., r = sqrt(1. - x * x);
        Vec U = u * r - n * x;
        if (slices > 1) {
            q = u * x + n * r;
            p = U * cos(psi) + v * sin(psi);
            sy = cross(p, q);
        }
        Vec d = p * c - q * h, out = p * c + q * h;
        Frame input{p * h + q * c, sy}, detector{q * c - p * h, sy};
        Light l(0., 0.);
        l.d = d;
        l.axes = input;
        Vec gx = turn ? (e * c - n * h) : u - n * (c * cos(psi) / h),
            gy = turn ? f : v - n * (c * sin(psi) / h);
        MeshTrace trace;
        if (!fan.empty())
            fan.trace(trace, mesh, l, shape, depth, tau, flux, aperture);
        else
            trace.run<true>(mesh, 0, l, shape.n, depth, tau, true, flux, aperture);
        int order = turn ? 1 : -1;
        auto map = [&](Vec w) { return (n * (2. * dot(w, n)) - w) * order; };
        for (auto& hit : trace.output) {
            auto& w = hit.wave;
            if (norm2(w.d - map(d)) > 1.e-18) continue;
            auto& panel = shape.facet(hit.panel);
            double area = panel.jacobian() * hit.support.area();
            Vec X{};
            Echo a{};
            a.u = equivalent(hit.support, panel, gx, X) / width;
            a.v = equivalent(hit.support, panel, gy, X) / height;
            Vec I = X, mx = map(input.p), my = map(input.s);
            // Tangential optical wavevector is continuous. Its derivative
            // on either side is perpendicular to that side's carrier.
            // Pull two independent tangents back along the stored path.
            auto bend = [](Vec z, Vec target, Vec normal) {
                return z - normal * (dot(z, target) / dot(normal, target));
            };
            Vec normal = panel.n;
            int k = hit.pilot;
            while (k > 0) {
                const auto& hop = trace.hops[k - 1];
                auto& side = shape.facet(hop.from);
                mx = bend(mx, hop.d, normal);
                my = bend(my, hop.d, normal);
                // The centroid follows an affine projection to each plane.
                I = I - hop.d * (dot(I - side.a, side.n) / dot(hop.d, side.n));
                normal = side.n;
                k = hop.parent;
            }
            if (!(norm2(bend(mx, d, normal) - input.p) + norm2(bend(my, d, normal) - input.s) <= 1.e-12))
                continue;
            Currents current{};
            current.add(panel.n, w.d, 1., w.value);
            a.A = current.project(detector) * (cis(kH * w.delay) * area);
            // The first variation of optical phase is kH (dd.I - ds.X):
            // internal contributions cancel across each flat boundary.
            if (turn) {
                a.xi = -(h * dot(n, I + X) + c * dot(q, I - X)) / width;
                a.eta = -dot(f, I - X) / height;
                a.omega = -kH * h * dot(f, I + X);
            } else {
                a.xi = -(dot(I + X, u) + c * cos(psi) * dot(I - X, n) / h) / width;
                a.eta = -(dot(I + X, v) + c * sin(psi) * dot(I - X, n) / h) / height;
                a.omega = c * kH * dot(I - X, f);
            }
            if (slices > 1) {
                // Use the physical Fresnel product at this incidence,
                // before linearising the remaining aperture phase.
                // dp/dx, dp/dy and dq/dx use unit-sphere coordinates.
                Vec dpdy = (v * (x * cos(psi)) + (n + q) * sin(psi)) * (-1. / (1. + r));
                Vec dpdx = (u * (-x / r) - n) * cos(psi), dqdx = u - n * (x / r);
                a.omega = kH * c * dot(v * cos(psi) - U * sin(psi), I - X);
                a.xi = (c / h * dot(dpdx, I - X) - dot(dqdx, I + X)) / width;
                a.eta = (c / h * dot(dpdy, I - X) - dot(v, I + X)) / height;
                a.A = a.A * (cis(kH * dot(w.d - out, X)) * specSinc(x0 * a.u));
                a.u = 0.;
            }
            if (a.A.sq() > 0.) row.keep(a);
        }
    }
    static std::vector<SlabPilot> prepare(const Config& c, const Shape& s, bool transverse = false) {
        const auto& mesh = c.mesh;
        int order = mesh.present() ? mesh.order : 6;
        int hy = mesh.present() && !mesh.vertical ? 1 : 2, hz = mesh.present() && !mesh.horizontal ? 1 : 2;
        std::vector<SlabPilot> groups;
        for (int i = 0; i < s.count; ++i) {
            const auto& f = s.facet(i);
            // The six walls of a hollow column already have a joint table.
            if (!mesh.present() && i >= 6 && i < 12) continue;
            bool exists = false;
            for (auto& g : groups) {
                for (auto& r : g.orbit)
                    if (norm2(r.n - f.n) < 1.e-19) {
                        exists = true;
                        break;
                    }
                if (exists) break;
            }
            if (exists) continue;
            SlabPilot g{};
            g.n = f.n;
            g.u = unit(f.u);
            g.v = unit(cross(f.n, g.u));
            if (transverse) {
                // A triangulated cap can be listed before a long side
                // with exactly the same normal. Prefer the thin axis of
                // the rectangular walls for the extra quadrature.
                double best = 0.;
                for (int j = i; j < s.count; ++j) {
                    const auto& t = s.facet(j);
                    if (norm2(t.n - g.n) > 1.e-19 || t.tri || t.rim >= 0) continue;
                    Vec u = t.u, v = t.v;
                    double a = norm2(u), b = norm2(v);
                    double score = fabs(a - b) * t.area;
                    if (score <= best) continue;
                    best = score;
                    g.u = unit(a < b ? u : v);
                    g.v = unit(cross(g.n, g.u));
                }
            }
            for (int j = i; j < s.count; ++j) {
                const auto& h = s.facet(j);
                if (norm2(h.n - g.n) > 1.e-19) continue;
                g.faces.push_back(j);
                g.area += h.area;
                Mask m{};
                m.fullFace(h, s.rims);
                Vec p{};
                g.width = fmax(g.width, equivalent(m, h, g.u, p));
                g.height = fmax(g.height, equivalent(m, h, g.v, p));
            }
            if (g.width <= 0. || g.height <= 0.) continue;
            int stabilizer = 0;
            for (int j = 0; j < order; ++j)
                for (int y = 0; y < hy; ++y)
                    for (int z = 0; z < hz; ++z) {
                        double a = 2. * pi * j / order, cs = cos(a), sn = sin(a);
                        auto op = [&](Vec w) {
                            if (y) w.y = -w.y;
                            if (z) w.z = -w.z;
                            return Vec{cs * w.x - sn * w.y, sn * w.x + cs * w.y, w.z};
                        };
                        SlabChart t{op(g.n), op(g.u), op(g.v), 0., 0., 0., 1., 0, 0};
                        if (norm2(t.n - g.n) < 1.e-19) ++stabilizer;
                        g.orbit.push_back(t);
                    }
            for (auto& t : g.orbit) t.mass = 1. / stabilizer;
            groups.push_back(std::move(g));
        }
        std::stable_sort(groups.begin(), groups.end(), [](auto& a, auto& b) { return a.area > b.area; });
        if (groups.size() > 16) groups.resize(16);
        if (!mesh.present() && s.mu > 0.) {
            // Side 8 and inclined lower face 16. The orbit also includes
            // the other five sides and the upper cavity.
            const auto& f = s.f[8];
            const auto& b = s.f[16];
            SlabPilot g{};
            g.faces = {8};
            g.tilt = 16;
            g.n = f.n;
            g.u = -unit(b.n - g.n * dot(g.n, b.n));
            g.v = cross(g.n, g.u);
            g.width = sqrt(norm2(f.v));
            g.height = sqrt(norm2(f.u));
            g.area = f.area;
            for (int j = 0; j < 6; ++j)
                for (int z : {-1, 1}) {
                    double a = pi * j / 3., cs = cos(a), sn = sin(a);
                    auto op = [&](Vec w) { return Vec{cs * w.x - sn * w.y, sn * w.x + cs * w.y, z * w.z}; };
                    // Include both signs of v. The direct estimand is even
                    // under this reflection after the Mueller reduction.
                    for (int sign : {-1, 1})
                        g.orbit.push_back({op(g.n), op(g.u), op(g.v) * double(sign), 0., 0., 0., .5, 0, 0});
                }
            groups.push_back(std::move(g));
        }
        if (c.cornerPairs()) {
            if (transverse) {
                for (auto& g : groups) g.fan.collect(s, g.n);
            } else
                axes(groups, mesh, s);
        }
        return groups;
    }
    bool configure(SlabChart& t, const Shape& s, double h, double c) const {
        if (tilt < 0) return true;
        double cosB = -dot(n, s.f[tilt].n), sin2 = 1. - cosB * cosB;
        if (h * h <= sin2 + 1.e-6 || cosB <= 0. || sin2 <= 1.e-10) return false;
        t.oblique = sin2;
        t.z0 = sin2 * (s.n * s.n - c * c) / (h * h);
        t.z1 = c * c * sin2 / (h * h * cosB * cosB);
        return t.z0 < 1.;
    }
    void gather(Packet& row, const Mesh& mesh, const Shape& s, double kH, double h, double c, double psi,
                int depth, double flux, double aperture, Visibility& eyes) const {

        if (tilt >= 0) {
            if (depth < 2) return;
            SlabChart t{};
            if (!configure(t, s, h, c)) return;
            double ca = cos(psi), sa = sin(psi), sb, cb;
            if (!t.centre(ca * ca, sb, cb)) return;
            Vec q = n * cb + u * sb, U = u * cb - n * sb, p = U * ca + v * sa;
            Vec d = p * c - q * h, out = p * c + q * h;
            if (dot(d, n) >= -1.e-10 || dot(out, n) <= 1.e-10) return;
            int j = faces[0];
            const auto& f = s.f[j];
            const auto& back = s.f[tilt];
            Branch a[2], b[2], e[2];
            if (split(f, d, s.n, a) < 2 || split(back, a[1].d, s.n, b) < 1 || split(f, b[0].d, s.n, e) < 2)
                return;
            if (norm2(e[1].d - out) > 1.e-18 || e[1].ice || !b[0].ice) return;
            Vec A = a[1].d, B = b[0].d;
            double bcos = dot(back.n, B), acos0 = dot(n, A);
            if (fabs(bcos) < 1.e-10 || fabs(acos0) < 1.e-10) return;
            Vec dx = U * (-h) - q * (c * ca), dy = v * (-h) - q * (c * sa), sx = U * h - q * (c * ca),
                sy = v * h - q * (c * sa);
            auto gradient = [&](Vec du, Vec ds) {
                Vec w = du - n * (dot(A, du) / acos0);
                return w - back.n * (dot(B, w) / bcos) - ds;
            };
            Vec gx = gradient(dx, sx), gy = gradient(dy, sy);
            Vec plane = unit(cross(p, q));
            Frame in{p * h + q * c, plane}, detector{q * c - p * h, plane};
            // d x (h p + c q)=p x q; s x (-h p+c q)=p x q.
            Jones J = e[1].F * b[0].F * a[1].F * change(frame(d), in);
            double phase = kH * (a[1].optical + b[0].optical + e[1].optical);
            auto receive = [&](const Mask& m) {
                if (!m.good()) return;
                double area = m.area() * f.jacobian();
                if (area * area * J.sq() * (1. + dot(out, n) * dot(out, n)) < aperture * aperture) return;
                Currents cur{};
                cur.add(n, out, 1., J);
                Echo spec{};
                spec.A = cur.project(detector) * (cis(phase) * area);
                Vec X{};
                spec.u = equivalent(m, f, gx, X) / (2. * h * width);
                spec.v = equivalent(m, f, gy, X) / (2. * h * height);
                Vec G = X - B * (dot(X - back.a, back.n) / bcos);
                Vec I = G - A * (dot(G - f.a, n) / acos0);
                spec.xi = (dot(dx, I) - dot(sx, X)) / (h * width);
                spec.eta = (dot(dy, I) - dot(sy, X)) / (h * height);
                if (spec.A.sq() > 0.) row.keep(spec);
            };
            // Use an EHD-compatible sink, never call a host lambda from
            // a device instantiation of visible(). Each of these segments
            // encounters at most one other cavity.
            Visibility::Difference entrance;
            Mask whole{};
            whole.full(false);
            visible(s, whole, j, tilt, A, true, entrance);
            check_front(0, entrance.n > 7);
            for (int l = 0; l < entrance.n; ++l) {
                auto& hit = entrance.fragments[l];
                check_front(0, hit.n > Mask::limit);
                if (!hit.good()) continue;
                Visibility::Difference exit;
                visible(s, hit, tilt, j, B, true, exit);
                check_front(0, exit.n > 7);
                for (int r = 0; r < exit.n; ++r) {
                    check_front(0, exit.fragments[r].n > Mask::limit);
                    receive(exit.fragments[r]);
                }
            }
            return;
        }
        Vec p = u * cos(psi) + v * sin(psi);
        Vec d = p * c - n * h, out = p * c + n * h;
        double l = sqrt(s.n * s.n - c * c), ct = l / s.n;
        double rp = (s.n * h - ct) / (s.n * h + ct), rs = (h - l) / (h + l);
        for (int j : faces) {
            const auto& f = s.facet(j);
            Mask input{};
            input.fullFace(f, s.rims);
            auto first = [&](const Mask& m) {
                auto add = [&](const Mask& hit, double steps, double a, double b) {
                    auto save = [&](const Mask& piece) {
                        double area = piece.area() * f.jacobian();
                        if (!(area > 0.) ||
                            area * area * (a * a + b * b) * (1. + h * h) < aperture * aperture)
                            return;
                        Vec X{};
                        Echo e{};
                        e.u = equivalent(piece, f, u, X) / width;
                        e.v = equivalent(piece, f, v, X) / height;
                        if (e.u <= 0. || e.v <= 0.) return;
                        Vec mid = X - p * (steps * c / l);
                        e.xi = -2. * dot(mid, u) / width;
                        e.eta = -2. * dot(mid, v) / height;
                        e.omega = 0.;
                        auto phase = cis(2. * kH * (l * steps - h * dot(X, n))) * (2. * h * area);
                        e.A = {phase * a, {}, {}, phase * b};
                        row.keep(e);
                    };
                    if (mesh.present())
                        eyes.clear(hit, j, -1, out, false, save);
                    else {
                        Mask visible = hit;
                        through_opening(s, j, -out, visible);
                        if (visible.good()) save(visible);
                    }
                };
                add(m, 0., rp, rs);
                if (depth < 2 || !mesh.present() || (!mesh.convex && f.solid < 0)) return;
                const Vec down = (p * c - n * l) * (1. / s.n), up = (p * c + n * l) * (1. / s.n);
                for (int b = 0; b < s.count; ++b) {
                    const auto& back = s.facet(b);
                    if (f.solid != back.solid || norm2(n + back.n) > 1.e-19) continue;
                    double gap = dot(n, f.a - back.a);
                    if (!(gap > 1.e-13)) continue;
                    Mask patch = m;
                    double pp = -rp * (1. - rp * rp), ss = -rs * (1. - rs * rs);
                    for (int t = 1; t <= depth / 2; ++t) {
                        push(f, back, down, ct, patch, s.rims);
                        if (!patch.good()) break;
                        push(back, f, up, ct, patch, s.rims);
                        if (!patch.good()) break;
                        add(patch, gap * t, pp, ss);
                        if (patch.area() * f.jacobian() * h * (pp * pp + ss * ss) < flux) break;
                        pp *= rp * rp;
                        ss *= rs * rs;
                    }
                }
            };
            // Visibility uses reusable scratch vectors. Keep the entrance
            // patches separate before testing the exit along another ray.
            if (mesh.present()) {
                std::vector<Mask> patches;
                eyes.clear(input, j, -1, -d, false, [&](const Mask& m) { patches.push_back(m); });
                for (auto& m : patches) first(m);
            } else {
                through_opening(s, j, d, input);
                if (input.good()) first(input);
            }
        }
    }
};
struct FacetControl {
    int matchedBins = 0, turnBins = 0, fanBins = 0;
    Buffer<SlabChart> charts;
    Buffer<Packet> rows;
    FacetControl(Device& d) : charts(d), rows(d) {}
    void setup(std::vector<MirrorControl>& controls, const Config& cfg, const Shape& deviceShape, double kH,
               Device& dev, int depth, double flux, double aperture) {
        Shape s = deviceShape;
        const auto& mesh = cfg.mesh;
        if (mesh.present()) s.attach(mesh.panels.data(), int(mesh.panels.size()), mesh.req, mesh.rims.data());
        auto groups = SlabPilot::prepare(cfg, s);
        // Keep the basis and ray selection for the cone independent
        // of the other angles requested by the user.
        const int slicesPerBin = cfg.fanSlices();
        auto inBand = [&](double angle) { return slicesPerBin && angle >= 118. && angle < 170.; };
        std::vector<SlabPilot> transverse;
        if (std::any_of(cfg.theta.begin(), cfg.theta.end(), inBand))
            transverse = SlabPilot::prepare(cfg, s, true);
        auto select = [&](int i) -> const std::vector<SlabPilot>& {
            return inBand(cfg.theta[i]) ? transverse : groups;
        };
        if (groups.empty()) return;
        struct Work {
            int id, group, first, count;
            double h, c, scale, K, limit;
            bool matched;
            int slices;
        };
        std::vector<Work> jobs;
        std::vector<SlabChart> geom;
        std::vector<int> start;
        int nt = int(cfg.theta.size());
        size_t used = 0;
        for (int i = 0; i < nt; ++i) {
            double h = sin(cfg.theta[i] * pi / 360.), c = cos(cfg.theta[i] * pi / 360.);
            start.push_back(int(geom.size()));
            if (cfg.theta[i] > 180. - 1.e-7 && cfg.theta[i] < 180.) continue;
            for (int a = 0; a < int(select(i).size()); ++a) {
                const auto& g = select(i)[a];
                double sx = kH * h * g.width, sy = kH * h * g.height;
                if (std::min(sx, sy) < 4. * pi / .3) continue;
                SlabChart root{};
                if (!g.configure(root, s, h, c) || (g.tilt >= 0 && depth < 2)) continue;
                int count = cfg.theta[i] == 180. ? 1 : cfg.pairBins;
                bool matched = cfg.cornerPairs() && (cfg.theta[i] >= 170. || !g.fan.empty()) && depth >= 3;
                double K = 0., limit = pi;
                if (g.turn) {
                    if (cfg.theta[i] < 170. || !matched || (g.turn < 0 && cfg.theta[i] == 180.)) continue;
                    sx = kH * g.width;
                    K = sy = cfg.theta[i] == 180. ? 0. : kH * g.height * c;
                    if (K > 0.) limit = fmin(pi * .5, 4. * pi / K);
                    count = 4 * cfg.pairBins;
                }
                if (matched) matchedBins += count;
                if (g.turn) turnBins += count;
                int pages = matched ? 2 : 1;
                int slices = 1;
                if (matched && depth >= 4 && g.fan.triple) {
                    slices = slicesPerBin;
                    fanBins += count * slices;
                }
                size_t slots = size_t(count) * pages * slices;
                if (used + slots > (size_t(1) << 21) || (used + slots) > dev.budget / (4 * sizeof(Packet)))
                    throw std::runtime_error(
                        "facet pilot exceeds memory budget, reduce --pair-control or --pair-slices");
                if (geom.size() + g.orbit.size() >
                    std::min(size_t(1) << 22, dev.budget / (8 * sizeof(SlabChart))))
                    throw std::runtime_error("facet charts exceed memory budget, reduce theta grid");
                double norm = 0.;
                for (auto t : g.orbit) {
                    g.configure(t, s, h, c);
                    t.sx = sx;
                    t.sy = sy;
                    t.pages = pages;
                    t.slices = slices;
                    t.turn = g.turn != 0;
                    // If the symmetry orbit already contains -n, sample
                    // the positive half of the roll on each oriented
                    // copy. Exactly at the pole both signs coincide.
                    if (g.reverseSymmetry && K > 0.) t.mass *= 2.;
                    t.bound = t.turn ? limit : sqrt(1. - 16. * pi * pi * (1. / (sx * sx) + 1. / (sy * sy)));
                    t.offset = int(used);
                    t.count = count;
                    geom.push_back(t);
                    norm += t.mass;
                }
                jobs.push_back({i, a, int(used), count, h, c,
                                norm / (4. * pi * sx * (g.turn ? 1. : sy) * count), K, limit, matched,
                                slices});
                used += slots;
            }
        }
        if (!used) return;
        start.push_back(int(geom.size()));
        std::vector<Packet> data(used);
        std::vector<Mueller> means(jobs.size());
        std::exception_ptr error;
#pragma omp parallel for schedule(dynamic) num_threads(std::min(16, omp_get_max_threads()))
        for (int k = 0; k < int(jobs.size()); ++k) try {
                const auto& w = jobs[k];
                const auto& g = select(w.id)[w.group];
                Visibility eyes{mesh, {}, {}};
                double step = 2. * pi / w.count;
                for (int j = 0; j < w.count; ++j)
                    for (int ix = 0; ix < w.slices; ix++) {
                        Mueller value{};
                        if (w.matched) {
                            MeshPacket bin{};
                            g.aligned(bin, mesh, s, kH, w.h, w.c, (j + .5) * step, std::min(depth, 8),
                                      cfg.tau, flux, aperture, (8. * pi * ((ix + 1.) / (w.slices + 1.) - .5)),
                                      w.slices);
                            for (int n = 0; n < bin.n; ++n)
                                data[w.first + 2 * (j * w.slices + ix) + n / Packet::limit].keep(
                                    bin.entries[n]);
                            value = g.turn ? PairMean::polarCell(bin, step, w.limit, w.K)
                                           : PairMean::cell(bin, step, 4. * pi, w.slices);
                        } else {
                            auto& row = data[w.first + j];
                            g.gather(row, mesh, s, kH, w.h, w.c, (j + .5) * step, depth, flux, aperture,
                                     eyes);
                            value = PairMean::cell(row, step);
                        }
                        for (int j1 = 0; j1 < 16; ++j1) means[k].m[j1] += w.scale * value.m[j1];
                    }
            } catch (...) {
#pragma omp critical
                { error = std::current_exception(); }
            }
        if (error) std::rethrow_exception(error);
        rows.resize(int(used));
        rows.set(data.data());
        charts.resize(int(geom.size()));
        charts.set(geom.data());
        for (size_t k = 0; k < jobs.size(); ++k) {
            auto& target = controls[jobs[k].id];
            if (!target.gain) {
                target.gain = 1.;
                target.inverseChord = .5 / jobs[k].h;
            }
            for (int j = 0; j < 16; ++j) target.expectation.m[j] += means[k].m[j];
        }
        for (int i = 0; i < nt; ++i)
            if (start[i + 1] > start[i]) {
                auto& dest = controls[i];
                dest.charts = charts.p + start[i];
                dest.chartCount = start[i + 1] - start[i];
                dest.onFacets = rows.p;
            }
    }
};
} // namespace pairs
