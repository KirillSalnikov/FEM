#pragma once
// Included after the box integral in pair_average.hpp.
namespace pairs {
struct SlabPilot {
    Vec n, u, v;
    std::vector<int> faces;
    std::vector<SlabChart> orbit;
    double width, height, area;
    int tilt = -1;
    static std::vector<SlabPilot> prepare(const Config& c, const Shape& s) {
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
    Buffer<SlabChart> charts;
    Buffer<Packet> rows;
    FacetControl(Device& d) : charts(d), rows(d) {}
    void setup(std::vector<MirrorControl>& controls, const Config& cfg, const Shape& deviceShape, double kH,
               Device& dev, int depth, double flux, double aperture) {
        Shape s = deviceShape;
        const auto& mesh = cfg.mesh;
        if (mesh.present()) s.attach(mesh.panels.data(), int(mesh.panels.size()), mesh.req, mesh.rims.data());
        auto groups = SlabPilot::prepare(cfg, s);
        if (groups.empty()) return;
        struct Work {
            int id, group, first, count;
            double h, c, scale;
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
            for (int a = 0; a < int(groups.size()); ++a) {
                const auto& g = groups[a];
                double sx = kH * h * g.width, sy = kH * h * g.height;
                if (std::min(sx, sy) < 4. * pi / .3) continue;
                SlabChart root{};
                if (!g.configure(root, s, h, c) || (g.tilt >= 0 && depth < 2)) continue;
                int count = cfg.theta[i] == 180. ? 1 : cfg.pairBins;
                if (used + count > (size_t(1) << 21) || (used + count) > dev.budget / (4 * sizeof(Packet)))
                    throw std::runtime_error(
                        "parallel-plane pilot exceeds memory budget, reduce --pair-control");
                if (geom.size() + g.orbit.size() >
                    std::min(size_t(1) << 22, dev.budget / (8 * sizeof(SlabChart))))
                    throw std::runtime_error("facet charts exceed memory budget, reduce theta grid");
                double norm = 0.;
                for (auto t : g.orbit) {
                    g.configure(t, s, h, c);
                    t.sx = sx;
                    t.sy = sy;
                    t.bound = sqrt(1. - 16. * pi * pi * (1. / (sx * sx) + 1. / (sy * sy)));
                    t.offset = int(used);
                    t.count = count;
                    geom.push_back(t);
                    norm += t.mass;
                }
                jobs.push_back({i, a, int(used), count, h, c, norm / (4. * pi * sx * sy * count)});
                used += count;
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
                const auto& g = groups[w.group];
                Visibility eyes{mesh, {}, {}};
                double step = 2. * pi / w.count;
                for (int j = 0; j < w.count; ++j) {
                    auto& row = data[w.first + j];
                    g.gather(row, mesh, s, kH, w.h, w.c, (j + .5) * step, depth, flux, aperture, eyes);
                    auto value = PairMean::cell(row, step);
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
