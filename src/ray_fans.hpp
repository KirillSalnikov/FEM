#pragma once
// Included from pair_average.hpp after the mesh visibility routines.
namespace pairs {
// S(w) = I - 2ww^T. When b=-n and d=-S(n)a, the internal product
// S(d) S(b) S(a) is exactly S(n). Entry through i and exit through
// -S(n)i preserve this relation through Snell refraction. Collect
// the panel indices once, then clip only these routes for each roll.
struct FanPaths {
    struct Path {
        int entry, first, back, last, exit;
    };
    std::vector<Path> paths;
    bool triple = false;
    bool empty() const { return paths.empty(); }

    void collect(const Shape& s, Vec n) {
        paths.clear();
        triple = false;
        const int size = s.count;
        std::vector<std::vector<int>> opposite(size), mirror(size);
        for (int i = 0; i < size; ++i) {
            const auto& a = s.facet(i);
            if (a.solid < 0) continue;
            const Vec partner = n * (2. * dot(n, a.n)) - a.n;
            for (int j = 0; j < size; ++j) {
                const auto& b = s.facet(j);
                if (b.solid != a.solid) continue;
                if (norm2(n + b.n) < 1.e-19) opposite[i].push_back(j);
                if (norm2(partner - b.n) < 1.e-19) mirror[i].push_back(j);
            }
        }
        // Large subdivisions can create many equivalent chains. Keep
        // using ordinary face controls in that case, with bounded setup.
        constexpr size_t limit = 512;
        for (int i = 0; i < size; ++i) {
            const auto& entry = s.facet(i);
            if (entry.solid < 0 || dot(n, entry.n) < 1.e-9) continue;
            if (norm2(n - entry.n) < 1.e-19) paths.push_back({i, -1, -1, -1, i});
            for (int b : opposite[i])
                for (int j : mirror[i]) {
                    paths.push_back({i, b, -1, -1, j});
                    if (paths.size() >= limit) {
                        paths.clear();
                        triple = false;
                        return;
                    }
                    for (int a = 0; a < size; ++a) {
                        const auto& side = s.facet(a);
                        if (a == b || side.solid != entry.solid || dot(n, side.n) > -1.e-9) continue;
                        for (int l : mirror[a]) {
                            if (l == a || l == b) continue;
                            triple = true;
                            paths.push_back({i, a, b, l, j});
                            if (paths.size() >= limit) {
                                paths.clear();
                                triple = false;
                                return;
                            }
                        }
                    }
                }
        }
    }

    // Only the control uses this sparse set. All paths inside one
    // convex bullet are affine projections. Other bullets can obscure
    // both ends, so test these in air with the ordinary visibility code.
    void trace(MeshTrace& history, const Mesh& mesh, const Light& light, const Shape& s, int depth,
               double tau, double minFlux, double aperture) const {
        Visibility visibility{mesh, {}, {}};
        int previous = -1;
        std::vector<Mask> patches;
        for (const auto& path : paths) {
            const int i = path.entry;
            const auto& f = s.facet(i);
            if (dot(f.n, light.d) >= -1.e-12) continue;
            const int hops = path.first < 0 ? 0 : path.back < 0 ? 2 : 4;
            if (hops > depth) continue;
            if (i != previous) {
                patches.clear();
                Mask face{};
                face.fullFace(f, s.rims);
                visibility.clear(face, i, -1, -light.d, false, [&](const Mask& m) { patches.push_back(m); });
                previous = i;
            }
            if (patches.empty()) continue;
            const int panel[5] = {i, path.first, hops == 2 ? path.exit : path.back, path.last, path.exit};
            Wave waves[5]{};
            int parent = 0;
            bool valid = true;
            for (int k = 0; k <= hops; ++k) {
                const auto& a = s.facet(panel[k]);
                Vec dir = k ? waves[k - 1].d : light.d;
                Branch choices[2];
                int count = split(a, dir, s.n, choices);
                int ix = hops && (k == 0 || k == hops);
                if (ix >= count) {
                    valid = false;
                    break;
                }
                auto& w = choices[ix];
                waves[k] = {w.d, (k ? waves[k - 1].delay : 0.) + w.optical,
                            w.F * (k ? waves[k - 1].value : incident(light))};
                if (k < hops) {
                    if (dot(w.d, s.facet(panel[k + 1]).n) <= 1.e-12) {
                        valid = false;
                        break;
                    }
                    history.hops.push_back({panel[k], parent, w.d});
                    parent = int(history.hops.size());
                }
            }
            if (!valid) continue;
            const auto& w = waves[hops];
            const auto& exit = s.facet(path.exit);
            const double c = dot(w.d, exit.n);
            if (c <= 1.e-12) continue;
            for (const auto& mask : patches) {
                Mask m = mask;
                for (int k = 0; k < hops; ++k) {
                    const auto& a = s.facet(panel[k]);
                    const auto& b = s.facet(panel[k + 1]);
                    const auto& ray = waves[k];
                    const double power = ray.value.sq();
                    if (k && (power < tau ||
                              power * m.area() * a.jacobian() * s.n * fabs(dot(a.n, ray.d)) < minFlux)) {
                        m.n = 0;
                        break;
                    }
                    push(a, b, ray.d, dot(ray.d, b.n), m, s.rims);
                    if (!m.good()) break;
                }
                if (!m.good()) continue;
                visibility.clear(m, path.exit, -1, w.d, false, [&](const Mask& piece) {
                    const double area = piece.area() * exit.jacobian();
                    if (area * area * w.value.sq() * (1. + c * c) >= aperture * aperture)
                        history.output.push_back({w, piece, path.exit, parent});
                });
            }
        }
    }
};
} // namespace pairs
