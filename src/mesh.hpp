#pragma once
#include "model.hpp"
#include <array>
#include <climits>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace eik {
// File coordinates are translated to the centre of their bounding box,
// then normalized by its longest side. The projected shadow is referenced
// to this origin. This choice is independent of triangulation and ordering.
struct Mesh {
    using Polygon = std::vector<int>;
    using Key = std::array<long long, 3>;
    std::vector<Face> panels, screen;
    std::vector<Rim> rims;
    // Lists of possible targets in input order. Populated only for small
    // assemblies of convex components. The GPU filters pairs in parallel.
    struct Neighbors {
        std::vector<int> air, ice;
    };
    std::vector<Neighbors> neighbors;
    std::vector<BulletLink> bullet;
    void shareBullet() {
        require(components == 6 && panels.size() % 6 == 0 && !neighbors.empty(),
                "invalid rosette components");
        const int count = int(panels.size() / 6);
        bullet.resize(count * count);
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < count; ++j) {
                auto& map = bullet[count * i + j];
                map = BulletLink::make(panels[i], panels[j]);
                // Compare every local UV map, including the end cap. The
                // decomposition of an imported polygon could differ under
                // rotation, in which case reuse would be invalid.
                for (int k = 1; k < 6; ++k) {
                    auto& f = panels[count * k + i];
                    auto& g = panels[count * k + j];
                    auto test = BulletLink::make(f, g);
                    Arm arm{k};
                    const auto& base = panels[i];
                    require(norm2(arm.local(f.n) - base.n) + norm2(arm.local(f.a) - base.a) +
                                    norm2(arm.local(f.u) - base.u) + norm2(arm.local(f.v) - base.v) <
                                1.e-22,
                            "noncongruent bullet rotation, use --bullet-operator off");
                    require(f.solid == g.solid && f.solid >= 0 && f.tri == panels[i].tri &&
                                f.hex == panels[i].hex &&
                                norm2(test.distance - map.distance) + norm2(test.u - map.u) +
                                        norm2(test.v - map.v) <
                                    1.e-21,
                            "noncongruent component charts, use --bullet-operator off");
                }
            }
        }
    }

    double length = 0., req = 0.;
    int components = 0, order = 1, polygonCount = 0;
    bool convex = true, horizontal = false, vertical = false;
    bool present() const { return !panels.empty(); }
    int transferFan() const {
        if (neighbors.empty()) return int(panels.size());
        size_t width = 1;
        for (auto& f : neighbors) width = std::max(width, f.ice.size() + f.air.size());
        return int(width);
    }
    // Per row: length of the air list, combined length, destinations.
    // The ordering inside either list matches the input mesh.
    std::vector<int> packedNeighbors() const {
        size_t pitch = transferFan() + 2;
        std::vector<int> flat(neighbors.size() * pitch);
        for (size_t j = 0; j < neighbors.size(); ++j) {
            auto& f = neighbors[j];
            int* b = flat.data() + j * pitch;
            b[0] = int(f.air.size());
            b[1] = int(f.air.size() + f.ice.size());
            std::copy(f.air.begin(), f.air.end(), b + 2);
            std::copy(f.ice.begin(), f.ice.end(), b + 2 + f.air.size());
        }
        return flat;
    }
    Domain domain() const {
        return {horizontal ? 1. : 2., (vertical ? pi : 2. * pi) / order, horizontal || vertical};
    }

  private:
    std::vector<Vec> vertices;
    std::vector<Polygon> polygons;
    std::vector<int> groups;
    std::map<Key, int> ids;
    static Key quantize(Vec v) {
        return {std::llround(v.x * 1.e10), std::llround(v.y * 1.e10), std::llround(v.z * 1.e10)};
    }
    static void require(bool valid, const std::string& msg) {
        if (!valid) throw std::invalid_argument("mesh: " + msg);
    }
    static Vec point(std::istringstream& in) {
        Vec v{};
        require(bool(in >> v.x >> v.y >> v.z) && std::isfinite(v.x) && std::isfinite(v.y) &&
                    std::isfinite(v.z),
                "expected three finite coordinates");
        return v;
    }
    static Polygon sorted(Polygon p) {
        std::sort(p.begin(), p.end());
        return p;
    }
    void parse(const std::filesystem::path& path, bool obj) {
        std::ifstream in(path);
        require(bool(in), "cannot open " + path.string());
        std::string line, tag;
        int header = 0;
        Polygon part;
        auto finish = [&]() {
            if (part.empty()) return;
            polygons.push_back(std::move(part));
            part.clear();
        };
        while (std::getline(in, line)) {
            line = line.substr(0, line.find('#'));
            std::istringstream row(line);
            if (!(row >> tag)) {
                if (!obj) finish();
                continue;
            }
            if (obj) {
                if (tag == "v") {
                    vertices.push_back(point(row));
                    continue;
                }
                if (tag == "vt" || tag == "vn" || tag == "o" || tag == "g" || tag == "s" || tag == "mtllib" ||
                    tag == "usemtl")
                    continue;
                require(tag == "f", "expected polygonal OBJ vertices and faces");
                while (row >> tag) {
                    const auto token = tag.substr(0, tag.find('/'));
                    size_t end = 0;
                    long long id = std::stoll(token, &end);
                    require(end == token.size() && id && id >= -static_cast<long long>(vertices.size()) &&
                                id <= static_cast<long long>(vertices.size()),
                            "invalid OBJ vertex index");
                    part.push_back(int(id < 0 ? static_cast<long long>(vertices.size()) + id : id - 1));
                }
                require(part.size() >= 3, "expected at least three indices");
                finish();
            } else {
                // Read the three MBS headers but infer convexity, connectivity
                // and symmetry from the actual surface below.
                std::istringstream values(line);
                if (header < 3) {
                    double x = 0., y = 0.;
                    require(bool(values >> x) && std::isfinite(x), "invalid .particle header");
                    if (header < 2) require(x == 0. || x == 1., "invalid geometry flag");
                    if (header == 2 || (header == 1 && x == 1.))
                        require(bool(values >> y) && std::isfinite(y), "incomplete .particle header");
                    ++header;
                    continue;
                }
                part.push_back(int(vertices.size()));
                vertices.push_back(point(values));
                require(!(values >> tag), "extra .particle coordinate");
            }
        }
        finish();
        require(!in.bad() && polygons.size() >= 4 && vertices.size() >= 4, "no closed polyhedron");
        require(vertices.size() < size_t(INT_MAX), "too many vertices");
    }
    void normalize() {
        std::vector<bool> used(vertices.size(), false);
        Vec a = vertices.at(polygons.front().front()), b = a;
        for (auto& p : polygons)
            for (int id : p) {
                auto v = vertices[id];
                used[id] = true;
                a = {std::min(a.x, v.x), std::min(a.y, v.y), std::min(a.z, v.z)};
                b = {std::max(b.x, v.x), std::max(b.y, v.y), std::max(b.z, v.z)};
            }
        length = std::max({b.x - a.x, b.y - a.y, b.z - a.z});
        require(length > 0. && std::isfinite(length) && std::isfinite(1. / length),
                "degenerate bounding box");
        Vec o = a + (b - a) * .5;
        std::vector<int> index(vertices.size());
        std::vector<Vec> unique;
        for (size_t i = 0; i < vertices.size(); i++)
            if (used[i]) {
                Vec v = (vertices[i] - o) * (1. / length);
                auto it = ids.emplace(quantize(v), int(unique.size()));
                index[i] = it.first->second;
                if (it.second) unique.push_back(v);
            }
        vertices.swap(unique);
        for (auto& p : polygons) {
            for (int& i : p) i = index[i];
            if (p.size() > 1 && p.back() == p.front()) p.pop_back();
            require(p.size() >= 3 && std::set<int>(p.begin(), p.end()).size() == p.size(),
                    "repeated or missing polygon vertices");
        }
    }
    // A disconnected closed component has its own winding. Correcting a
    // whole component and checking both uses of every edge avoids relying
    // on a normal or an aggregate flag supplied by a file.
    void orient() {
        using Pair = std::pair<int, int>;
        std::map<Pair, std::vector<Pair>> edges;
        for (size_t i = 0; i < polygons.size(); ++i) {
            const auto& p = polygons[i];
            int a = p.back();
            for (int b : p) {
                edges[std::minmax(a, b)].push_back({int(i), int(a < b)});
                a = b;
            }
        }
        std::vector<std::vector<Pair>> link(polygons.size());
        for (const auto& item : edges) {
            const auto& e = item.second;
            require(e.size() == 2, "each edge must have exactly two incident polygons");
            auto [i, a] = e[0];
            auto [j, b] = e[1];
            link[i].push_back({j, a == b});
            link[j].push_back({i, a == b});
        }
        groups.resize(polygons.size());
        std::vector<int> flip(polygons.size(), -1);
        double volume6 = 0.;
        for (int root = 0; root < int(polygons.size()); ++root) {
            if (flip[root] >= 0) continue;
            ++components;
            std::vector<int> group = {root};
            flip[root] = 0;
            double vol = 0.;
            for (size_t k = 0; k < group.size(); k++) {
                int i = group[k];
                groups[i] = components - 1;
                for (auto [j, w] : link[i]) {
                    if (flip[j] < 0) {
                        flip[j] = flip[i] ^ w;
                        group.push_back(j);
                    } else
                        require(flip[j] == (flip[i] ^ w), "inconsistent winding around an edge");
                }
                auto& p = polygons[i];
                if (flip[i]) std::reverse(p.begin(), p.end());
                for (size_t m = 2; m < p.size(); m++)
                    vol += dot(vertices[p[0]], cross(vertices[p[m - 1]], vertices[p[m]]));
            }
            require(fabs(vol) > 1.e-15, "vanishing component volume");
            if (vol < 0.)
                for (int i : group) std::reverse(polygons[i].begin(), polygons[i].end());
            volume6 += fabs(vol);
        }
        req = cbrt(volume6 / (8. * pi));
    }
    // A convex connected component is the intersection of its supporting
    // half-spaces. Its internal segments need no visibility subtraction.
    // Components can share vertices, so classify points by incident faces.
    void detectSolids(const std::vector<size_t>& starts) {
        if (components < 2) return;
        std::vector<std::vector<int>> byComponent(components);
        for (size_t j = 0; j < groups.size(); ++j) byComponent[groups[j]].push_back(int(j));
        for (int c = 0; c < components; ++c) {
            const auto& group = byComponent[c];
            std::set<int> points;
            for (int i : group) points.insert(polygons[i].begin(), polygons[i].end());
            bool supported = true;
            for (int i : group)
                for (size_t j = starts[i]; supported && j < starts[i + 1]; ++j) {
                    const auto& f = panels[j];
                    for (int id : points)
                        if (dot(vertices[id] - f.a, f.n) > 2.e-12) {
                            supported = false;
                            break;
                        }
                }
            if (supported)
                for (int i : group)
                    for (size_t j = starts[i]; j < starts[i + 1]; ++j) panels[j].solid = c;
        }
    }
    // For an air segment both endpoints must lie in the exterior
    // half-space of the opposite face. An enclosing vertex box gives
    // a conservative test even for triangular panels.
    void prepareNeighbors() {
        neighbors.clear();
        if (components < 2 || panels.size() > 1024) return;
        for (const auto& face : panels)
            if (face.solid < 0 || face.rim >= 0) return;
        auto sees = [](const Face& f, const Face& g) {
            double du = dot(g.u, f.n), dv = dot(g.v, f.n);
            return dot(g.a - f.a, f.n) + (g.tri ? fmax(0., fmax(du, dv)) : fmax(0., du) + fmax(0., dv)) >=
                   -2.e-10;
        };
        neighbors.resize(panels.size());
        for (size_t i = 0; i < panels.size(); ++i) {
            const auto& f = panels[i];
            for (size_t j = 0; j < panels.size(); ++j) {
                if (i == j) continue;
                const auto& g = panels[j];
                if (f.solid == g.solid)
                    neighbors[i].ice.push_back(int(j));
                else if (!f.hull && !g.hull && sees(f, g) && sees(g, f))
                    neighbors[i].air.push_back(int(j));
            }
        }
    }
    // Check geometry and polygon incidence, not the file header. A missed
    // symmetry only increases the integration domain. Reject approximate
    // matches to avoid erasing small chiral features at large ka.
    template <class Transform> bool invariant(Transform map, const std::set<Polygon>& signatures) const {
        std::vector<int> index;
        std::vector<bool> used(vertices.size(), false);
        for (auto v : vertices) {
            auto it = ids.find(quantize(map(v)));
            if (it == ids.end() || used[it->second]) return false;
            used[it->second] = true;
            index.push_back(it->second);
        }
        for (auto f : polygons) {
            for (int& i : f) i = index[i];
            if (!signatures.count(sorted(f))) return false;
        }
        return true;
    }
    void detect() {
        std::set<Polygon> signatures;
        for (auto& p : polygons) signatures.insert(sorted(p));
        horizontal = invariant([](Vec v) { return Vec{v.x, v.y, -v.z}; }, signatures);
        vertical = invariant([](Vec v) { return Vec{v.x, -v.y, v.z}; }, signatures);
        for (int k = std::min(int(vertices.size()), 64); k >= 2; --k) {
            double c = cos(2. * pi / k), s = sin(2. * pi / k);
            if (invariant([&](Vec v) { return Vec{c * v.x - s * v.y, s * v.x + c * v.y, v.z}; },
                          signatures)) {
                order = k;
                break;
            }
        }
    }
    static Face facet(Vec a, Vec b, Vec c, bool tri) {
        Face f{};
        f.a = a;
        f.u = b - a;
        f.v = c - a;
        Vec cr = cross(f.u, f.v);
        require(norm2(cr) > 1.e-28, "vanishing panel area");
        f.n = unit(cr);
        f.dualU = cross(f.v, cr) * (1. / norm2(cr));
        f.dualV = cross(cr, f.u) * (1. / norm2(cr));
        f.tri = tri;
        f.area = sqrt(norm2(cr)) * (tri ? .5 : 1.);
        f.hull = true;
        return f;
    }
    void panel(Vec a, Vec b, Vec c, bool tri) {
        Face f = facet(a, b, c, tri);
        for (Vec x : vertices)
            if (dot(x - f.a, f.n) > 2.e-10) {
                f.hull = convex = false;
                break;
            }
        panels.push_back(f);
    }
    // Projection commutes with the convex hull. Build it only once for
    // the optional MBS shadow convention. The front chart then covers
    // the projected polygon exactly once at every incidence. Rays, volume
    // and symmetry are still those of the original, possibly concave mesh.
    void makeScreen() {
        using Edge = std::pair<int, int>;
        struct Triangle {
            int a, b, c;
            Face f;
        };
        auto best = [&](auto score) {
            double top = 0.;
            int index = -1;
            for (int i = 0; i < int(vertices.size()); ++i) {
                double d = score(vertices[i]);
                if (d > top) {
                    top = d;
                    index = i;
                }
            }
            require(index >= 0, "cannot make a 3D shadow hull");
            return index;
        };
        const auto& v = vertices;
        int a = 0;
        int b = best([&](Vec p) { return norm2(p - v[a]); });
        int c = best([&](Vec p) { return norm2(cross(v[b] - v[a], p - v[a])); });
        Vec k = cross(v[b] - v[a], v[c] - v[a]);
        int d = best([&](Vec p) { return fabs(dot(k, p - v[a])); });
        Vec center = (v[a] + v[b] + v[c] + v[d]) * .25;
        std::vector<Triangle> skin;
        auto insert = [&](int i, int j, int h) {
            if (dot(cross(v[j] - v[i], v[h] - v[i]), center - v[i]) > 0.) std::swap(i, j);
            skin.push_back({i, j, h, facet(v[i], v[j], v[h], true)});
        };
        insert(a, b, c);
        insert(a, b, d);
        insert(a, c, d);
        insert(b, c, d);
        for (int i = 0; i < int(v.size()); ++i) {
            if (i == a || i == b || i == c || i == d) continue;
            std::set<Edge> rim;
            auto edge = [&](int j, int h) {
                if (!rim.erase({h, j})) require(rim.emplace(j, h).second, "invalid shadow horizon");
            };
            auto front = [&](const Triangle& t) {
                if (dot(v[i] - t.f.a, t.f.n) <= 2.e-12) return false;
                edge(t.a, t.b);
                edge(t.b, t.c);
                edge(t.c, t.a);
                return true;
            };
            skin.erase(std::remove_if(skin.begin(), skin.end(), front), skin.end());
            for (auto [j, h] : rim) insert(j, h, i);
        }
        // Reject a cracked or nonconvex screen instead of silently radiating
        // a multiply covered (or missing) part of the projected area.
        std::set<Edge> edges;
        for (const auto& t : skin) {
            require(edges.emplace(t.a, t.b).second && edges.emplace(t.b, t.c).second &&
                        edges.emplace(t.c, t.a).second,
                    "overlapping shadow triangles");
            for (Vec p : v) require(dot(p - t.f.a, t.f.n) < 2.e-10, "degenerate shadow hull");
            screen.push_back(t.f);
        }
        for (auto [i, j] : edges) require(edges.count({j, i}), "open shadow hull");
        require(!screen.empty() && screen.size() <= size_t(INT_MAX / 8192), "invalid shadow panel count");
    }
    bool join(const Polygon& poly, Face& merged) {
        if (poly.size() < 4 || poly.size() > Rim::limit) return false;
        // The narrowest rectangle is unnecessary. Use the longest edge
        // to fix a well-conditioned, winding-preserving local frame.
        Vec axis{};
        double best = 0;
        for (int i = 0, j = int(poly.size()) - 1; i < int(poly.size()); j = i++) {
            Vec side = vertices[poly[i]] - vertices[poly[j]];
            double l = norm2(side);
            if (l > best) {
                best = l;
                axis = side;
            }
        }
        if (best < 1.e-25) return false;
        Vec org = vertices[poly.front()], u = unit(axis), v = unit(cross(merged.n, u));
        u = cross(v, merged.n);
        Rim rim{};
        rim.count = int(poly.size());
        double xl = 0., xr = 0., yl = 0., yr = 0.;
        for (int i = 0; i < rim.count; ++i) {
            Vec p = vertices[poly[i]] - org;
            if (fabs(dot(p, merged.n)) > 5.e-13) return false;
            double x = dot(p, u), y = dot(p, v);
            xl = std::min(xl, x);
            xr = std::max(xr, x);
            yl = std::min(yl, y);
            yr = std::max(yr, y);
            rim.v[i] = {x, y};
        }
        double dx = xr - xl, dy = yr - yl;
        if (dx * dy <= 1.e-14) return false;
        for (int i = 0; i < rim.count; ++i) rim.v[i] = {(rim.v[i].x - xl) / dx, (rim.v[i].y - yl) / dy};
        double area = 0.;
        for (int i = 0, j = rim.count - 1; i < rim.count; j = i++) {
            UV a = rim.v[j], b = rim.v[i];
            area += a.x * b.y - b.x * a.y;
            for (int k = 0; k < rim.count; ++k) {
                UV c = rim.v[k];
                if ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) < -1.e-13) return false;
            }
        }
        if (area < 1.e-10) return false;
        Vec corner = org + u * xl + v * yl;
        merged = facet(corner, corner + u * dx, corner + v * dy, false);
        merged.rim = int(rims.size());
        merged.area *= .5 * area;
        rims.push_back(rim);
        return true;
    }
    void splitFace(const Polygon& poly) {
        std::vector<Vec> p;
        for (int i : poly) p.push_back(vertices[i]);
        Vec n{};
        for (size_t i = 1; i + 1 < p.size(); i++) n = n + cross(p[i] - p[0], p[i + 1] - p[0]);
        require(norm2(n) > 1.e-28, "zero-area polygon");
        n = unit(n);
        for (auto v : p) require(fabs(dot(v - p[0], n)) < 5.e-8, "nonplanar polygon");
        if (p.size() == 4 && norm2(p[0] + p[2] - p[1] - p[3]) < 1.e-23) {
            panel(p[0], p[1], p[3], false);
            return;
        }
        // Ear clipping also handles nonconvex planar OBJ faces. A reentrant
        // solid is sent through the occlusion-aware path after subdivision.
        auto side = [&](Vec a, Vec b, Vec q) { return dot(cross(b - a, q - a), n); };
        while (p.size() > 3) {
            bool found = false;
            for (size_t i = 0; i < p.size(); ++i) {
                size_t l = (i + p.size() - 1) % p.size(), r = (i + 1) % p.size();
                if (side(p[l], p[i], p[r]) <= 1.e-14) continue;
                bool free = true;
                for (size_t j = 0; j < p.size(); j++)
                    if (j != i && j != l && j != r) {
                        if (side(p[l], p[i], p[j]) >= -1.e-14 && side(p[i], p[r], p[j]) >= -1.e-14 &&
                            side(p[r], p[l], p[j]) >= -1.e-14) {
                            free = false;
                            break;
                        }
                    }
                if (!free) continue;
                panel(p[l], p[i], p[r], true);
                p.erase(p.begin() + i);
                found = true;
                break;
            }
            require(found, "cannot triangulate a degenerate or self-intersecting face");
        }
        require(side(p[0], p[1], p[2]) > 1.e-14, "invalid winding or self-intersection");
        panel(p[0], p[1], p[2], true);
    }

  public:
    static Mesh load(const std::filesystem::path& path, bool obj, bool hullShadow = false,
                     bool whole = false) {
        Mesh m;
        m.parse(path, obj);
        return finish(std::move(m), hullShadow, whole);
    }
    // Six convex bullets arranged along the coordinate axes. Their points
    // are in the centre or on a sphere of radius gap. The generator keeps
    // the transverse orientation of each hexagon fixed in the body frame.
    static Mesh rosette(double length, double diameter, double cap, double gap, bool hullShadow, bool whole) {
        require(length > 0. && diameter > 0. && cap > 0. && gap >= 0. &&
                    std::isfinite(length + diameter + cap + gap),
                "invalid bullet dimensions");
        // Each component stays inside its open 45-degree axial cone. The
        // origin at zero gap may be shared, but never an edge or surface.
        require(gap + cap > .5 * diameter, "tips too short to guarantee disjoint bullets");
        Mesh m;
        constexpr Vec axes[]{{0, 0, -1}, {-1, 0, 0}, {0, 0, 1}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}};
        constexpr Vec transverse[]{{1, 0, 0}, {0, 0, -1}, {-1, 0, 0}, {0, 0, 1}, {0, 0, -1}, {0, 0, -1}};
        for (int j = 0; j < 6; ++j) {
            Vec w = axes[j], u = transverse[j], v = cross(-w, u);
            int point = int(m.vertices.size());
            m.vertices.push_back(w * gap);
            for (double z : {gap + cap, gap + cap + length})
                for (int i = 0; i < 6; ++i) {
                    double a = i * (pi / 3.);
                    m.vertices.push_back(w * z + (u * cos(a) + v * sin(a)) * (.5 * diameter));
                }
            const int a = point + 1, b = a + 6;
            m.polygons.push_back({a, a + 1, point});
            for (int i = 0; i < 6; ++i) {
                int next = (i + 1) % 6;
                m.polygons.push_back({a + next, a + i, b + i, b + next});
            }
            m.polygons.push_back({b, b + 5, b + 4, b + 3, b + 2, b + 1});
            for (int i = 1; i < 6; ++i) m.polygons.push_back({a + i, a + (i + 1) % 6, point});
        }
        auto result = finish(std::move(m), hullShadow, whole, true);
        require(result.components == 6, "degenerate bullet rosette");
        return result;
    }

  private:
    bool hexagon(const Polygon& p, Face& f) const {
        if (p.size() != 6 || !f.hull || f.solid < 0) return false;
        Vec center{};
        for (int id : p) center = center + vertices[id] * (1. / 6.);
        const Vec u = (vertices[p[0]] - center) * 2., v = cross(f.n, u) * sqrt(.75);
        Vec a = center - (u + v) * .5;
        auto merged = facet(a, a + u, a + v, false);
        for (int j = 0; j < 6; ++j) {
            double angle = j * pi / 3.;
            Vec x = center + u * (.5 * cos(angle)) + v * (sin(angle) / sqrt(3.));
            if (norm2(x - vertices[p[j]]) > 1.e-24) return false;
        }
        merged.solid = f.solid;
        merged.hex = true;
        merged.area *= .75;
        f = merged;
        return true;
    }
    static Mesh finish(Mesh m, bool hullShadow, bool whole, bool rosette = false) {
        m.normalize();
        m.orient();
        m.detect();
        m.convex = m.components == 1;
        m.polygonCount = int(m.polygons.size());
        std::vector<size_t> starts;
        for (const auto& p : m.polygons) {
            size_t start = m.panels.size();
            starts.push_back(start);
            m.splitFace(p);
            // The input polygon is symmetric as a whole. A diagonal
            // chosen by ear clipping need not respect that symmetry.
            if (m.panels.size() - start > 1)
                for (size_t j = start; j < m.panels.size(); ++j) m.panels[j].subdivided = true;
        }
        starts.push_back(m.panels.size());
        m.detectSolids(starts);
        if (whole && (m.convex || rosette)) {
            std::vector<Face> combined;
            for (size_t i = 0; i < m.polygons.size(); ++i) {
                auto f = m.panels[starts[i]];
                if (f.subdivided && (rosette ? m.hexagon(m.polygons[i], f) : m.join(m.polygons[i], f)))
                    combined.push_back(f);
                else
                    combined.insert(combined.end(), m.panels.begin() + starts[i],
                                    m.panels.begin() + starts[i + 1]);
            }
            m.panels = std::move(combined);
        }
        require(m.panels.size() <= size_t(INT_MAX / 8192), "too many panels for the orientation batch");
        if (hullShadow && !m.convex) m.makeScreen();
        m.prepareNeighbors();
        m.vertices.clear();
        m.polygons.clear();
        m.groups.clear();
        m.ids.clear();
        return m;
    }
};
} // namespace eik
