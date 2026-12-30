#pragma once
#include "mesh.hpp"
#include "transport.cuh"
#include "loss.hpp"
#include <exception>
#include <vector>

// The generic visibility path works in the coordinates of the receiving
// face. Intersections with any other plane occur at affine distances.
// Half-plane subtraction gives exact disjoint visible pieces. Unlike the
// special hexagon path, external rays may encounter the body again.
namespace eik {
EHD Line rayDistance(const Face& f, const Face& g, Vec d) {
    double q = 1. / dot(d, g.n);
    return {-dot(f.u, g.n) * q, -dot(f.v, g.n) * q, dot(g.a - f.a, g.n) * q};
}

// Backproject a potential blocker to the current face. The segment end
// adds one upper bound on distance. Both distances are affine in UV.
EHD Silhouette shadowPlanes(const Face& f, const Face& blocker, Vec d, bool finiteSegment, Line maxT) {
    const Line t = rayDistance(f, blocker, d);
    Vec u = f.u + d * t.a, v = f.v + d * t.b;
    UV anchor = blocker.project(f.a + d * t.c);
    Line x{dot(u, blocker.dualU), dot(v, blocker.dualU), anchor.x};
    Line y{dot(u, blocker.dualV), dot(v, blocker.dualV), anchor.y};
    const Line one{0., 0., 1.}, eps{0., 0., hit_eps};
    Silhouette cut{};
    cut.h[cut.n++] = t - eps;
    if (finiteSegment) cut.h[cut.n++] = maxT - t - eps;
    cut.h[cut.n++] = x;
    cut.h[cut.n++] = y;
    if (blocker.tri)
        cut.h[cut.n++] = one - x - y;
    else {
        cut.h[cut.n++] = one - x;
        cut.h[cut.n++] = one - y;
    }

    return cut;
}
// A blocker can miss a patch even if each of its half-planes cuts it.
// Clip a private copy first. Discarding an artificial subdivision matters
// once the next optical step screens small patches by area.
EHD bool occludes(const Mask& input, const Silhouette& cut) {
    for (int i = 0; i < cut.n; ++i)
        if (shadowClass(input, cut.h[i]) == 1) return false;
    Mask common;
    common.copy_active(input);
    for (int i = 0; i < cut.n && common.good(); ++i) {
        auto line = cut.h[i];
        int side = shadowClass(common, line);
        if (side == 1) return false;
        if (side == 2) common.crop(line);
    }
    return common.n > Mask::limit || common.area() > 1.e-17;
}
struct Visibility {
    struct Difference {
        Mask fragments[7];
        int n = 0;
        EHD void operator()(const Mask& m) {
            if (n < 7) fragments[n].copy_active(m);
            ++n;
        }
    };
    const Mesh& mesh;
    std::vector<Mask> work, next;
    static void pieces(std::vector<Mask>& out, const Mask& m) {
        check_front(0, m.n > Mask::limit);
        if (m.area() <= 1.e-17) return;
        // A subsequent occluder can add up to six vertices.
        if (m.n <= Mask::limit - 6) {
            out.emplace_back().copy_active(m);
            return;
        }
        for (int i = 1; i + 1 < m.n; ++i) {
            Mask t{};
            t.n = 3;
            t.v[0] = m.v[0];
            t.v[1] = m.v[i];
            t.v[2] = m.v[i + 1];
            if (t.area() > 1.e-17) out.push_back(t);
        }
    }
    // From face 'origin', look towards 'end' or infinity (end=-1).
    // Only the first crossing of a closed surface can be visible.
    template <class Emit> void clear(const Mask& input, int origin, int end, Vec d, bool ice, Emit emit) {
        if (mesh.convex || (ice && mesh.panels[origin].solid >= 0) || (end < 0 && mesh.panels[origin].hull)) {
            emit(input);
            return;
        }
        work.clear();
        pieces(work, input);
        const auto& f = mesh.panels[origin];
        int dest = end < 0 ? -1 : mesh.panels[end].solid;
        auto bounds = Bounds::of(f, input);
        Line maxT{};
        if (end >= 0) maxT = rayDistance(f, mesh.panels[end], d);
        const auto* candidates = mesh.neighbors.empty() ? nullptr : &mesh.neighbors[origin].air;
        int n = int(candidates ? candidates->size() : mesh.panels.size());
        for (int id = 0; id < n && !work.empty(); ++id) {
            const int i = candidates ? (*candidates)[id] : id;
            if (i == origin || i == end) continue;
            const Face& blocker = mesh.panels[i];
            if (blocker.hull) continue;
            if (blocker.solid >= 0 && (blocker.solid == f.solid || blocker.solid == dest)) continue;
            if (!intersects(blocker, d, ice, bounds)) continue;
            const auto cut = shadowPlanes(f, blocker, d, end >= 0, maxT);
            next.clear();
            for (auto& m : work) {
                Difference diff;
                if (!partitionShadow(m, cut, diff, false)) {
                    next.emplace_back().copy_active(m);
                    continue;
                }
                if (diff.n > 7) throw std::runtime_error("invalid blocker subdivision");
                for (int j = 0; j < diff.n; ++j) pieces(next, diff.fragments[j]);
            }
            work.swap(next);
        }
        for (const auto& mask : work) emit(mask);
    }
};
struct MeshTrace {
    // When preparing analytic controls only, keep the parent and the
    // outgoing segment. The production rays retain their original layout.
    struct Hop {
        int from, parent;
        Vec d;
    };
    std::vector<Hop> hops;
    std::vector<Mode> direct, output;
    Transport stats;
    std::vector<Line> attenuation;
    template <bool Record = false, bool Lossy = false>
    void run(const Mesh& mesh, int pose, const Light& l, double index, int depth, double tau, bool projected,
             double minFlux, double aperture, double kappa = 0., double minKH = 0.) {
        const int nfaces = int(mesh.panels.size());
        const int start = pose * nfaces;
        Visibility visibility{mesh, {}, {}};
        for (int i = 0; i < nfaces; ++i) {
            const auto& f = mesh.panels[i];
            if (dot(f.n, l.d) >= -1.e-12) continue;
            Mask m{};
            m.fullFace(f, mesh.rims.data());
            visibility.clear(m, i, -1, -l.d, false, [&](const Mask& p) {
                direct.push_back({{l.d, 0., incident(l)}, p, start + i, 0});
            });
        }
        if (direct.empty()) throw std::runtime_error("mesh has no illuminated area");
        double cutoff = 0.;
        std::vector<Mode> front = direct, next;
        std::vector<Line> loss, pending;
        if constexpr (Lossy) loss.resize(direct.size());
        for (int level = 0; !front.empty(); level++) {
            stats.depth = level;
            stats.modes += front.size();
            if (level == depth) stats.remaining += front.size();
            next.clear();
            if constexpr (Lossy) pending.clear();
            for (auto& mode : front) {
                if constexpr (!Record) mode.pilot = level;
                const int from = mode.panel - start;
                const auto& f = mesh.panels[from];
                const auto& m = mode.support;
                const Wave& w = mode.wave;
                Line line{};
                if constexpr (Lossy) line = loss[&mode - front.data()];
                if (!projected) {
                    output.push_back(mode);
                    if constexpr (Lossy) attenuation.push_back(line);
                }
                Branch b[2];
                int n = splitMesh(mesh.panels.data(), nfaces, from, w.d, index, b, !mesh.bullet.empty());
                if constexpr (Lossy) absorbingFresnel(f, w.d, index, kappa, b, n);
                if (n == 1) ++stats.tir;
                if (!level)
                    for (int j = 0; j < n; ++j) cutoff = std::max(cutoff, tau * b[j].F.sq());
                for (int j = 0; j < n; ++j) {
                    const auto& ray = b[j];
                    Wave wave{ray.d, w.delay + ray.optical, ray.F * w.value};
                    double power = wave.value.sq();
                    const double c = dot(ray.d, f.n);
                    if constexpr (Lossy) power *= maxTransmission(line, m, minKH);
                    if (!ray.ice && projected) {
                        visibility.clear(m, from, -1, ray.d, false, [&](const Mask& p) {
                            double area = p.area() * f.jacobian();
                            if (area * area * power * (1. + c * c) >= aperture * aperture) {
                                output.push_back({wave, p, mode.panel, mode.pilot});
                                if constexpr (Lossy) attenuation.push_back(line);
                            }
                        });
                    }
                    if (level == depth || (!ray.ice && (mesh.convex || f.hull)) || power == 0.) continue;
                    double flux = power * m.area() * f.jacobian() * (ray.ice ? index : 1.) * fabs(c);
                    if (level && (power < cutoff || flux < minFlux)) continue;
                    int parent = 0;
                    if constexpr (Record) {
                        if (hops.size() >= size_t(INT_MAX))
                            throw std::runtime_error("beam history too large, reduce --pair-depth");
                        hops.push_back({from, mode.pilot, ray.d});
                        parent = int(hops.size());
                    }
                    const auto bounds = Bounds::of(f, m);
                    const auto* list = mesh.neighbors.empty() ? nullptr : &mesh.neighbors[from];
                    const auto* dst = list ? (ray.ice ? &list->ice : &list->air) : nullptr;
                    const int count = dst ? int(dst->size()) : nfaces;
                    for (int off = 0; off < count; ++off) {
                        const int k = dst ? (*dst)[off] : off;
                        if (from == k) continue;
                        const Face& g = mesh.panels[k];
                        if (!ray.ice && g.hull) continue;
                        if ((f.solid >= 0 || g.solid >= 0) && (ray.ice != (f.solid == g.solid))) continue;
                        if (!intersects(g, ray.d, ray.ice, bounds)) continue;
                        double den = dot(ray.d, g.n);
                        Mask target = m;
                        meshPush(mesh.bullet.empty() ? nullptr : mesh.bullet.data(), nfaces, from, k,
                                 mesh.panels.data(), ray.d, den, target, mesh.rims.data());
                        check_front(0, target.n > Mask::limit);
                        if (target.area() <= 1.e-17) continue;
                        visibility.clear(target, k, from, -ray.d, ray.ice, [&](const Mask& p) {
                            next.push_back({wave, p, start + k, parent});
                            if constexpr (Lossy)
                                pending.push_back(carryLoss(line, f, g, ray.d, ray.ice ? kappa : 0.));
                        });
                    }
                }
            }
            front.swap(next);
            if constexpr (Lossy) loss.swap(pending);
        }
    }
};
// Optional one-point quadrature for comparing attenuation conventions.
// Compute this once per exit even when many sizes or angles share it.
struct CentroidLoss {
    const Mode* mode;
    Line* lines;
    EHD void operator()(int index) const {
        const auto& m = mode[index].support;
        const Line l = lines[index];
        const UV o = m.v[0];
        double sum = 0., area = 0.;
        for (int i = 1; i + 1 < m.n; ++i) {
            UV x = m.v[i], y = m.v[i + 1];
            double w = (x.x - o.x) * (y.y - o.y) - (y.x - o.y) * (x.y - o.y);
            area += w;
            sum += (l(x) + l(y) + l(o)) * (w / 3.);
        }
        lines[index] = {0., 0., area == 0. ? l(o) : sum / area};
    }
};
// A CPU reference is useful on general nonconvex meshes. Diffraction and
// reduction of any resulting exit list can run on the GPU unchanged.
inline int traceMesh(const Mesh& mesh, double index, const std::vector<Light>& sun, int depth, double tau,
                     Buffer<Mode>& rows, Transport& stats, bool projected, double minFlux, double minAperture,
                     Buffer<Line>* optical = nullptr, double kappa = 0., double minKH = 0.) {
    std::vector<MeshTrace> traces(sun.size());
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic) if (sun.size() > 1)
    for (int i = 0; i < int(sun.size()); i++) {
        try {
            if (kappa > 0.)
                traces[i].run<false, true>(mesh, i, sun[i], index, depth, tau, projected, minFlux,
                                           minAperture, kappa, minKH);
            else
                traces[i].run(mesh, i, sun[i], index, depth, tau, projected, minFlux, minAperture);
        } catch (...) {
#pragma omp critical(fem_mesh_error)
            {
                if (!error) error = std::current_exception();
            }
        }
    }
    if (error) std::rethrow_exception(error);
    size_t all = 0;
    for (const auto& t : traces) {
        all += t.output.size() + (projected ? t.direct.size() : 0);
        stats.modes += t.stats.modes;
        stats.remaining += t.stats.remaining;
        stats.tir += t.stats.tir;
        stats.depth = std::max(stats.depth, t.stats.depth);
    }
    if (!all || all > size_t(INT_MAX)) throw std::runtime_error("invalid mesh trace count, reduce --batch");
    std::vector<Mode> out;
    out.reserve(all);
    if (projected)
        for (const auto& t : traces) out.insert(out.end(), t.direct.begin(), t.direct.end());
    stats.lastDirect = int(out.size());
    stats.groups.tagged = true;
    for (const auto& t : traces) out.insert(out.end(), t.output.begin(), t.output.end());
    if (kappa > 0.) {
        std::vector<Line> opticalDepth(stats.lastDirect);
        opticalDepth.reserve(all);
        for (const auto& t : traces)
            opticalDepth.insert(opticalDepth.end(), t.attenuation.begin(), t.attenuation.end());
        if (!optical || opticalDepth.size() != all) throw std::logic_error("misaligned absorption data");
        optical->resize(all);
        optical->set(opticalDepth.data());
    }
    rows.resize(all);
    rows.set(out.data());
    return int(all);
}
} // namespace eik
