#pragma once
#include "transport.cuh"
namespace eik {
// In a convex prism only the reflected wave can remain inside. Once a
// wave leaves it sees clear space. Store only visible apertures and the
// two consecutive layers of interior footprints.
struct PrismStats {
    Progress footprint, visible;
};
// Only valid with a merged pair of caps. In the first layer the
// interior branch is the transmitted wave. Its subsequent reflections
// stay in the particle. Transmission generates exactly one exit patch.
struct WalkPrism {
    const Shape* model;
    const Mode* front;
    double* cutoff;
    bool direct, last;
    double tau, minFlux, minAperture;
    Append inside, exit;
    EHD void operator()(int i) const {
        const Mode& u = front[i];
        const int from = u.panel % faces;
        const Face& f = model->f[from];
        const auto& m = u.support;
        const auto& w = u.wave;
        double area = m.area() * f.jacobian();
        Branch b[2];
        int n = split(f, w.d, model->n, b);
        if (direct)
            for (int j = 0; j < n; ++j) raiseCutoff(cutoff + u.panel / faces, tau * b[j].F.sq());
        int out = direct ? 0 : 1;
        if (out < n) {
            const auto& ray = b[out];
            Jones A = ray.F * w.value;
            double c = dot(ray.d, f.n);
            if (area * area * A.sq() * (1. + c * c) >= minAperture * minAperture)
                exit.put(u.panel, {ray.d, w.delay + ray.optical, A}, m);
        }
        if (last) return;
        if (n == 1) add(&inside.stats->tir);
        int in = direct ? 1 : 0;
        if (in >= n) return;
        auto& ray = b[in];
        Jones A = ray.F * w.value;
        double power = A.sq();
        if (power == 0. || (!direct && (power < cutoff[u.panel / faces] ||
                                        area * power * model->n * fabs(dot(ray.d, f.n)) < minFlux)))
            return;
        Wave next{ray.d, w.delay + ray.optical, A};
        Bounds bound = Bounds::of(f, m);
        int cap = next.d.z > 0. ? 0 : 12;
        for (int k = 0; k < 7; ++k) {
            int face = k < 6 ? 6 + k : cap;
            if (face == from) continue;
            const auto& g = model->f[face];
            if (!intersects(g, next.d, true, bound)) continue;
            Mask target;
            target.copy_active(m);
            push(f, g, next.d, dot(g.n, next.d), target);
            if (target.n > Mask::limit || target.area() > 1.e-17)
                inside.put(u.panel - from + face, next, target);
        }
    }
};
inline int prism(Device& d, const Shape* s, const Light* lights, int batch, int depth, double tau,
                 Buffer<Mode>& rows, Transport& t, double minFlux, double minAperture) {
    Buffer<Mode> left(d, 64 * batch), right(d, 64 * batch);
    Buffer<Mode>* front = &left;
    Buffer<Mode>* next = &right;
    Buffer<double> threshold(d, batch);
    threshold.clear();
    Buffer<PrismStats> stats(d, 1);
    stats.clear();
    rows.grow(batch * 32, 0);
    d.run(batch * faces, Start{s, lights, {rows.p, &stats.p->footprint, rows.size}});
    auto direct = stats.one().footprint;
    // A copy of each illuminated patch starts the exit list. These
    // are the negative shadow, not additional reflected light.
    int count = direct.regions, available = count;
    check_front(count, direct.overflow);
    if (!count || count > rows.size) throw std::runtime_error("invalid direct illumination");
    t.lastDirect = count;
    for (int level = 0; count; level++) {
        // Repeat the current layer if either buffer is too small.
        // On retry only completed output and the current input are live.
        PrismStats r;
        for (;;) {
            stats.clear();
            d.run(count, WalkPrism{s,
                                   level ? front->p : rows.p,
                                   threshold.p,
                                   level == 0,
                                   level == depth,
                                   tau,
                                   minFlux,
                                   minAperture,
                                   {next->p, &stats.p->footprint, next->size},
                                   {rows.p + available, &stats.p->visible, rows.size - available}});
            r = stats.one();
            check_front(r.footprint.regions, r.footprint.overflow);
            check_front(r.visible.regions, r.visible.overflow);
            if (r.footprint.regions <= next->size && r.visible.regions <= rows.size - available) break;
            if (r.visible.regions > INT_MAX - available)
                throw std::runtime_error("too many exits, reduce --batch");
            rows.grow(available + r.visible.regions, available);
            next->grow(r.footprint.regions, 0);
        }
        t.modes += count;
        t.depth = std::max(t.depth, level);
        t.tir += r.footprint.tir;
        if (level == depth) t.remaining += count;
        available += r.visible.regions;
        std::swap(front, next);
        count = r.footprint.regions;
    }
    return available;
}
} // namespace eik
