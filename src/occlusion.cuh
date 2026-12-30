#pragma once
#include "prism.cuh"
#include "visibility.hpp"

namespace eik {
// Local depth-first subdivision for reentrant meshes. A lane can emit
// multiple disjoint patches. If the stack proves insufficient we discard
// this batch and replay it using the unbounded host visibility algorithm.
struct PendingCuts {
    static constexpr int limit = 6;
    Mask pieces[limit];
    int resume[limit], n = 0, after = 0;
    bool failed = false;
    EHD void operator()(const Mask& m) {
        if (m.n > Mask::limit || n >= limit) {
            failed = true;
            return;
        }
        pieces[n].copy_active(m);
        resume[n++] = after;
    }
};
struct MeshSend {
    Append out;
    int panel;
    Wave wave;
    double area2;
    EHD void emit(const Mask& m) const {
        if (area2 == 0. || m.area() * m.area() >= area2) out.put(panel, wave, m);
    }
    EHD void visible(const Shape& model, const Mask& input, int origin, int end, Vec d, bool ice) const {
        const Face& f = model.panels[origin];
        if ((ice && f.solid >= 0) || (end < 0 && f.hull)) {
            emit(input);
            return;
        }
        int dest = end < 0 ? -1 : model.panels[end].solid;
        auto bounds = Bounds::of(f, input);
        Line maxT{};
        if (end >= 0) maxT = rayDistance(f, model.panels[end], d);
        PendingCuts stack;
        stack(input);
        while (stack.n && !stack.failed) {
            int k = --stack.n;
            Mask m;
            m.copy_active(stack.pieces[k]);
            int i = stack.resume[k];
            for (; i < model.count; ++i) {
                const Face& b = model.panels[i];
                if (i == origin || i == end || b.hull) continue;
                if (b.solid >= 0 && (b.solid == f.solid || b.solid == dest)) continue;
                if (!intersects(b, d, ice, bounds)) continue;
                auto cut = shadowPlanes(f, b, d, end >= 0, maxT);
                if (!occludes(m, cut)) continue;
                stack.after = i + 1;
                subtract(m, cut, stack);
                break;
            }
            if (i == model.count) emit(m);
        }
        if (stack.failed) add(&out.stats->overflow);
    }
};
struct MaskedSun {
    const Shape* model;
    const Light* lights;
    Append direct;
    EHD void operator()(int i) const {
        int face = i % model->count;
        const Face& f = model->panels[face];
        const Light& l = lights[i / model->count];
        if (dot(l.d, f.n) >= -1.e-12) return;
        Mask m;
        m.full(f.tri);
        MeshSend src{direct, i, {l.d, 0., incident(l)}, 0.};
        src.visible(*model, m, face, -1, -l.d, false);
    }
};
// At an interface the outside branch is both a possible escape and a
// possible source of another illumination. Their masks do not overlap.
struct MeshInterface {
    const Shape* model;
    const Mode* front;
    double* cutoff;
    Split* splitOut;
    bool direct, last;
    double tau, minFlux, aperture;
    Append exits;
    EHD void operator()(int i) const {
        const Mode& m = front[i];
        const int from = m.panel % model->count;
        const Face& f = model->panels[from];
        auto& dst = splitOut[i];
        dst.part[0].ice = dst.part[1].ice = -1;
        Branch b[2];
        int n = split(f, m.wave.d, model->n, b);
        if (n == 1) add(&exits.stats->tir);
        if (!last) dst.bounds = Bounds::of(f, m.support);
        const double area = m.support.area() * f.jacobian();
        for (int j = 0; j < n; j++) {
            const auto& ray = b[j];
            if (direct) raiseCutoff(cutoff + m.panel / model->count, tau * ray.F.sq());
            Wave w{ray.d, m.wave.delay + ray.optical, ray.F * m.wave.value};
            const double power = w.value.sq(), c = dot(w.d, f.n);
            if (!power) continue;
            if (!ray.ice) {
                double threshold = aperture / f.jacobian();
                MeshSend send{exits, m.panel, w, threshold * threshold / (power * (1. + c * c))};
                send.visible(*model, m.support, from, -1, w.d, false);
                if (f.hull) continue;
            }
            if (last) continue;
            double flux = area * power * fabs(c) * (ray.ice ? model->n : 1.);
            if (!direct && (power < cutoff[m.panel / model->count] || flux < minFlux)) continue;
            dst.part[j] = {w, int(ray.ice)};
        }
    }
};
struct MaskedNext {
    const Shape* model;
    const Mode* front;
    const Split* split;
    Append next;
    EHD void operator()(int task) const {
        int i = task / model->count, to = task % model->count;
        const Mode& m = front[i];
        const int from = m.panel % model->count;
        if (from == to) return;
        const Face& g = model->panels[to];
        const auto& event = split[i];
        for (int k = 0; k < 2; k++) {
            const Emitter& ray = event.part[k];
            if (ray.ice < 0 || (!ray.ice && g.hull)) continue;
            int origin = model->panels[from].solid;
            if ((origin >= 0 || g.solid >= 0) && (ray.ice != (origin == g.solid))) continue;
            Vec d = ray.wave.d;
            if (!intersects(g, d, ray.ice, event.bounds)) continue;
            Mask target;
            target.copy_active(m.support);
            push(model->panels[from], g, d, dot(g.n, d), target);
            if (target.n > Mask::limit) {
                add(&next.stats->overflow);
                continue;
            }
            if (target.area() <= 1.e-17) continue;
            MeshSend send{next, m.panel - from + to, ray.wave, 0.};
            send.visible(*model, target, to, from, -d, ray.ice);
        }
    }
};
// A negative return requests the exact CPU fallback. Neither an overflow
// nor a truncated queue is allowed to contribute any partial sum.
inline int occluded(Device& d, const Shape* s, const Light* lights, int batch, int count, int depth,
                    double tau, Buffer<Mode>& rows, Transport& stats, double flux, double aperture) {
    Buffer<Mode> left(d, 64 * batch), right(d, 64 * batch);
    Buffer<Mode>* front = &left;
    Buffer<Mode>* next = &right;
    Buffer<double> threshold(d, batch);
    threshold.clear();
    Buffer<PrismStats> progress(d, 1);
    Buffer<Split> branches(d);
    rows.grow(batch * std::max(32, count), 0);
    int available;
    for (;;) {
        progress.clear();
        d.run(batch * count, MaskedSun{s, lights, {rows.p, &progress.p->footprint, rows.size}});
        auto r = progress.one().footprint;
        if (r.overflow || r.regions <= 0) return -1;
        available = r.regions;
        if (available <= rows.size) break;
        rows.grow(available, 0);
    }
    stats.lastDirect = available;
    int n = available;
    for (int k = 0; n; ++k) {
        if (n > INT_MAX / count) throw std::runtime_error("mesh frontier too large, reduce --batch");
        branches.grow(n, 0);
        PrismStats r;
        for (;;) {
            progress.clear();
            const auto* input = k ? front->p : rows.p;
            d.run(n, MeshInterface{s,
                                   input,
                                   threshold.p,
                                   branches.p,
                                   k == 0,
                                   k == depth,
                                   tau,
                                   flux,
                                   aperture,
                                   {rows.p + available, &progress.p->visible, rows.size - available}});
            if (k < depth)
                d.run(n * count,
                      MaskedNext{s, input, branches.p, {next->p, &progress.p->footprint, next->size}});
            r = progress.one();
            if (r.footprint.overflow || r.visible.overflow) return -1;
            check_front(r.footprint.regions, 0);
            check_front(r.visible.regions, 0);
            if (r.footprint.regions <= next->size && r.visible.regions <= rows.size - available) break;
            if (r.visible.regions > INT_MAX - available)
                throw std::runtime_error("too many exits, reduce --batch");
            rows.grow(available + r.visible.regions, available);
            next->grow(r.footprint.regions, 0);
        }
        stats.modes += n;
        stats.depth = std::max(stats.depth, k);
        stats.tir += r.visible.tir;
        if (k == depth) stats.remaining += n;
        available += r.visible.regions;
        std::swap(front, next);
        n = r.footprint.regions;
    }
    return available;
}
} // namespace eik
