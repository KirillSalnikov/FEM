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
template <bool Lossy> struct MeshSend {
    Append out;
    int panel;
    Wave wave;
    double area2;
    Line* target = nullptr;
    Line loss{};
    EHD void emit(const Mask& m) const {
        if (area2 == 0. || m.area() * m.area() >= area2) {
            int slot = out.put(panel, wave, m);
            if constexpr (Lossy)
                if (slot >= 0) target[slot] = loss;
        }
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
        const int* near = model.neighbors ? model.neighbors + origin * model.pitch : nullptr;
        int count = near ? near[0] : model.count;
        PendingCuts stack;
        stack(input);
        while (stack.n && !stack.failed) {
            int k = --stack.n;
            Mask m;
            m.copy_active(stack.pieces[k]);
            int i = stack.resume[k];
            for (; i < count; ++i) {
                int id = near ? near[2 + i] : i;
                const Face& b = model.panels[id];
                if (id == origin || id == end || b.hull) continue;
                if (b.solid >= 0 && (b.solid == f.solid || b.solid == dest)) continue;
                if (!intersects(b, d, ice, bounds)) continue;
                auto cut = shadowPlanes(f, b, d, end >= 0, maxT);
                const int saved = stack.n;
                stack.after = i + 1;
                if (!partitionShadow(m, cut, stack, model.mixedTrace)) {
                    stack.n = saved;
                    stack.failed = false;
                    continue;
                }
                break;
            }
            if (i == count) emit(m);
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
        m.fullFace(f, model->rims);
        MeshSend<false> src{direct, i, {l.d, 0., incident(l)}, 0.};
        src.visible(*model, m, face, -1, -l.d, false);
    }
};
// At an interface the outside branch is both a possible escape and a
// possible source of another illumination. Their masks do not overlap.
template <bool Lossy> struct MeshInterface {
    const Shape* model;
    const Mode* front;
    double* cutoff;
    Split* splitOut;
    bool direct, last;
    double tau, minFlux, aperture;
    Append exits;
    const Line* incoming = nullptr;
    Line* outgoing = nullptr;
    double minKH = 0.;
    EHD void operator()(int i) const {
        const Mode& m = front[i];
        const int from = m.panel % model->count;
        const Face& f = model->panels[from];
        auto& dst = splitOut[i];
        dst.part[0].ice = dst.part[1].ice = -1;
        Branch b[2];
        int n = splitMesh(model->panels, model->count, from, m.wave.d, model->n, b, model->bullet,
                          model->mixedTrace);
        if constexpr (Lossy) absorbingFresnel(f, m.wave.d, model->n, model->kappa, b, n);
        if (n == 1) add(&exits.stats->tir);
        if (!last) dst.bounds = Bounds::of(f, m.support);
        const double area = m.support.area() * f.jacobian();
        for (int j = 0; j < n; j++) {
            const auto& ray = b[j];
            if (direct) raiseCutoff(cutoff + m.panel / model->count, tau * ray.F.sq());
            Wave w{ray.d, m.wave.delay + ray.optical, ray.F * m.wave.value};
            double power = w.value.sq();
            const double c = dot(w.d, f.n);
            if constexpr (Lossy) power *= maxTransmission(incoming[i], m.support, minKH);
            if (!power) continue;
            if (!ray.ice) {
                double threshold = aperture / f.jacobian();
                MeshSend<Lossy> send{exits, m.panel, w, threshold * threshold / (power * (1. + c * c))};
                if constexpr (Lossy) {
                    send.target = outgoing;
                    send.loss = incoming[i];
                }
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
// An assembly is much sparser than the all-face product. First reject
// unreachable destinations without constructing a polygon. One target
// is either in the same solid or in another one, never both. The two
// queues therefore share storage and grow from opposite ends.
struct SelectTransfers {
    const Shape* model;
    const Mode* front;
    const Split* split;
    int fan, capacity;
    int* counts;
    int* tasks;
    EHD void operator()(int task) const {
        int i = task / fan, slot = task - i * fan;
        const auto& m = front[i];
        const int from = m.panel % model->count;
        const int* ids = model->neighbors + from * model->pitch;
        if (slot >= ids[1]) return;
        int ice = slot >= ids[0];
        const auto& event = split[i];
        int j = event.part[0].ice == ice ? 0 : 1;
        const auto& ray = event.part[j];
        if (ray.ice != ice) return;
        int to = ids[slot + 2];
        if (!intersects(model->panels[to], ray.wave.d, ice, event.bounds)) return;
        int key = i * model->count + to;
        int k = add(counts + ice);
        tasks[ice ? k : capacity - 1 - k] = j ? ~key : key;
    }
};
template <bool Ice, bool Lossy> struct TransferFaces {
    const Shape* model;
    const Mode* front;
    const Split* split;
    int stride, capacity;
    const int* counts;
    const int* tasks;
    Append next;
    const Line* incoming = nullptr;
    Line* outgoing = nullptr;
    EHD void operator()(int work) const {
        int n = counts[int(Ice)];
        for (unsigned batch = unsigned(work); batch < unsigned(n); batch += unsigned(stride)) {
            int key = tasks[Ice ? batch : capacity - 1 - batch];
            int q = key >= 0 ? key : ~key;
            int i = q / model->count, to = q - i * model->count;
            const auto& ray = split[i].part[int(key < 0)];
            const Mode& m = front[i];
            int from = m.panel % model->count;
            auto& g = model->panels[to];
            auto d = ray.wave.d;
            Mask target;
            target.copy_active(m.support);
            meshPush(model->bullet, model->count, from, to, model->panels, d, dot(g.n, d), target,
                     model->rims);
            if (target.n > Mask::limit) {
                add(&next.stats->overflow);
                continue;
            }
            if (target.area() <= 1.e-17) continue;
            MeshSend<Lossy> send{next, m.panel - from + to, ray.wave, 0.};
            if constexpr (Lossy) {
                send.target = outgoing;
                send.loss = carryLoss(incoming[i], model->panels[from], g, d, ray.ice ? model->kappa : 0.);
            }
            if constexpr (Ice)
                send.emit(target);
            else
                send.visible(*model, target, to, from, -d, false);
        }
    }
};
template <bool Lossy> struct MaskedNext {
    const Shape* model;
    int fan;
    const Mode* front;
    const Split* split;
    Append next;
    const Line* incoming = nullptr;
    Line* outgoing = nullptr;
    EHD void operator()(int task) const {
        int i = task / fan, to = task % fan;
        const Mode& m = front[i];
        const int from = m.panel % model->count;
        if (model->neighbors) {
            const int* ids = model->neighbors + model->pitch * from;
            if (to >= ids[1]) return;
            to = ids[to + 2];
        }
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
            meshPush(model->bullet, model->count, from, to, model->panels, d, dot(g.n, d), target,
                     model->rims);
            if (target.n > Mask::limit) {
                add(&next.stats->overflow);
                continue;
            }
            if (target.area() <= 1.e-17) continue;
            MeshSend<Lossy> send{next, m.panel - from + to, ray.wave, 0.};
            if constexpr (Lossy) {
                send.target = outgoing;
                send.loss = carryLoss(incoming[i], model->panels[from], g, d, ray.ice ? model->kappa : 0.);
            }
            send.visible(*model, target, to, from, -d, ray.ice);
        }
    }
};
// A negative return requests the exact CPU fallback. Neither an overflow
// nor a truncated queue is allowed to contribute any partial sum.
template <bool Lossy = false>
inline int occluded(Device& d, const Shape* s, const Light* lights, int batch, int count, int depth,
                    double tau, Buffer<Mode>& rows, Transport& stats, double flux, double aperture,
                    int fan = 0, Buffer<Line>* optical = nullptr, double minKH = 0.) {
    if (batch < 1 || count < 1 || batch > INT_MAX / std::max(count, 64) || fan < 0 || fan > count)
        throw std::runtime_error("invalid mesh frontier size, reduce --batch");
    if (!fan) fan = count;
    int initial = 64 * batch, reserve = 0;
    if (fan < count) {
        size_t freeBytes = d.budget > d.reserved ? d.budget - d.reserved : 0;
        size_t expected = size_t(batch) * count * (flux > 0. ? 6 : 12);
        size_t slots = std::min({expected, freeBytes / (10 * sizeof(Mode)), size_t(INT_MAX)});
        initial = std::max(initial, int(slots));
        reserve = int(slots);
    }
    Buffer<int> tasks(d), counts(d, fan < count ? 2 : 0);
    Buffer<Mode> left(d, initial), right(d, initial);
    Buffer<Mode>* front = &left;
    Buffer<Mode>* next = &right;
    Buffer<Line> a(d), b(d);
    Buffer<Line>* inLoss = &a;
    Buffer<Line>* outLoss = &b;
    Buffer<double> threshold(d, batch);
    threshold.clear();
    Buffer<PrismStats> progress(d, 1);
    Buffer<Split> branches(d, reserve);
    int capacity = std::max(reserve, batch * std::max(32, count));
    if (reserve && rows.size < capacity) {
        rows.resize(capacity);
        rows.clear();
    } else
        rows.grow(capacity, 0);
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
    if constexpr (Lossy) {
        optical->grow(rows.size, 0);
        optical->clear();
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
            const Line* in = nullptr;
            Line* out = nullptr;
            Line* emitted = nullptr;
            if constexpr (Lossy) {
                optical->grow(rows.size, available);
                outLoss->grow(next->size, 0);
                in = k ? inLoss->p : optical->p;
                out = outLoss->p;
                emitted = optical->p + available;
            }
            d.run(n, MeshInterface<Lossy>{s,
                                          input,
                                          threshold.p,
                                          branches.p,
                                          k == 0,
                                          k == depth,
                                          tau,
                                          flux,
                                          aperture,
                                          {rows.p + available, &progress.p->visible, rows.size - available},
                                          in,
                                          emitted,
                                          minKH});
            if (k < depth && fan < count &&
                (size_t(n) * fan <= size_t(tasks.size) ||
                 size_t(n) * fan * sizeof(int) * 2 < d.budget - d.reserved)) {
                // The filter writes a fresh pair of lists. Its unused
                // middle and the previous list are never read.
                if (tasks.size < n * fan) tasks.resize(size_t(n) * fan);
                counts.clear();
                d.run(n * fan, SelectTransfers{s, input, branches.p, fan, n * fan, counts.p, tasks.p});
                Append dst{next->p, &progress.p->footprint, next->size};
                int stride = n * std::min(fan, 3);
                d.run(stride, TransferFaces<true, Lossy>{s, input, branches.p, stride, n * fan, counts.p,
                                                         tasks.p, dst, in, out});
                d.run(n, TransferFaces<false, Lossy>{s, input, branches.p, n, n * fan, counts.p, tasks.p, dst,
                                                     in, out});
            } else if (k < depth)
                d.run(n * fan,
                      MaskedNext<Lossy>{
                          s, fan, input, branches.p, {next->p, &progress.p->footprint, next->size}, in, out});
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
        stats.groups.close(k, available);
        std::swap(front, next);
        if constexpr (Lossy) std::swap(inLoss, outLoss);
        n = r.footprint.regions;
    }
    return available;
}
} // namespace eik
