#pragma once
#include "device.hpp"
#include "billiard.hpp"

namespace eik {
EHD int add(int* x, int v = 1) {
#ifdef __CUDA_ARCH__
    return atomicAdd(x, v);
#else
    int t = *x;
    *x += v;
    return t;
#endif
}
// The relative Jones cutoff used by MBS-fast is scaled by the
// largest squared Frobenius norm after the *first* illuminated
// interface, including both reflected and transmitted waves.
struct Calibrate {
    const Shape* model;
    const Light* lights;
    double* cutoff;
    double relative;
    EHD void operator()(int i) const {
        auto& s = *model;
        auto& wave = lights[i];
        double best = 0.;
        for (int j = 0; j < faces; ++j) {
            Mask mask;
            sunlight(s, j, wave.d, mask);
            if (mask.area() <= 1.e-17) continue;
            Branch b[2];
            int n = split(s.f[j], wave.d, s.n, b);
            for (int k = 0; k < n; ++k) best = fmax(best, b[k].F.sq());
        }
        cutoff[i] = relative * best;
    }
};
struct Bounds {
    Vec center;
    double radius;
    EHD static Bounds of(const Face& f, const Mask& m) {
        double x0 = 1., y0 = 1., x1 = 0., y1 = 0.;
        for (int i = 0; i < m.n; ++i) {
            auto v = m.v[i];
            x0 = fmin(x0, v.x);
            x1 = fmax(x1, v.x);
            y0 = fmin(y0, v.y);
            y1 = fmax(y1, v.y);
        }
        Vec a = f.u * (.5 * (x1 - x0)), b = f.v * (.5 * (y1 - y0));
        return {f.point(.5 * (x0 + x1), .5 * (y0 + y1)), sqrt(fmax(norm2(a + b), norm2(a - b))) + 1.e-10};
    }
};
EHD bool intersects(const Face& g, Vec d, bool ice, const Bounds& b) {
    double den = dot(g.n, d);
    if ((ice ? den : -den) <= 1.e-12) return false;
    Vec a = b.center - g.a;
    double height = dot(a, g.n);
    if ((ice ? height : -height) > b.radius) return false;
    const Vec u = g.dualU - g.n * (dot(g.dualU, d) / den);
    const double x = dot(u, a), dx = fmax(-x, x - 1.);
    const double rr = b.radius * b.radius;
    if (dx > 0. && dx * dx > norm2(u) * rr) return false;
    const Vec v = g.dualV - g.n * (dot(g.dualV, d) / den);
    const double y = dot(v, a), dy = fmax(-y, y - 1.);
    if (dy > 0. && dy * dy > norm2(v) * rr) return false;
    double ds = x + y - 1.;
    return !g.tri || ds <= 0. || ds * ds <= norm2(u + v) * rr;
}

// A row is an incoming carrier restricted to a continuous facet patch.
// The carrier phase is exp(ikH (delay + m d.x)). Each lifted row has
// one parent. Forward substitution can therefore be fused into assembly.
struct Wave {
    Vec d;
    double delay;
    Jones value;
};
struct Mode {
    Wave wave;
    Mask support;
    int panel; // orientation * faces + facet
    EHD void set(int p, const Wave& w, const Mask& m) {
        panel = p;
        wave = w;
        support.copy_active(m);
    }
};
struct Progress {
    int regions, candidates, overflow, tir;
};
struct Append {
    Mode* rows;
    Progress* stats;
    int cap;
    EHD void put(int panel, const Wave& wave, const Mask& m) const {
        if (m.n > Mask::limit) {
            add(&stats->overflow);
            return;
        }
        if (!m.good()) return;
        int idx = add(&stats->regions);
        if (idx < cap) rows[idx].set(panel, wave, m);
    }
};
struct Start {
    const Shape* model;
    const Light* lights;
    Append dst;
    EHD void operator()(int i) const {
        auto& l = lights[i / faces];
        Mask m;
        sunlight(*model, i % faces, l.d, m);
        if (m.n > Mask::limit || m.area() > 1.e-17) dst.put(i, {l.d, 0., incident(l)}, m);
    }
};
struct Emitter {
    Wave wave;
    int ice;
};
struct Split {
    Emitter part[2];
    Bounds ball;
};
struct Prepare {
    const Shape* model;
    const Mode* front;
    const double* cutoff;
    Split* splitOut;
    Progress* stats;
    bool direct;
    EHD void operator()(int i) const {
        const auto& u = front[i];
        int panel = u.panel % faces;
        const Face& f = model->f[panel];
        Branch b[2];
        int n = split(f, u.wave.d, model->n, b);
        if (n == 1) add(&stats->tir);
        auto& dst = splitOut[i];
        dst.ball = Bounds::of(f, u.support);
        for (int k = 0; k < 2; ++k) {
            Emitter& e = dst.part[k];
            e.ice = -1;
            // An exterior wave leaving a vertical side cannot re-enter.
            if (k >= n || (!b[k].ice && panel / 6 == 1)) continue;
            Jones A = b[k].F * u.wave.value;
            double power = A.sq();
            if (power == 0. || (!direct && power < cutoff[u.panel / faces])) continue;
            e.ice = b[k].ice;
            e.wave = {b[k].d, u.wave.delay + b[k].optical, A};
        }
    }
};
// Reject only geometrically impossible transfers before polygon clipping.
struct Filter {
    const Shape* model;
    const Mode* front;
    const Split* flux;
    Progress* stats;
    int* entries;
    EHD void operator()(int task) const {
        const int q = task / faces, j = task % faces;
        const auto& part = flux[q / 2];
        const auto& e = part.part[q % 2];
        if (e.ice < 0) return;
        int i = front[q / 2].panel % faces;
        if (i == j) return;
        int a = i / 6, b = j / 6;
        if (e.ice ? (a == b && a != 1) : (a == 1 || a != b)) return;
        if (intersects(model->f[j], e.wave.d, e.ice, part.ball)) entries[add(&stats->candidates)] = task;
    }
};
struct Store {
    Append dst;
    const Wave& wave;
    int panel;
    EHD void operator()(const Mask& m) const { dst.put(panel, wave, m); }
};
struct Transfer {
    const Shape* model;
    const Mode* front;
    const Split* flux;
    const int* entries;
    Append dst;
    EHD void operator()(int task) const {
        if (task >= dst.stats->candidates) return;
        task = entries[task];
        int q = task / faces, j = task % faces;
        const auto& e = flux[q / 2].part[q % 2];
        const auto& u = front[q / 2];
        int i = u.panel % faces;
        Store emit{dst, e.wave, u.panel - i + j};
        visible(*model, u.support, i, j, e.wave.d, bool(e.ice), emit);
    }
};

constexpr int team = 128, tailLimit = 96, tailSteps = 64;
struct Step {
    const Shape* shape;
    const double* cut;
    Split* split;
    int* entries;
    Mode* data;
    int size;
};
struct Run {
    int count, end, steps, tir, overflow;
};
// The sparse suffix of a batch fits into one CUDA block. Commit only
// completed levels, returning to the host if the output needs to grow.
struct Tail {
    Step op;
    int offset, count, limit;
    Run* result;
    EHD void operator()(int lane) const {
#ifdef __CUDA_ARCH__
        __shared__ Progress stats;
        Run r{count, offset + count, 0, 0, 0};
        while (r.count && r.steps < limit && r.count <= tailLimit) {
            if (lane == 0) stats = {};
            __syncthreads();
            const Mode* front = op.data + r.end - r.count;
            Prepare prep{op.shape, front, op.cut, op.split, &stats, false};
            if (lane < r.count) prep(lane);
            __syncthreads();
            Filter filter{op.shape, front, op.split, &stats, op.entries};
            for (int i = lane; i < 2 * r.count * faces; i += team) filter(i);
            __syncthreads();
            Transfer send{op.shape, front, op.split, op.entries, {op.data + r.end, &stats, op.size - r.end}};
            for (int i = lane; i < stats.candidates; i += team) send(i);
            __syncthreads();
            Progress p = stats;
            __syncthreads();
            if (p.overflow || p.regions > op.size - r.end) {
                r.overflow = p.overflow;
                break;
            }
            r.count = p.regions;
            r.end += r.count;
            ++r.steps;
            r.tir += p.tir;
        }
        if (lane == 0) *result = r;
#else
        (void)lane;
#endif
    }
};
// Certify long sequences of uncut total reflections in parallel.
// Noncommutative prefix products preserve the order of Jones blocks.
struct Chain {
    Step op;
    int offset, count, limit;
    Run* result;
    EHD void operator()(int lane) const {
#ifdef __CUDA_ARCH__
        __shared__ int stop;
        __shared__ Jones prefix[team];
        __shared__ double delays[team];
        if (lane == 0) stop = limit;
        __syncthreads();
        int slot = lane % count, h = lane / count;
        const Mode& base = op.data[offset + slot];
        Billiard b;
        Mask patch;
        Branch wave;
        const auto& s = *op.shape;
        int face = base.panel % faces;
        bool valid = h < limit && base.wave.value.sq() > op.cut[base.panel / faces] * (1. + 1.e-9) &&
                     b.init(s, face, base.wave.d) && b.segment(s, base.support, h, patch, wave);
        if (h < limit && !valid) atomicMin(&stop, h);
        __syncthreads();
        if (lane == 0) *result = {count, offset + (stop + 1) * count, stop, stop * count, 0};
        if (!stop) return;
        if (h < stop) {
            prefix[lane] = wave.F;
            delays[lane] = wave.optical;
        }
        __syncthreads();
        for (int jump = 1; jump < stop; jump *= 2) {
            Jones z;
            double path = 0.;
            if (h >= jump && h < stop) {
                z = prefix[lane] * prefix[lane - jump * count];
                path = delays[lane] + delays[lane - jump * count];
            }
            __syncthreads();
            if (h >= jump && h < stop) {
                prefix[lane] = z;
                delays[lane] = path;
            }
            __syncthreads();
        }
        if (h >= stop) return;
        patch.n = base.support.n;
        for (int i = 0; i < patch.n; ++i) patch.v[i] = b.at(base.support.v[i], h + 1);
        op.data[offset + count + lane].set(
            base.panel - face + b.side(h + 1),
            {wave.d, base.wave.delay + delays[lane], prefix[lane] * base.wave.value}, patch);
#else
        (void)lane;
#endif
    }
};
struct Transport {
    long long modes = 0, tir = 0, remaining = 0;
    int depth = 0, resident = 0, parallel = 0, lastDirect = 0;
};
inline void check_front(int count, int overflow) {
    if (overflow) throw std::runtime_error("facet patch exceeds vertex capacity");
    if (count < 0) throw std::runtime_error("facet count overflow");
}

inline int propagate(Device& d, const Shape* s, const Light* lights, int batch, int depth, double cutoff,
                     bool compact, Buffer<Mode>& rows, Transport& t) {
    Buffer<double> threshold(d, batch);
    d.run(batch, Calibrate{s, lights, threshold.p, cutoff});
    Buffer<Progress> progress(d, 1);
    Buffer<Run> run(d, 1);
    Buffer<Split> flux(d, tailLimit);
    Buffer<int> pairs(d, 2 * faces * tailLimit);
    int offset = 0, level = 0;
    rows.grow(batch * 1024, 0);
    progress.clear();
    d.run(batch * faces, Start{s, lights, {rows.p, progress.p, rows.size}});
    Progress p = progress.one();
    int n = p.regions;
    t.lastDirect = n;
    check_front(n, p.overflow);
    if (!n || n > rows.size) throw std::runtime_error("invalid direct illumination");
    while (n && level < depth) {
        if (n > INT_MAX / (2 * faces * 26)) throw std::runtime_error("front too large, reduce --batch");
        const int end = offset + n;
        if (!d.cpu && compact && level >= 2 && n <= tailLimit && depth - level >= 4) {
            Step op{s, threshold.p, flux.p, pairs.p, rows.p, rows.size};
            int span = std::min({(rows.size - end) / n, team / n, depth - level});
            Run r{};
            if (n <= 4 && span >= 4) {
                d.run(team, Chain{op, offset, n, span, run.p});
                r = run.one();
                t.parallel += r.steps;
            }
            if (!r.steps) {
                d.run(team, Tail{op, offset, n, std::min(tailSteps, depth - level), run.p});
                r = run.one();
                check_front(r.count, r.overflow);
                t.resident += r.steps;
            }
            if (r.steps) {
                n = r.count;
                offset = r.end - n;
                level += r.steps;
                t.tir += r.tir;
                continue;
            }
        }
        if (n > flux.size) {
            flux.resize(2 * n);
            pairs.resize(4 * faces * n);
        }
        progress.clear();
        d.run(n, Prepare{s, rows.p + offset, threshold.p, flux.p, progress.p, level == 0});
        d.run(2 * n * faces, Filter{s, rows.p + offset, flux.p, progress.p, pairs.p});
        for (;;) {
            d.run(2 * n * faces,
                  Transfer{s, rows.p + offset, flux.p, pairs.p, {rows.p + end, progress.p, rows.size - end}});
            p = progress.one();
            check_front(p.regions, p.overflow);
            if (p.regions <= rows.size - end) break;
            if (p.regions > INT_MAX - end) throw std::runtime_error("too many masks, reduce --batch");
            rows.grow(end + p.regions, end);
            p.regions = 0;
            progress.set(&p);
        }
        t.tir += p.tir;
        offset = end;
        n = p.regions;
        ++level;
    }
    t.modes += offset + n;
    t.depth = std::max(t.depth, level - int(!n));
    t.remaining += n;
    return offset + n;
}
} // namespace eik
