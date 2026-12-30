#pragma once
#include "far_field.cuh"
#include "azimuth.hpp"
#include "mirror.hpp"

namespace eik {
struct Rotation {
    double c, s, weight;
    int replica;
};
struct View {
    double ct, st;
    int index;
    MirrorControl cv{};
    static View at(double theta, int index) {
        double t = theta * pi / 180.;
        return {cos(t), sin(t), index};
    }
};
#ifdef __CUDACC__
struct BuildDistribution {
    const View* views;
    const Rotation* rot;
    const Light* lights;
    int nt;
    AzimuthProposal prop;
    AzimuthProposal::Distribution* distribution;
    EHD void operator()(int i) const {
        int u = i / nt;
        const View& v = views[i % nt];
        const Rotation& a = rot[u];
        double start = .5 + atan2(a.s, a.c) / (2. * pi);
        distribution[i].setup(prop, lights[u], v.ct, v.st, start >= 1. ? 0. : start);
    }
};
struct Detectors {
    const View* views;
    const Rotation* rotations;
    const Light* lights;
    const double2* phi;
    int width, nphi;
    Detector* det;
    AzimuthProposal proposal;
    double* wt;
    const AzimuthProposal::Distribution* distributions;
    int first, total;
    bool fast;
    EHD void operator()(int i) const {
        int face = i / width, j = (i % width) / nphi, p = i % nphi;
        auto& a = rotations[face];
        auto& l = lights[face];
        auto& b = views[j];
        double c = phi[p].x * a.c - phi[p].y * a.s;
        double s = phi[p].y * a.c + phi[p].x * a.s;
        if (distributions) {
            auto& g = distributions[i / nphi];
            wt[i] = g.draw(g.offset + double(first + p) / total, c, s, fast);
        } else if (wt)
            wt[i] = proposal(l, b.ct, b.st, c, s);
        Vec u = l.axes.p * c + l.axes.s * s, v = l.axes.s * c - l.axes.p * s;
        det[i] = {l.d * b.ct + u * b.st, {u * b.ct - l.d * b.st, v}, c, s};
    }
};
// Finish the coherent sum for a single detector BEFORE forming intensities.
// A warp integrates one (incident direction, scattering angle) over phi.
// Reflection symmetry removes the two off-diagonal 2x2 blocks exactly.
//
// The packed kernel supplies two complex columns in single precision.
// Rotate and form their outer product in that precision. All reductions
// across detectors, weights and control variates remain in double.
__device__ __forceinline__ float2 cohere(float2 a, float2 b) {
    return make_float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}
__device__ __forceinline__ float2 combine(float2 a, float2 b, float c, float s) {
    return make_float2(a.x * c + b.x * s, a.y * c + b.y * s);
}
template <bool mirror> __device__ __forceinline__ Mueller stokes32(Jones value, float cs, float sn) {
    float2 A = make_float2(value.a.r, value.a.i), B = make_float2(value.b.r, value.b.i);
    float2 C = make_float2(value.c.r, value.c.i), D = make_float2(value.d.r, value.d.i);
    float2 a = combine(A, B, cs, sn), b = combine(B, A, cs, -sn);
    float2 c = combine(C, D, cs, sn), d = combine(D, C, cs, -sn);
    float p = cohere(a, a).x, q = cohere(b, b).x, r = cohere(c, c).x, s = cohere(d, d).x;
    float2 u = cohere(a, d), v = cohere(b, c);
    Mueller m{{.5f * ((p + q) + (r + s)), .5f * ((p - q) + (r - s)), 0, 0, .5f * ((p + q) - (r + s)),
               .5f * ((p - q) - (r - s)), 0, 0, 0, 0, u.x + v.x, u.y - v.y, 0, 0, -u.y - v.y, u.x - v.x}};
    if constexpr (!mirror) {
        float2 x = cohere(a, b), y = cohere(c, d), z = cohere(a, c), w = cohere(b, d);
        m.m[2] = -x.x - y.x;
        m.m[3] = -x.y - y.y;
        m.m[6] = -x.x + y.x;
        m.m[7] = -x.y + y.y;
        m.m[8] = -z.x - w.x;
        m.m[9] = -z.x + w.x;
        m.m[12] = z.y + w.y;
        m.m[13] = z.y - w.y;
    }
    return m;
}
template <bool mirror> struct ReduceMueller {
    bool mixed;
    const Jones* j;
    const View* views;
    const Rotation* rotations;
    const Detector* det;
    Mueller* mu;
    int nphi, nt, nout;
    const Light* lights;
    double scale;
    const double* wt;
    EHD void operator()(int idx) const {
#ifdef __CUDA_ARCH__
        int group = idx >> 5, lane = idx & 31;
        int a = group / nt;
        const View& r = views[group % nt];
        constexpr int col[16] = {0, 1, 4, 5, 10, 11, 14, 15, 2, 3, 6, 7, 8, 9, 12, 13};
        constexpr int terms = mirror ? 8 : 16;
        double v[terms] = {};
        for (int l = lane; l < nphi; l += 32) {
            int k = group * nphi + l;
            double c = det[k].cp, s = det[k].sp;
            Mueller m = mixed ? stokes32<mirror>(j[k], c, s)
                              : Mueller::from(j[k] * Jones{{c, 0}, {-s, 0}, {s, 0}, {c, 0}});
            if (r.cv.gain > 0.) r.cv.correct(m, -r.cv.spike(lights[a].d, det[k].d));
#pragma unroll
            for (int h = 0; h < terms; ++h) v[h] += m.m[col[h]] * (wt ? wt[k] : 1.);
        }
#pragma unroll
        for (int di = 16; di; di /= 2) {
#pragma unroll
            for (int h = 0; h < terms; h++) v[h] += __shfl_down_sync(0xffffffffu, v[h], di);
        }
        if (lane == 0) {
            auto dst = mu[rotations[a].replica * nout + r.index].m;
            double w = scale * rotations[a].weight;
            if (r.cv.gain > 0.) {
                // Add the exact integral once, without the proposal weights.
                Mueller plus{};
                r.cv.correct(plus, r.cv.mean * double(nphi) / rotations[a].weight);
                for (int h = 0; h < terms; h++) v[h] += plus.m[col[h]];
            }
#pragma unroll
            for (int h = 0; h < terms; ++h) atomicAdd(dst + col[h], v[h] * w);
        }
#else
        (void)idx;
#endif
    }
};
struct DeviceAverage {
    Device& d;
    Buffer<double2> azimuth;
    DeviceAverage(Device& dev, int nphi) : d(dev), azimuth(dev, nphi) {
        std::vector<double2> a(nphi);
        for (int p = 0; p < nphi; ++p) a[p] = {cos(2 * pi * p / nphi), sin(2 * pi * p / nphi)};
        azimuth.set(a.data());
    }
    void integrate(FarField& far, const Light* sun, const std::vector<Rotation>& rot,
                   const std::vector<View>& views, int nout, double kH, double units, bool mixed,
                   Mueller* out, AzimuthProposal prop = {}, bool mirror = true) const {
        const int count = int(rot.size()), nphi = azimuth.size;
        Buffer<Rotation> poses(d, count);
        poses.set(rot.data());
        Buffer<View> angles(d, views.size());
        angles.set(views.data());
        // Bound both the scratch space and the number of tile jobs.
        const int maxwidth = std::min((1 << 20) / count, (INT_MAX / far.tiles.size / 32) * 32);
        if (!maxwidth) throw std::runtime_error("too many detector tiles, reduce --batch");
        const int chunk = std::min(nphi, maxwidth);
        int span = std::min(maxwidth / chunk, int(views.size()));
        far.det.resize(count * span * chunk);
        Buffer<double> weights(d, prop.kH ? count * span * chunk : 0);
        far.result.resize(count * span * chunk);
        Buffer<AzimuthProposal::Distribution> distributions(d, prop.kH && chunk >= 16 ? count * span : 0);
        const double scale = kH * kH / (4. * pi) * units;
        for (int offset = 0; offset < (int)views.size(); offset += span) {
            const int nt = std::min(span, int(views.size()) - offset);
            const View* v = angles.p + offset;
            for (int p = 0; p < nphi; p += chunk) {
                int np = std::min(chunk, nphi - p);
                int w = nt * np;
                if (distributions.p && p == 0)
                    d.run(nt * count, BuildDistribution{v, poses.p, sun, nt, prop, distributions.p});
                d.run(count * w, Detectors{v, poses.p, sun, azimuth.p + p, w, np, far.det.p, prop, weights.p,
                                           distributions.p, p, nphi, mixed});
                far.launch(w, kH, mixed);
                if (mirror)
                    d.run(count * nt * 32,
                          ReduceMueller<true>{mixed, far.result.p, v, poses.p, far.det.p, out, np, nt, nout,
                                              sun, scale * scale / nphi, weights.p});
                else
                    d.run(count * nt * 32,
                          ReduceMueller<false>{mixed, far.result.p, v, poses.p, far.det.p, out, np, nt, nout,
                                               sun, scale * scale / nphi, weights.p});
            }
        }
        d.sync();
    }
};
#endif
} // namespace eik
