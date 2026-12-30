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
struct Detectors {
    const View* views;
    const Rotation* rotations;
    const Light* lights;
    const double2* phi;
    int width, nphi;
    Detector* det;
    AzimuthProposal proposal;
    double* wt;
    EHD void operator()(int i) const {
        int face = i / width, j = (i % width) / nphi, p = i % nphi;
        auto& a = rotations[face];
        auto& l = lights[face];
        auto& b = views[j];
        double c = phi[p].x * a.c - phi[p].y * a.s;
        double s = phi[p].y * a.c + phi[p].x * a.s;
        if (wt) wt[i] = proposal(l, b.ct, b.st, c, s);
        Vec u = l.axes.p * c + l.axes.s * s, v = l.axes.s * c - l.axes.p * s;
        det[i] = {l.d * b.ct + u * b.st, {u * b.ct - l.d * b.st, v}, c, s};
    }
};
// Finish the coherent sum for a single detector BEFORE forming intensities.
// A warp integrates one (incident direction, scattering angle) over phi.
// Reflection symmetry removes the two off-diagonal 2x2 blocks exactly.
template <bool mirror> struct ReduceMueller {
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
            Mueller m = Mueller::from(j[k] * Jones{{c, 0}, {-s, 0}, {s, 0}, {c, 0}});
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
        const double scale = kH * kH / (4. * pi) * units;
        for (int offset = 0; offset < (int)views.size(); offset += span) {
            const int nt = std::min(span, int(views.size()) - offset);
            const View* v = angles.p + offset;
            for (int p = 0; p < nphi; p += chunk) {
                int np = std::min(chunk, nphi - p);
                int w = nt * np;
                d.run(count * w,
                      Detectors{v, poses.p, sun, azimuth.p + p, w, np, far.det.p, prop, weights.p});
                far.launch(w, kH, mixed);
                if (mirror)
                    d.run(count * nt * 32,
                          ReduceMueller<true>{far.result.p, v, poses.p, far.det.p, out, np, nt, nout, sun,
                                              scale * scale / nphi, weights.p});
                else
                    d.run(count * nt * 32,
                          ReduceMueller<false>{far.result.p, v, poses.p, far.det.p, out, np, nt, nout, sun,
                                               scale * scale / nphi, weights.p});
            }
        }
        d.sync();
    }
};
#endif
} // namespace eik
