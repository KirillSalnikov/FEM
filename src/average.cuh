#pragma once
#include "far_field.cuh"
#include "azimuth.hpp"
#include "beams.hpp"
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
struct BuildBeams {
    const Packed* p;
    const int* offsets;
    const View* views;
    const Rotation* rot;
    const Light* lights;
    int nt;
    BeamLobes* lobes;
    EHD void operator()(int i) const {
#ifdef __CUDA_ARCH__
        int u = i / nt;
        const auto& v = views[i % nt];
        const auto& l = lights[u];
        auto& dst = lobes[i];
        dst.count = 0;
        dst.offset = .5 + atan2(rot[u].s, rot[u].c) / (2. * pi);
        if (v.st < 1.e-6) return;
        using Lobe = BeamLobes::Lobe;
        // Rays with identical centers can have different amplitudes and
        // widths. A strict order makes selection independent of GPU atomics.
        auto less = [](const Lobe& a, const Lobe& b) {
            if (a.w != b.w) return a.w < b.w;
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            return a.a < b.a;
        };
        float weakest = 0.f;
        int worst = 0;
        BeamLobes::Lobe row[BeamLobes::limit];
        int n = 0;
        for (int j = offsets[u]; j < offsets[u + 1]; ++j) {
            const auto& b = p[j];
            if (b.j[2].w < 3.e-6f) continue;
            const auto d = b.d;
            float x = l.axes.p.x * d.x + l.axes.p.y * d.y + l.axes.p.z * d.z;
            float y = l.axes.s.x * d.x + l.axes.s.y * d.y + l.axes.s.z * d.z;
            float ct = l.d.x * d.x + l.d.y * d.y + l.d.z * d.z;
            float st = sqrtf(x * x + y * y);
            if (st < 1.e-5f) continue;
            float h = v.st - st, z = v.ct - ct;
            float R = 0.18f * b.j[2].x;
            float t = 1.f + R * (h * h + z * z);
            float a = sqrtf(t / (t + 4.f * R * st * float(v.st)));
            if (!(a > 1.e-14f && a <= .42f)) continue;
            float val = b.j[2].w * a * rsqrtf(t) / t;
            if (val < weakest || !(val > 0.f && isfinite(val))) continue;
            BeamLobes::Lobe lobe{x / st, y / st, a, val};
            if (n == BeamLobes::limit && !less(row[worst], lobe)) continue;
            int pos = n < BeamLobes::limit ? n++ : worst;
            row[pos] = lobe;
            if (n == BeamLobes::limit) {
                weakest = row[0].w;
                worst = 0;
                for (int k = 1; k < n; ++k)
                    if (less(row[k], row[worst])) {
                        weakest = row[k].w;
                        worst = k;
                    }
            }
        }
        for (int j = 1; j < n; ++j) {
            auto a = row[j];
            int k = j;
            while (k > 0 && less(a, row[k - 1])) {
                row[k] = row[k - 1];
                --k;
            }
            row[k] = a;
        }
        float top = 0.f;
        for (int j = 0; j < n; ++j) top = fmaxf(top, row[j].w);
        if (top <= 0) return;
        float sum = 1.e-12f / top;
        for (int j = 0; j < n; ++j) {
            float y = row[j].w / top;
            row[j].w = y < .0004f ? 0 : powf(y, 0.7f);
            sum += row[j].w;
        }
        float mass = 0.7f / sum;
        for (int j = 0; j < n; ++j) {
            auto a = row[j];
            a.w *= mass;
            if (a.w >= .003f) dst.peak[dst.count++] = a;
        }
#endif
    }
};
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
// The block size is 128. All lanes of a warp own the same incident
// direction and polar angle, including in the last partial block.
template <bool mirror>
__device__ __forceinline__ void finishWarp(double* v, int lane, const Rotation& rot, const View& r,
                                           Mueller* mu, int nout, int samples, double scale) {
    constexpr int col[16] = {0, 1, 4, 5, 10, 11, 14, 15, 2, 3, 6, 7, 8, 9, 12, 13};
    constexpr int terms = mirror ? 8 : 16;
#pragma unroll
    for (int di = 16; di; di /= 2) {
#pragma unroll
        for (int h = 0; h < terms; h++) v[h] += __shfl_down_sync(0xffffffffu, v[h], di);
    }
    if (lane == 0) {
        auto dst = mu[rot.replica * nout + r.index].m;
        double w = scale * rot.weight;
        if (r.cv.gain > 0.) {
            // Add the exact integral once, without the proposal weights.
            Mueller plus{};
            r.cv.restore(plus, double(samples) / rot.weight);
            for (int h = 0; h < terms; h++) v[h] += plus.m[col[h]];
        }
#pragma unroll
        for (int h = 0; h < terms; ++h) atomicAdd(dst + col[h], v[h] * w);
    }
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
            if (r.cv.gain > 0.) r.cv.remove(m, lights[a].d, det[k].d);
#pragma unroll
            for (int h = 0; h < terms; ++h) v[h] += m.m[col[h]] * (wt ? wt[k] : 1.);
        }
        finishWarp<mirror>(v, lane, rotations[a], r, mu, nout, nphi, scale);
#else
        (void)idx;
#endif
    }
};

// One lane computes and immediately consumes one scattered field. This
// path never allocates per-detector buffers for directions or Jones data.
// As in FarField, sum at most 64 patches per FP32 partial field and
// combine those partial fields in FP64 before forming the intensity.
// angular = 0 uniform, 1 prism invariants, 2 observed escaping beams.
template <bool mirror, int angular> struct ApertureAverage {
    const Packed* pack;
    const int* offsets;
    const View* views;
    const Rotation* rot;
    const Light* lights;
    const double2* phi;
    const AzimuthProposal::Distribution* proposals;
    const BeamLobes* beam;
    Mueller* out;
    int nphi, nt, nout;
    double scale;
    EHD void operator()(int i) const {
#ifdef __CUDA_ARCH__
        int p = i % nphi, idx = i / nphi, pose = idx / nt;
        const auto& l = lights[pose];
        const auto& a = rot[pose];
        const auto& g = views[idx % nt];
        double c = phi[p].x * a.c - phi[p].y * a.s;
        double s = phi[p].y * a.c + phi[p].x * a.s;
        double weight = 1.;
        if constexpr (angular == 2) {
            const auto& b = beam[idx];
            weight = b.draw(b.offset + double(p) / nphi, c, s);
        } else if constexpr (angular == 1) {
            const auto& u = proposals[idx];
            weight = u.draw(u.offset + double(p) / nphi, c, s, true);
        }
        Vec x = l.axes.p * c + l.axes.s * s, y = l.axes.s * c - l.axes.p * s;
        Detector d{l.d * g.ct + x * g.st, {x * g.ct - l.d * g.st, y}, c, s};
        int end = offsets[pose + 1];
        Jones j{};
        for (int t = offsets[pose]; t < end; t += 64) j = j + integrate32<true>(pack, t, min(t + 64, end), d);
        auto m = stokes32<mirror>(j, c, s);
        if (g.cv.gain > 0.) g.cv.remove(m, l.d, d.d);
        constexpr int col[16] = {0, 1, 4, 5, 10, 11, 14, 15, 2, 3, 6, 7, 8, 9, 12, 13};
        constexpr int terms = mirror ? 8 : 16;

        double v[terms];
#pragma unroll
        for (int h = 0; h < terms; ++h) v[h] = m.m[col[h]] * weight;
        finishWarp<mirror>(v, i & 31, a, g, out, nout, 32, scale);
#else
        (void)i;
#endif
    }
};
// The same detector samples every incremental group. Sum complex
// amplitudes first, including all interference with earlier groups.
struct CopyDepthView {
    Detector* det;
    int pitch;
    EHD void operator()(int i) const { det[pitch + i] = det[i % pitch]; }
};
struct CoherentPrefix {
    Jones* data;
    int pitch, groups;
    EHD void operator()(int i) const {
        Jones field = data[i];
        for (int j = 1; j < groups; ++j) {
            int k = i + j * pitch;
            field = field + data[k];
            data[k] = field;
        }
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
                   Mueller* out, AzimuthProposal prop = {}, bool mirror = true, bool beamMode = false,
                   int groups = 1, int pitch = 0) const {
        const int count = int(rot.size()), nphi = azimuth.size;
        Buffer<Rotation> poses(d, count);
        poses.set(rot.data());
        Buffer<View> angles(d, views.size());
        angles.set(views.data());

        // The fused path needs complete warps and short aperture lists.
        // For long lists the tiled kernel provides more parallelism.
        // Beam-guided sampling must use the same law at all resolutions,
        // even if the fine level has more than 256 apertures.
        int maxPatches = 0;
        for (int u = 0; u < count; ++u) maxPatches = std::max(maxPatches, far.begin[u + 1] - far.begin[u]);
        const int bulk = (1 << 24) / count / nphi;
        if (groups == 1 && mixed && far.apertures && (nphi & 31) == 0 && nphi <= 512 &&
            (maxPatches <= 256 || beamMode) && bulk > 0) {
            far.preparePacked(kH);
            Buffer<int> offsets(d, count + 1);
            offsets.set(far.begin.data());
            const int span = std::min(int(views.size()), bulk);
            Buffer<BeamLobes> beam(d, beamMode ? span * count : 0);
            Buffer<AzimuthProposal::Distribution> guide(d, prop.kH ? span * count : 0);
            const double scale = kH * kH / (4. * pi) * units;
            for (int first = 0; first < (int)views.size(); first += span) {
                int nt = std::min(span, int(views.size()) - first);
                const View* vs = angles.p + first;
                if (beamMode)
                    d.run(count * nt, BuildBeams{far.pack.p, offsets.p, vs, poses.p, sun, nt, beam.p});
                else if (prop.kH)
                    d.run(nt * count, BuildDistribution{vs, poses.p, sun, nt, prop, guide.p});
                auto submit = [&](auto m, auto a) {
                    d.run(count * nt * nphi, ApertureAverage<decltype(m)::value, decltype(a)::value>{
                                                 far.pack.p, offsets.p, vs, poses.p, sun, azimuth.p, guide.p,
                                                 beam.p, out, nphi, nt, nout, scale * scale / nphi});
                };
                if (beamMode) {
                    if (mirror)
                        submit(std::true_type{}, std::integral_constant<int, 2>{});
                    else
                        submit(std::false_type{}, std::integral_constant<int, 2>{});
                } else if (mirror) {
                    if (prop.kH)
                        submit(std::true_type{}, std::true_type{});
                    else
                        submit(std::true_type{}, std::false_type{});
                } else {
                    if (prop.kH)
                        submit(std::false_type{}, std::true_type{});
                    else
                        submit(std::false_type{}, std::false_type{});
                }
            }
            d.sync();
            return;
        }
        // Bound both the scratch space and the number of tile jobs.
        const int maxwidth = std::min((1 << 20) / count / groups, (INT_MAX / far.tiles.size / 32) * 32);
        if (!maxwidth) throw std::runtime_error("too many detector tiles, reduce --batch");
        const int chunk = std::min(nphi, maxwidth);
        int span = std::min(maxwidth / chunk, int(views.size()));
        far.det.resize(count * span * chunk * groups);
        Buffer<double> weights(d, prop.kH ? count * span * chunk : 0);
        far.result.resize(count * span * chunk * groups);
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
                if (groups > 1) d.run((groups - 1) * count * w, CopyDepthView{far.det.p, count * w});
                far.launch(w, kH, mixed);
                if (groups > 1) d.run(count * w, CoherentPrefix{far.result.p, count * w, groups});
                for (int g = 0; g < groups; ++g) {
                    if (mirror)
                        d.run(count * nt * 32,
                              ReduceMueller<true>{mixed, far.result.p + g * count * w, v, poses.p, far.det.p,
                                                  out + g * pitch, np, nt, nout, sun, scale * scale / nphi,
                                                  weights.p});
                    else
                        d.run(count * nt * 32,
                              ReduceMueller<false>{mixed, far.result.p + g * count * w, v, poses.p, far.det.p,
                                                   out + g * pitch, np, nt, nout, sun, scale * scale / nphi,
                                                   weights.p});
                }
            }
        }
        d.sync();
    }
};
#endif
} // namespace eik
