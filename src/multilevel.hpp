#pragma once
#include "cli.hpp"
#include "lattice.hpp"
#include "depth_check.hpp"
#include "prism.cuh"
#include "occlusion.cuh"
#include "checkpoint.hpp"
#include "pair_average.hpp"
#include <chrono>
#include <exception>
#include <memory>
#include <numeric>
#include <iomanip>
#include <omp.h>

namespace eik {
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Times {
    double transport = 0., prepare = 0., diffraction = 0.;
};

struct Level {
    int depth, batch;
    double flux, aperture;
};
inline void accumulate(Transport& total, const Transport& part, bool fine) {
    total.modes += part.modes;
    total.tir += part.tir;
    total.orbit += part.orbit;
    if (fine) total.remaining += part.remaining;
    total.depth = std::max(total.depth, part.depth);
    total.resident += part.resident;
    total.parallel += part.parallel;
    total.fallbackBatches += part.fallbackBatches;
}

inline Guide pilot(const Config& c) {
    if (!c.beamFocus) return {};
    return {std::min(c.lowDepth, 4), std::max({8.e-4, c.minFlux, c.coarseFlux, c.three ? c.midFlux : 0.}),
            std::max({8.e-4, c.minAperture, c.coarseAperture, c.three ? c.midAperture : 0.})};
}
// The fast convex path can discard exited rays immediately. An
// arbitrary closed surface also needs visibility through the air.
inline int importedTransport(const Config& c, Device& d, const Shape* s, const std::vector<Light>& lights,
                             const Light* sun, const Level& level, TraceRows& data, Transport& stats) {
    if (c.kappa > 0.) {
        Mesh native;
        if (!c.mesh.present()) {
            Shape body(c.n, c.diameter, c.mu, c.wholeCaps);
            native.req = body.req;
            native.convex = c.mu == 0.;
            native.panels.assign(body.f, body.f + faces);
            for (int i = 0; i < faces; ++i) native.panels[i].hull = (native.convex || (i >= 6 && i < 12));
        }
        const auto& mesh = c.mesh.present() ? c.mesh : native;
        double minKH = *std::min_element(c.sizes.begin(), c.sizes.end()) / mesh.req;
        auto finish = [&](int size) {
            if (c.centroidAbsorption) d.run(size, CentroidLoss{data.p, data.attenuation.p});
            return size;
        };
        if (c.projected && !d.cpu) {
            Transport attempt;
            attempt.groups = stats.groups;
            int n = occluded<true>(d, s, sun, int(lights.size()), int(mesh.panels.size()), level.depth, c.tau,
                                   data, attempt, level.flux, level.aperture, mesh.transferFan(),
                                   &data.attenuation, minKH);
            if (n >= 0) {
                accumulate(stats, attempt, true);
                stats.lastDirect = attempt.lastDirect;
                stats.groups = attempt.groups;
                return finish(n);
            }
            ++stats.fallbackBatches;
        }
        return finish(traceMesh(mesh, c.n, lights, level.depth, c.tau, data, stats, c.projected, level.flux,
                                level.aperture, &data.attenuation, c.kappa, minKH));
    }
    if (c.mesh.convex && c.projected && !d.cpu)
        return prism<true>(d, s, sun, int(lights.size()), level.depth, c.tau, data, stats, level.flux,
                           level.aperture, int(c.mesh.panels.size()), pilot(c));
    if (c.projected && !d.cpu) {
        Transport attempt;
        attempt.groups = stats.groups;
        int fan = c.mesh.transferFan();
        int n = occluded(d, s, sun, int(lights.size()), int(c.mesh.panels.size()), level.depth, c.tau, data,
                         attempt, level.flux, level.aperture, fan);
        if (n >= 0) {
            accumulate(stats, attempt, true);
            stats.lastDirect = attempt.lastDirect;
            stats.groups = attempt.groups;
            return n;
        }
        ++stats.fallbackBatches;
    }
    return traceMesh(c.mesh, c.n, lights, level.depth, c.tau, data, stats, c.projected, level.flux,
                     level.aperture);
}

// Each Record contains one row of the angular diagram. Transport is
// independent of theta, so a batch of incidences serves all active rows.
class Integrator {
    const Config& c;
    Device& d;
    const Shape* model;
    Transport& stats;
    Times& times;
    double kH, units;
    Lattice lattice;
    AzimuthProposal azimuth;
    PairControl pairs, finePairs;
    // Present only during a paired depth check. The first cumulative
    // field uses rows. Subsequent depths each get one additional table.
    std::vector<std::vector<Record>> depthRows;
    int groups() const { return 1 + int(depthRows.size()); }
    int panelCount() const { return c.mesh.present() ? int(c.mesh.panels.size()) : faces; }
    bool usePrism() const { return c.wholeCaps && c.projected; }
    MirrorControl mirror(int level, int i, std::vector<MirrorFacet>& facets) const {
        // All additive controls cancel between identical check samples.
        if (groups() > 1) return {};
        if (level > 0 && !finePairs.controls.empty()) return finePairs.controls[i];
        if (!pairs.controls.empty()) return pairs.controls[i];
        if (c.mirrorControl && c.mesh.present())
            return MirrorControl::mesh(kH, c.mesh.panels, c.n, c.theta[i], facets);
        return c.mirrorControl ? MirrorControl::prism(kH, c.diameter, c.n, c.theta[i]) : MirrorControl{};
    }
    std::vector<Record> rows;
    TraceRows data;

    int hostLanes = 1;

    // Budget one buffer set per incidence. Large unscreened fans and
    // nonconvex surfaces require more headroom than a clipped prism.
    int parallelCount(int nodes, int angles, const Level& level) const {
        if (!d.cpu || c.batch || angles > 256 || omp_get_max_threads() < 2) return 1;
        size_t mib = usePrism() ? 64 : 128;
        if (!level.flux || !level.aperture) mib = std::max(mib, std::min<size_t>(2048, 2ull * level.depth));
        size_t capacity = (d.budget - d.reserved) / ((mib << 20) + angles * sizeof(Mueller));
        const int group = usePrism() ? 8 : 4;
        return std::min(
            {nodes, group * std::min(128, omp_get_max_threads()), int(std::min<size_t>(128, capacity))});
    }
    int transport(Device& target, const Level& level, const std::vector<Light>& lights, const Light* sun,
                  TraceRows& result, Transport& block, int cycles, bool fine) const {
        int count = int(lights.size());
        if (groups() > 1) block.groups.start(c.depth, c.depthChecks);
        int n = c.generalTrace() ? importedTransport(c, target, model, lights, sun, level, result, block)
                : usePrism() ? prism(target, model, sun, count, level.depth, c.tau, result, block, level.flux,
                                     level.aperture, faces, pilot(c), cycles)
                             : propagate(target, model, sun, count, level.depth, c.tau, true, result, block,
                                         level.flux);
        if (fine && c.automatic && block.remaining)
            throw std::runtime_error("unresolved transport at --max-depth, raise it or specify --depth");
        return n;
    }
    // Build the azimuth CDF once per (incidence, detector ring).
    void hostRay(const Radiation& job, const int* offsets, int poses, const Light& sun, const Rotation& rot,
                 const MirrorControl& cv, double deg, Mueller* dest, int pitch) const {
        const double scale = kH * kH / (4. * pi) * units;
        int nphi = deg == 0. || deg == 180. ? 1 : c.azimuths;
        double theta = deg * pi / 180., ct = cos(theta), st = sin(theta), offset = atan2(rot.s, rot.c);
        AzimuthProposal::Distribution distribution;
        if (c.prismFocus) distribution.setup(azimuth, sun, ct, st, 0.);
        for (int p = 0; p < nphi; ++p) {
            double phi = offset + 2. * pi * p / nphi;
            double cp = cos(phi), sp = sin(phi);
            double w = c.prismFocus ? distribution.draw(.5 + atan2(sp, cp) / (2. * pi), cp, sp) : 1.;
            Vec u = sun.axes.p * cp + sun.axes.s * sp, v = sun.axes.s * cp - sun.axes.p * sp;
            Detector det{sun.d * ct + u * st, {u * ct - sun.d * st, v}, cp, sp};
            Jones a{};
            for (int g = 0; g < groups(); ++g) {
                a = a + job.integrate(offsets[g * poses], offsets[g * poses + 1], det);
                auto m = Mueller::from(det.finish(a, kH) * Z{units, 0.});
                if (cv.gain > 0.) cv.remove(m, sun.d, det.d, scale * scale);
                for (int e = 0; e < 16; ++e) dest[g * pitch].m[e] += m.m[e] * (rot.weight * w) / nphi;
            }
        }
        if (cv.gain > 0.) cv.restore(*dest, scale * scale);
    }
    void integrateHost(int level, const FarField& far, const std::vector<int>& ids,
                       const std::vector<Light>& sun, const std::vector<Rotation>& rot, Mueller* sums) const {
        int nt = int(ids.size());
        Radiation job{far.shape, far.rows, far.src.p, nullptr, nullptr, nullptr, 0, 0, kH, far.attenuation};
#pragma omp parallel for schedule(dynamic)
        for (int j = 0; j < nt; ++j) {
            std::vector<MirrorFacet> facets;
            auto cv = mirror(level, ids[j], facets);
            for (size_t i = 0; i < sun.size(); ++i)
                hostRay(job, far.begin.data() + i, int(sun.size()), sun[i], rot[i], cv, c.theta[ids[j]],
                        sums + rot[i].replica * nt + j, shifts * nt);
        }
    }
    struct Lane {
        Device host{Device::HostWorker{}};
        TraceRows data{host};
        int size = 0;
        Transport tr;
        std::unique_ptr<FarField> far;
        std::vector<Light> sun{Light(0., 0.)};
        Rotation rot;
    };
    template <class F> static void distribute(int tasks, int threads, F job) {
        std::exception_ptr error;
#pragma omp parallel for num_threads(threads) schedule(dynamic)
        for (int i = 0; i < tasks; ++i) {
            try {
                job(i);
            } catch (...) {
#pragma omp critical(eik_host_error)
                {
                    if (!error) error = std::current_exception();
                }
            }
        }
        if (error) std::rethrow_exception(error);
    }
    // A single angle does not expose enough independent work on the CPU.
    // Run distinct incidences in separate buffers and reduce each replica
    // in the original order. Keep the usual wall timers for all stages.
    void parallelHost(const Lattice& rule, int id, int first, int end, const std::vector<int>& ids,
                      int cycles, bool fine, Mueller* sums, int lanes) {
        const Level& level = levels[id];
        int nt = int(ids.size());
        std::vector<MirrorControl> controls(nt);
        std::vector<std::vector<MirrorFacet>> facets(nt);
        for (int j = 0; j < nt; ++j) controls[j] = mirror(id, ids[j], facets[j]);
        const int threads = std::min(lanes, omp_get_max_threads());
        Buffer<Mueller> partial(d, nt * lanes * groups());
        std::vector<Lane> lane(lanes);
        for (auto& a : lane) a.host.budget = (d.budget - d.reserved) / lanes;
        std::vector<int> order(lanes);
        hostLanes = std::max(hostLanes, lanes);
        for (int begin = first * shifts; begin < end * shifts; begin += lanes) {
            int n = std::min(lanes, end * shifts - begin);
            auto start = Clock::now();
            distribute(n, threads, [&](int i) {
                auto& a = lane[i];
                rule.sample(a.sun[0], a.rot, (begin + i) / shifts, (begin + i) % shifts);
                a.tr = {};
                a.size = transport(a.host, level, a.sun, a.sun.data(), a.data, a.tr, cycles, fine);
            });
            for (int i = 0; i < n; ++i) accumulate(stats, lane[i].tr, fine);
            traced += n;
            times.transport += ms(start);
            start = Clock::now();
            distribute(n, threads, [&](int i) {
                auto& a = lane[i];
                a.far = std::make_unique<FarField>(
                    a.host, model, a.data, a.size, 1, c.projected ? a.tr.lastDirect : 0, level.aperture,
                    usePrism() || (c.generalTrace() && c.projected), a.sun.data(), int(c.mesh.screen.size()),
                    a.data.attenuation.p, a.tr.groups, panelCount());
            });
            times.prepare += ms(start);
            start = Clock::now();
            std::iota(order.begin(), order.begin() + n, 0);
            std::sort(order.begin(), order.begin() + n,
                      [&](int a, int b) { return lane[a].far->begin.back() > lane[b].far->begin.back(); });
            distribute(n * nt, threads, [&](int k) {
                int j = k % nt, i = order[k / nt];
                auto& a = lane[i];
                const auto& f = *a.far;
                Radiation job{f.shape, f.rows, f.src.p, nullptr, nullptr, nullptr, 0, 0, kH, f.attenuation};
                Mueller* sum = partial.p + (i * nt + j) * groups();
                for (int g = 0; g < groups(); ++g) sum[g] = {};
                hostRay(job, f.begin.data(), 1, a.sun[0], a.rot, controls[j], c.theta[ids[j]], sum, 1);
            });
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < nt; ++j) {
                    for (int g = 0; g < groups(); ++g) {
                        auto& dst = sums[(g * shifts + lane[i].rot.replica) * nt + j];
                        auto& src = partial.p[(i * nt + j) * groups() + g];
                        for (int e = 0; e < 16; ++e) dst.m[e] += src.m[e];
                    }
                }
                lane[i].far.reset();
            }
            times.diffraction += ms(start);
        }
        // Sum the individual high-water marks. This bounds concurrent
        // buffer use even when the longest paths occur in different waves.
        size_t peak = d.reserved;
        for (auto& a : lane) peak += a.host.peak;
        d.peak = std::max(d.peak, peak);
    }
    void integrateBatches(const Lattice& rule, int id, int first, int end, const std::vector<int>& ids,
                          int cycles, bool fine, Buffer<Mueller>& sums) {
        const Level& level = levels[id];
#ifdef __CUDACC__
        int nt = int(ids.size());
        Buffer<MirrorFacet> buf(d);
        std::vector<MirrorFacet> facets, active;
        std::vector<View> views;
        for (int j = 0; j < nt; ++j) {
            views.push_back(View::at(c.theta[ids[j]], j));
            views.back().cv = mirror(id, ids[j], active);
            if (facets.size() + active.size() > size_t(INT_MAX))
                throw std::runtime_error("too many specular controls, reduce --theta-points");
            facets.insert(facets.end(), active.begin(), active.end());
        }
        if (!facets.empty() && !d.cpu) {
            buf.resize(int(facets.size()));
            buf.set(facets.data());
            size_t offset = 0;
            for (auto& v : views)
                if (v.cv.count) {
                    v.cv.facets = buf.p + offset;
                    offset += v.cv.count;
                }
        }
#endif
        // Replica is the fastest index, including at a batch boundary.
        for (int begin = first * shifts; begin < end * shifts; begin += level.batch) {
            auto start = Clock::now();
            const int count = std::min(level.batch, end * shifts - begin);
            std::vector<Light> lights(count, Light(0., 0.));
            std::vector<Rotation> rot(count);
#pragma omp parallel for if (!d.cpu && count >= 256) num_threads(8)
            for (int j = 0; j < count; ++j)
                rule.sample(lights[j], rot[j], (begin + j) / shifts, (begin + j) % shifts);
            Buffer<Light> sun(d, count);
            sun.set(lights.data());
            Transport block;
            int n = transport(d, level, lights, sun.p, data, block, cycles, fine);
            accumulate(stats, block, fine);
            traced += count;
            times.transport += ms(start);
            start = Clock::now();
            FarField far(d, model, data, n, count, c.projected ? block.lastDirect : 0, level.aperture,
                         usePrism() || (c.generalTrace() && c.projected), sun.p, int(c.mesh.screen.size()),
                         data.attenuation.p, block.groups, panelCount());
            d.sync();
            times.prepare += ms(start);
            start = Clock::now();
            if (d.cpu) integrateHost(id, far, ids, lights, rot, sums.p);
#ifdef __CUDACC__
            else {
                // One azimuth suffices on axis. The Stokes rotation is
                // averaged analytically after the coherent sum.
                bool pole = nt == 1 && (c.theta[ids.front()] == 0. || c.theta[ids.front()] == 180.);
                DeviceAverage avg(d, pole ? 1 : c.azimuths);
                avg.integrate(far, sun.p, rot, views, nt, kH, units, c.mixed, sums.p, azimuth,
                              c.domain.mirror, c.beamFocus, groups(), nt * shifts);
            }
#endif
            times.diffraction += ms(start);
        }
    }
    void extend(int id, int first, int end, const std::vector<int>& ids) {
        const Level& level = levels[id];
        Lattice rule = lattice;
        const bool back = c.prismFocus && ids.size() == 1 && c.theta[ids.front()] == 180.;
        if (c.planeFocus && ids.size() == 1 && c.theta[ids.front()] == 180.) rule.focusPlanes(c.sizes[0]);
        if (back) rule.focusBackscatter(kH, c.diameter);
        bool cone = c.coneFocus && !back && c.theta[ids.front()] >= ConeDensity::angle;
        if (cone) rule.focusCone(kH, c.diameter, c.n, c.theta);
        // Long, nearly horizontal orbits cluster at the exact backscatter
        // pole. Elsewhere divergent chains cost more than they save on CUDA.
        int cycles = c.tirCycles < 0 ? int(d.cpu || back || cone) : c.tirCycles;
        const bool fine = id == (c.restore ? 3 : 2);
        int nt = int(ids.size());
        Buffer<Mueller> sums(d, nt * shifts * groups());
        sums.clear();
        int lanes = parallelCount((end - first) * shifts, nt, level);
        if (lanes > 1)
            parallelHost(rule, id, first, end, ids, cycles, fine, sums.p, lanes);
        else
            integrateBatches(rule, id, first, end, ids, cycles, fine, sums);
        std::vector<Mueller> result(sums.size);
        sums.get(result.data(), sums.size);
        for (int g = 0; g < groups(); ++g) {
            auto& target = g ? depthRows[g - 1] : rows;
            for (int j = 0; j < nt; ++j)
                target[ids[j]].append(id, end, result.data() + g * nt * shifts + j, nt, c.theta[ids[j]],
                                      c.domain.mirror);
        }
    }
    void fill(int id, const std::vector<Counts>& target) {
        // Use the smallest fine prefix first so that every subsequent
        // subtraction has a matching prefix on the cheaper level.
        for (;;) {
            int first = INT_MAX, smallest = INT_MAX;
            std::vector<int> active;
            for (size_t j = 0; j < rows.size(); ++j) {
                int n = rows[j].count(id);
                const Counts& t = target[j];
                // Some external plans use N2>N1. The middle level
                // supplies both Q1(N1) and the paired term Q1(N2).
                int goal = (id == 1) ? std::max(t.middle, t.fine) : t.at(id);
                if (n >= goal) continue;
                if (n < first) {
                    first = n;
                    active.clear();
                    smallest = INT_MAX;
                }
                if (n == first) {
                    active.push_back(int(j));
                    smallest = std::min(smallest, c.restore ? t.restored : t.fine);
                    if (c.three) smallest = std::min(smallest, t.middle);
                }
            }
            if (active.empty()) break;
            int end = first ? first * 2 : smallest;
            // Keep the 180-degree incidence proposal identical at all
            // levels, independent of which other rows still need work.
            if ((c.prismFocus || c.planeFocus) && c.theta[active.back()] == 180. && active.size() > 1) {
                int last = active.back();
                active.pop_back();
                extend(id, first, end, {last});
            }
            if (c.coneFocus && c.theta[active.front()] < ConeDensity::angle &&
                c.theta[active.back()] >= ConeDensity::angle) {
                auto split = std::lower_bound(active.begin(), active.end(), ConeDensity::angle,
                                              [&](int i, double angle) { return c.theta[i] < angle; });
                extend(id, first, end, std::vector<int>(split, active.end()));
                active.erase(split, active.end());
            }
            extend(id, first, end, active);
        }
    }
    // A correction can have either sign and may almost vanish. Scale
    // deviations of each level by the same final intensity as the result.
    double variation(const Record& row, int level, const Precision& e) const {
        const auto z = row.term(level);
        const auto& m = e.mean.m;
        if (!(m[0] > 0.)) return 1.;
        double spread = 0.;
        for (int j = 0; j < 16; ++j) {
            double avg = 0., avgI = 0.;
            for (const auto& x : z) {
                avg += x.m[j] / shifts;
                avgI += x.m[0] / shifts;
            }
            double a = 0., b = 0.;
            for (const auto& x : z) {
                double d = x.m[j] - avg;
                double r = d - (m[j] / m[0]) * (x.m[0] - avgI);
                a += d * d;
                b += r * r;
            }
            spread = std::max({spread, a, b});
        }
        return 2.3646242516 * sqrt(spread / (shifts * (shifts - 1.))) / m[0];
    }
    // Sparse expensive corrections need not force every other active
    // theta to the same depth budget. Respect the nested prefix constraint
    // even when one level is already at its cap.
    bool refineRow(int j, const Precision& e, Counts& t) const {
        const double a = variation(rows[j], 0, e) / c.target;
        const double b = c.three ? variation(rows[j], 1, e) / c.target : 0.;
        const double h = variation(rows[j], 2, e) / c.target;
        const double r = c.restore ? variation(rows[j], 3, e) / c.target : 0.;
        bool low = a > .44, mid = b > (c.fast ? .34 : .4), high = h > (c.fast ? .35 : .4);
        bool raw = r > .4 && r > .30 * std::max({a, b, h});
        // A newly enabled unscreened difference can be noisy at just 128
        // samples. Refine it first if it dominates and a longer paired
        // prefix is already present. Do not double a million good samples
        // on the cheaper levels just to obtain 128 additional differences.
        if (raw && t.restored < t.fine && r >= std::max({a, b, h})) low = mid = high = false;
        if (!low && !mid && !high && !raw) {
            double top = std::max({a, b, h, r});
            low = a >= top;
            mid = b >= top;
            high = h >= top;
            raw = c.restore && r >= top;
        }
        auto extend = [&](int n, bool yes) { return yes ? std::min(n * 2, c.maxSamples) : n; };
        const Counts prev = t;
        t.restored = extend(prev.restored, raw);
        t.fine = std::max(t.restored, extend(prev.fine, high));
        if (c.three) t.middle = std::max(extend(prev.middle, mid), t.fine);
        t.coarse = std::max({t.fine, t.middle, extend(prev.coarse, low)});
        return prev.coarse != t.coarse || prev.middle != t.middle || prev.fine != t.fine ||
               prev.restored != t.restored;
    }

    int refine(const std::vector<Precision>& err, std::vector<bool>& active,
               std::vector<Counts>& target) const {
        // Repeated tests can stop on a lucky group of shifts. Require a
        // reserve while many rows remain. Neighbours can only request
        // MORE samples. The actual Mueller matrices are never smoothed.
        int pending = int(std::count(active.begin(), active.end(), true));
        const double reserve = pending <= 5 ? .92 : (pending <= 20 ? .84 : (c.fast ? .70 : .60));
        Counts shared;
        bool grow[3] = {};
        int next = 0;
        for (int j = 0; j < int(rows.size()); ++j)
            if (active[j]) {
                double local[5];
                for (int q = 0; q < 5; ++q)
                    local[q] = err[std::clamp(j + q - 2, 0, int(rows.size()) - 1)].error();
                std::sort(local, local + 5);
                if (std::max(err[j].error(), local[2]) <= reserve * c.target ||
                    (!c.individual && maxima[c.restore ? 3 : 2] >= c.maxSamples)) {
                    active[j] = false;
                    continue;
                }
                if (c.individual || c.restore) {
                    active[j] = refineRow(j, err[j], target[j]);
                    if (active[j]) {
                        ++next;
                        if (!c.individual) {
                            shared.coarse = std::max(shared.coarse, target[j].coarse);
                            shared.middle = std::max(shared.middle, target[j].middle);
                            shared.fine = std::max(shared.fine, target[j].fine);
                            shared.restored = std::max(shared.restored, target[j].restored);
                        }
                    }
                    continue;
                }
                ++next;
                const int paired = c.three ? 1 : 2;
                if (maxima[0] < std::min(c.maxSamples, c.fast ? 8192 : 16384)) {
                    grow[0] = grow[paired] = true;
                    continue;
                }
                double a = variation(rows[j], 0, err[j]);
                double b = variation(rows[j], paired, err[j]);
                double h = c.three ? variation(rows[j], 2, err[j]) : 0.;
                // Once the leading estimate hits its cap, infinite
                // refinement of a nearly deterministic correction cannot
                // repair its statistical uncertainty. Report the failed
                // row without spending the entire cap on that correction.
                if (maxima[0] >= c.maxSamples && a > c.target + b + h) {
                    --next;
                    active[j] = false;
                    continue;
                }
                if (c.three && h >= std::max(a, b) && h > 0.45 * c.target) {
                    grow[2] = true;
                } else {
                    grow[0] |= a >= .56 * b;
                    grow[paired] |= b >= (c.fast ? .90 : .55) * a || maxima[0] >= c.maxSamples;
                    if (c.three && maxima[1] >= c.maxSamples) grow[2] = true;
                }
            }
        if (c.individual || !next) return next;
        if (c.restore) {
            for (size_t j = 0; j < rows.size(); ++j)
                if (active[j]) target[j] = shared;
            return next;
        }
        // Move the still active rows in lockstep. A hemisphere of new
        // incidence directions is transported only once at each level.
        auto extendCount = [&](int i) { return std::min(c.maxSamples, maxima[i] * (1 + int(grow[i]))); };
        Counts counts;
        counts.fine = extendCount(2);
        if (c.three) counts.middle = std::max(counts.fine, extendCount(1));
        counts.coarse = std::max({extendCount(0), counts.middle, counts.fine});
        for (size_t j = 0; j < rows.size(); ++j)
            if (active[j]) target[j] = counts;
        return next;
    }
    std::ofstream file(const char* suffix) const {
        auto path = c.output.parent_path() / (c.output.stem().string() + suffix);
        std::ofstream stream;
        stream.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        stream.open(path);
        stream << std::setprecision(17);
        return stream;
    }

  public:
    Level levels[4];
    long long traced = 0, priorTraced = 0, priorLimit = 0;
    double priorMs = 0., integratedMs = 0.;
    int rounds = 0, maxima[4] = {};
    double worst = 0.;
    Integrator(const Config& cfg, Device& dev, const Shape& shape, const Shape* s, Transport& t, Times& tm,
               int batch)
        : c(cfg), d(dev), model(s), stats(t), times(tm), kH(c.sizes[0] / shape.req),
          units(c.dimensionless ? 1. : c.lambda / (2 * pi)),
          lattice(c.seed, 2. / (kH * sqrt(1. + c.diameter * c.diameter)), c.azimuths, c.focus, c.mbsLattice,
                  c.extendedLattice, c.domain, c.owen),
          azimuth{c.prismFocus ? kH : 0., c.diameter, c.n}, pairs(c, d, shape, kH),
          finePairs(c, d, shape, kH, true), rows(c.theta.size()), data(d),
          levels{{c.lowDepth, c.batch || d.cpu ? batch : std::min(4096, 32 * batch), c.coarseFlux,
                  c.coarseAperture},
                 {c.midDepth, c.batch || d.cpu ? batch : std::min(1024, 8 * batch), c.midFlux, c.midAperture},
                 {c.depth, c.batch || d.cpu ? batch : 2 * batch, c.minFlux, c.minAperture},
                 {c.depth, c.batch || d.cpu ? batch : 2 * batch, 0., 0.}} {
        if (c.mesh.present() && !c.batch) {
            // Limit the number of uncommitted CPU fragments. Convex GPU
            // transport has no reflected branches in the exterior medium.
            int cap = c.projected && !d.cpu ? std::max(32, 8192 / int(c.mesh.panels.size())) : 32;
            for (auto& level : levels) {
                level.batch = d.cpu ? std::min(16, omp_get_max_threads()) : std::min(level.batch, cap);
                // The queue of a disjoint assembly can grow quickly in
                // the air. Use a larger batch only for shallow fronts.
                if (!d.cpu && c.projected && c.fast && level.depth <= 8 && !c.mesh.neighbors.empty()) {
                    int cap = level.flux >= 1.e-4   ? 2048
                              : level.flux >= 1.e-5 ? 1024
                              : level.flux > 0.     ? 512
                                                    : 256;
                    if (level.depth > 5) cap = std::min(cap, 512);
                    size_t reserve =
                        size_t(c.mesh.panels.size()) * (size_t(16) << 10) * std::max(4, level.depth);
                    int n = 1;
                    while (n < cap && reserve <= d.budget / (2 * n)) n *= 2;
                    level.batch = std::max(level.batch, n);
                }
                // Small fronts starve a wavefront GPU, especially in the
                // last few bounces. Scale by geometry as well as free VRAM.
                if (d.cpu || !c.projected || !c.fast || level.depth > 12 || !c.mesh.convex) continue;
                size_t allowance = c.mesh.panels.size() * (size_t(24) << 10) * std::max(8, level.depth);
                int n = 1;
                while (n < 4096 && allowance <= d.budget / (2 * n)) n *= 2;
                level.batch = std::max(level.batch, n);
            }
        }
        // Deep, narrow prisms leave very few active footprints in the tail.
        // Let independent incidences fill the device on these sparse layers.
        // Avoid this policy for cavities, which have many more live branches.
        if (!c.batch && !d.cpu && usePrism() && c.depth >= 64 && c.diameter <= .7 && c.minFlux > 0.) {
            int cap = 1;
            while (cap < 4096 && size_t(2 * cap) <= d.budget / (2u << 20)) cap *= 2;
            for (int j = 0; j < 3; ++j) levels[j].batch = std::max(levels[j].batch, cap);
            // Without the throughput screen, many deep trajectories can
            // remain live. Limit the unscreened front separately.
            levels[3].batch = std::min(cap, 512);
        }
    }
    void integrate(std::vector<Mueller>& output) {
        auto target = c.counts;
        if (c.adaptive) {
            const int n = std::max(c.minRestored, std::min(1024, c.maxSamples));
            const int m = std::max(c.minRestored, std::min(128, c.maxSamples));
            target.assign(rows.size(), Counts{n, m, c.three ? m : 0, c.minRestored});
        }
        std::vector<bool> active(rows.size(), true);
        const auto start = Clock::now();
        if (c.resume) {
            readState(c, rows, active, target, priorTraced, priorLimit, priorMs);
            // A previous cap may have been smaller than the startup
            // counts. Restore the minimum work of a new run at this cap.
            for (size_t j = 0; j < target.size(); ++j) {
                auto& row = target[j];
                if (row.restored < c.minRestored) active[j] = true;
                // An older three-level state may start at 128 even when
                // the requested minimum is smaller. Use its first saved
                // paired sum rather than referring to an absent prefix.
                if (c.restore)
                    row.restored = std::max({row.restored, c.minRestored, rows[j].prefix[2].begin()->first});
                row.fine = std::max({row.fine, row.restored, std::min(c.maxSamples, 128)});
                if (c.three) row.middle = std::max(row.middle, row.fine);
                row.coarse = std::max({row.coarse, row.middle, row.fine, std::min(c.maxSamples, 1024)});
            }
            std::cerr << "Reusing " << priorTraced << " prior incidences from " << c.state << '\n';
        }
        // A saved angle may have passed the original test. Reopen
        // only those where the requested lower bound exceeds its work.
        if (c.minimumPlan) {
            for (size_t j = 0; j < rows.size(); ++j) {
                auto& t = target[j];
                const auto& m = c.counts[j];
                if (m.coarse > t.coarse || m.middle > t.middle || m.fine > t.fine || m.restored > t.restored)
                    active[j] = true;
                t.coarse = std::max(t.coarse, m.coarse);
                t.middle = std::max(t.middle, m.middle);
                t.fine = std::max(t.fine, m.fine);
                t.restored = std::max(t.restored, m.restored);
            }
        }
        std::vector<Precision> err(rows.size());
        for (;;) {
            ++rounds;
            for (int i = 0; i < (c.restore ? 4 : 3); ++i)
                if (i != 1 || c.three) fill(i, target);
            worst = 0.;
            for (size_t j = 0; j < rows.size(); ++j) {
                const auto& row = rows[j];
                err[j] = estimate(row.result(c.adaptive ? 0 : target[j].middle));
                output[j] = err[j].mean;
                worst = std::max(worst, err[j].error());
                for (int i = 0; i < (c.restore ? 4 : 3); ++i) maxima[i] = std::max(maxima[i], row.count(i));
            }
            integratedMs = ms(start);
            if (!c.adaptive) break;
            if (!c.state.empty())
                saveState(c, rows, active, priorTraced + traced, priorLimit + stats.remaining,
                          priorMs + integratedMs);
            int next = refine(err, active, target);
            std::cerr << "Round " << rounds << " | max counts " << maxima[0];
            if (c.three) std::cerr << " / " << maxima[1];
            std::cerr << " / " << maxima[2];
            if (c.restore) std::cerr << " / " << maxima[3];
            std::cerr << " | pointwise 95% " << 100 * worst << "% | refine " << next << " rows\n";
            if (!next) break;
        }
    }
    std::vector<DepthTrial> depthTrials;
    std::vector<DepthTail> tails;
    int depthCandidate = -1;
    double depthWorst = 0., depthMs = 0.;
    long long checkedIncidences = 0;
    unsigned checkSeed() const { return unsigned(c.seed) ^ 0x40000000u; }
    bool depthPassed() const { return !depthTrials.empty() && depthWorst <= c.depthTolerance; }

    // Only the finest physical model is repeated at the check depths.
    // Every depth uses the same independent incidences, azimuths, pilot
    // and weights. Thus the pilot cancels even with unequal sample counts
    // in the original multilevel estimate.
    void checkDepth(const std::vector<Mueller>& baseline) {
        if (c.depthChecks.empty()) return;
        const auto start = Clock::now();
        const int id = c.restore ? 3 : 2;
        const auto plan = levels[id];
        const auto original = stats;
        const auto earlier = traced;
        auto mainRows = std::move(rows);
        auto previousLattice = lattice;
        lattice = Lattice(checkSeed(), 2. / (kH * sqrt(1. + c.diameter * c.diameter)), c.azimuths, c.focus,
                          c.mbsLattice, c.extendedLattice, c.domain, c.owen);
        if (c.depthReturns) lattice.focusOrbit(c.diameter, c.mu, c.n);
        const int n = c.depthSamples;
        std::vector<Counts> targets(baseline.size(), Counts{n, n, n, n});
        std::vector<std::vector<Replicas>> samplesByDepth;
        std::vector<int> grid{c.depth};
        grid.insert(grid.end(), c.depthChecks.begin(), c.depthChecks.end());
        auto compare = [&](int from, int to, const std::vector<Replicas>& x, const std::vector<Replicas>& y) {
            DepthTrial test{from, to, {}};
            double error = 0.;
            for (size_t j = 0; j < baseline.size(); ++j) {
                auto e = DepthContrast::paired(baseline[j], x[j], y[j], n);
                error = std::max(error, e.bound());
                test.rows.push_back(e);
            }
            depthWorst = std::max(depthWorst, error);
            std::cerr << "Depth " << from << " -> " << to << " | max paired change + radius " << error * 100.
                      << "%\n";
            depthTrials.push_back(std::move(test));
        };
        auto evaluate = [&](int depth) {
            levels[id].depth = depth;
            if (c.mesh.present() && !d.cpu && !c.batch && depth > 8)
                levels[id].batch = std::min(plan.batch, 32);
            rows.clear();
            rows.resize(baseline.size());
            fill(id, targets);
            std::vector<Replicas> samples;
            samples.reserve(rows.size());
            for (const auto& row : rows) samples.push_back(row.prefix[id].at(n));
            return samples;
        };
        if (c.shareDepth()) depthRows.resize(c.depthChecks.size(), std::vector<Record>(baseline.size()));
        samplesByDepth.push_back(evaluate(c.shareDepth() ? c.depthChecks.back() : c.depth));
        int check = 0;
        for (int next : c.depthChecks) {
            std::vector<Replicas> values;
            if (c.shareDepth()) {
                values.reserve(baseline.size());
                for (const auto& row : depthRows[check++]) values.push_back(row.prefix[id].at(n));
            } else
                values = evaluate(next);
            for (size_t i = 0; i < samplesByDepth.size(); ++i)
                compare(grid[i], next, samplesByDepth[i], values);
            samplesByDepth.push_back(std::move(values));
        }
        tails = DepthTail::bounds(grid, depthTrials);
        for (const auto& t : tails)
            if (t.supported(grid.back()) && t.upper <= c.depthTolerance) {
                depthCandidate = t.depth;
                break;
            }
        if (depthCandidate > c.depth)
            std::cerr << "Depth " << c.depth << " failed. Candidate for a new run: " << depthCandidate
                      << " (verify with a new seed).\n";
        else if (depthCandidate < 0)
            std::cerr << "No supported depth in this grid. Inspect paired95 and the depth range.\n";
        // Keep the checkpoint, reported depth cap and output rows at D.
        // Times still include all checks, with their own subtotal.
        depthRows.clear();
        stats = original;
        checkedIncidences = traced - earlier;
        traced = earlier;
        rows = std::move(mainRows);
        lattice = std::move(previousLattice);
        levels[id] = plan;
        depthMs = ms(start);
    }
    void saveDepth() const {
        if (depthTrials.empty()) return;
        auto csv = file("_depth.csv");
        csv << "from_depth,to_depth,theta_deg,worst_element,metric,abs_change,paired95,upper,passed\n";
        for (const auto& trial : depthTrials)
            for (size_t j = 0; j < trial.rows.size(); ++j) {
                const auto& a = trial.rows[j];
                csv << trial.from << ',' << trial.to << ',' << c.theta[j] << ",M" << a.element / 4 + 1
                    << a.element % 4 + 1 << (a.ratio ? ",ratio_linearised," : ",scaled,") << a.change << ','
                    << a.radius << ',' << a.bound() << ',' << int(a.bound() <= c.depthTolerance) << '\n';
            }
        csv.close();
        auto profile = file("_depth_profile.csv");
        profile << "depth,deeper_checks,supported,max_from,max_to,upper,passed\n";
        for (const auto& t : tails) {
            const bool supported = t.supported(c.depthChecks.back());
            profile << t.depth << ',' << t.farther << ',' << int(supported) << ',' << t.from << ',' << t.to
                    << ',' << t.upper << ',' << int(supported && t.upper <= c.depthTolerance) << '\n';
        }
        profile.close();
    }
    void save() const {
        saveDepth();
        auto plan = file("_plan.csv");
        plan << "theta_deg,N_level0,N_level1" << (c.three ? ",N_level2" : "")
             << (c.restore ? ",N_level3" : "") << ",phi_points\n";
        auto errors = file("_errors.csv");
        errors << "theta_deg,scaled95,ratio95,worst_element\n";
        std::ofstream shiftsOut;
        if (c.saveReplicas) {
            shiftsOut = file("_replicas.csv");
            shiftsOut << "seed,theta_deg";
            for (int i = 0; i < 16; ++i) shiftsOut << ",M" << i / 4 + 1 << i % 4 + 1;
            shiftsOut << '\n';
        }
        for (size_t j = 0; j < rows.size(); ++j) {
            const auto& row = rows[j];
            int middle = c.adaptive ? row.count(1) : c.counts[j].middle;
            auto values = row.result(middle);
            auto e = estimate(values);
            plan << c.theta[j] << ',' << row.count(0) << ',';
            if (c.three) plan << middle << ',';
            plan << row.count(2) << ',';
            if (c.restore) plan << row.count(3) << ',';
            plan << c.azimuths << '\n';
            errors << c.theta[j] << ',' << e.scaled << ',' << e.ratio << ",M" << e.worst / 4 + 1
                   << e.worst % 4 + 1 << '\n';
            if (c.saveReplicas)
                for (int k = 0; k < shifts; ++k) {
                    shiftsOut << initialShift[k] + unsigned(c.seed) << ',' << c.theta[j];
                    for (double x : values[k].m) shiftsOut << ',' << x;
                    shiftsOut << '\n';
                }
        }
        plan.close();
        errors.close();
        if (c.saveReplicas) shiftsOut.close();
    }
    void report(std::ostream& out) const {
        out << ",\"integration\":\"" << (c.adaptive ? "adaptive" : "plan") << "\",\"sampling\":\""
            << (c.beamFocus    ? "beams"
                : c.planeFocus ? "planes"
                : c.coneFocus  ? "cone"
                : c.prismFocus ? "prism"
                : c.focus      ? "hollow"
                               : "uniform")
            << "\",\"shifts\":" << shifts << ",\"low_depth\":" << c.lowDepth
            << ",\"coarse_flux\":" << c.coarseFlux << ",\"coarse_aperture\":" << c.coarseAperture
            << ",\"low_batch\":" << levels[0].batch << ",\"fine_batch\":" << levels[2].batch
            << ",\"max_low_count\":" << maxima[0] << ",\"max_fine_count\":" << maxima[2]
            << ",\"traced\":" << traced << ",\"rounds\":" << rounds << ",\"pointwise95\":";
        if (std::isfinite(worst))
            out << worst;
        else
            out << "null";
        out << ",\"lattice\":\""
            << (c.owen              ? "owen"
                : c.mbsLattice      ? "mbs"
                : c.extendedLattice ? "extended"
                                    : "balanced")
            << "\",\"allocation\":\"" << (c.individual ? "individual" : "shared")
            << "\",\"mirror_control\":" << (c.mirrorControl ? "true" : "false") << ",\"levels\":"
            << (c.restore ? 4
                : c.three ? 3
                          : 2);
        if (d.cpu) out << ",\"cpu_lanes\":" << hostLanes;
        if (c.pairBins)
            out << ",\"pair_bins\":" << c.pairBins << ",\"pair_depth\":" << c.pairDepth
                << ",\"pair_fine_depth\":" << c.pairFineDepth << ",\"pair_cells\":"
                << (pairs.rays.size + finePairs.rays.size + pairs.tilted.rows.size +
                    finePairs.tilted.rows.size)
                << ",\"pair_ms\":" << (pairs.setupMs + finePairs.setupMs)
                << ",\"matched_bins\":" << pairs.tilted.matchedBins + finePairs.tilted.matchedBins
                << ",\"fan_bins\":" << pairs.tilted.fanBins + finePairs.tilted.fanBins
                << ",\"pair_slices\":" << c.fanSlices()
                << ",\"half_turn_bins\":" << pairs.tilted.turnBins + finePairs.tilted.turnBins;
        if (c.restore)
            out << ",\"restore_weak\":true,\"max_restored_count\":" << maxima[3]
                << ",\"restored_batch\":" << levels[3].batch << ",\"min_restored\":" << c.minRestored;
        if (c.three)
            out << ",\"mid_depth\":" << c.midDepth << ",\"mid_flux\":" << c.midFlux
                << ",\"mid_aperture\":" << c.midAperture << ",\"max_middle_count\":" << maxima[1]
                << ",\"middle_batch\":" << levels[1].batch;
        if (!c.state.empty())
            out << ",\"previous_traced\":" << priorTraced << ",\"previous_at_limit\":" << priorLimit
                << ",\"integration_cumulative_ms\":" << priorMs + integratedMs;
        const bool passed = worst <= c.target;
        out << ",\"convergence_scope\":\"" << (c.adaptive ? "orientation" : "fixed_plan")
            << (!depthTrials.empty() ? "_and_depth_probes"
                : c.automatic        ? "_and_exhaustion"
                                     : "_only")
            << "\",\"depth_status\":\""
            << (!depthTrials.empty() ? (depthPassed() ? "passed" : "unresolved")
                : c.automatic        ? "exhausted"
                                     : "unchecked")
            << "\",\"depth_checked\":" << (!depthTrials.empty() ? "true" : "false");
        if (!depthTrials.empty())
            out << ",\"depth_passed\":" << (depthPassed() ? "true" : "false") << ",\"depth_sampling\":\""
                << (c.depthReturns ? "returns" : "native") << "\""
                << ",\"depth_seed\":" << checkSeed() << ",\"depth_samples\":" << c.depthSamples
                << ",\"depth_mode\":\"" << (c.shareDepth() ? "shared" : "replay") << "\""
                << ",\"depth_traced\":" << checkedIncidences << ",\"depth_check_ms\":" << depthMs
                << ",\"depth_rtol\":" << c.depthTolerance << ",\"depth_upper\":" << depthWorst
                << ",\"depth_candidate\":" << (depthCandidate >= 0 ? std::to_string(depthCandidate) : "null")
                << ",\"depth_comparisons\":" << depthTrials.size()
                << ",\"depth_max_checked\":" << c.depthChecks.back();
        if (c.adaptive)
            out << ",\"rtol\":" << c.target << ",\"orientation_converged\":" << (passed ? "true" : "false")
                << ",\"converged\":" << (passed && (depthTrials.empty() || depthPassed()) ? "true" : "false");
    }
};
} // namespace eik
