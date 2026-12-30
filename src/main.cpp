#include "cli.hpp"
#include "multilevel.hpp"
#include "tmatrix/solve.cuh"
#include "tmatrix/restore.cuh"
#include <optional>
#include <chrono>
#include <omp.h>
#include <iomanip>

namespace eik {
struct Output {
    const Config& cfg;
    std::vector<Mueller> sums;
    std::vector<Jones> amplitudes;
    explicit Output(const Config& c) : cfg(c) {
        size_t n = c.sizes.size() * c.theta.size();
        if (n > 10000000) throw std::invalid_argument("split the output into fewer sizes or angles");
        sums.resize(n);
        if (c.jones) amplitudes.resize(n);
    }
    void add(size_t index, Jones j) {
        if (!cfg.dimensionless) j = j * Z{cfg.lambda / (2. * pi), 0.};
        if (cfg.jones) amplitudes[index] = j;
        Mueller m = Mueller::from(j);
        for (int p = 0; p < 16; ++p) sums[index].m[p] += m.m[p];
    }
    void write() const {
        namespace fs = std::filesystem;
        if (!cfg.output.parent_path().empty()) fs::create_directories(cfg.output.parent_path());
        std::ofstream out, amp;
        out.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        out.open(cfg.output);
        out << std::setprecision(17) << "ka,theta_deg";
        for (int i = 1; i <= 4; ++i)
            for (int j = 1; j <= 4; ++j) out << ",M" << i << j;
        out << '\n';
        if (cfg.jones) {
            amp.exceptions(std::ios_base::badbit | std::ios_base::failbit);
            auto path = cfg.output.parent_path() / (cfg.output.stem().string() + "_jones.csv");
            amp.open(path);
            amp << std::setprecision(17) << "ka,theta_deg,pp_re,pp_im,ps_re,ps_im,sp_re,sp_im,ss_re,ss_im\n";
        }
        size_t idx = 0;
        double scale = cfg.multilevel() ? 1. : 1. / (double(cfg.count) * cfg.azimuths);
        for (double ka : cfg.sizes)
            for (double angle : cfg.theta) {
                out << ka << ',' << angle;
                Mueller m = sums[idx];
                if (cfg.sweep) m.isotropic_symmetry(angle, cfg.domain.mirror);
                for (double x : m.m) {
                    double v = x * scale;
                    if (!std::isfinite(v)) throw std::runtime_error("nonfinite Mueller element");
                    out << ',' << v;
                }
                out << '\n';
                if (cfg.jones) {
                    const Jones& a = amplitudes[idx];
                    amp << ka << ',' << angle;
                    for (Z q : {a.a, a.b, a.c, a.d}) amp << ',' << q.r << ',' << q.i;
                    amp << '\n';
                }
                ++idx;
            }
        out.close();
        if (cfg.jones) amp.close();
    }
};
inline void compute(const Config& c, Device& d, const Shape& shape, const Shape* s, int batch, Output& out,
                    Transport& stats, Times& t) {
    // Identical media have zero scattered field. In particular a grazing
    // wave has a nonzero tangential trace but creates no interface event.
    if (c.transparent()) return;
    Sequence sequence(c);
    TraceRows rows(d);
#ifdef __CUDACC__
    std::vector<View> views;
    if (!d.cpu && c.sweep)
        for (size_t j = 0; j < c.theta.size(); ++j) views.push_back(View::at(c.theta[j], int(j)));
#endif
    for (int first = 0; first < c.count; first += batch) {
        int count = std::min(batch, c.count - first);
        auto start = Clock::now();
        std::vector<Light> lights;
        std::vector<double> phi;
        for (int i = 0; i < count; ++i) {
            auto pose = sequence(first + i);
            lights.push_back(pose.light);
            phi.push_back(pose.phi);
        }
        Buffer<Light> sun(d, count);
        sun.set(lights.data());
        bool convexPrism = c.wholeCaps && c.projected;
        int n = c.generalTrace()
                    ? importedTransport(c, d, s, lights, sun.p,
                                        Level{c.depth, batch, c.minFlux, c.minAperture}, rows, stats)
                : convexPrism ? prism(d, s, sun.p, count, c.depth, c.tau, rows, stats, c.minFlux,
                                      c.minAperture, faces, {}, c.tirCycles)
                              : propagate(d, s, sun.p, count, c.depth, c.tau, true, rows, stats, c.minFlux);
        if (c.automatic && stats.remaining)
            throw std::runtime_error(std::to_string(stats.remaining) +
                                     " patches still active at --max-depth " + std::to_string(c.depth) +
                                     ", raise the cap or set --depth explicitly");
        t.transport += ms(start);
        start = Clock::now();
        FarField far(d, s, rows, n, count, c.projected ? stats.lastDirect : 0, c.minAperture,
                     convexPrism || (c.generalTrace() && c.projected), sun.p, int(c.mesh.screen.size()),
                     rows.attenuation.p);
        d.sync();
        t.prepare += ms(start);
        start = Clock::now();
#ifdef __CUDACC__
        if (!d.cpu && c.sweep) {
            DeviceAverage avg(d, c.azimuths);
            std::vector<Rotation> rot;
            for (double p : phi) rot.push_back({cos(p), sin(p), 1., 0});
            Buffer<Mueller> reduced(d, out.sums.size());
            reduced.clear();
            const int nt = int(c.theta.size());
            for (size_t k = 0; k < c.sizes.size(); ++k)
                avg.integrate(far, sun.p, rot, views, nt, c.sizes[k] / shape.req,
                              c.dimensionless ? 1. : c.lambda / (2 * pi), c.mixed, reduced.p + k * nt, {},
                              c.domain.mirror);
            std::vector<Mueller> host(reduced.size);
            reduced.get(host.data(), reduced.size);
            for (size_t j = 0; j < host.size(); ++j)
                for (int p = 0; p < 16; ++p) out.sums[j].m[p] += host[j].m[p] * c.azimuths;
            t.diffraction += ms(start);
            continue;
        }
#endif
        std::vector<Detector> detectors;
        std::vector<Jones> values;
        const size_t directions = c.theta.size() * c.azimuths;
        for (size_t begin = 0; begin < directions;) {
            const int width = int(std::min<size_t>(256, directions - begin));
            detectors.clear();
            detectors.reserve(width * count);
            for (int j = 0; j < count; ++j)
                for (int q = 0; q < width; ++q) {
                    size_t id = begin + q;
                    double theta = c.theta[id % c.theta.size()] * pi / 180.;
                    double azimuth = phi[j] + 2. * pi * (id / c.theta.size()) / c.azimuths;
                    detectors.push_back(Detector::make(lights[j], theta, azimuth));
                }
            for (size_t k = 0; k < c.sizes.size(); ++k) {
                far.evaluate(detectors, width, c.sizes[k] / shape.req, values, c.mixed);
                for (int j = 0; j < count; ++j)
                    for (int q = 0; q < width; ++q) {
                        size_t index = k * c.theta.size() + (begin + q) % c.theta.size();
                        out.add(index, values[j * width + q]);
                    }
            }
            begin += width;
        }
        t.diffraction += ms(start);
    }
}
int run(const Config& c) {
    auto start = Clock::now();
    if (c.threads) omp_set_num_threads(c.threads);
    if (!c.tm.source.empty()) return tm::reaverage<Output>(c, start);
    Shape shape(c.n, c.diameter, c.mu, c.wholeCaps);
    if (c.tm.dry) return tm::preview(c, c.mesh.present() ? c.mesh.req : shape.req);
    Device d(c.cpu);
    int batch = c.batch ? c.batch : (c.cpu ? 1 : int(std::clamp<size_t>(d.budget / (32u << 20), 1, 128)));
    if (!c.multilevel()) batch = std::min(batch, c.count);
    Output out(c);
    Buffer<Shape> body(d, 1);
    Buffer<BulletLink> shared(d, c.mesh.bullet.size());
    Buffer<int> neighbors(d);
    Buffer<Rim> rims(d, c.mesh.rims.size());
    Buffer<Face> panels(d, c.mesh.present() ? c.mesh.panels.size() + c.mesh.screen.size()
                                            : (c.kappa > 0. && !d.cpu && c.projected ? faces : 0));
    if (!c.mesh.present() && panels.size) {
        for (int i = 0; i < faces; ++i) shape.f[i].hull = (c.mu == 0. || (i >= 6 && i < 12));
        panels.set(shape.f);
        shape.panels = panels.p;
    }
    if (c.mesh.present()) {
        if (c.mesh.screen.empty())
            panels.set(c.mesh.panels.data());
        else {
            // The screen lives outside [0,count). Only radiation can
            // access these virtual panels. No intersection tests see them.
            auto all = c.mesh.panels;
            all.insert(all.end(), c.mesh.screen.begin(), c.mesh.screen.end());
            panels.set(all.data());
        }
        if (!c.mesh.rims.empty()) rims.set(c.mesh.rims.data());
        shape.attach(panels.p, int(c.mesh.panels.size()), c.mesh.req, rims.p);
        if (!c.mesh.bullet.empty()) {
            shared.set(c.mesh.bullet.data());
            shape.bullet = shared.p;
        }
        if (!d.cpu && !c.mesh.neighbors.empty()) {
            auto flat = c.mesh.packedNeighbors();
            shape.pitch = c.mesh.transferFan() + 2;
            neighbors.resize(flat.size());
            neighbors.set(flat.data());
            shape.neighbors = neighbors.p;
        }
    }
    shape.kappa = c.kappa;
    shape.mixedTrace = c.mixedTrace;
    body.set(&shape);
    if (c.tm.enabled) {
        if (c.mixed) return tm::solve<float>(c, d, shape.req, body.p, out, start);
        return tm::solve<double>(c, d, shape.req, body.p, out, start);
    }
    Transport stats;
    Times t;
    double init = ms(start);
    std::optional<Integrator> integration;
    if (c.multilevel() && !c.transparent()) {
        integration.emplace(c, d, shape, body.p, stats, t, batch);
        integration->integrate(out.sums);
        integration->checkDepth(out.sums);
    } else
        compute(c, d, shape, body.p, batch, out, stats, t);
    out.write();
    if (integration) integration->save();
    std::cerr << "Mueller: " << c.output << '\n';
    if (stats.remaining)
        std::cerr << "Fixed depth left " << stats.remaining
                  << " final patches. Later interactions omitted.\n";
    std::cout << std::setprecision(16) << "{\"backend\":\"" << (d.cpu ? "cpu" : "cuda")
              << "\",\"orientations\":" << (integration ? integration->maxima[0] * shifts : c.count)
              << ",\"batch\":" << batch << ",\"phi_points\":" << c.azimuths
              << ",\"theta_points\":" << c.theta.size() << ",\"averaged\":" << int(c.sweep)
              << ",\"phi_offset_deg\":" << c.phi;
    if (integration) integration->report(std::cout);
    std::cout << ",\"trace_precision\":\"" << (c.mixedTrace ? "mixed" : "double") << "\"";
    if (c.rosette) std::cout << ",\"bullet_links\":" << c.mesh.bullet.size();
    if (!c.mesh.present() && c.mu == 0.)
        std::cout << ",\"caps\":\"" << (c.wholeCaps ? "whole" : "split") << "\"";
    if (c.scice) {
        const auto size = Dimensions::scice(c.sizes.front(), c.lambda);
        std::cout << ",\"shape\":\"scice-column\",\"height_um\":" << size.height
                  << ",\"diameter_um\":" << size.diameter;
    }
    if (c.mesh.present()) {
        if (c.projected) std::cout << ",\"shadow\":\"" << c.shadow << "\"";
        if (c.rosette) {
            std::cout << ",\"shape\":\"bullet-rosette\",\"rosette_joined\":" << (c.joined ? "true" : "false")
                      << ",\"shaft_over_diameter\":" << c.shaft / c.armDiameter
                      << ",\"tip_over_diameter\":" << c.tip / c.armDiameter;
        } else
            std::cout << ",\"shape\":\"mesh\"";
        std::cout << ",\"faces\":" << c.mesh.polygonCount << ",\"panels\":" << shape.count
                  << ",\"merged_faces\":"
                  << (c.mesh.rims.size() + std::count_if(c.mesh.panels.begin(), c.mesh.panels.end(),
                                                         [](const Face& f) { return f.hex; }))
                  << ",\"components\":" << c.mesh.components << ",\"convex\":" << int(c.mesh.convex)
                  << ",\"host_fallback_batches\":" << stats.fallbackBatches
                  << ",\"unit_um\":" << c.sizes.front() * c.lambda / (2. * pi * shape.req)
                  << ",\"mesh_transport\":\""
                  << (!d.cpu && c.projected ? (stats.fallbackBatches ? "cuda+cpu" : "cuda") : "cpu") << "\"";
    }
    if (c.sweep)
        std::cout << ",\"cosine_range\":" << c.domain.cosineRange
                  << ",\"gamma_range_deg\":" << c.domain.gammaRange * 180. / pi
                  << ",\"mirror\":" << int(c.domain.mirror);
    if (c.kappa > 0.)
        std::cout << ",\"absorption\":\"" << (c.centroidAbsorption ? "centroid" : "integrated") << "\"";
    if (c.transparent()) std::cout << ",\"transparent\":true";
    if (c.sweep)
        std::cout << ",\"seed\":" << c.seed;
    else
        std::cout << ",\"beta_deg\":" << c.beta << ",\"gamma_deg\":" << c.gamma;
    std::cout << ",\"auto_depth\":" << int(c.automatic) << ",\"depth_cap\":" << c.depth
              << ",\"diffraction\":\"" << (c.projected ? "projected" : "surface")
              << "\",\"dimensionless\":" << int(c.dimensionless) << ",\"index\":" << c.n
              << ",\"kappa\":" << c.kappa;
    if (!c.mesh.present()) std::cout << ",\"mu\":" << c.mu << ",\"D_over_H\":" << c.diameter;
    std::cout << ",\"wavelength_um\":" << c.lambda << ",\"ka\":[";
    for (size_t k = 0; k < c.sizes.size(); ++k) std::cout << (k ? "," : "") << c.sizes[k];
    std::cout << "],\"precision\":\"" << (c.mixed ? "mixed" : "double") << "\",\"min_flux\":" << c.minFlux
              << ",\"min_aperture\":" << c.minAperture << ",\"cutoff\":" << c.tau
              << ",\"modes\":" << stats.modes << ",\"depth\":" << stats.depth
              << ",\"at_limit\":" << stats.remaining << ",\"tir\":" << stats.tir
              << ",\"orbit_steps\":" << stats.orbit << ",\"resident_steps\":" << stats.resident
              << ",\"parallel_steps\":" << stats.parallel
              << ",\"peak_buffers_MiB\":" << double(d.peak) / 1048576. << ",\"startup_ms\":" << init
              << ",\"transport_ms\":" << t.transport << ",\"prepare_ms\":" << t.prepare
              << ",\"diffraction_ms\":" << t.diffraction << ",\"total_ms\":" << ms(start) << "}\n";
    if (c.adaptive && integration && integration->worst > c.target) return 3;
    if (integration && !c.depthChecks.empty() && !integration->depthPassed()) return 4;
    return 0;
}
} // namespace eik
int main(int argc, char** argv) try {
    return eik::run(eik::Config(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "fem: " << e.what() << '\n';
    return 1;
}
