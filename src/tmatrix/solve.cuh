#pragma once
#include "build.cuh"
#include <random>

namespace eik::tm {
inline void describe(std::ostream& out, const Config& c, const Plan& plan) {
    out << std::setprecision(17) << "\"format\":\"FEM-T1\",";
    plan.report(out);
    out << ",\"coefficient_bytes\":" << (c.mixed ? 8 : 16)
        << ",\"value_bytes\":" << plan.count * (c.mixed ? 8 : 16) << ",\"ka\":" << c.sizes.front()
        << ",\"wavelength_um\":" << c.lambda << ",\"index\":" << c.n << ",\"kappa\":" << c.kappa
        << ",\"diffraction\":\"" << (c.projected ? "projected" : "surface") << "\",\"depth_cap\":" << c.depth
        << ",\"auto_depth\":" << int(c.automatic) << ",\"cutoff\":" << c.tau << ",\"min_flux\":" << c.minFlux
        << ",\"min_aperture\":" << c.minAperture;
    out << ",\"trace_precision\":\"" << (c.mixedTrace ? "mixed" : "double") << "\"";
    if (c.kappa > 0.)
        out << ",\"absorption\":\"" << (c.centroidAbsorption ? "centroid" : "integrated") << "\"";
    if (c.rosette) out << ",\"bullet_links\":" << c.mesh.bullet.size();
    if (c.mesh.present() && c.projected) out << ",\"shadow\":\"" << c.shadow << "\"";
    if (!c.mesh.present() && c.mu == 0.) out << ",\"caps\":\"" << (c.wholeCaps ? "whole" : "split") << "\"";
    if (c.mesh.present())
        out << ",\"shape\":\"mesh\",\"faces\":" << c.mesh.polygonCount;
    else
        out << ",\"shape\":\"" << (c.scice ? "scice-column" : "hexagonal-column") << "\",\"mu\":" << c.mu
            << ",\"D_over_H\":" << c.diameter;
}
// The file has one variable-length JSON line, a band directory, a column
// permutation and the coefficients. Do not ignore the directory on SSD.
inline double payloadBytes(const Config& c, const Plan& p) {
    double columns = 2. * p.rin * (p.rin + 2.);
    return sizeof(Band) * p.bandCount + sizeof(int) * columns + p.count * (c.mixed ? 8. : 16.);
}

inline int preview(const Config& c, double req) {
    Plan plan(c, req);
    const int parts = std::max(1, c.tm.orderParts);
    Plan peak = plan;
    peak.count = 0.;
    bool indexable = true;
    for (const auto& block : plan.partitions(parts)) {
        indexable &= block.indexable(c.tm.construct());
        if (block.count > peak.count) peak = block;
    }
    std::cout << "{\"dry_run\":true,";
    describe(std::cout, c, plan);
    double ring = bytesPerRing(plan, c);
    std::cout << ",\"ring_bytes\":" << ring << ",\"wave_cache_gib\":" << ring * plan.ni / (1u << 30);
    std::cout << ",\"order_parts\":" << parts
              << ",\"peak_coefficients\":" << (c.tm.construct() ? peak.count : 0.);
    std::cout << ",\"constructed\":" << int(c.tm.construct()) << ",\"saved\":" << int(!c.tm.meanOnly);
    bool construct = c.tm.construct();
    const double rows = 2. * plan.rout * (plan.rout + 2.);
    const double cols = 2. * plan.rin * (plan.rin + 2.);
    double matrix = construct ? payloadBytes(c, peak) : 0.;
    const double resident = (construct ? matrix - sizeof(int) * cols : 0.) +
                            sizeof(ModeKey) * (construct ? std::max(rows, cols) : rows);
    double build = 0.;
    if (!c.transparent()) {
        const double pair = c.mixed ? sizeof(Polar<float>) : sizeof(Polar<double>);
        // Include one polar slab. Device work queues, FFT workspace and
        // variable-size paths can only increase the actual peak.
        build = rows * pair * (plan.no + plan.ph) + 2. * plan.no * plan.no * sizeof(Detector);
        if (c.tm.waveCacheMiB) build += ring;
        if (construct)
            build +=
                (cols * (parts > 1 ? 1 : plan.ni) + peak.bandCount) * pair + peak.tileCount * sizeof(Tile);
    }
    std::cout << ",\"indexable\":" << (indexable ? "true" : "false")
              << ",\"file_payload_bytes\":" << (c.tm.meanOnly ? 0. : matrix)
              << ",\"minimum_buffer_bytes\":" << resident + build << "}\n";
    return 0;
}
inline std::filesystem::path destination(const Config& c) {
    return c.output.parent_path() / (c.output.stem().string() + "_T.femt");
}
template <class T> void save(const Matrix<T>& m, const Config& c) {
    namespace fs = std::filesystem;
    static_assert(sizeof(int) == 4 && sizeof(Band) == 20 && sizeof(Complex<T>) == 2 * sizeof(T));
    int one = 1;
    if (*reinterpret_cast<char*>(&one) != 1)
        throw std::runtime_error("T storage requires little-endian data");
    auto path = destination(c), tmp = path;
    tmp += ".part-" + std::to_string(std::random_device{}());
    try {
        std::ofstream out;
        out.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        out.open(tmp, std::ios::binary);
        out << "{";
        describe(out, c, m.plan);
        out << ",\"bands\":" << m.layout.bands.size() << ",\"ids\":" << m.layout.columns.size() << "}\n";
        out.write(reinterpret_cast<const char*>(m.layout.bands.data()), m.layout.bands.size() * sizeof(Band));
        out.write(reinterpret_cast<const char*>(m.layout.columns.data()),
                  m.layout.columns.size() * sizeof(int));
        std::vector<Complex<T>> stage(std::min(m.layout.count, 1 << 20));
        for (int p = 0; p < m.layout.count;) {
            auto* src = m.value.p + p;
            int n = std::min(int(stage.size()), m.layout.count - p);
#ifdef __CUDACC__
            if (!m.device.cpu) {
                CUDA_OK(cudaMemcpy(stage.data(), src, n * sizeof(Complex<T>), cudaMemcpyDeviceToHost));
                src = stage.data();
            }
#endif
            for (int j = 0; j < n; ++j)
                if (!std::isfinite(src[j].r) || !std::isfinite(src[j].i))
                    throw std::runtime_error("nonfinite T-matrix coefficient");
            out.write(reinterpret_cast<const char*>(src), n * sizeof(Complex<T>));
            p += n;
        }
        out.close();
        fs::rename(tmp, path);
    } catch (...) {
        std::error_code ec;
        fs::remove(tmp, ec);
        throw;
    }
    std::cerr << "T-matrix: " << path << '\n';
}
template <class T, class Output>
int solve(const Config& c, Device& d, double req, const Shape* s, Output& out, Clock::time_point start) {
    namespace fs = std::filesystem;
    Plan p(c, req);
    int parts = std::max(1, c.tm.orderParts);
    auto groups = p.partitions(parts);
    for (const auto& group : groups) group.check(c.tm.construct());
    if (!c.tm.meanOnly) {
        auto dir = c.output.parent_path();
        if (dir.empty()) dir = ".";
        fs::create_directories(dir);
        if (fs::space(dir).available < payloadBytes(c, p))
            throw std::runtime_error("insufficient space for T-matrix payload, try --mean-only");
    }
    Timing t;
    Transport stats;
    double peak = 0.;
    std::vector<Mueller> check(c.tm.checkLin || c.tm.nodal ? c.theta.size() : 0);
    double truncation = 0.;
    WaveCache<T> cache(d, p, c);
    double init = ms(start);
    for (int u = 0; u < parts; ++u) {
        const auto& sub = groups[u];
        if (c.tm.construct()) peak = std::max(peak, sub.count);
        if (parts > 1)
            std::cerr << "Order partition " << u + 1 << "/" << parts << " (" << sub.count << " entries)\n";
        Matrix<T> m(d, sub, c.tm.construct());
        if (c.transparent()) {
            if (m.value.size) m.value.clear();
        } else
            assemble(m, c, req, s, t, stats, check, cache);
        if (!c.tm.meanOnly) {
            auto before = Clock::now();
            save(m, c);
            t.save = ms(before);
        }
        if (!c.tm.buildOnly && !c.tm.nodal) {
            if (!u)
                average(m, c, t, out.sums);
            else {
                std::vector<Mueller> a(c.theta.size());
                average(m, c, t, a);
                for (size_t j = 0; j < a.size(); j++)
                    for (int i = 0; i < 16; ++i) out.sums[j].m[i] += a[j].m[i];
            }
        }
    }
    if (!c.tm.buildOnly) {
        if (c.tm.nodal) out.sums = std::move(check);
        if (c.tm.checkLin) {
            Config copy = c;
            copy.output = c.output.parent_path() / (c.output.stem().string() + "_nodal.csv");
            Output control(copy);
            control.sums = std::move(check);
            control.write();
            for (size_t j = 0; j < c.theta.size(); j++) {
                Mueller a = out.sums[j], b = control.sums[j];
                a.isotropic_symmetry(c.theta[j], c.domain.mirror);
                b.isotropic_symmetry(c.theta[j], c.domain.mirror);
                if (b.m[0] > 0.)
                    for (int i = 0; i < 16; ++i)
                        truncation = std::max(truncation, std::abs(a.m[i] - b.m[i]) / b.m[0]);
            }
            std::cerr << "Input projection difference: " << 100. * truncation << "% of nodal M11\n";
        }
        out.write();
        std::cerr << "Mueller: " << c.output << '\n';
    }
    if (stats.remaining) std::cerr << "Fixed depth left " << stats.remaining << " final patches.\n";
    std::cout << "{\"backend\":\"" << (d.cpu ? "cpu" : "cuda") << "\",";
    describe(std::cout, c, p);
    cache.report(std::cout);
    std::cout << ",\"incident_fft_parts\":" << t.ringParts << ",\"outgoing_blas_parts\":" << t.polarParts;
    const int64_t evaluations = c.transparent() ? 0 : (int64_t(parts) * p.ni - cache.stats.reads) * p.ph;
    std::cout << ",\"incident_evaluations\":" << evaluations;
    std::cout << ",\"order_parts\":" << parts << ",\"peak_coefficients\":" << peak;
    if (c.tm.checkLin) std::cout << ",\"input_projection_delta\":" << truncation;
    std::cout << ",\"constructed\":" << int(c.tm.construct()) << ",\"nodal\":" << int(c.tm.nodal)
              << ",\"nodal_ms\":" << t.nodal;
    std::cout << ",\"averaged\":" << int(!c.tm.buildOnly) << ",\"saved\":" << int(!c.tm.meanOnly)
              << ",\"theta_points\":" << c.theta.size() << ",\"dimensionless\":" << int(c.dimensionless)
              << ",\"front\":" << t.front << ",\"batch\":" << t.batch << ",\"build_slab\":" << t.slab
              << ",\"mean_slab\":" << t.meanSlab << ",\"modes\":" << stats.modes
              << ",\"orbit_steps\":" << stats.orbit << ",\"at_limit\":" << stats.remaining
              << ",\"host_fallback_batches\":" << stats.fallbackBatches
              << ",\"peak_buffers_MiB\":" << double(d.peak) / 1048576. << ",\"startup_ms\":" << init
              << ",\"field_ms\":" << t.field << ",\"outgoing_ms\":" << t.projectOut
              << ",\"incident_ms\":" << t.projectIn << ",\"mean_ms\":" << t.mean << ",\"save_ms\":" << t.save
              << ",\"total_ms\":" << ms(start) << "}\n";
    return 0;
}
} // namespace eik::tm
