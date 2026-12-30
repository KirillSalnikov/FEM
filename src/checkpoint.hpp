#pragma once
#include "cli.hpp"
#include "lattice.hpp"
#include <iomanip>

namespace eik {
// Checkpoints contain only sums of Mueller elements over dyadic prefixes.
// No per-ray geometry is serialized. Use native doubles and an explicit
// schema tag. Refuse changes that would alter any individual quadrature node.
inline std::string runIdentity(const Config& c) {
    std::ostringstream s;
    s << (c.restore ? "FEM-ML-3" : "FEM-ML-2");
    if (c.kappa > 0.)
        s << "-loss1-" << std::setprecision(17) << c.kappa << '-' << c.centroidAbsorption << '-';
    if (!c.useSymmetry) s << "-sphere";
    if (c.mesh.present()) {
        // Removing intermediate partitions in clear segments can alter
        // area thresholds even when the unscreened integrals are equal.
        if (!c.mesh.convex) s << "-visibility2";
        if (c.bulletOp) s << "-bullet1";
        s << "-mesh " << std::hexfloat << c.mesh.req << ' ' << c.mesh.panels.size() << ' '
          << c.domain.cosineRange << ' ' << c.domain.gammaRange << ' ' << c.domain.mirror;
        for (auto& f : c.mesh.panels) {
            for (Vec v : {f.a, f.u, f.v}) s << ' ' << v.x << ' ' << v.y << ' ' << v.z;
            s << ' ' << f.tri;
            if (f.rim >= 0) {
                auto& rim = c.mesh.rims[f.rim];
                s << " rim " << rim.count;
                for (int i = 0; i < rim.count; ++i) s << ' ' << rim.v[i].x << ' ' << rim.v[i].y;
            }
            if (c.mirrorControl) s << ' ' << f.hull << ' ' << f.subdivided;
        }
    }
    if (c.mixedTrace) s << "-mt1";
    if (c.shadow == "convex-hull") s << "-h";
    if (c.owen) s << "-owen";
    if (c.extendedLattice) s << "-e";
    if (c.mirrorControl) s << "-m";
    if (c.pairBins && (c.mu > 0. || c.mesh.present()))
        s << (c.mu > 0. ? "-hollow-v2" : c.cornerPairs() ? "-corners-v1" : "-facets-v1");
    if (c.fanSlices() &&
        std::any_of(c.theta.begin(), c.theta.end(), [](double x) { return x >= 118. && x < 170.; }))
        s << "-fan-v1-" << c.fanSlices();
    if (c.pairBins) s << "-pairs-v1-" << c.pairBins << '-' << c.pairDepth << '-' << c.pairFineDepth;
    if (c.beamFocus) s << "-b1";
    if (c.coneFocus) s << "-cone2";
    if (c.planeFocus) s << "-planes1";
    if (c.individual) s << "-i";
    s << ' ' << std::hexfloat << c.n << ' ' << c.mu << ' ' << c.diameter << ' ' << c.sizes.front() << ' '
      << c.lambda << ' ' << c.dimensionless << ' ' << c.wholeCaps << ' ' << c.projected << ' ' << c.seed
      << ' ' << c.azimuths << ' ' << c.mbsLattice << ' ' << c.focus << ' ' << c.prismFocus << ' ' << c.three
      << ' ' << c.automatic << ' ' << c.lowDepth << ' ' << c.midDepth << ' ' << c.depth << ' ' << c.tau << ' '
      << c.coarseFlux << ' ' << c.coarseAperture << ' ' << c.midFlux << ' ' << c.midAperture << ' '
      << c.minFlux << ' ' << c.minAperture << ' ' << c.mixed << ' ' << c.cpu << ' ' << c.theta.size();
    for (double a : c.theta) s << ' ' << a;
    s << '\n';
    return s.str();
}

class StateFile {
    std::fstream f;
    uint64_t checksum = 14695981039346656037ull;
    void update(const char* x, size_t n) {
        for (size_t j = 0; j < n; ++j) {
            checksum ^= static_cast<unsigned char>(x[j]);
            checksum *= 1099511628211ull;
        }
    }

  public:
    bool extendThree = false;
    StateFile(const std::filesystem::path& path, bool write, const Config& c) {
        f.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        f.open(path, std::ios::binary | (write ? std::ios::out | std::ios::trunc : std::ios::in));
        const auto key = runIdentity(c);
        if (write)
            f.write(key.data(), key.size());
        else {
            std::string actual(key.size(), ' ');
            f.read(actual.data(), actual.size());
            // The first three levels are unchanged. Only a strictly
            // matching three-level checkpoint may acquire a fourth level.
            if (key != actual && c.restore) {
                std::string old = key;
                old.replace(0, 8, "FEM-ML-2");
                extendThree = (actual == old);
            }
            if (key != actual && !extendThree)
                throw std::runtime_error("checkpoint does not match the optical model, sampling, or grid");
        }
    }
    template <typename T> void put(const T& value) {
        static_assert(std::is_trivially_copyable<T>::value);
        auto p = reinterpret_cast<const char*>(&value);
        update(p, sizeof(T));
        f.write(p, sizeof(T));
    }
    template <typename T> T get() {
        static_assert(std::is_trivially_copyable<T>::value);
        T v;
        auto p = reinterpret_cast<char*>(&v);
        f.read(p, sizeof(T));
        update(p, sizeof(T));
        return v;
    }
    void close(bool writing) {
        if (writing)
            f.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
        else {
            uint64_t expected;
            f.read(reinterpret_cast<char*>(&expected), sizeof(expected));
            if (checksum != expected || f.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("damaged orientation checkpoint");
        }
        f.close();
    }
};

inline void saveState(const Config& c, const std::vector<Record>& rows, const std::vector<bool>& active,
                      long long traced, long long atLimit, double elapsed) {
    auto temp = c.state;
    temp += ".writing";
    if (!c.state.parent_path().empty()) std::filesystem::create_directories(c.state.parent_path());
    StateFile f(temp, true, c);
    f.put(c.maxSamples);
    f.put(c.target);
    f.put(traced);
    f.put(atLimit);
    f.put(elapsed);
    for (size_t i = 0; i < rows.size(); ++i) {
        f.put(uint8_t(active[i]));
        for (int id = 0; id < (c.restore ? 4 : 3); ++id) {
            const auto& level = rows[i].prefix[id];
            f.put(int(level.size()));
            for (const auto& [n, values] : level) {
                f.put(n);
                f.put(values);
            }
        }
    }
    f.close(true);
    std::filesystem::rename(temp, c.state);
}
inline void readState(const Config& c, std::vector<Record>& rows, std::vector<bool>& active,
                      std::vector<Counts>& target, long long& traced, long long& atLimit, double& elapsed) {
    StateFile f(c.state, false, c);
    const int cap = f.get<int>();
    const double rtol = f.get<double>();
    traced = f.get<long long>();
    atLimit = f.get<long long>();
    elapsed = f.get<double>();
    const bool reconsider = cap != c.maxSamples || rtol != c.target || f.extendThree;
    const bool four = c.restore && !f.extendThree;
    for (size_t j = 0; j < rows.size(); ++j) {
        auto& row = rows[j];
        active[j] = (f.get<uint8_t>() != 0) || reconsider;
        for (int id = 0; id < (four ? 4 : 3); ++id) {
            const int size = f.get<int>();
            if (size < 0 || size > 27 || ((size == 0) != (id == 1 && !c.three)))
                throw std::runtime_error("invalid level count in checkpoint");
            int prev = 0;
            for (int i = 0; i < size; ++i) {
                const int n = f.get<int>();
                if (!powerOfTwo(n) || n <= 0 || n > c.maxSamples || (i && n != 2 * prev))
                    throw std::runtime_error(
                        "invalid prefix or insufficient --max-orientations for checkpoint");
                row.prefix[id].emplace(n, f.get<Replicas>());
                prev = n;
            }
        }
        target[j] = {row.count(0), row.count(2), row.count(1), row.count(3)};
        if (!row.prefix[0].count(row.count(c.three ? 1 : 2)) ||
            (c.three && !row.prefix[1].count(row.count(2))) || (four && !row.prefix[2].count(row.count(3))))
            throw std::runtime_error("unpaired correction in checkpoint");
    }
    f.close(false);
}
} // namespace eik
