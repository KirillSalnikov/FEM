#pragma once
#include "mesh.hpp"
#include "plane_density.hpp"
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace eik {
inline constexpr const char* usage =
    R"(FEM | coherent diffraction by columns, six-bullet rosettes and imported meshes
  fem --particle 10 1 0.7 48.81407483429036 --k-eq 200 --ri 1.3116 0
      --wavelength-um 0.532 --beta 53.1 --gamma 13.7 --output results/column

Shape and material
  --obj FILE              closed, oriented polygonal OBJ surface
  --particle-file FILE     MBS polygon file. Geometry is checked independently
  --symmetry auto|none     average over a verified domain or the entire sphere
  --scice-column           solid column from ka and wavelength (one size)
  --mesh-panels split|whole  retain convex input faces of up to 8 vertices with whole
  --caps auto|split|whole  tessellate or merge planar hexagonal ends
  --particle 1 H D         solid column, diameter across opposite vertices
  --particle 3 H D [CAP]   six bullets, H = shaft, D = diameter, default 62 deg tips
  --bullet-operator on|off  reuse one rotated bullet and its transport maps (off)
  --rosette-joined         put all tips at the origin (otherwise tips 1 um from centre before scaling)
  --particle 10 H D A      hollow column, A = atan(mu H / D) in degrees
  --diameter R --mu M      alternative D/H and relative cavity depth (0.7, 0.8)
  --k-eq X | --ka X        k times equal-volume radius, overrides physical H
  --ka-list X,Y,...        reuse the transport at several sizes
  --wavelength-um W        vacuum wavelength in micrometres (0.532)
  --ri N K | --index N     relative index N+iK, K >= 0 (1.3116 0)
  --absorption integrated|centroid   Beer amplitude over each patch (integrated)
  Without size flags use H from --particle if given, or ka=200.

Illumination and detectors (all angles in degrees)
  --beta B --gamma G       fixed incidence (53.1, 13.7)
  --orientations N         isotropic average over N incidences, also --sweep
  --seed N                 shifts the orientation sequence (373)
  --phi F --phi-points P   scattering-plane azimuth and uniform replicas (0, 1)
  --theta-range LO HI      scattering interval (0 180), LO=HI for one angle
  --theta-points N         equally spaced including endpoints (181)
  --theta-grid-file PATH   alternatively read increasing theta values from text

Transition matrix (one size, default projected, depth 8)
  --tmatrix                project the Jones kernel and average the finite expansion
  --from-tmatrix FILE      average a saved FEM-T1 on a new theta grid, skipping ray tracing
  --lin L --lout L         incident and outgoing multipole orders
  --nt N --nphi P --nout M full incident grid N x P, outgoing grid M x 2M
  --build-only             construct and save the matrix without its average
  --mean-only              construct and average in memory, skip the matrix file
  --nodal-mean             use incident quadrature and analytic roll averaging
  --order-parts N          assemble disjoint Fourier differences in N passes (--tmatrix --mean-only)
  --wave-cache-mib N       limit host cache of outgoing waves (CUDA, --order-parts > 1)
  --cache-bits B           scale 32 fields, store 12 or 16 bits/component (opt in, mixed)
  --scaled-cache           shorthand for --cache-bits 16
  --check-lin              compute both means on the same rays, write _nodal.csv
  --dry-run                print orders and storage estimate before allocating
                           the default matrix file is <output stem>_T.femt

Isotropic orientation integration (one size, default projected, depth 24)
  --fullauto               adapt sample counts for each requested theta
  --depth-check auto|sweep|D1,D2   compare two, eight or specified depths above D
  --depth-mode auto|shared|replay   reuse each depth prefix unless beam-guided (auto)
                            (auto: about 1.25 D and 2 D, at least D+8)
  --depth-sampling native|returns  focus a hollow-column check crossing level 38
  --depth-samples N         paired incidences per shift (default 128, dyadic)
  --depth-rtol R            depth tolerance as a fraction of M11 (default --rtol)
  --min-plan FILE          minimum dyadic counts by angle in --fullauto (also --resume)
  --rtol R                 pointwise statistical target (0.01 means 1 percent)
  --max-orientations N     limit per shift, power of two (131072)
  --orientation-plan CSV   fixed counts per angle, e.g. a previous _plan.csv
  --lattice balanced|extended|mbs|owen   rank-1 or Owen-Sobol (default balanced)
  --allocation shared|individual    grow all active rows together or separately (shared)
  --mirror-control          specular control on prism walls or exposed mesh faces
  --pair-control N          analytic beam pairs for projected diffraction, N pilot bins
                            per family (try 64-128, implies --mirror-control)
  --pair-depth N            pilot reflection cap (default min(6,low depth))
  --pair-fine-depth N       build a separate pilot for higher levels
  --pair-slices N           transverse knots for 118 <= theta < 170 (0 off,
                            1 centre or odd 3..63, default at most 17)
  --pair-corners auto|on|off
                            mesh paths near backscatter (170..180 deg)
                            auto on assemblies with --pair-fine-depth >=3
                            try --pair-control 32 --pair-fine-depth 4
  --restore-weak            add a paired level without flux and aperture screens
                            to --fast --fullauto (keeps --cutoff and depth)
  --sampling auto|uniform|hollow|prism|cone|planes|beams
                            importance density (auto). For a rosette at
                            180 degrees try planes + --pair-control 32
      beams: convex, projected, CUDA mixed with 32 to 512 phi points
  --low-depth N            depth of the coupled control (4)
  --coarse-flux F          flux threshold for the control
  --coarse-aperture A      projected aperture threshold for the control
  --mid-depth N            depth for the middle level (default final depth)
  --mid-flux F             intermediate flux threshold (1e-5, three levels)
  --mid-aperture A         intermediate aperture threshold (2e-5)
  --seed N                 offset for the eight lattice shifts (373)
  --min-restored N         minimum unscreened prefix per shift with --restore-weak
                           in --fullauto (power of two, default min(128,cap))
  --checkpoint FILE        atomically save --fullauto after each round
  --resume FILE            resume compatible sums, update after each round
  --save-replicas          also write the eight independent estimates
  --phi-points P           power of two (64, or from the plan)
  A plan fixes the grid. It does not certify the target. An adaptive run
  reaching its sample cap without converging writes diagnostics and exits 3.
  A fixed depth alone tests orientation convergence only. --depth-check
  compares paired results at deeper truncations, writes _depth.csv and
  returns 4 for an unresolved depth if the orientation test passed.

Transport and output
  --diffraction surface    equivalent currents on physical facets (default)
  --diffraction projected  escaping waves plus the projected shadow
  --shadow MODE            projected shadow only. silhouette (default for files)
                           or convex-hull (default for --particle 3)
  --trace-precision double|mixed   CUDA Fresnel and shadow signs (double)
  --trace-cutoff-jones R   relative squared Jones norm, also --cutoff
                           1e-10 fixed, 1e-7 averaged over orientations
  --depth auto             continue until no patches survive (default)
  --max-depth N            fail if auto still has patches at this level (2048)
  --depth N                explicitly truncate at level N, also --max-reflections N
  --precision auto|double|mixed   CUDA aperture arithmetic (auto)
  --min-flux F             reject transfers below integrated flux F (default 0)
  --min-aperture A         omit weak projected apertures (default 0)
  --fast                   screened projected average, plus a third control
                           in --fullauto (1e-7 flux, 5e-6 aperture at the end)
  --backend cpu|cuda       CPU binary defaults to cpu, CUDA binary to cuda
  --tir-cycles auto|on|off  chain deep reflections, using six-bounce powers
                           (projected solid prism with whole caps only)
  --batch N                maximum number of simultaneous incidences
  --threads N              CPU workers for transport and diffraction (OpenMP)
  --output PATH            directory or .csv file (default mueller.csv)
  --jones                  also write complex amplitudes for a single plane
  --dimensionless          write kF and k^2 M instead of F [um] and M [um^2/sr]
  --help                   print this help
)";
inline double number(const std::string& arg) {
    char* end = nullptr;
    errno = 0;
    double v = std::strtod(arg.c_str(), &end);
    if (errno == ERANGE || end == arg.c_str() || *end || !std::isfinite(v))
        throw std::invalid_argument("invalid number: " + arg);
    return v;
}
inline int integer(const std::string& arg, int lo, int hi) {
    double x = number(arg);
    if (x < lo || x > hi || x != int(x))
        throw std::invalid_argument("expected integer from " + std::to_string(lo) + " to " +
                                    std::to_string(hi) + ", got " + arg);
    return int(x);
}
struct Counts {
    int coarse = 0, fine = 0, middle = 0, restored = 0;
    int at(int level) const {
        return level == 0 ? coarse : level == 1 ? middle : level == 2 ? fine : restored;
    }
};
inline bool powerOfTwo(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}
struct TRequest {
    bool enabled = false, buildOnly = false, meanOnly = false, dry = false;
    bool nodal = false, checkLin = false;
    int waveCacheMiB = 0, cacheBits = 0;
    std::filesystem::path source;
    bool construct() const { return !(meanOnly && nodal); }
    int lin = 0, lout = 0, nt = 0, nphi = 0, nout = 0, orderParts = 0;
};
struct Config {
    TRequest tm;
    bool adaptive = false, saveReplicas = false, focus = false;
    int maxSamples = 131072, lowDepth = 4, minRestored = 0;
    int pairBins = 0, pairDepth = -1, pairFineDepth = -1;
    std::string depthMode = "auto";
    bool shareDepth() const { return depthMode == "shared" || (depthMode == "auto" && !beamFocus); }
    bool depthReturns = false;
    int depthSamples = 128;
    std::vector<int> depthChecks;
    double depthTolerance = 0.;
    int pairCorners = -1, pairSlices = -1;
    int fanSlices() const {
        if (!cornerPairs() || std::max(pairDepth, pairFineDepth) < 4) return 0;
        if (pairSlices >= 0) return pairSlices;
        // Bound storage for a dense azimuthal pilot. Independent of
        // host and device memory, so a saved plan is reproducible.
        return 2 * std::min(8, 512 / pairBins) + 1;
    }
    double target = .01, coarseFlux = 0., coarseAperture = 0.;
    std::string plan;
    bool minimumPlan = false;
    Mesh mesh;
    Domain domain;
    bool useSymmetry = true;
    bool restore = false;
    bool three = false, mbsLattice = false, prismFocus = false, beamFocus = false, coneFocus = false;
    bool planeFocus = false;
    bool owen = false, extendedLattice = false, individual = false, mirrorControl = false;
    int midDepth = -1;
    double midFlux = 1.e-5, midAperture = 2.e-5;
    std::vector<Counts> counts;
    bool cornerPairs() const {
        return pairBins && mesh.present() && mesh.panels.size() <= 256 &&
               (pairCorners == 1 || (pairCorners < 0 && !mesh.neighbors.empty() && pairFineDepth >= 3));
    }
    bool multilevel() const { return adaptive || !plan.empty(); }
    void readPlan() {
        std::ifstream in(plan);
        std::string line;
        if (!std::getline(in, line)) throw std::invalid_argument("cannot read orientation plan: " + plan);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        bool four = line == "theta_deg,N_level0,N_level1,N_level2,N_level3,phi_points";
        if (restore != four) throw std::invalid_argument("use --restore-weak with a four-level plan only");
        three = four || line == "theta_deg,N_level0,N_level1,N_level2,phi_points";
        if (!three && line != "theta_deg,N_level0,N_level1,phi_points")
            throw std::invalid_argument(
                "expected columns theta_deg,N_level0,N_level1[,N_level2[,N_level3]],phi_points");
        while (std::getline(in, line)) {
            if (std::count(line.begin(), line.end(), ',') != (four ? 5 : three ? 4 : 3))
                throw std::invalid_argument("wrong field count in orientation plan");
            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream row(line);
            std::string t, a, b, h, p, r, more;
            if (!(row >> t >> a) || (three && !(row >> h)) || !(row >> b) || (four && !(row >> r)) ||
                !(row >> p) || row >> more)
                throw std::invalid_argument("invalid orientation plan row");
            const int mid = three ? integer(h, 1, 67108864) : 0;
            const int raw = four ? integer(r, 1, 67108864) : 0;
            double x = number(t);
            const int n = integer(a, 1, 67108864), m = integer(b, 1, 67108864), k = integer(p, 1, 65536);
            if (x < 0. || x > 180. || (!theta.empty() && x <= theta.back()) || theta.size() >= 8192)
                throw std::invalid_argument(
                    "expected at most 8192 strictly increasing theta angles in [0,180]");
            if (!powerOfTwo(n) || !powerOfTwo(m) || m > n || !powerOfTwo(k) ||
                (four && (!powerOfTwo(raw) || raw > m)) || (three && (!powerOfTwo(mid) || mid > n)) ||
                (!theta.empty() && azimuths != k))
                throw std::invalid_argument("expected dyadic N1,N2 <= N0, N3 <= N2 and constant dyadic phi");
            theta.push_back(x);
            counts.push_back({n, m, mid, raw});
            azimuths = k;
        }
        if (in.bad() || theta.empty()) throw std::invalid_argument("empty or unreadable orientation plan");
    }

    double diameter = .7, mu = .8, n = 1.3116, kappa = 0., lambda = .532, tau = 1.e-10;
    double minFlux = 0., minAperture = 0.;
    std::string precision = "auto";
    int tirCycles = -1;
    bool fast = false, mixed = false, scice = false, wholeCaps = false;
    double beta = 53.1, gamma = 13.7, phi = 0.;
    std::vector<double> sizes, theta;
    int threads = 0, count = 1, batch = 0, seed = 373, azimuths = 1, depth = 2048;
    std::string shadow;
    bool mixedTrace = false;
    bool rosette = false, joined = false, bulletOp = false;
    double tip = 0., shaft = 0., armDiameter = 0.;
    bool projected = false, dimensionless = false, sweep = false, automatic = true, jones = false;
#ifdef __CUDACC__
    bool cpu = false;
#else
    bool cpu = true;
#endif
    bool resume = false;
    std::filesystem::path state;
    std::filesystem::path output = "mueller.csv";
    bool centroidAbsorption = false;
    bool transparent() const { return n == 1. && kappa == 0.; }
    bool generalTrace() const { return mesh.present() || kappa > 0.; }
    explicit Config(int argc, char** argv) {
        std::string depthProbe;
        bool depthParams = false, explicitDepthTolerance = false;
        bool explicitModel = false, explicitDepth = false, phiSet = false, controlFlux = false,
             controlArea = false, autoSetting = false, mlSetting = false, azimuthSet = false;
        std::string sampling = "auto", caps = "auto", panelMode;
        bool fluxSet = false, apertureSet = false, midSet = false;
        bool explicitCutoff = false, fixed = false, ratio = false, particle = false, cap = false,
             grid = false, uniform = false;
        double height = 0., start = 0., stop = 180.;
        int points = 181;
        std::string filename, meshFile, rebuildOption;
        bool obj = false;
        for (int i = 1; i < argc; ++i) {
            const std::string k = argv[i];
            if (k != "--from-tmatrix" && k != "--theta-range" && k != "--theta-points" && k != "--ntheta" &&
                k != "--theta-grid-file" && k != "--output" && k != "--backend" && k != "--threads" &&
                k != "--precision" && k != "--dimensionless")
                rebuildOption = k;
            auto next = [&]() -> std::string {
                if (++i >= argc) throw std::invalid_argument("missing value after " + k);
                return argv[i];
            };
            auto real = [&]() { return number(next()); };
            if (k == "--help" || k == "-h") {
                std::cout << usage;
                std::exit(0);
            } else if (k == "--from-tmatrix") {
                if (!tm.source.empty()) throw std::invalid_argument("specify one T-matrix file");
                tm.source = next();
                if (tm.source.empty()) throw std::invalid_argument("empty T-matrix path");
                tm.enabled = tm.meanOnly = true;
            } else if (k == "--tmatrix") {
                tm.enabled = true;
            } else if (k == "--lin" || k == "--lout" || k == "--nt" || k == "--nphi" || k == "--nout") {
                int val = integer(next(), 1, 1000000);
                if (k == "--lin")
                    tm.lin = val;
                else if (k == "--lout")
                    tm.lout = val;
                else if (k == "--nt")
                    tm.nt = val;
                else if (k == "--nphi")
                    tm.nphi = val;
                else
                    tm.nout = val;
            } else if (k == "--scaled-cache" || k == "--cache-bits") {
                int bits = k == "--scaled-cache" ? 16 : integer(next(), 12, 16);
                if ((bits != 12 && bits != 16) || (tm.cacheBits && tm.cacheBits != bits))
                    throw std::invalid_argument("choose --cache-bits 12 or --cache-bits 16");
                tm.cacheBits = bits;
            } else if (k == "--wave-cache-mib") {
                tm.waveCacheMiB = integer(next(), 1, 1 << 26);
            } else if (k == "--order-parts") {
                tm.orderParts = integer(next(), 1, 4096);
            } else if (k == "--nodal-mean") {
                tm.nodal = true;
            } else if (k == "--check-lin") {
                tm.checkLin = true;
            } else if (k == "--mean-only") {
                tm.meanOnly = true;
            } else if (k == "--build-only") {
                tm.buildOnly = true;
            } else if (k == "--dry-run") {
                tm.dry = true;
            } else if (k == "--obj" || k == "--particle-file") {
                if (!meshFile.empty()) throw std::invalid_argument("specify one mesh");
                obj = k == "--obj";
                meshFile = next();
                if (meshFile.empty()) throw std::invalid_argument("empty mesh path");
            } else if (k == "--symmetry") {
                auto v = next();
                if (v != "auto" && v != "none") throw std::invalid_argument("expected auto or none symmetry");
                useSymmetry = v == "auto";
            } else if (k == "--scice-column" || k == "--sciice-column") {
                scice = true;
            } else if (k == "--caps") {
                caps = next();
            } else if (k == "--rosette-joined") {
                joined = true;
            } else if (k == "--particle") {
                if (particle) throw std::invalid_argument("specify one particle");
                particle = true;
                int type = integer(next(), 1, 10);
                if (type != 1 && type != 3 && type != 10)
                    throw std::invalid_argument("supported particle types are 1, 3 and 10");
                height = real();
                if (height <= 0.) throw std::invalid_argument("H must be positive");
                double D = real();
                if (type == 3) {
                    rosette = true;
                    armDiameter = D;
                    shaft = height;
                    tip = i + 1 < argc && argv[i + 1][0] != '-' ? real()
                                                                : D * sqrt(3.) * tan(62. * pi / 180.) * .25;
                    continue;
                }
                diameter = D / height;
                double angle = type == 10 ? real() : 0.;
                if (angle < 0. || angle >= 90.) throw std::invalid_argument("cavity angle must be in [0,90)");
                mu = diameter * tan(angle * pi / 180.);
            } else if (k == "--diameter") {
                ratio = true;
                diameter = real();
            } else if (k == "--mu") {
                ratio = true;
                mu = real();
            } else if (k == "--k-eq" || k == "--ka" || k == "--ka-list") {
                if (!sizes.empty()) throw std::invalid_argument("use one size option");
                std::string line = next();
                if (k == "--ka-list") {
                    if (line.empty() || line.back() == ',') throw std::invalid_argument("empty size");
                    std::istringstream input(line);
                    while (std::getline(input, line, ',')) sizes.push_back(number(line));
                } else
                    sizes.push_back(number(line));
            } else if (k == "--wavelength-um" || k == "--wavelength")
                lambda = real();
            else if (k == "--ri" || k == "--index") {
                n = real();
                kappa = k == "--ri" ? real() : 0.;
                if (kappa < 0. || !std::isfinite(kappa * kappa * kappa * kappa))
                    throw std::invalid_argument("expected nonnegative finite extinction index in --ri N K");
            } else if (k == "--absorption") {
                auto p = next();
                if (p != "integrated" && p != "centroid")
                    throw std::invalid_argument("expected integrated or centroid absorption");
                centroidAbsorption = p == "centroid";
            } else if (k == "--beta") {
                fixed = true;
                beta = real();
            } else if (k == "--gamma") {
                fixed = true;
                gamma = real();
            } else if (k == "--orientations" || k == "--sweep") {
                sweep = true;
                count = integer(next(), 1, 1000000);
            } else if (k == "--seed")
                seed = integer(next(), 0, 2147483647);
            else if (k == "--phi") {
                azimuthSet = true;
                phi = real();
            } else if (k == "--phi-points") {
                phiSet = true;
                azimuths = integer(next(), 1, 65536);
            } else if (k == "--theta-range") {
                uniform = true;
                start = real();
                stop = real();
            } else if (k == "--theta-points" || k == "--ntheta") {
                uniform = true;
                points = integer(next(), 1, 1000000);
            } else if (k == "--theta-grid-file") {
                grid = true;
                filename = next();
            } else if (k == "--mesh-panels") {
                panelMode = next();
                if (panelMode != "whole" && panelMode != "split")
                    throw std::invalid_argument("invalid mesh panel mode");
            } else if (k == "--shadow") {
                shadow = next();
                if (shadow != "silhouette" && shadow != "convex-hull")
                    throw std::invalid_argument("shadow must be silhouette or convex-hull");
            } else if (k == "--diffraction") {
                auto v = next();
                if (v != "surface" && v != "projected")
                    throw std::invalid_argument("diffraction must be surface or projected");
                explicitModel = true;
                projected = v == "projected";
            } else if (k == "--dimensionless")
                dimensionless = true;
            else if (k == "--cutoff" || k == "--trace-cutoff-jones") {
                tau = real();
                explicitCutoff = true;
            } else if (k == "--depth" || k == "--max-reflections") {
                auto v = next();
                explicitDepth = true;
                automatic = v == "auto" && k == "--depth";
                if (!automatic) depth = integer(v, 0, 8192);
            } else if (k == "--depth-sampling") {
                const auto p = next();
                if (p != "native" && p != "returns")
                    throw std::invalid_argument("expected --depth-sampling native or returns");
                depthReturns = p == "returns";
                depthParams = true;
            } else if (k == "--depth-mode") {
                depthMode = next();
                if (depthMode != "auto" && depthMode != "replay" && depthMode != "shared")
                    throw std::invalid_argument("expected --depth-mode auto, replay or shared");
                depthParams = true;
            } else if (k == "--depth-check") {
                mlSetting = true;
                depthProbe = next();
                if (depthProbe.empty())
                    throw std::invalid_argument("expected auto or a list of deeper levels");
            } else if (k == "--depth-samples") {
                depthParams = true;
                depthSamples = integer(next(), 1, 1 << 20);
                if (!powerOfTwo(depthSamples)) throw std::invalid_argument("expected dyadic --depth-samples");
            } else if (k == "--depth-rtol") {
                depthParams = explicitDepthTolerance = true;
                depthTolerance = real();
                if (!(depthTolerance > 0. && depthTolerance < 1.))
                    throw std::invalid_argument("expected 0 < --depth-rtol < 1");
            } else if (k == "--max-depth") {
                cap = true;
                depth = integer(next(), 1, 8192);
            } else if (k == "--threads")
                threads = integer(next(), 1, 1024);
            else if (k == "--tir-cycles") {
                auto v = next();
                if (v == "auto")
                    tirCycles = -1;
                else if (v == "on")
                    tirCycles = 1;
                else if (v == "off")
                    tirCycles = 0;
                else
                    throw std::invalid_argument("specify --tir-cycles auto, on or off");
            } else if (k == "--batch")
                batch = integer(next(), 1, 4096);
            else if (k == "--precision")
                precision = next();
            else if (k == "--min-flux") {
                minFlux = real();
                fluxSet = true;
            } else if (k == "--min-aperture") {
                minAperture = real();
                apertureSet = true;
            } else if (k == "--restore-weak") {
                mlSetting = restore = fast = true;
            } else if (k == "--fast")
                fast = true;
            else if (k == "--cpu")
                cpu = true;
            else if (k == "--fullauto")
                adaptive = true;
            else if (k == "--rtol") {
                autoSetting = true;
                target = real();
            } else if (k == "--max-orientations") {
                autoSetting = true;
                maxSamples = integer(next(), 16, 67108864);
            } else if (k == "--min-restored") {
                autoSetting = true;
                minRestored = integer(next(), 16, 67108864);
            } else if (k == "--orientation-plan" || k == "--min-plan") {
                if (!plan.empty()) throw std::invalid_argument("specify only one orientation plan");
                minimumPlan = k == "--min-plan";
                if (minimumPlan) autoSetting = true;
                plan = next();
                if (plan.empty()) throw std::invalid_argument("empty orientation plan path");
            } else if (k == "--lattice") {
                mlSetting = true;
                auto rule = next();
                if (rule != "balanced" && rule != "extended" && rule != "mbs" && rule != "owen")
                    throw std::invalid_argument("expected balanced, extended, mbs or owen lattice");
                owen = rule == "owen";
                mbsLattice = rule == "mbs";
                extendedLattice = rule == "extended";
            } else if (k == "--allocation") {
                autoSetting = true;
                auto allocation = next();
                if (allocation != "individual" && allocation != "shared")
                    throw std::invalid_argument("expected shared or individual allocation");
                individual = allocation == "individual";
            } else if (k == "--pair-control") {
                mlSetting = mirrorControl = true;
                pairBins = integer(next(), 1, 4096);
            } else if (k == "--pair-slices") {
                mlSetting = true;
                pairSlices = integer(next(), 0, 63);
                if (pairSlices && !(pairSlices & 1))
                    throw std::invalid_argument("--pair-slices expects zero or an odd count");
            } else if (k == "--pair-corners") {
                mlSetting = true;
                auto mode = next();
                if (mode != "auto" && mode != "on" && mode != "off")
                    throw std::invalid_argument("expected auto, on or off for --pair-corners");
                pairCorners = mode == "auto" ? -1 : int(mode == "on");
            } else if (k == "--pair-depth") {
                mlSetting = true;
                pairDepth = integer(next(), 0, 64);
            } else if (k == "--pair-fine-depth") {
                mlSetting = true;
                pairFineDepth = integer(next(), 0, 64);
            } else if (k == "--mirror-control") {
                mlSetting = mirrorControl = true;
            } else if (k == "--sampling") {
                mlSetting = true;
                sampling = next();
            } else if (k == "--low-depth") {
                mlSetting = true;
                lowDepth = integer(next(), 0, 8192);
            } else if (k == "--coarse-flux") {
                mlSetting = true;
                controlFlux = true;
                coarseFlux = real();
            } else if (k == "--coarse-aperture") {
                mlSetting = true;
                controlArea = true;
                coarseAperture = real();
            } else if (k == "--mid-depth") {
                midSet = true;
                midDepth = integer(next(), 0, 8192);
            } else if (k == "--trace-precision") {
                auto p = next();
                if (p != "double" && p != "mixed")
                    throw std::invalid_argument("expected double or mixed tracing");
                mixedTrace = p == "mixed";
            } else if (k == "--bullet-operator") {
                auto m = next();
                if (m != "on" && m != "off")
                    throw std::invalid_argument("expected --bullet-operator on or off");
                bulletOp = m == "on";
            } else if (k == "--mid-flux") {
                midSet = true;
                midFlux = real();
            } else if (k == "--mid-aperture") {
                midSet = true;
                midAperture = real();
            } else if (k == "--checkpoint" || k == "--resume") {
                if (!state.empty()) throw std::invalid_argument("specify just one checkpoint path");
                state = next();
                if (state.empty()) throw std::invalid_argument("empty checkpoint path");
                resume = k == "--resume";
            } else if (k == "--save-replicas") {
                mlSetting = true;
                saveReplicas = true;
            } else if (k == "--backend") {
                auto b = next();
                if (b != "cuda" && b != "cpu") throw std::invalid_argument("backend must be cuda or cpu");
                cpu = b == "cpu";
            } else if (k == "--output")
                output = next();
            else if (k == "--jones")
                jones = true;
            else
                throw std::invalid_argument("unknown option " + k + ", try --help");
        }
        if (!tm.source.empty() && !rebuildOption.empty())
            throw std::invalid_argument(rebuildOption + " is incompatible with --from-tmatrix");
        if (centroidAbsorption && kappa == 0.)
            throw std::invalid_argument("centroid absorption requires nonzero --ri N K");
        if (kappa > 0. && !explicitModel) projected = true;
        if (joined && !rosette) throw std::invalid_argument("--rosette-joined requires --particle 3");
        if (rosette && shadow.empty() && (!explicitModel || projected)) shadow = "convex-hull";
        if (!meshFile.empty() || rosette) {
            if ((!meshFile.empty() && particle) || ratio || scice || caps != "auto")
                throw std::invalid_argument("choose just one mesh or built-in shape");
            mesh = rosette ? Mesh::rosette(shaft, armDiameter, tip, joined ? 0. : 1., shadow == "convex-hull",
                                           panelMode == "whole")
                           : Mesh::load(meshFile, obj, shadow == "convex-hull", panelMode == "whole");
            domain = mesh.domain();
            mu = 0.;
            diameter = 1.;
            height = mesh.length;
            if (!explicitModel) projected = true;
        }
        if (bulletOp) {
            if (!rosette) throw std::invalid_argument("--bullet-operator on needs a six-bullet rosette");
            mesh.shareBullet();
        }
        if (!panelMode.empty() && !mesh.present())
            throw std::invalid_argument("--mesh-panels requires an imported mesh or rosette");
        if (!shadow.empty() && (!mesh.present() || !projected))
            throw std::invalid_argument(
                "--shadow requires an imported mesh or rosette and projected diffraction");
        if (shadow.empty()) shadow = "silhouette";
        if (!useSymmetry) domain = Domain::sphere();
        if (scice) {
            if (particle || ratio || sizes.size() != 1 || !(sizes.front() > 0.) || !(lambda > 0.))
                throw std::invalid_argument("--scice-column requires one positive --ka and no other shape");
            const auto body = Dimensions::scice(sizes.front(), lambda);
            mu = 0.;
            diameter = body.diameter / body.height;
        }
        if (caps != "auto" && caps != "whole" && caps != "split")
            throw std::invalid_argument("expected auto, whole or split caps");
        if (caps == "whole" && mu != 0.) throw std::invalid_argument("whole caps require a solid column");
        wholeCaps = !mesh.present() && mu == 0. &&
                    (caps == "whole" ||
                     (caps == "auto" && (scice || fast || tm.enabled || tirCycles > 0 || pairBins)));
        if (pairSlices > 0 && !cornerPairs())
            throw std::invalid_argument("--pair-slices needs --pair-control and active --pair-corners");
        if (pairCorners == 1 && (!pairBins || !mesh.present() || mesh.panels.size() > 256))
            throw std::invalid_argument(
                "--pair-corners on requires --pair-control and a mesh with up to 256 panels");
        if ((pairDepth >= 0 || pairFineDepth >= 0) && !pairBins)
            throw std::invalid_argument("pilot depths require --pair-control");
        if (pairBins && !wholeCaps && mu == 0. && !mesh.present())
            throw std::invalid_argument("--pair-control on a solid built-in column requires whole caps");
        if (minRestored && (!adaptive || !restore || !powerOfTwo(minRestored) || minRestored > maxSamples))
            throw std::invalid_argument("--min-restored needs --fullauto --restore-weak and a power of two "
                                        "within --max-orientations");
        if (restore && adaptive && !minRestored) minRestored = std::min(maxSamples, 128);
        if (autoSetting && !adaptive)
            throw std::invalid_argument("adaptive controls (--rtol, --max-orientations, --allocation, "
                                        "--min-plan, --min-restored) require --fullauto");
        if (mlSetting && !multilevel())
            throw std::invalid_argument("use --fullauto or --orientation-plan with the selected settings");
        if (multilevel()) {
            if (sweep || fixed || azimuthSet || (adaptive && !minimumPlan && !plan.empty()))
                throw std::invalid_argument("choose just one orientation mode");
            if (!plan.empty() && (grid || uniform || phiSet))
                throw std::invalid_argument("the plan already specifies theta and phi counts");
            if (!powerOfTwo(maxSamples) || !(target > 0. && target < 1.))
                throw std::invalid_argument("expected dyadic sample cap and 0 < rtol < 1");
            beamFocus = sampling == "beams";
            coneFocus = sampling == "cone";
            planeFocus = sampling == "planes";
            if ((mesh.present() || !useSymmetry) && sampling != "auto" && sampling != "uniform" &&
                !planeFocus && !beamFocus)
                throw std::invalid_argument(
                    "for files or --symmetry none use uniform, planes or beams sampling");
            if (sampling != "auto" && sampling != "uniform" && sampling != "hollow" && sampling != "prism" &&
                !coneFocus && !beamFocus && !planeFocus)
                throw std::invalid_argument(
                    "expected auto, uniform, hollow, prism, cone, planes or beams sampling");
            sweep = true;
            if (!explicitModel) projected = true;
            if (!explicitDepth && !cap) {
                automatic = false;
                depth = 24;
            }
            if (pairBins) {
                if (pairDepth < 0) pairDepth = std::min(6, lowDepth);
                if (pairSlices > 0 && std::max(pairDepth, pairFineDepth) < 4)
                    throw std::invalid_argument("--pair-slices needs a pilot depth of at least 4");
                if (pairCorners == 1 && std::max(pairDepth, pairFineDepth) < 3)
                    throw std::invalid_argument("--pair-corners on needs a pilot depth of at least 3");
                if (pairDepth > depth || pairFineDepth > depth)
                    throw std::invalid_argument("pilot depth exceeds --depth");
            }
            if (depth < lowDepth) throw std::invalid_argument("low depth exceeds final depth");
            if (!phiSet) azimuths = 64;
            if (!powerOfTwo(azimuths))
                throw std::invalid_argument("lattice requires a power of two for --phi-points");
            three = fast && adaptive;
            if (!controlFlux) coarseFlux = fast ? 8.e-4 : 0.;
            if (!controlArea) coarseAperture = fast ? 8.e-4 : 0.;
            if (coarseFlux < 0. || coarseAperture < 0. || !std::isfinite(coarseAperture * coarseAperture) ||
                (!projected && coarseAperture != 0.))
                throw std::invalid_argument("invalid control thresholds for diffraction model");
            if (mirrorControl && !projected)
                throw std::invalid_argument("mirror control requires projected diffraction");
            if ((sampling == "prism" || coneFocus) && mu != 0.)
                throw std::invalid_argument("prism sampling requires a solid column");
            prismFocus =
                !mesh.present() && useSymmetry &&
                (coneFocus || sampling == "prism" || (sampling == "auto" && (scice || fast) && mu == 0.));
            focus = useSymmetry && (sampling == "hollow" || (sampling == "auto" && mu > 0.));
        }
        if ((tm.waveCacheMiB && tm.orderParts < 2) || (tm.cacheBits && !tm.waveCacheMiB))
            throw std::invalid_argument("wave cache requires --order-parts > 1, use --wave-cache-mib N");
        if (tm.orderParts && (!tm.enabled || !tm.meanOnly || tm.nodal || tm.buildOnly))
            throw std::invalid_argument(
                "--order-parts requires --tmatrix --mean-only with a finite incident expansion");
        if (tm.enabled) {
            if (sweep || fixed || azimuthSet || phiSet || jones || (tm.meanOnly && tm.buildOnly))
                throw std::invalid_argument("select one T-matrix mode without explicit orientation options");
            if (int(tm.checkLin) + int(tm.nodal) + int(tm.buildOnly) > 1)
                throw std::invalid_argument("choose --nodal-mean, --check-lin or --build-only");
            if (sizes.size() > 1) throw std::invalid_argument("pass one size per T-matrix");
            sweep = true;
            if (!explicitModel) projected = true;
            if (!explicitDepth && !cap) {
                automatic = false;
                depth = 8;
            }
        } else if (tm.lin || tm.lout || tm.nt || tm.nphi || tm.nout || tm.dry || tm.checkLin || tm.nodal ||
                   tm.buildOnly || tm.meanOnly)
            throw std::invalid_argument("T-matrix settings require --tmatrix");
        if (!explicitCutoff && sweep) tau = 1.e-7;
        if (!cpu && threads) throw std::invalid_argument("--threads requires --backend cpu");
        if (particle && ratio) throw std::invalid_argument("choose --particle or --diameter and --mu");
        if (beamFocus && depthMode == "shared")
            throw std::invalid_argument("beam-guided sampling requires --depth-mode replay");
        if (depthParams && depthProbe.empty())
            throw std::invalid_argument("depth sampling settings require --depth-check");
        if (!depthProbe.empty()) {
            if (!multilevel() || automatic || transparent())
                throw std::invalid_argument("--depth-check requires a nontransparent --fullauto or "
                                            "--orientation-plan calculation at a fixed depth");
            if (!explicitDepthTolerance) depthTolerance = target;
            if (depthProbe == "auto") {
                depthChecks = {depth + std::max(1, (depth + 3) / 4), std::max(depth + 8, 2 * depth)};
            } else if (depthProbe == "sweep") {
                int last = depth;
                for (int numerator : {1, 2, 3, 4, 8, 12, 20, 36}) {
                    last = std::max(last + 1, depth + (numerator * depth + 11) / 12);
                    depthChecks.push_back(last);
                }
            } else {
                for (size_t pos = 0;;) {
                    const auto end = depthProbe.find(',', pos);
                    int nextDepth = integer(depthProbe.substr(pos, end - pos), 1, 8192);
                    if (nextDepth <= (depthChecks.empty() ? depth : depthChecks.back()))
                        throw std::invalid_argument("check depths must increase above --depth");
                    depthChecks.push_back(nextDepth);
                    if (end == std::string::npos) break;
                    pos = end + 1;
                }
            }
            if (depthChecks.size() < 2 || depthChecks.size() > 8 || depthChecks.back() > 8192 ||
                depthChecks.back() < depth + std::max(2, (depth + 1) / 2))
                throw std::invalid_argument("use 2 to 8 depths up to 8192, ending at least "
                                            "max(2,ceil(depth/2)) above --depth");
            if (depthReturns &&
                (!focus || mesh.present() || mu <= 0. || depth >= 38 || depthChecks.back() < 38 ||
                 n * sqrt(3.) * diameter >= std::hypot(4. * mu, sqrt(3.) * diameter)))
                throw std::invalid_argument(
                    "--depth-sampling returns requires a hollow column with "
                    "an accessible axis, --sampling auto or hollow, and a depth check crossing 38");
        }
        if (cap && !automatic) throw std::invalid_argument("--max-depth requires automatic depth");
        if (lambda <= 0. || tau < 0. || tau >= 1.)
            throw std::invalid_argument("require wavelength > 0 and cutoff in [0,1)");
        if (sweep && fixed) throw std::invalid_argument("choose fixed incidence or --orientations");
        if (jones && (sweep || azimuths != 1))
            throw std::invalid_argument("--jones requires fixed incidence and one phi");
        if (beta < 0. || beta > 180.) throw std::invalid_argument("beta must be in [0,180]");
        gamma = fmod(gamma, 360.);
        phi = fmod(phi, 360.);
        auto shape = Shape(n, diameter, mu);
        if (mesh.present())
            shape.attach(mesh.panels.data(), int(mesh.panels.size()), mesh.req, mesh.rims.data());
        if (sizes.empty())
            sizes.push_back(particle || mesh.present() ? 2. * pi * shape.req * height / lambda : 200.);
        std::set<double> seen;
        for (double ka : sizes) {
            double h = (ka / shape.req) * lambda / (2. * pi);
            if (!(h > 0.) || !std::isfinite(h) || !std::isfinite(ka / shape.req) || !seen.insert(ka).second)
                throw std::invalid_argument("sizes must be distinct, positive and finite");
        }
        if (precision != "auto" && precision != "mixed" && precision != "double")
            throw std::invalid_argument("expected auto, double or mixed precision");
        if (cpu && mixedTrace && !tm.dry) throw std::invalid_argument("mixed tracing requires CUDA");
        if (cpu && precision == "mixed" && !tm.dry)
            throw std::invalid_argument("mixed precision requires CUDA");
        double kmax = *std::max_element(sizes.begin(), sizes.end()) / shape.req;
        double kmin = *std::min_element(sizes.begin(), sizes.end()) / shape.req;
        // Previewing the CUDA layout requires neither the toolkit nor a device.
        mixed = (!cpu || (tm.dry && precision == "mixed")) &&
                (precision == "mixed" ||
                 (precision == "auto" && sweep && (kmin >= 64. || (tm.enabled && kmin >= 16. && n >= 1.01)) &&
                  kmax * (mesh.present() ? sqrt(3.) : sqrt(1. + diameter * diameter)) <= 2048.));
        if (kappa > 0.) {
            if (tirCycles > 0 || beamFocus)
                throw std::invalid_argument(
                    "lossy rays require individual segments, disable --tir-cycles on and --sampling beams");
            if (precision == "mixed" || mixedTrace)
                throw std::invalid_argument(
                    "absorption currently requires double tracing and aperture arithmetic");
            mixed = false;
        }
        if (tm.waveCacheMiB && cpu && !tm.dry)
            throw std::invalid_argument("--wave-cache-mib requires CUDA, or use --dry-run for estimates");
        if (tm.cacheBits && !mixed) throw std::invalid_argument("--cache-bits requires mixed precision");
        if (fast) {
            if (!projected || !sweep) throw std::invalid_argument("--fast requires a projected average");
            if (!fluxSet) minFlux = 1.e-7;
            if (!apertureSet) minAperture = 5.e-6;
        }
        if (minFlux < 0. || minAperture < 0. || !std::isfinite(minAperture * minAperture))
            throw std::invalid_argument("invalid screening threshold");
        if (tirCycles > 0 && (!projected || !wholeCaps))
            throw std::invalid_argument(
                "--tir-cycles on requires projected diffraction on a solid prism with whole caps");
        if (!projected && minAperture != 0.)
            throw std::invalid_argument("--min-aperture requires --diffraction projected");
        if (multilevel() && sizes.size() != 1) throw std::invalid_argument("pass one size per lattice run");
        if (!plan.empty()) {
            readPlan();
            if (minimumPlan) {
                if (three != fast)
                    throw std::invalid_argument("minimum plan levels must match --fast and --restore-weak");
                for (const auto& row : counts)
                    if (row.coarse > maxSamples || (three && row.middle < row.fine))
                        throw std::invalid_argument("minimum plan exceeds the cap or has non-nested counts");
            }
        } else if (grid) {
            if (uniform) throw std::invalid_argument("choose a theta file or a uniform grid");
            std::ifstream in(filename);
            if (!in) throw std::invalid_argument("cannot read " + filename);
            std::string value;
            while (in >> value) {
                double a = number(value);
                if (a < 0. || a > 180. || (!theta.empty() && a <= theta.back()) || theta.size() >= 1000000)
                    throw std::invalid_argument("expected increasing angles in [0,180]");
                theta.push_back(a);
            }
            if (in.bad() || theta.empty()) throw std::invalid_argument("invalid theta file");
        } else {
            if (start < 0. || stop > 180. || start > stop || (points == 1 && start != stop))
                throw std::invalid_argument("invalid theta range, give equal endpoints for a single angle");
            if (start == stop)
                theta.push_back(start);
            else
                for (int i = 0; i < points; ++i)
                    theta.push_back(i == points - 1 ? stop : start + (stop - start) * i / (points - 1));
        }
        if (midDepth < 0) midDepth = depth;
        if (three && (midDepth < lowDepth || midDepth > depth))
            throw std::invalid_argument("expected low depth <= middle depth <= final depth");
        if (!three && midSet)
            throw std::invalid_argument(
                "middle level requires --fast --fullauto or a plan with at least three levels");
        if (three && (midFlux < 0. || midAperture < 0. || !std::isfinite(midAperture * midAperture) ||
                      (!projected && midAperture > 0.)))
            throw std::invalid_argument("invalid middle thresholds");
        if (beamFocus) {
            if (!mixed || cpu || !projected || azimuths < 32 || azimuths > 512)
                throw std::invalid_argument(
                    "beams sampling requires CUDA mixed, projected diffraction and 32 to 512 phi points");
            if (mesh.present() ? !mesh.convex : !wholeCaps)
                throw std::invalid_argument(
                    "beams sampling needs a convex mesh or a solid column with whole caps");
            if (batch > (1 << 24) / azimuths)
                throw std::invalid_argument("reduce --batch for beams sampling");
        }
        if (planeFocus && (!mesh.present() || !PlaneDensity::supports(domain)))
            throw std::invalid_argument("planes sampling requires a mesh with an azimuth sector divisible by "
                                        "45 degrees (try --symmetry none)");
        if (planeFocus && (theta.empty() || theta.back() != 180.))
            throw std::invalid_argument("planes sampling needs the backscatter angle at 180 degrees");
        if (coneFocus && (theta.empty() || theta.back() < 175.))
            throw std::invalid_argument("cone sampling needs at least one angle from 175 to 180 deg");
        if (multilevel() && theta.size() > 8192)
            throw std::invalid_argument("split the lattice run into fewer theta angles");
        if (output.empty()) throw std::invalid_argument("empty output path");
        if (output.extension() != ".csv") output /= "mueller.csv";
        if (!state.empty()) {
            if (!adaptive || transparent())
                throw std::invalid_argument("checkpoints require a nontransparent --fullauto problem");
            if (state.extension() == ".csv" || state == output)
                throw std::invalid_argument("use a separate non-CSV checkpoint, e.g. run.fem");
            if (resume != std::filesystem::exists(state))
                throw std::invalid_argument(resume ? "missing checkpoint"
                                                   : "checkpoint exists, select --resume or a new file");
        }
    }
};
struct Pose {
    Light light;
    double phi;
};
class Sequence {
    double shift1, shift2;
    const Config& c;

  public:
    explicit Sequence(const Config& cfg) : c(cfg) {
        std::mt19937_64 rnd(c.seed);
        std::uniform_real_distribution<double> h(0., 1.);
        shift1 = h(rnd);
        shift2 = h(rnd);
    }
    Pose operator()(int i) const {
        double phi = c.phi * pi / 180.;
        if (!c.sweep) return {Light(c.beta * pi / 180., c.gamma * pi / 180.), phi};
        // Uniform cos(beta) and azimuth over the verified integration domain.
        // Independent azimuth coordinate supplies the third rotation.
        double beta = acos(1. - c.domain.cosineRange * (1. - (i + .5) / c.count));
        double gamma = fmod(shift1 + i * .618033988749894848, 1.) * c.domain.gammaRange;
        phi += 2. * pi * fmod(shift2 + i * .414213562373095049, 1.);
        return {Light(beta, gamma), phi};
    }
};
} // namespace eik
