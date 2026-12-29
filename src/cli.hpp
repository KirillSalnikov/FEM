#pragma once
#include "model.hpp"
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
inline constexpr const char* usage = R"(FEM | coherent diffraction by a solid or hollow hexagonal column
  fem --particle 10 1 0.7 48.81407483429036 --k-eq 200 --ri 1.3116 0
      --wavelength-um 0.532 --beta 53.1 --gamma 13.7 --output results/column

Shape and material
  --particle 1 H D         solid column, diameter across opposite vertices
  --particle 10 H D A      hollow column, A = atan(mu H / D) in degrees
  --diameter R --mu M      alternative D/H and relative cavity depth (0.7, 0.8)
  --k-eq X | --ka X        k times equal-volume radius, overrides physical H
  --ka-list X,Y,...        reuse the transport at several sizes
  --wavelength-um W        vacuum wavelength in micrometres (0.532)
  --ri N 0 | --index N     real index relative to air (1.3116)
  Without size flags use H from --particle if given, or ka=200.

Illumination and detectors (all angles in degrees)
  --beta B --gamma G       fixed incidence (53.1, 13.7)
  --orientations N         isotropic average over N incidences, also --sweep
  --seed N                 shifts the orientation sequence (373)
  --phi F --phi-points P   scattering-plane azimuth and uniform replicas (0, 1)
  --theta-range LO HI      scattering interval (0 180), LO=HI for one angle
  --theta-points N         equally spaced including endpoints (181)
  --theta-grid-file PATH   alternatively read increasing theta values from text

Transport and output
  --diffraction surface    equivalent currents on physical facets (default)
  --diffraction projected  escaping waves plus the projected shadow
  --trace-cutoff-jones R   relative squared Jones norm, also --cutoff
                           1e-10 fixed, 1e-7 averaged over orientations
  --depth auto             continue until no patches survive (default)
  --max-depth N            fail if auto still has patches at this level (2048)
  --depth N                explicitly truncate at level N, also --max-reflections N
  --backend cpu|cuda       CPU binary defaults to cpu, CUDA binary to cuda
  --batch N                maximum number of simultaneous incidences
  --threads N              CPU diffraction workers (default OpenMP settings)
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
struct Config {
    double diameter = .7, mu = .8, n = 1.3116, lambda = .532, tau = 1.e-10;
    double beta = 53.1, gamma = 13.7, phi = 0.;
    std::vector<double> sizes, theta;
    int threads = 0, count = 1, batch = 0, seed = 373, azimuths = 1, depth = 2048;
    bool projected = false, dimensionless = false, sweep = false, automatic = true, jones = false;
#ifdef __CUDACC__
    bool cpu = false;
#else
    bool cpu = true;
#endif
    std::filesystem::path output = "mueller.csv";
    explicit Config(int argc, char** argv) {
        bool explicitCutoff = false, fixed = false, ratio = false, particle = false, cap = false,
             grid = false, uniform = false;
        double height = 0., start = 0., stop = 180.;
        int points = 181;
        std::string filename;
        for (int i = 1; i < argc; ++i) {
            const std::string k = argv[i];
            auto next = [&]() -> std::string {
                if (++i >= argc) throw std::invalid_argument("missing value after " + k);
                return argv[i];
            };
            auto real = [&]() { return number(next()); };
            if (k == "--help" || k == "-h") {
                std::cout << usage;
                std::exit(0);
            } else if (k == "--particle") {
                if (particle) throw std::invalid_argument("specify one particle");
                particle = true;
                int type = integer(next(), 1, 10);
                if (type != 1 && type != 10)
                    throw std::invalid_argument("supported particle types are 1 and 10");
                height = real();
                if (height <= 0.) throw std::invalid_argument("H must be positive");
                diameter = real() / height;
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
                if (k == "--ri" && real() != 0.)
                    throw std::invalid_argument("absorption is unsupported, use --ri N 0");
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
            else if (k == "--phi")
                phi = real();
            else if (k == "--phi-points")
                azimuths = integer(next(), 1, 65536);
            else if (k == "--theta-range") {
                uniform = true;
                start = real();
                stop = real();
            } else if (k == "--theta-points" || k == "--ntheta") {
                uniform = true;
                points = integer(next(), 1, 1000000);
            } else if (k == "--theta-grid-file") {
                grid = true;
                filename = next();
            } else if (k == "--diffraction") {
                auto v = next();
                if (v != "surface" && v != "projected")
                    throw std::invalid_argument("diffraction must be surface or projected");
                projected = v == "projected";
            } else if (k == "--dimensionless")
                dimensionless = true;
            else if (k == "--cutoff" || k == "--trace-cutoff-jones") {
                tau = real();
                explicitCutoff = true;
            } else if (k == "--depth" || k == "--max-reflections") {
                auto v = next();
                automatic = v == "auto" && k == "--depth";
                if (!automatic) depth = integer(v, 0, 8192);
            } else if (k == "--max-depth") {
                cap = true;
                depth = integer(next(), 1, 8192);
            } else if (k == "--threads")
                threads = integer(next(), 1, 1024);
            else if (k == "--batch")
                batch = integer(next(), 1, 4096);
            else if (k == "--cpu")
                cpu = true;
            else if (k == "--fullauto")
                throw std::invalid_argument(
                    "FullAuto is not implemented. Use --orientations N to prescribe a fixed sample count.");
            else if (k == "--backend") {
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
        if (!explicitCutoff && sweep) tau = 1.e-7;
        if (!cpu && threads) throw std::invalid_argument("--threads requires --backend cpu");
        if (particle && ratio) throw std::invalid_argument("choose --particle or --diameter and --mu");
        if (cap && !automatic) throw std::invalid_argument("--max-depth requires automatic depth");
        if (lambda <= 0. || tau < 0. || tau >= 1.)
            throw std::invalid_argument("require wavelength > 0 and cutoff in [0,1)");
        if (sweep && fixed) throw std::invalid_argument("choose fixed incidence or --orientations");
        if (jones && (sweep || azimuths != 1))
            throw std::invalid_argument("--jones requires fixed incidence and one phi");
        if (beta < 0. || beta > 180.) throw std::invalid_argument("beta must be in [0,180]");
        gamma = fmod(gamma, 360.);
        phi = fmod(phi, 360.);
        const auto shape = Shape(n, diameter, mu);
        if (sizes.empty()) sizes.push_back(particle ? 2. * pi * shape.req * height / lambda : 200.);
        std::set<double> seen;
        for (double ka : sizes) {
            double h = (ka / shape.req) * lambda / (2. * pi);
            if (!(h > 0.) || !std::isfinite(h) || !std::isfinite(ka / shape.req) || !seen.insert(ka).second)
                throw std::invalid_argument("sizes must be distinct, positive and finite");
        }
        if (grid) {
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
        if (output.empty()) throw std::invalid_argument("empty output path");
        if (output.extension() != ".csv") output /= "mueller.csv";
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
        // D6h: uniform cos(beta), gamma in one 30-degree sector.
        // Independent azimuth coordinate supplies the third rotation.
        double beta = acos((i + .5) / c.count);
        double gamma = fmod(shift1 + i * .618033988749894848, 1.) * pi / 6.;
        phi += 2. * pi * fmod(shift2 + i * .414213562373095049, 1.);
        return {Light(beta, gamma), phi};
    }
};
} // namespace eik
