// FP64 field probe for tools/check_pole.py. Each output row holds the
// incident (beta, -gamma), reciprocal proposal density, and four complex
// Jones amplitudes. Units are radians and micrometres.
#include "lattice.hpp"
#include "prism.cuh"
#include <charconv>
#include <iostream>
#include <string_view>

using namespace eik;
struct Sample {
    double beta, azimuth, weight;
    Jones field;
};

static int bounded(std::string_view s, int low, int high) {
    int value;
    auto r = std::from_chars(s.data(), s.data() + s.size(), value);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || value < low || value > high)
        throw std::invalid_argument("invalid integer: " + std::string(s));
    return value;
}

int main(int argc, char** argv) try {
    if (argc != 6)
        throw std::invalid_argument("usage: pole_jones ka depth count_per_shift seed raw|screened");
    const double k = bounded(argv[1], 1, 10000);
    int depth = bounded(argv[2], 1, 8192), count = bounded(argv[3], 1, 1048576),
        seed = bounded(argv[4], 0, 2147483647);
    std::string mode(argv[5]);
    if (mode != "raw" && mode != "screened") throw std::invalid_argument("expected raw or screened");
    double flux = mode == "raw" ? 0. : 1.e-8, area = mode == "raw" ? 0. : 2.e-7;
    auto dim = Dimensions::scice(k, .532);
    double ratio = dim.diameter / dim.height;
    Shape shape(1.3116, ratio, 0., true);
    double kH = k / shape.req;
    Lattice rule(seed, 2. / (kH * sqrt(1. + ratio * ratio)), 1, false, false, true);
    rule.focusBackscatter(kH, ratio);
    std::vector<Sample> samples(count * shifts);
    std::exception_ptr failure;
#pragma omp parallel
    {
        Device d(true);
        Buffer<Mode> data(d);
#pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < int(samples.size()); ++i) {
            try {
                Light l(0., 0.);
                Rotation r{};
                rule.sample(l, r, i / shifts, i % shifts);
                Transport t;
                int n = prism(d, &shape, &l, 1, depth, 1.e-7, data, t, flux, area);
                FarField far(d, &shape, data, n, 1, t.lastDirect, area, true);
                Radiation job{&shape, far.rows, far.src.p, nullptr, nullptr, nullptr, 0, 0, kH};
                Detector det = Detector::make(l, pi, 0.);
                auto a = job.integrate(far.begin[0], far.begin[1], det);
                Jones z = det.finish(a, kH) * Z{.532 / (2 * pi), 0.};
                samples[i] = {acos(l.d.z), atan2(l.d.y, l.d.x), r.weight, z};
            } catch (...) {
#pragma omp critical
                if (!failure) failure = std::current_exception();
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    static_assert(sizeof(Sample) == 11 * sizeof(double));
    std::cout.write(reinterpret_cast<const char*>(samples.data()), samples.size() * sizeof(Sample));
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
