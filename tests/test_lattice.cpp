#include "lattice.hpp"
#include <iostream>
using namespace eik;
void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}
static void checkInverse() {
    // Reference used by the original lattice. Test the endpoint branch,
    // the two-lobe rule and sharply concentrated conditional densities.
    for (double width : {.2, .003, 2.e-5, 1.e-7}) {
        Proposal rule{width, {.6475, .0199}, {.8056, .1422}};
        for (auto args : {std::array<double, 3>{.055, 0., 0.},
                          {.52, 0., 0.},
                          {.045, .07, .15},
                          {.8, .05, .01},
                          {.005, .94, .03}}) {
            const auto [e, a, b] = args;
            double base = 1. - e - a - b;
            for (int i = 0; i <= 1024; ++i) {
                double target = double(i) / 1024., q = target;
                double weight = rule.invert(q, e, a, b);
                double l = 0., r = 1.;
                for (int k = 0; k < 50; ++k) {
                    double x = .5 * (l + r);
                    double cdf = x * (base + e * width / (1. + width - x)) + a * rule.spot.cdf(x) +
                                 b * rule.band.cdf(x);
                    if (cdf < target)
                        l = x;
                    else
                        r = x;
                }
                require(fabs(q - .5 * (l + r)) < 4.e-15 && q > 0. && q < 1., "inverse orientation CDF");
                double pdf = base + e * rule.density(q) + a * rule.spot.pdf(q) + b * rule.band.pdf(q);
                require(weight > 0. && fabs(weight / pdf - 1.) < 2.e-14, "incorrect proposal density");
            }
        }
    }
}

int main() {
    // MBS-fast Sobol3D, first and last points of several disjoint ranges.
    for (auto ref :
         std::array<std::array<uint32_t, 4>, 5>{{{0, 1426652301u, 70654589u, 1600792645u},
                                                 {1, 874383804u, 3535678882u, 3187968921u},
                                                 {257, 903946448u, 2574969569u, 123060606u},
                                                 {65007, 4213884817u, 3643941960u, 351357860u},
                                                 {4000201, 400202027u, 3995894405u, 1495924963u}}}) {
        auto node = Owen::point(ref[0], 11);
        require(node == Owen::Node{ref[1], ref[2], ref[3]}, "Owen-Sobol reference");
    }

    checkInverse();
    // Check an integral with a known Haar mean in the reduced D6h cell.
    // Vary the proposal, the generator and the optical scale independently.
    for (bool focus : {false, true})
        for (bool mbs : {false, true})
            for (double s : {.003, .04}) {
                Lattice rule(173, s, 64, focus, mbs);
                double mass = 0., z2 = 0., spin = 0.;
                constexpr int n = 8192;
                for (int rep = 0; rep < shifts; ++rep)
                    for (int i = 0; i < n; ++i) {
                        Light l(0., 0.);
                        Rotation a;
                        rule.sample(l, a, i, rep);
                        require(a.replica == rep && a.weight > 0., "invalid proposal");
                        mass += a.weight;
                        z2 += a.weight * l.d.z * l.d.z;
                        spin += a.weight * cos(64. * atan2(a.s, a.c));
                    }
                const double r = 1. / (shifts * n);
                require(fabs(mass * r - 1.) < .003 && fabs(z2 * r - 1. / 3) < .003 && fabs(spin * r) < .003,
                        "importance-weighted Haar moments");
            }
    // A three-level estimator has two *paired* corrections. The
    // contributions below depend on both replica and prefix index.
    Record r;
    for (int id = 0; id < 3; ++id) {
        const int stop = 8 >> id;
        int first = 0;
        for (int n = 2; n <= stop; n *= 2) {
            Replicas part{};
            for (int k = 0; k < shifts; ++k)
                for (int j = first; j < n; ++j) part[k].m[0] += 10. + k + (id + 1) * j + id * id;
            r.append(id, n, part.data(), 1, 15.);
            first = n;
        }
    }
    auto y = r.result();
    for (int k = 0; k < shifts; ++k)
        require(fabs(y[k].m[0] - (10. + k + 3.5 + 1.5 + 1. + .5 + 3.)) < 1.e-12,
                "coupled prefix subtraction");
    for (auto& x : y) x.m[1] = .5 * x.m[0];
    const auto p = estimate(y);
    require(p.ratio == 0. && p.scaled > 0. && p.worst == 0, "correlated denominator");
    std::cout << "Haar weights, three-level estimator and ratio uncertainty passed\n";
}
