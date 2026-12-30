#include "lattice.hpp"
#include <iostream>
using namespace eik;
void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}
int main() {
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
