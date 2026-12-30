#include "beams.hpp"
#include <iostream>

using namespace eik;
void require(bool ok) {
    if (!ok) throw std::runtime_error("beam density normalization or angular moment");
}
int main() {
    BeamLobes q{};
    double c = -1., s = 0.;
    require(q.draw(1., c, s) == 1. && c == -1. && s == 0.);
    // Coincident centers with distinct widths, plus two separate lobes.
    // The test integrates against uniform measure, so the exact answer
    // is independent of the importance density. The last two masses
    // also exercise boundaries off the integration lattice.
    q.peak[0] = {1.f, 0.f, .04f, .25f};
    q.peak[1] = {1.f, 0.f, .001f, .125f};
    q.peak[2] = {-.8f, .6f, .012f, .151f};
    q.peak[3] = {-.5f, -.8660254f, .31f, .093f};
    for (q.count = 1; q.count <= 4; ++q.count) {
        constexpr int n = 1 << 19;
        double re[7] = {}, im[7] = {};
        for (int i = 0; i < n; ++i) {
            double weight = q.draw((i + .5) / n + .375, c, s);
            require(weight > 0. && weight <= 1. / (1. - q.total()) + 1.e-12);
            require(fabs(c * c + s * s - 1.) < 2.e-15);
            double x = weight / n, y = 0.;
            for (int j = 0; j <= 6; ++j) {
                re[j] += x;
                im[j] += y;
                double next = x * c - y * s;
                y = x * s + y * c;
                x = next;
            }
        }
        for (int j = 0; j <= 6; ++j) {
            require(fabs(re[j] - (j == 0)) < 1.e-5 && fabs(im[j]) < 1.e-5);
        }
    }
    std::cout << "Beam importance weights and first six Fourier moments passed\n";
}
