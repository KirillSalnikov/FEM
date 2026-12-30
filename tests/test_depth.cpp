#include "multilevel.hpp"
#include <iostream>
using namespace eik;
static void check(bool valid) {
    if (!valid) throw std::runtime_error("invalid paired depth estimate");
}
int main() {
    Mueller scale{};
    scale.m[0] = 2.;
    scale.m[1] = -1.;
    Replicas base{}, near{}, far{};
    for (int i = 0; i < shifts; ++i) {
        // Large common fluctuations must cancel before computing
        // the error bar. The first increase alone is a false plateau.
        base[i].m[0] = 50. * i;
        near[i].m[0] = far[i].m[0] = base[i].m[0] + .02;
        far[i].m[1] = .2;
    }
    auto small = DepthContrast::paired(scale, base, near, 2);
    auto large = DepthContrast::paired(scale, base, far, 2);
    check(fabs(small.bound() - .005) < 1.e-12);
    check(large.element == 1 && large.ratio && fabs(large.bound() - .0525) < 1.e-12);
    far = base;
    for (int i = 0; i < shifts; ++i) far[i].m[15] = i & 1 ? -.4 : .4;
    auto noise = DepthContrast::paired(scale, base, far, 2);
    check(noise.element == 15 && noise.change < 1.e-12);
    check(fabs(noise.radius - 2.3646242516 * .1 / sqrt(7.)) < 1.e-12);
    // Adjacent steps pass but an interior pair fails. A last isolated
    // comparison is insufficient for a new candidate.
    std::vector<int> grid{24, 26, 28, 30, 40, 48, 64};
    std::vector<DepthTrial> trials;
    const double signal[] = {0., -.006, 0., .006, 0., 0., 0.};
    for (size_t i = 0; i < grid.size(); ++i)
        for (size_t j = i + 1; j < grid.size(); ++j)
            trials.push_back({grid[i], grid[j], {{fabs(signal[i] - signal[j]), 0., 0, false}}});
    const auto tail = DepthTail::bounds(grid, trials);
    check(tail.size() == 6 && tail[0].from == 26 && tail[0].to == 30 && tail[0].upper > .01);
    check(tail[1].upper > .01 && tail[2].upper < .01 && tail[2].supported(64));
    check(tail[4].supported(64) && !tail[4].supported(59) && !tail[5].supported(128));
    std::cout << "Paired depth contrasts and false plateau checked\n";
}
