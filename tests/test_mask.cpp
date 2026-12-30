#include <vector>
#include "mask.hpp"
#include <iostream>
#include <random>
#include <array>
using namespace eik;
static void check(bool v, const char* why) {
    if (!v) throw std::runtime_error(why);
}
int main() {
    // When the shadow touches a shared edge, do not partition a finite
    // footprint based on rounding noise at the endpoints of that edge.
    Mask square{};
    square.full(0);
    for (double delta : {-2.e-15, 0., 2.e-15}) {
        check(shadowClass(square, {1., 0., -1. + delta}) == 1, "touching outside edge");
        check(shadowClass(square, {-1., 0., 1. + delta}) == 0, "touching inside edge");
    }
    check(shadowClass(square, {1., 0., -1. + 1.e-8}) == 2, "thin overlap");

    // A duplicated corner after a grazing projection must not define a
    // new separating line. Regression for sweep 8, pose 7, level 7.
    Mask corner{};
    for (auto q : {UV{0., .7089867}, UV{1. - 9.e-13, 9.e-13}, UV{1., 4.e-13}, UV{.8558379, 0.},
                   UV{.8546109, 0.}, UV{0., .6063912}})
        corner.append(q);
    check(corner.contains({.2, .52}), "roundoff edge");
    check(!corner.contains({.2, .1}), "outside footprint");
    std::mt19937_64 rnd(45);
    std::uniform_real_distribution<double> h(-1, 1);
    double maxFlux = 0;
    long long total = 0, rays = 0, fail = 0;
    int most = 0;
    for (double mu : {0., .21, .8, .99})
        for (double diameter : {.39, .7, 1.7}) {
            Shape s(1.3116, diameter, mu);
            for (int iter = 0; iter < 250; ++iter) {
                Vec d = unit({h(rnd), h(rnd), h(rnd)});
                if (iter < 3) d = iter == 0 ? Vec{1, 0, 0} : iter == 1 ? Vec{0, 0, -1} : Vec{0, 1, 0};
                for (int i = 0; i < faces; ++i) {
                    const auto& f = s.f[i];
                    auto cosine = dot(d, f.n);
                    if (fabs(cosine) <= 1.e-12) continue;
                    bool ice = cosine < 0.;
                    Mask light;
                    sunlight(s, i, d, light);
                    Mask src;
                    src.full(f.tri);
                    std::array<std::vector<Mask>, faces> projected;
                    double flux = 0.;
                    for (int j = 0; j < faces; ++j) {
                        auto add = [&](Mask& m) {
                            check(m.good(), "invalid mask");
                            most = std::max(most, m.n);
                            const auto& g = s.f[j];
                            flux += fabs(dot(g.n, d)) * m.area() * g.area * (1. + g.tri);
                            projected[j].push_back(m);
                            ++total;
                        };
                        visible(s, src, i, j, d, ice, add);
                    }
                    if (ice) {
                        double err = fabs(flux - fabs(cosine) * f.area);
                        if (err > 1.e-9 && fail++ < 4)
                            std::cerr << "area " << mu << " " << diameter << " " << iter << " " << i << " "
                                      << err << "\n";
                        maxFlux = std::max(maxFlux, err);
                    }
                    if (iter < 3) continue; // exact ties on diagonals/ridges are measure zero
                    for (int t = 0; t < 6; ++t) {
                        double u = .5 * (1 + h(rnd)), v = .5 * (1 + h(rnd));
                        if (f.tri && u + v > 1.) {
                            u = 1. - u;
                            v = 1. - v;
                        }
                        Vec x = f.point(u, v);
                        bool exposed = ice && s.next(x, -d, i, false) < 0;
                        if (exposed != (light.good() && light.contains(f.project(x))) && fail++ < 4)
                            std::cerr << "sun " << mu << " " << iter << " " << i << "\n";
                        Vec y{};
                        int j = s.next(x, d, i, ice, &y);
                        int n = 0;
                        if (j < 0) continue;
                        auto q = s.f[j].project(y);
                        for (auto& m : projected[j]) n += m.contains(q);
                        if (n != 1 && fail++ < 4)
                            std::cerr << "coverage " << mu << " " << iter << " " << i << " " << j << " " << n
                                      << "\n";
                        ++rays;
                    }
                }
            }
        }
    std::cout << "visible masks " << total << " max vertices " << most << " point tests " << rays
              << " max projected area error " << maxFlux << " failed " << fail << "\n";
    return fail > 0;
}
