#include "optics.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using namespace eik;
static void check(bool v, const char* why) {
    if (!v) throw std::runtime_error(why);
}
int main() {
    std::mt19937_64 gen(713);
    std::uniform_real_distribution<double> h(-1, 1);
    double maxFlux = 0, maxPhase = 0;
    int total = 0, tir = 0;
    for (double mu : {0., .8, .99}) {
        Shape s(1.3116, .7, mu);

        for (int iter = 0; iter < 250; ++iter)
            for (int face = 0; face < faces; ++face) {
                auto& f = s.f[face];
                double u = .5 * (1 + h(gen)), v = .5 * (1 + h(gen));
                if (f.tri && u + v > 1.) {
                    u = 1 - u;
                    v = 1 - v;
                }
                Vec x0 = f.point(u, v);
                Vec d = unit({h(gen), h(gen), h(gen)});
                bool ice = dot(d, f.n) > 0.;
                Vec x{};
                int id = s.next(x0, -d, face, ice, &x);
                if (ice) check(id != -1, "open ice segment");
                if (id >= 0) {
                    Vec y{};
                    int rev = s.next(x, d, id, ice, &y);
                    check(rev == face && norm2(y - x0) < 1.e-20, "geometry reversibility");
                }
                Branch b[2];
                int count = split(f, d, s.n, b);
                check(count, "grazing");
                double nIn = ice ? s.n : 1., nOut = ice ? 1. : s.n;
                Jones input = change(frame(d), frame(d));
                double flux[2] = {};
                for (int k = 0; k < count; ++k) {
                    auto& z = b[k];
                    auto r = z.F * input;
                    double coef = (k ? nOut : nIn) * fabs(dot(z.d, f.n)) / (nIn * fabs(dot(d, f.n)));
                    flux[0] += coef * (r.a.sq() + r.c.sq());
                    flux[1] += coef * (r.b.sq() + r.d.sq());
                    check(fabs(norm2(z.d) - 1) < 1.e-13, "direction normalization");
                    check(z.ice == (dot(z.d, f.n) < 0.), "side");
                    maxPhase =
                        std::max(maxPhase, fabs((200 / s.req) *
                                                (z.optical + dot(z.d * (k ? nOut : nIn) - d * nIn, x0))));
                }
                for (double t : flux) maxFlux = std::max(maxFlux, fabs(1. - t));
                ++total;
                tir += count == 1;
            }
    }
    check(maxFlux < 1.e-10 && maxPhase < 1.e-9 && tir > 0, "interface condition");
    std::cout << "interfaces " << total << " TIR " << tir << " max_flux " << maxFlux << " max_phase_rad "
              << maxPhase << "\n";
}
