#include "billiard.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using namespace eik;
int main() {
    std::mt19937_64 rnd(5361);
    std::uniform_real_distribution<double> h(-1, 1);
    double maxErr = 0;
    long long passed = 0, stopped = 0, far = 0;
    for (double mu : {0., .8, .99})
        for (double diameter : {.4, .7, 1.5}) {
            Shape s(1.3116, diameter, mu);
            for (int n = 0; n < 450; ++n) {
                double eps = n % 2 ? .0007 : .08;
                int side = 6 + rnd() % 6;
                const auto& f = s.f[side];
                double ang = pi / 3. + eps * h(rnd);
                Vec d = unit(f.n * cos(ang) + unit(f.u) * ((n % 3 ? -1. : 1.) * sin(ang)) +
                             Vec{0, 0, 3 * eps * h(rnd)});
                Billiard b;
                if (!b.init(s, side, d)) throw std::runtime_error("translation identity");
                double x = .5 + .4 * h(rnd), y = .5 + .18 * h(rnd);
                Mask src;
                src.full(0);
                for (int j = 0; j < 4; ++j) src.v[j] = {x + .004 * src.v[j].x, y + .003 * src.v[j].y};
                Mask exact = src;
                for (int l = 0; l < 128; ++l) {
                    Mask m;
                    Branch r;
                    if (!b.segment(s, src, l, m, r)) {
                        ++stopped;
                        break;
                    }
                    if (side != b.side(l) || norm2(d - b.direction(s, l)) > 1.e-20)
                        throw std::runtime_error("wrong side or direction");
                    Branch terms[2];
                    if (split(s.f[side], d, s.n, terms) != 1)
                        throw std::runtime_error("wrong TIR classification");
                    d = terms[0].d;
                    for (int j = 0; j < 4; ++j) {
                        UV p = exact.v[j];
                        Vec a = s.f[side].point(p.x, p.y), q{};
                        int next = s.next(a, d, side, true, &q);
                        if (next != b.side(l + 1)) throw std::runtime_error("false visibility certificate");
                        UV z = s.f[next].project(q);
                        exact.v[j] = z;
                        auto u = b.at(src.v[j], l + 1);
                        maxErr = std::max(maxErr, fabs(z.x - u.x) + fabs(z.y - u.y));
                    }
                    side = b.side(l + 1);
                    ++passed;
                    far += l >= 96;
                }
            }
        }
    std::cout << "certified side transfers " << passed << " hops past 96 " << far << " rejected chains "
              << stopped << " max UV difference " << maxErr << "\n";
    if (!far || !stopped || maxErr > 2.e-9) throw std::runtime_error("billiard test");
}
