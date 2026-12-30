#include "optics.hpp"
#include <iostream>
#include <stdexcept>
using namespace eik;

int main() {
    Face f{};
    f.n = {0., 0., 1.};
    f.a = {.13, -.31, .55};
    const double n = 1.3116;
    int protectedRays = 0, fastRays = 0;
    for (int id = 0; id < 6; ++id) {
        Arm a{id};
        Face g{};
        g.a = a.global(f.a);
        g.n = a.global(f.n);
        if (norm2(cross(a.global({1, 0, 0}), a.global({0, 1, 0})) - g.n) > 0.)
            throw std::runtime_error("improper rotation");
        for (int j = -3; j < 500; ++j) {
            double si = j < 0 ? (j == -1   ? 1. / n - 1.e-10
                                 : j == -2 ? 1. / n + 1.e-12
                                           : n / sqrt(1. + n * n))
                              : j / 500.;
            double theta = j * 1.713;
            for (double sign : {1., -1.}) {
                Vec d = unit({si * cos(theta), si * sin(theta), sign * sqrt(1. - si * si)});
                if (norm2(a.local(a.global(d)) - d) > 0.) throw std::runtime_error("inverse rotation");
                Branch base[2], full[2], fast[2];
                int count = split(f, d, n, full, a);
                if (count != split(f, d, n, fast, a, true) || count != split(g, a.global(d), n, base))
                    throw std::runtime_error("changed Snell branch count");
                bool guard = (sign > 0. && (j == -1 || j == -2)) || (sign < 0. && j == -3) || count == 1;
                for (int k = 0; k < count; ++k) {
                    if (norm2(full[k].d - fast[k].d) > 0. || full[k].optical != fast[k].optical ||
                        norm2(full[k].d - base[k].d) > 1.e-25 ||
                        fabs(full[k].optical - base[k].optical) > 1.e-12)
                        throw std::runtime_error("Snell direction or phase changed");
                    if ((full[k].F - base[k].F).sq() > 1.e-22)
                        throw std::runtime_error("global polarization basis");
                    double ds = (full[k].F - fast[k].F).sq();
                    if (guard) {
                        ++protectedRays;
                        if (ds != 0.) throw std::runtime_error("critical, Brewster or TIR guard");
                    } else {
                        fastRays += ds > 0.;
                        if (ds > 2.e-12 * full[k].F.sq()) throw std::runtime_error("mixed Jones error");
                    }
                }
            }
        }
    }
    if (protectedRays < 100 || fastRays < 100) throw std::runtime_error("unexercised trace branch");
    std::cout << "Six rotated Fresnel maps verified, protected " << protectedRays << ", mixed " << fastRays
              << "\n";
}
