#include "plane_density.hpp"
#include <iostream>
#include <stdexcept>
using namespace eik;
static void check(bool valid, const char* text) {
    if (!valid) throw std::runtime_error(text);
}
int main() {
    check(!PlaneDensity::supports(Domain{}), "30 degree sector is not a quarter period");
    for (double ka : {1., 40., 200., 1000., 10000.}) {
        PlaneDensity density;
        density.setup(ka);
        for (auto domain :
             {Domain{1., pi / 2., true}, Domain{1., pi / 4., true}, Domain{2., pi, true}, Domain::sphere()}) {
            check(PlaneDensity::supports(domain), "compatible sector");
            for (double uu : {0., 1.e-7, .01, .101, .21, .489, .5, .75, .9, .99, 1.}) {
                for (double vv : {0., 1.e-6, .01, .06, .22, .33, .5, .88, .97, 1.}) {
                    double u = uu, v = vv;
                    double w = density.apply(u, v, domain);
                    check(0. <= u && u <= 1. && 0. <= v && v <= 1. && w > 0. && w <= 1.25,
                          "weight or coordinate");
                    // Evaluate the 3-D density directly, outside the two
                    // one-dimensional conditional inversions.
                    double s = density.width;
                    double z = 1. - u * domain.cosineRange;
                    double radius = sqrt((1. - z) * (1. + z)), gamma = v * domain.gammaRange;
                    double rho = 1. - density.mix;
                    for (double t : {z, radius * cos(gamma), radius * sin(gamma)})
                        rho += density.mix * s / (3. * atan(1. / s) * (s * s + t * t));
                    check(fabs(rho * w - 1.) < 2.e-8, "joint plane density");
                    if (uu >= .01 && uu < .99 && vv >= .01 && vv < .99) {
                        // This map is triangular, so the determinant is
                        // the product of the two diagonal derivatives.
                        const double h = 1.e-6;
                        auto map = [&](double x, double y, bool first) {
                            density.apply(x, y, domain);
                            return first ? x : y;
                        };
                        double dx = (map(uu + h, vv, true) - map(uu - h, vv, true)) / (2. * h);
                        double dy = (map(uu, vv + h, false) - map(uu, vv - h, false)) / (2. * h);
                        check(fabs(dx * dy - w) < 2.e-5, "weighted coordinate Jacobian");
                    }
                }
            }
        }
        // A constant and low angular moments at uniform orientation.
        constexpr int count = 1 << 17;
        double mass = 0., polar = 0., mixed = 0.;
        for (int i = 0; i < count; ++i) {
            double u = (i + .5) / count, v = (((i * 5833) & (count - 1)) + .5) / count;
            double w = density.apply(u, v, Domain{1., .5 * pi, true});
            double z = 1. - u, x2 = (1. - z * z) * pow(cos(.5 * pi * v), 2.);
            mass += w / count;
            polar += w * z * z / count;
            mixed += w * z * z * x2 / count;
        }
        check(fabs(mass - 1.) < .0005 && fabs(polar - 1. / 3.) < .0005 && fabs(mixed - 1. / 15.) < .0005,
              "plane sampling changes spherical moments");
        std::cout << "plane weights " << ka << " " << mass << " " << polar << " " << mixed << "\n";
    }
}
