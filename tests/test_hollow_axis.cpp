#include "lattice.hpp"
#include <iostream>
using namespace eik;
static void check(bool valid) {
    if (!valid) throw std::runtime_error("invalid return axis of a hollow column");
}
static void paths(double index, double diameter, double mu) {
    Shape s(index, diameter, mu, false);
    const double r = sqrt(3.) * diameter / (4. * mu);
    const double z = index * r / sqrt(1. + r * r);
    if (z >= 1.) return;
    Light light(acos(z), pi / 6.);
    // The string labels the six top faces A..F, the six sides G..L
    // and the six bottom faces M..R. The first and last actions are
    // refractions. This tests directions, not the area admitted by
    // the aperture clipping stage.
    for (const std::string path :
         {"IRHGLKJIHGAGLKJIHGLNLKJIHGLKEKJIHGLKJPI", "IPJKLGHIJDJKLGHIJKLNLGHIJKLGAGHIJKLGHRI",
          "IRHGLKJIHGAGLKJIHGLNLKJIHGLKJDJIHGLKJPI"}) {
        check(path.size() == 39);
        Branch b[2];
        check(split(s.f[path.front() - 'A'], light.d, index, b) == 2);
        Vec v = b[1].d;
        check(fabs(v.z + r / sqrt(1. + r * r)) < 1e-12);
        for (size_t j = 1; j + 1 < path.size(); ++j) {
            Vec normal = s.f[path[j] - 'A'].n;
            v = v - normal * (2. * dot(normal, v));
        }
        check(norm2(v + b[1].d) < 1e-23);
        check(split(s.f[path.back() - 'A'], v, index, b) == 2);
        check(norm2(b[1].d + light.d) < 1e-21);
    }
}
int main() {
    for (double mu : {.55, .7, .8, .89, .97})
        for (double d : {.3, .65, .7, .83, 1.3})
            for (double n : {1.08, 1.3116, 1.45, 1.78}) paths(n, d, mu);
    const double sb = sqrt(1. - pow(1.3116 * sqrt(3.) * .7 / hypot(3.2, sqrt(3.) * .7), 2));
    check(fabs(asin(sb) * 180. / pi - 62.308572) < 1.e-6);
    Lattice table(373, .0006, 16, true, false, true);
    table.focusOrbit(.7, .8, 1.3116);
    double sum = 0., mz = 0., mz2 = 0., gamma = 0., peak = 0.;
    const int n = 1 << 15;
    for (int s = 0; s < shifts; s++)
        for (int j = 0; j < n; j++) {
            Light sun(0., 0.);
            Rotation rot{};
            table.sample(sun, rot, j, s);
            double w = rot.weight / (n * shifts);
            double x = -sun.d.z, y = atan2(-sun.d.y, sun.d.x) * 6. / pi;
            check(w > 0. && w < 2. / (n * shifts));
            sum += w;
            mz += w * x;
            mz2 += w * x * x;
            gamma += w * y;
            peak += w * pow(x, 2) * pow(y, 3);
        }
    const double err = std::max(
        {fabs(sum - 1.), fabs(mz - .5), fabs(mz2 - 1. / 3.), fabs(gamma - .5), fabs(peak - 1. / 12.)});
    std::cout << "Hollow column return axes, weighted moment error " << err << "\n";
    check(err < 1e-4);
}
