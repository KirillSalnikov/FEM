#include "prism.cuh"
#include <random>
#include <iomanip>
#include <iostream>
using namespace eik;
int main(int argc, char** argv) {
    std::mt19937 rnd(97);
    auto U = [&]() { return std::generate_canonical<double, 53>(rnd); };
    int N = argc > 1 ? std::atoi(argv[1]) : 3000;
    long long skip = 0, steps = 0;
    double ex = 0., ed = 0., ew = 0., ep = 0., eq = 0.;
    int saved = 0;
    // Random position, size, index and both signs of propagation. Never
    // use the cycle formulas to construct the explicit reference.
    for (int it = 0; it < N; ++it) {
        double n = it % 4 == 0 ? 1.3116 : 1.16 + 2.84 * U();
        Shape model(n, .05 + 3.95 * U(), 0., true);
        int face = 6 + it % 6, sign = (it / 6) % 2 ? 1 : -1;
        auto& f = model.f[face];
        double d = pi / 3. + (U() - .5) * pow(10., -5 * U());
        double dz = (U() - .5) * pow(10., -5 * U());
        double l = sqrt(1. - dz * dz);
        Vec v = f.n * (l * cos(d)) - unit(f.u) * (sign * l * sin(d)) + Vec{0., 0., dz};
        Wave w{v, U() - .5, {{.572, .637}, {.23, -.24}, {-.412, .003}, {-.08, .288}}}, b = w;
        Mask m;
        m.full(false);
        double s = .01 + .25 * U(), t = .01 + .25 * U(), x = U() * (1. - s), y = U() * (1. - t);
        for (int i = 0; i < m.n; ++i) {
            m.v[i].x = x + s * m.v[i].x;
            m.v[i].y = y + t * m.v[i].y;
        }
        Mask a;
        a.copy_active(m);
        Branch p[2];
        if (split(f, w.d, n, p) != 1) continue;
        int max = 6 + int(635. * U());
        if (circuit(&model, face, m, w, p[0], 5, 0., 0., a.area() * f.jacobian())) return 5;
        if (circuit(&model, face, m, w, p[0], max, 1.e8, 0., a.area() * f.jacobian())) return 6;
        if (circuit(&model, face, m, w, p[0], max, 0., 1.e8, a.area() * f.jacobian())) return 7;
        int k = circuit(&model, face, m, w, p[0], max, 1.e-7, 1.e-9, a.area() * f.jacobian());
        if (!k) continue;
        if (k % 6 || k > max) return 1;
        ++skip;
        steps += k;
        int from = face;
        for (int j = 0; j < k; ++j) {
            int to = 6 + (from + sign) % 6;
            if (split(model.f[from], b.d, n, p) != 1) {
                std::cerr << "leak at " << it << " " << j << "\n";
                return 2;
            }
            Mask q;
            if (!prismExit(model.f[from], model.f[to], p[0].d, a, q)) {
                std::cerr << "clipped at " << it << " " << j << " " << from << " " << to << "\n";
                return 3;
            }
            b = {p[0].d, b.delay + p[0].optical, p[0].F * b.value};
            a.copy_active(q);
            from = to;
        }
        if (from != face) return 4;
        double err = 0.;
        for (int j = 0; j < a.n; ++j)
            err = std::max(err, std::max(fabs(m.v[j].x - a.v[j].x), fabs(m.v[j].y - a.v[j].y)));
        if (err > ex) saved = it;
        ex = std::max(ex, err);
        ed = std::max(ed, sqrt(norm2(w.d - b.d)));
        ew = std::max(ew, sqrt((w.value - b.value).sq()));
        ep = std::max(ep, fabs(w.delay - b.delay));
        double kH = 10000. / model.req;
        eq = std::max(eq, sqrt((w.value * cis(w.delay * kH) - b.value * cis(b.delay * kH)).sq()));
    }
    std::cout << skip << " " << steps << " " << saved << " errors " << std::setprecision(9) << ex << " " << ed
              << " " << ew << " " << ep << " " << eq << "\n";
    return (skip < N / 3 || steps < 6 * skip || ex > 1.e-8 || ed > 1.e-9 || ew > 1.e-7 || ep > 1.e-7 ||
            eq > 1.e-4);
}
