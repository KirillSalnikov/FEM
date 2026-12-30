#include "far_field.cuh"
#include "occlusion.cuh"
#include <iostream>
#include <random>

using namespace eik;
static void check(bool valid, const char* why) {
    if (!valid) throw std::runtime_error(why);
}
// Compare continuous visible pieces to independent point ray tests.
// Exercise shadows falling on reentrant faces for oblique incidence.
static void direct(const Mesh& mesh) {
    Shape s(1.3116, 1., 0.);
    s.attach(mesh.panels.data(), int(mesh.panels.size()), mesh.req);
    std::mt19937_64 rnd(44);
    std::uniform_real_distribution<double> h(0., 1.);
    size_t lit = 0, blocked = 0;
    for (int t = 0; t < 70; ++t) {
        Light l(acos(1. - 2. * h(rnd)), 2. * pi * h(rnd));
        MeshTrace data;
        data.run(mesh, 0, l, 1.3116, 0, 1.e-7, true, 0., 0.);
        for (int i = 0; i < s.count; ++i) {
            auto& f = s.facet(i);
            if (dot(f.n, l.d) >= -1.e-12) continue;
            for (int j = 0; j < 90; ++j) {
                UV p{h(rnd), h(rnd)};
                if (!f.inside(p)) continue;
                int hits = 0;
                for (const auto& part : data.direct)
                    if (part.panel == i && part.support.contains(p)) ++hits;
                bool clear = s.next(f.point(p.x, p.y), -l.d, i, false) < 0;
                check(hits == int(clear), "incorrect mask or overlapping shadows");
                if (clear)
                    ++lit;
                else
                    ++blocked;
            }
        }
    }
    check(lit > 1000 && blocked > 100, "insufficient coverage of reentrant faces");
    std::cout << "illuminated points " << lit << " shadow points " << blocked << '\n';
}
// Exercise both device algorithms in host emulation even without CUDA.
static double compare(const Mesh& mesh, int count = 48, int depth = 8, bool compact = true) {
    Shape s(1.3116, 1., 0.);
    s.attach(mesh.panels.data(), int(mesh.panels.size()), mesh.req);
    auto packed = mesh.packedNeighbors();
    int fan = s.count;
    if (compact && !packed.empty()) {
        fan = mesh.transferFan();
        s.pitch = fan + 2;
        s.neighbors = packed.data();
        Shape pilot = s;
        pilot.attach(mesh.panels.data(), s.count, mesh.req);
        check(!pilot.neighbors && !pilot.pitch, "reattaching panels must clear adjacency");
        check(fan < s.count, "no reduction in fan");
    }
    Device d(true);
    Buffer<Mode> a(d), b(d);
    Transport first, second;
    std::vector<Light> lights;
    for (int i = 0; i < count; i++) lights.emplace_back(acos(1. - 2. * (i + .37) / count), i * 2.438 + .13);
    int m = traceMesh(mesh, s.n, lights, depth, 1.e-7, a, first, true, 0., 0.);
    int n = mesh.convex ? prism<true>(d, &s, lights.data(), int(lights.size()), depth, 1.e-7, b, second, 0.,
                                      0., s.count)
                        : occluded(d, &s, lights.data(), int(lights.size()), s.count, depth, 1.e-7, b, second,
                                   0., 0., fan);
    check(n > 0 && first.lastDirect == second.lastDirect, "fallback on a small mesh");
    FarField f(d, &s, a, m, int(lights.size()), first.lastDirect, 0., true);
    FarField g(d, &s, b, n, int(lights.size()), second.lastDirect, 0., true);
    Radiation u{&s, a.p, f.src.p, nullptr, nullptr, nullptr, 0, 0, 200. / s.req};
    Radiation v{&s, b.p, g.src.p, nullptr, nullptr, nullptr, 0, 0, 200. / s.req};
    double worst = 0.;
    for (size_t i = 0; i < lights.size(); i++)
        for (int j = 0; j < 24; ++j) {
            auto det = Detector::make(lights[i], j * pi / 23., .37 * j);
            auto x = u.integrate(f.begin[i], f.begin[i + 1], det);
            auto y = v.integrate(g.begin[i], g.begin[i + 1], det);
            worst = std::max(worst, sqrt((x - y).sq()));
        }
    return worst;
}
int main() {
    auto t = Mesh::load("examples/tetra.obj", true);
    auto e = Mesh::load("examples/elbow.obj", true);
    check(t.convex && !t.domain().mirror && t.order == 1 && t.domain().cosineRange == 2.,
          "chiral orientation domain");
    check(!e.convex && e.order == 1 && e.horizontal && !e.vertical, "reentrant mesh classification");
    auto volume = [](const Mesh& m) { return (4. * pi / 3.) * pow(m.length * m.req, 3.); };
    check(fabs(volume(t) - 1.31 * .92 / 6.) < 2.e-15, "tetrahedron volume");
    check(fabs(volume(e) - .85 * (2. * .62 + .76 * (1.5 - .62))) < 2.e-14, "elbow volume");
    direct(e);
    // Each half-space intersects the triangle, but their common area is zero.
    // Splitting the patch would change the result of an area threshold.
    Mask whole{};
    whole.full(1);
    Silhouette cut{};
    cut.h[cut.n++] = {1., 0., -.6};
    cut.h[cut.n++] = {0., 1., -.6};
    check(!occludes(whole, cut), "phantom obstruction");
    cut.h[0].c = -.1;
    check(occludes(whole, cut), "missing obstruction");
    double H = 1.7503048374984227, cap = .25 * sqrt(3.) * tan(62. * pi / 180.);
    auto joined = Mesh::rosette(H, 1., cap, 0., true, false);
    auto spaced = Mesh::rosette(H, 1., cap, 1., false, false);
    const double vol = 6. * 3. * sqrt(3.) / 8. * (H + cap / 3.);
    for (const auto& rose : {&joined, &spaced}) {
        check(rose->components == 6 && rose->polygonCount == 78 && !rose->convex, "rosette connectivity");
        check(rose->horizontal && rose->vertical && rose->order == 2, "rosette domain");
        check(fabs(volume(*rose) - vol) < 5.e-14, "rosette volume");
        check(rose->neighbors.size() == rose->panels.size(), "missing convex neighbours");
        for (size_t j = 0; j < rose->panels.size(); ++j) {
            const auto& f = rose->panels[j];
            check(f.solid >= 0, "uncertified convex component");
            for (int q : rose->neighbors[j].ice) check(f.solid == rose->panels[q].solid, "internal jump");
            for (int q : rose->neighbors[j].air) check(f.solid != rose->panels[q].solid, "external self-hit");
        }
    }
    check(!joined.screen.empty() && spaced.screen.empty(), "rosette screen");
    direct(joined);
    double err = std::max(
        {compare(t), compare(e), compare(joined, 7, 5), compare(joined, 4, 4, false), compare(spaced, 4, 3)});
    std::cout << "max mesh field difference " << err << '\n';
    check(err < 1.e-11, "device subdivision versus host visibility");
}
