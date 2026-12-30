#include "multilevel.hpp"
#include <iostream>

using namespace eik;
using pairs::SlabPilot;
static void check(bool valid, const char* text) {
    if (!valid) throw std::runtime_error(text);
}

// Trace a half turn without a paraxial approximation. For each retained
// aperture, retrace its interfaces forward at two nearby incidences. This
// gives the phase slopes independently of the backward tangent recursion.
static int slopes(const Mesh& mesh, const Shape& s, SlabPilot g, double psi) {
    const double h = sin(175. * pi / 360.), c = cos(175. * pi / 360.), k = 387.;
    const double W = g.width;
    Vec n = g.n, u = g.u, v = g.v;
    Vec e = u * cos(psi) + v * sin(psi), f = v * cos(psi) - u * sin(psi);
    Vec d = n * c - e * h, out = n * c + e * h;
    Frame input{n * h + e * c, f}, detector{e * c - n * h, f};
    MeshPacket row{};
    g.aligned(row, mesh, s, k, h, c, psi, 4, 0., 0., 0.);
    if (!row.n) return 0;
    Light l(0., 0.);
    l.d = d;
    l.axes = input;
    MeshTrace trace;
    trace.run<true>(mesh, 0, l, s.n, 4, 0., true, 0., 0.);
    bool seen[MeshPacket::limit]{};
    for (auto& hit : trace.output) {
        auto& w = hit.wave;
        if (norm2(out - w.d) > 1.e-18 || !hit.pilot) continue;
        auto& a = s.facet(hit.panel);
        Currents current{};
        current.add(a.n, w.d, 1., w.value);
        Jones A = current.project(detector) * (cis(k * w.delay) * (a.jacobian() * hit.support.area()));
        if (A.sq() < 1.e-14) continue;
        Vec X{};
        pairs::equivalent(hit.support, a, f, X);
        std::vector<MeshTrace::Hop> chain{{hit.panel, hit.pilot, w.d}};
        while (chain.back().parent) chain.push_back(trace.hops[chain.back().parent - 1]);
        std::reverse(chain.begin(), chain.end());
        auto phase = [&](double x, double y, double t) {
            double z = x / (k * W), alpha = y / (k * W * c), r = sqrt(1. - z * z);
            Vec et = e * cos(t) + f * sin(t), ft = f * cos(t) - e * sin(t);
            Vec p = (n * r - et * z) * cos(alpha) - ft * sin(alpha);
            Vec q = et * r + n * z;
            Vec dir = p * c - q * h;
            double delay = 0.;
            for (auto& step : chain) {
                Branch b[2];
                int nb = split(s.facet(step.from), dir, s.n, b);
                int i = nb == 2 && norm2(b[1].d - step.d) < norm2(b[0].d - step.d);
                check(norm2(b[i].d - step.d) < 1.e-6, "branch switch");
                dir = b[i].d;
                delay += b[i].optical;
            }
            return k * (delay + dot(dir - (p * c + q * h), X));
        };

        for (int j = 0; j < row.n; ++j) {
            auto& a = row.entries[j];
            if ((a.A - A).sq() > 1.e-20 * A.sq()) continue;
            double step = 1.e-5;
            double dx = (phase(step, 0., 0.) - phase(-step, 0., 0.)) / (2. * step);
            double dy = (phase(0., step, 0.) - phase(0., -step, 0.)) / (2. * step);
            double dt = (phase(0., 0., step) - phase(0., 0., -step)) / (2. * step);
            if (fabs(a.xi - dx) + fabs(a.eta - dy) + fabs(a.omega - dt) < 1.e-6) seen[j] = true;
        }
    }
    int verified = 0;
    for (int j = 0; j < row.n; ++j)
        if (row.entries[j].A.sq() >= 1.e-14) {
            check(seen[j], "half-turn phase differs from forward finite differences");
            ++verified;
        }
    return verified;
}
int main() {
    double H = 1.7503048374984227, cap = .25 * sqrt(3.) * tan(62. * pi / 180.);
    auto mesh = Mesh::rosette(H, 1., cap, 0., true, false);
    Shape s(1.3116, 1., 0.);
    s.attach(mesh.panels.data(), int(mesh.panels.size()), mesh.req, mesh.rims.data());
    SlabPilot first{};
    first.n = {0., 0., 1.};
    first.u = {1., 0., 0.};
    first.v = {0., 1., 0.};
    first.orbit.push_back({first.n, first.u, first.v, 0., 0., 0., 1., 0, 0});
    std::vector<SlabPilot> groups{first};
    SlabPilot::axes(groups, mesh, s);
    int verified = 0;
    for (auto& g : groups)
        if (g.turn > 0)
            for (double psi : {.714, 1.05, 2.1, 4.14}) verified += slopes(mesh, s, g, psi);
    check(verified > 100, "no phase slopes verified");
    std::cout << "Forward ray checks: " << verified << "\n";
}
