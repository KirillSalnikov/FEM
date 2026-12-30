#include "multilevel.hpp"
#include <iostream>

using namespace eik;
using pairs::SlabPilot;
static void check(bool valid, const char* text) {
    if (!valid) throw std::runtime_error(text);
}

// Trace a half turn or an off-axis return. For each retained
// aperture, retrace its interfaces forward at two nearby incidences. This
// gives the phase slopes independently of the backward tangent recursion.
static int slopes(const Mesh& mesh, const Shape& s, SlabPilot g, double psi, double x0 = 0.) {
    const double h = sin(175. * pi / 360.), c = cos(175. * pi / 360.), k = 387.;
    const double W = g.width;
    Vec n = g.n, u = g.u, v = g.v;
    Vec e = u * cos(psi) + v * sin(psi), f = v * cos(psi) - u * sin(psi);
    auto direction = [&](double x, double y, double t) {
        Vec et = e * cos(t) + f * sin(t), ft = f * cos(t) - e * sin(t);
        if (g.turn) {
            double z = x / (k * W), alpha = y / (k * W * c), r = sqrt(1. - z * z);
            return Frame{(n * r - et * z) * cos(alpha) - ft * sin(alpha), et * r + n * z};
        }
        double X = (x + x0) / (k * W * h), Y = y / (k * g.height * h);
        Vec q = u * X + v * Y + n * sqrt(1. - X * X - Y * Y);
        // Parallel transport by the exact rotation n -> q.
        Vec axis = cross(n, q);
        Vec p = et + cross(axis, et) + cross(axis, cross(axis, et)) * (1. / (1. + dot(n, q)));
        return Frame{p, q};
    };
    auto center = direction(0., 0., 0.);
    Vec p0 = center.p, q0 = center.s, side = cross(p0, q0);
    Vec d = p0 * c - q0 * h, out = p0 * c + q0 * h;
    Frame input{p0 * h + q0 * c, side}, detector{q0 * c - p0 * h, side};
    MeshPacket row{};
    g.aligned(row, mesh, s, k, h, c, psi, 4, 0., 0., 0., x0, g.turn ? 1 : 7);
    if (!row.n) return 0;
    Light l(0., 0.);
    l.d = d;
    l.axes = input;
    MeshTrace trace;
    trace.run<true>(mesh, 0, l, s.n, 4, 0., true, 0., 0.);
    bool seen[MeshPacket::limit]{};
    for (auto& hit : trace.output) {
        auto& w = hit.wave;
        Vec expected = g.turn ? out : d - n * (2. * dot(n, d));
        if (norm2(expected - w.d) > 1.e-18) continue;
        auto& a = s.facet(hit.panel);
        Currents current{};
        current.add(a.n, w.d, 1., w.value);
        Jones A = current.project(detector) * (cis(k * w.delay) * (a.jacobian() * hit.support.area()));
        if (A.sq() < 1.e-14) continue;
        Vec X{};
        double width = pairs::equivalent(hit.support, a, u - n * (c * cos(psi) / h), X) / W;
        if (!g.turn) A = A * (cis(k * dot(w.d - out, X)) * specSinc(x0 * width));
        std::vector<MeshTrace::Hop> chain{{hit.panel, hit.pilot, w.d}};
        while (chain.back().parent) chain.push_back(trace.hops[chain.back().parent - 1]);
        std::reverse(chain.begin(), chain.end());
        auto phase = [&](double x, double y, double t) {
            auto axes = direction(x, y, t);
            Vec p = axes.p, q = axes.s;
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
            check(seen[j], "phase differs from forward finite differences");
            ++verified;
        }
    return verified;
}
// Compare the preselected ray chains to a full visibility walk on the
// same off-centre apertures. The latter also contains other paths.
static void fanPaths(const Mesh& mesh, const Shape& s) {
    SlabPilot plain{};
    plain.n = {-.5, 0., sqrt(.75)};
    plain.u = {sqrt(.75), 0., .5};
    plain.v = cross(plain.n, plain.u);
    plain.width = plain.height = 1.;
    auto chosen = plain;
    chosen.fan.collect(s, chosen.n);
    check(chosen.fan.triple, "missing three-bounce paths");
    const double h = sin(155. * pi / 360.), c = cos(155. * pi / 360.);
    int verified = 0, triples = 0, slopeCount = 0;
    for (double psi : {.00293583, .23, .55, 1.5})
        for (double x : {-3., 0., 4.}) {
            slopeCount += slopes(mesh, s, chosen, psi, x);
            auto evaluate = [&](const SlabPilot& g, int depth) {
                MeshPacket row{};
                g.aligned(row, mesh, s, 831.059, h, c, psi, depth, 0., 0., 0., x, 7);
                return row;
            };
            auto full = evaluate(plain, 4), part = evaluate(chosen, 4), shallow = evaluate(chosen, 3);
            for (int j = 0; j < part.n; ++j) {
                const auto& a = part.entries[j];
                if (a.A.sq() < 1.e-14) continue;
                auto found = [&](const MeshPacket& row) {
                    for (int l = 0; l < row.n; ++l) {
                        auto& b = row.entries[l];
                        if ((a.A - b.A).sq() < 1.e-20 * a.A.sq() &&
                            fabs(a.u - b.u) + fabs(a.v - b.v) + fabs(a.xi - b.xi) + fabs(a.eta - b.eta) +
                                    fabs(a.omega - b.omega) <
                                1.e-9)
                            return true;
                    }
                    return false;
                };
                check(found(full), "fan route differs from full visibility walk");
                ++verified;
                if (!found(shallow)) ++triples;
            }
        }
    check(slopeCount > 20, "too few off-axis phase slopes verified");
    check(verified && triples, "no triple-reflection apertures checked");
    std::cout << "Fan apertures checked: " << verified << " (triple: " << triples
              << "), off-axis slopes: " << slopeCount << "\n";
}

int main() {
    double H = 1.7503048374984227, cap = .25 * sqrt(3.) * tan(62. * pi / 180.);
    auto mesh = Mesh::rosette(H, 1., cap, 0., true, false);
    Shape s(1.3116, 1., 0.);
    s.attach(mesh.panels.data(), int(mesh.panels.size()), mesh.req, mesh.rims.data());
    fanPaths(mesh, s);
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
