#pragma once
#include "mean.cuh"
#include <optional>
namespace eik::tm {
inline std::vector<Detector> observationGrid(const Rule& outgoing) {
    const int no = int(outgoing.angle.size());
    std::vector<Detector> grid;
    grid.reserve(2 * no * no);
    for (double t : outgoing.angle)
        for (int j = 0; j < 2 * no; j++) {
            Light ray(pi - t, -pi * j / no);
            grid.push_back({ray.d, ray.axes, 1., 0.});
        }
    return grid;
}
inline int tTrace(const Config& c, Device& d, const Shape* s, const std::vector<Light>& inc, const Light* sun,
                  Buffer<Mode>& data, Transport& trace) {
    if (c.mesh.present())
        return importedTransport(c, d, s, inc, sun, Level{c.depth, int(inc.size()), c.minFlux, c.minAperture},
                                 data, trace);
    if (c.projected && c.wholeCaps)
        return prism(d, s, sun, int(inc.size()), c.depth, c.tau, data, trace, c.minFlux, c.minAperture);
    return propagate(d, s, sun, int(inc.size()), c.depth, c.tau, true, data, trace, c.minFlux);
}

template <class T>
void assemble(Matrix<T>& m, const Config& c, double req, const Shape* model, Timing& times, Transport& stats,
              std::vector<Mueller>& check) {
    auto start = Clock::now();
    const Plan& p = m.plan;
    Device& d = m.device;
    bool construct = c.tm.construct();
    bool direct = c.tm.nodal || c.tm.checkLin;
    int rows = size(p.rout), cols = construct ? size(p.rin) : 0, width = 2 * p.no * p.no;
    const auto& layout = m.layout;
    int nb = int(layout.bands.size());
    const double kH = c.sizes[0] / req;
    const double factor = -pow(kH / (4. * pi), 2) * p.rot * (p.horizontal ? 2 : 1);
    Rule ti(p.nt), to(p.no);
    std::optional<RollAverage<T>> nodal;
    if (direct) nodal.emplace(d, p, c);
    ti.angle.resize(p.ni);
    ti.weight.resize(p.ni);
    auto inputWeights = ti.weight;
    for (auto& w : ti.weight) w *= factor * 2. * pi / p.np;
    for (auto& w : to.weight) w *= pi / p.no;
    Buffer<Polar<T>> bi(d), bo(d);
    // Each illumination band reads consecutive degrees in its own order.
    // Permute the input meridians once, outside the projection over rows.
    if (construct) basis(bi, p.rin, ti.angle, ti.weight, layout.columns.data());
    basis(bo, p.rout, to.angle, to.weight);
    int freq = std::max(construct ? p.rin : 0, direct ? p.rout : 0);
    std::vector<Complex<T>> phase(cells(int64_t(2 * freq + 1) * p.ph));
    for (int k = -freq; k <= freq; k++)
        for (int j = 0; j < p.ph; j++)
            phase[(k + freq) * p.ph + j] = Complex<T>::of(cis(k * 2. * pi * (j + .5) / p.np));
    Buffer<Complex<T>> phi(d, phase.size());
    phi.set(phase.data());
    Buffer<Tile> tiles(d, layout.tiles.size());
    if (construct) tiles.set(layout.tiles.data());
    Buffer<Detector> grid(d, width);
    grid.set(observationGrid(to).data());
    // Slabs only partition the polar quadrature. The FFT of a complete
    // circle and the contributions of a single incident wave stay together.
    size_t available = d.budget - d.reserved;
    size_t slabBytes = (size_t(rows) * p.ph + nb) * sizeof(Polar<T>);
    int maxPolar = std::min({p.ni, INT_MAX / std::max(nb, 1), INT_MAX / rows / p.ph});
    int slab = int(std::min<size_t>(maxPolar, available / 2 / slabBytes));
    if (nodal) slab = std::min(slab, nodal->capacity(p.ph, p.ni, size_t(nb) * sizeof(Polar<T>)));
    if (!slab) throw std::runtime_error("insufficient memory for one T-matrix slab");
    int batch = std::min({c.batch ? c.batch : 64, std::max(1, (1 << 20) / width), slab * p.ph});
    batch = std::min({batch, INT_MAX / rows, INT_MAX / 4 / width});
    if (!batch) throw std::runtime_error("too many detector points per incidence");
    times.batch = batch;
    times.slab = slab;
    Fourier<T> transform(d, 2 * p.no);
    Buffer<Mode> data(d);
    Buffer<Light> sun(d);
    Buffer<Polar<T>> waves(d, cells(int64_t(rows) * slab * p.ph)), partial(d, size_t(nb) * slab);
    times.projectOut += ms(start);
    for (int base = 0; base < p.ni; base += slab) {
        int nr = std::min(p.ni - base, slab), poses = nr * p.ph;
        for (int pos = 0; pos < poses; pos += batch) {
            start = Clock::now();
            int n = std::min(batch, poses - pos);
            std::vector<Light> l;
            l.reserve(n);
            for (int j = pos; j < pos + n; ++j) {
                double a = 2. * pi * ((j % p.ph) + .5) / p.np;
                l.emplace_back(pi - ti.angle[base + j / p.ph], -a);
            }
            sun.resize(n);
            sun.set(l.data());
            Transport trace;
            int k = tTrace(c, d, model, l, sun.p, data, trace);
            if (c.automatic && trace.remaining)
                throw std::runtime_error("unresolved transport in T-matrix, raise --max-depth");
            accumulate(stats, trace, true);
            FarField far(d, model, data, k, n, c.projected ? trace.lastDirect : 0, c.minAperture,
                         c.projected && (c.mesh.present() || c.wholeCaps), sun.p, int(c.mesh.screen.size()));
            far.result.resize(n * width);
            if (d.cpu) {
                Radiation job{far.shape, far.rows, far.src.p, nullptr, nullptr, nullptr, 0, 0, kH};
#pragma omp parallel for schedule(dynamic, 32)
                for (int j = 0; j < n * width; ++j) {
                    int q = j / width;
                    far.result.p[j] = job.integrate(far.begin[q], far.begin[q + 1], grid.p[j % width]);
                }
            } else {
                far.det.resize(n * width);
                dispatch(d, n * width, RepeatGrid{grid.p, far.det.p, width});
                far.launch(width, kH, c.mixed);
                d.sync();
            }
            times.field += ms(start);
            start = Clock::now();
            transform.apply(far.result.p, n * p.no);
            dispatch(d, n * rows,
                     Outgoing<T>{transform.output.p, bo.p, m.keys.p, waves.p, poses, pos, rows, p.no});
            d.sync();
            times.projectOut += ms(start);
        }
        start = Clock::now();
        if (construct) {
            dispatch(d, nb * nr,
                     IncidentFourier<T>{waves.p, m.keys.p, m.bands.p, phi.p, partial.p, nr, p.ph, freq,
                                        p.vertical});
            dispatch(d, cells(int64_t(tiles.size) * 32),
                     IncidentPolar<T>{partial.p, bi.p + base * cols, m.bands.p, tiles.p, m.value.p, nr, cols,
                                      base != 0});
            d.sync();
            times.projectIn += ms(start);
        }
        if (nodal) {
            start = Clock::now();
            dispatch(d, rows * poses, Align<T>{waves.p, m.keys.p, phi.p, poses, p.ph, freq});
            std::vector<double> beta(ti.angle.begin() + base, ti.angle.begin() + base + nr), w(nr);
            double units = c.dimensionless ? 2. * pi : c.lambda;
            double amplitude = units * kH * kH / (8. * pi * pi);
            for (int j = 0; j < nr; ++j)
                w[j] = inputWeights[base + j] * (p.horizontal ? 1. : .5) * amplitude * amplitude / p.ph;
            nodal->add(m.keys.p, waves.p, p.ph, beta, w, false);
            d.sync();
            times.nodal += ms(start);
        }
    }
    if (nodal) nodal->result.get(check.data(), nodal->angles);
}
} // namespace eik::tm
