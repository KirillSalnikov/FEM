#pragma once
#include "mean.cuh"
#include "project.cuh"
#include "hemisphere.cuh"
#include "cache.hpp"
#include "rings.cuh"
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
                  TraceRows& data, Transport& trace) {
    if (c.generalTrace())
        return importedTransport(c, d, s, inc, sun, Level{c.depth, int(inc.size()), c.minFlux, c.minAperture},
                                 data, trace);
    if (c.projected && c.wholeCaps)
        return prism(d, s, sun, int(inc.size()), c.depth, c.tau, data, trace, c.minFlux, c.minAperture, faces,
                     {}, c.tirCycles);
    return propagate(d, s, sun, int(inc.size()), c.depth, c.tau, true, data, trace, c.minFlux);
}

template <class T>
void assemble(Matrix<T>& m, const Config& c, double req, const Shape* model, Timing& times, Transport& stats,
              std::vector<Mueller>& check, WaveCache<T>& cache) {
    auto start = Clock::now();
    const Plan& p = m.plan;
    Device& d = m.device;
    bool construct = c.tm.construct();
    bool direct = c.tm.nodal || (c.tm.checkLin && p.part == 0);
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
    if (construct && p.parts == 1) basis(bi, p.rin, ti.angle, ti.weight, layout.columns.data());
    basis(bo, p.rout, to.angle, to.weight);

    Buffer<Complex<T>> pw(d);
    if (!d.cpu && (d.budget - d.reserved) / sizeof(Complex<T>) >= size_t(bo.size / 2)) {
        pw.resize(bo.size / 2);
        d.run(pw.size, OutWeights<T>{bo.p, m.keys.p, pw.p, rows / 2});
        bo.release();
    }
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
    if (cache.rings) {
        if (available < cache.per)
            throw std::runtime_error("insufficient device memory to stage a wave ring");
        available -= cache.per;
    }
    size_t slabBytes = (size_t(rows) * p.ph + nb + (p.parts > 1 ? cols : 0)) * sizeof(Polar<T>);
    int maxPolar = std::min({p.ni, INT_MAX / std::max(nb, 1), INT_MAX / rows / p.ph});
    if (p.parts > 1) maxPolar = std::min(maxPolar, INT_MAX / cols);
    int slab = int(std::min<size_t>(maxPolar, available / 2 / slabBytes));
    if (nodal) slab = std::min(slab, nodal->capacity(p.ph, p.ni, size_t(nb) * sizeof(Polar<T>)));
    if (!slab) throw std::runtime_error("insufficient memory for one T-matrix slab");
    bool packed = false;
#ifdef __CUDACC__
    packed = !d.cpu && c.mixed && std::is_same_v<T, float>;
#endif
    // Cap live FFT cells independently of the size of the ray queue.
    int limit = packed && available >= (size_t(512) << 20) ? 2 : 1;
    bool regular = packed && !c.mesh.present() && c.wholeCaps && c.projected && c.depth <= 32;
    int nominal = regular ? 256 : 64;
    int batch = std::min({c.batch ? c.batch : nominal, std::max(1, (limit << 20) / width), slab * p.ph});
    batch = std::min({batch, INT_MAX / rows, INT_MAX / 4 / width});
    if (!batch) throw std::runtime_error("too many detector points per incidence");
    // Make the last field panel of a full slab the same size whenever
    // possible, to avoid rebuilding an FFT plan for just a few rings.
    if (!c.batch && packed) {
        for (int x = batch; x >= batch / 2 + 1; --x)
            if ((slab * p.ph) % x == 0) {
                batch = x;
                break;
            }
    }
    // For shallow solid prisms many small detector batches can reuse
    // the same wavefront queue. Keep an explicit --batch as a hard cap.
    int front = batch;
    if (regular && !c.batch && available >= (size_t(1024) << 20))
        front = std::min(slab * p.ph, 512 / batch * batch);
    times.front = front;
    times.batch = batch;
    times.slab = slab;
    Fourier<T> transform(d, 2 * p.no);
    TraceRows data(d);
    Buffer<Light> sun(d);
    Buffer<Polar<T>> waves(d, cells(int64_t(rows) * slab * p.ph)), partial(d, size_t(nb) * slab);
#ifdef __CUDACC__
    PolarProjection polar(d);
    if constexpr (std::is_same_v<T, float>) {
        if (packed && pw.size) polar.init(p.rout, p.no, batch, pw);
        if (polar.table.size) ++times.polarParts;
    }
#endif
    times.projectOut += ms(start);
    RingFourier<T> rings(d, p, layout, slab);
    if (rings.tile) ++times.ringParts;
    for (int base = 0; base < p.ni; base += slab) {
        int nr = std::min(p.ni - base, slab), poses = nr * p.ph;
        int skip = p.part ? cache.transfer(p.part, base, nr, waves.p) : 0;
        for (int pos = skip * p.ph; pos < poses; pos += front) {
            start = Clock::now();
            int n = std::min(front, poses - pos);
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
                         c.projected && (c.generalTrace() || c.wholeCaps), sun.p, int(c.mesh.screen.size()),
                         data.attenuation.p);

            Buffer<int> offsets(d);
#ifdef __CUDACC__
            if (packed) {
                far.preparePacked(kH);
                offsets.resize(n + 1);
                offsets.set(far.begin.data());
            }
#endif
            for (int q = 0; q < n; q += batch) {
                int chunk = std::min(n - q, batch);
#ifdef __CUDACC__
                if constexpr (std::is_same_v<T, float>)
                    if (packed) {
                        transform.output.resize(cells(4LL * chunk * width));
                        if (far.apertures)
                            d.run(chunk * width, FFTFields<true>{far.pack.p, offsets.p + q, grid.p,
                                                                 transform.output.p, width, 2 * p.no});
                        else
                            d.run(chunk * width, FFTFields<false>{far.pack.p, offsets.p + q, grid.p,
                                                                  transform.output.p, width, 2 * p.no});
                        d.sync();
                    }
#endif
                if (!packed) {
                    far.result.resize(n * width);
                    if (d.cpu) {
                        Radiation job{far.shape, far.rows, far.src.p, nullptr, nullptr,
                                      nullptr,   0,        0,         kH,      far.attenuation};
#pragma omp parallel for schedule(dynamic, 32)
                        for (int j = 0; j < n * width; ++j) {
                            int t = j / width;
                            far.result.p[j] =
                                job.integrate(far.begin[t], far.begin[t + 1], grid.p[j % width]);
                        }
                    } else {
                        far.det.resize(n * width);
                        dispatch(d, n * width, RepeatGrid{grid.p, far.det.p, width});
                        far.launch(width, kH, c.mixed);
                        d.sync();
                    }
                }
                times.field += ms(start);
                start = Clock::now();
                transform.apply(packed ? nullptr : far.result.p, chunk * p.no);
#ifdef __CUDACC__
                if (polar.table.size) {
                    if constexpr (std::is_same_v<T, float>)
                        polar.apply(chunk, transform.output.p, m.keys.p, waves.p, poses, pos + q);
                } else
#endif
                    if (pw.size)
                    dispatch(d, chunk * (rows / 2),
                             OutPairs<T>{transform.output.p, pw.p, m.keys.p, waves.p, poses, pos + q,
                                         rows / 2, p.no});
                else
                    dispatch(
                        d, chunk * rows,
                        Outgoing<T>{transform.output.p, bo.p, m.keys.p, waves.p, poses, pos + q, rows, p.no});
                d.sync();
                times.projectOut += ms(start);
                start = Clock::now();
            }
        }
        if (!p.part) cache.transfer(0, base, nr, waves.p);
        start = Clock::now();
        if (construct) {
            if (p.parts > 1) {
                std::vector<double> angles(ti.angle.begin() + base, ti.angle.begin() + base + nr);
                std::vector<double> weights(ti.weight.begin() + base, ti.weight.begin() + base + nr);
                basis(bi, p.rin, angles, weights, layout.columns.data());
            }
            IncidentFourier<T> azimuth{waves.p, m.keys.p, m.bands.p, phi.p,     partial.p,
                                       nr,      p.ph,     freq,      p.vertical};
            if (rings.tile)
                rings.apply(azimuth);
            else
                dispatch(d, nb * nr, azimuth);
            dispatch(d, cells(int64_t(tiles.size) * 32),
                     IncidentPolar<T>{partial.p, bi.p + (p.parts == 1 ? base * cols : 0), m.bands.p, tiles.p,
                                      m.value.p, nr, cols, base != 0});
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
