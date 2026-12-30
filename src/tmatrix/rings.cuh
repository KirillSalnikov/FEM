#pragma once
#include "kernels.cuh"
#include <optional>
namespace eik::tm {
// On a row with order m_o the input has m_i=m_o+r*q. Modulate by
// m_o once; an FFT over one rotation sector then provides every q.
template <class T> struct RingPack {
    IncidentFourier<T> a;
    const int* ids;
    Complex<T>* target;
    int base, count, N;
    EHD void operator()(int i) const {
        int u = i / a.az, j = i % a.az;
        int offset = 2 * u * N;
        bool active = u < count;
        const int row = active ? ids[base + u / a.mu] : 0;
        ModeKey k = a.keys[row];
        int col = (u % a.mu) * a.az + j;
        Complex<T> phase = a.phase[(k.m + a.order) * a.az + j];
        Polar<T> z = active ? a.wave[row * a.az * a.mu + col] * phase : Polar<T>{};
        target[offset + j] = z.p;
        target[offset + j + N] = z.s;
        if (a.mirror) {
            auto v = active ? a.wave[k.reflected() * a.az * a.mu + col] * (phase.conj() * T(k.sign()))
                            : Polar<T>{};
            target[offset + N - j - 1] = v.p * T(-1);
            target[offset + 2 * N - j - 1] = v.s;
        }
    }
};
template <class T> struct RingRead {
    IncidentFourier<T> a;
    const int* index;
    const Complex<T>* fft;
    const Complex<T>* shift;
    int first, base, rot, N;
    EHD void operator()(int i) const {
        int id = i / a.mu + first;
        auto b = a.bands[id];
        int q = (b.m - a.keys[b.row].m) / rot;
        // cuFFT uses negative Fourier phases. A half-grid shift
        // distinguishes adjacent sectors at the periodic boundary.
        int col = (index[b.row] - base) * a.mu + i % a.mu;
        int j = col * 2 * N + (q <= 0 ? -q : N - q);
        auto p = shift[q + N];
        a.dest[first * a.mu + i] = {fft[j] * p, fft[j + N] * p};
    }
};
template <class T> struct RingFourier {
    Device& d;
    const Plan& p;
    int N, tile = 0;
    std::optional<Fourier<T>> transform;
    Buffer<int> ids, index;
    Buffer<Complex<T>> shifts;
    std::vector<int> band;
    RingFourier(Device& dev, const Plan& plan, const Layout& layout, int slab)
        : d(dev), p(plan), N(p.np / p.rot), ids(d), index(d), shifts(d) {
        // Keep the CPU direct sum as an independent reference. The mode
        // center must fit the tabulated phase range. Since np > 2*rin,
        // rin >= rout also guarantees |m_i-m_o|/rot < N.
        if (d.cpu || p.rin < 24 || p.rin < p.rout || layout.rows.empty() || !layout.count) return;
        size_t limit = std::min<size_t>(size_t(96) << 20, (d.budget - d.reserved) / 6);
        const size_t extra = 2 * layout.rows.size() * sizeof(int) + (2ull * N + 1) * sizeof(Complex<T>);
        if (extra >= limit) return;
        limit -= extra;
        std::vector<int> labels, offsets(layout.rows.size(), -1);
        for (int i = 0; i < int(layout.rows.size()); ++i) {
            auto r = layout.rows[i];
            if (!r.n) continue;
            offsets[i] = int(labels.size());
            labels.push_back(i);
            band.push_back(r.first);
        }
        band.push_back(int(layout.bands.size()));
        size_t batch = std::min<size_t>(limit / (2ull * N * sizeof(Complex<T>)), labels.size() * slab);
        if (batch < size_t(slab)) return;
        tile = int(batch / 2) * 2;
        if (tile < slab) {
            tile = 0;
            return;
        }
        std::vector<Complex<T>> z(2 * N + 1);
        for (int q = -N; q <= N; ++q) z[N + q] = Complex<T>::of(cis(pi * q / N));
        ids.resize(labels.size());
        ids.set(labels.data());
        index.resize(offsets.size());
        index.set(offsets.data());
        shifts.resize(z.size());
        shifts.set(z.data());
        transform.emplace(d, N);
        transform->output.resize(cells(2LL * N * tile));
    }
    void apply(IncidentFourier<T> a) {
        int rows = tile / a.mu;
        for (int base = 0; base < ids.size; base += rows) {
            int end = std::min(base + rows, ids.size);
            auto fft = transform->output.p;
            dispatch(d, tile * a.az, RingPack<T>{a, ids.p, fft, base, (end - base) * a.mu, N});
            // cuFFT batches four fields per illumination, two per ring here.
            transform->apply(nullptr, tile / 2);
            dispatch(d, (band[end] - band[base]) * a.mu,
                     RingRead<T>{a, index.p, fft, shifts.p, band[base], base, p.rot, N});
        }
    }
};
} // namespace eik::tm
