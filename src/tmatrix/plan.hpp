#pragma once
#include "../cli.hpp"
#include "harmonics.hpp"
#include <cstdint>
#include <iomanip>
#include <map>

namespace eik::tm {
inline int residue(int m, int r) {
    return (m % r + r) % r;
}
struct Plan {
    int rin, rout, nt, np, no, rot;
    bool horizontal, vertical;
    int ni, ph, polar, span;
    int part = 0, parts = 1;
    int frequencies() const { return (vertical ? span + 1 : 2 * span + 1); }
    int channels() const { return 1 + (frequencies() - 1 - part) / parts; }
    double count, bandCount, tileCount;
    int channel(int output, int input) const {
        int q = (output - input) / rot;
        return vertical ? abs(q) : q + span;
    }
    bool keep(int output, int input) const { return parts == 1 || channel(output, input) % parts == part; }
    // A frequency contribution is kept intact for every incident and
    // outgoing degree. Interleave frequencies to balance memory use.
    // Count all partitions in one pass without allocating their layouts.
    std::vector<Plan> partitions(int stride) const {
        if (stride < 1 || stride > frequencies())
            throw std::invalid_argument("more partitions than independent azimuth orders");
        if (stride == 1) return {*this};
        if (rout > 512 || rin > 2048)
            throw std::invalid_argument("frequency streaming requires lout <= 512 and lin <= 2048");
        std::vector<Plan> groups(stride, *this);
        for (int i = 0; i < stride; i++) {
            auto& g = groups[i];
            g.part = i;
            g.parts = stride;
            g.count = g.bandCount = g.tileCount = 0.;
        }
        for (int m = vertical ? 0 : -rout; m <= rout; m++) {
            int rows = 2 * (rout - std::max(1, abs(m)) + 1);
            for (int mi = -rin + residue(m + rin, rot); mi <= rin; mi += rot) {
                auto& g = groups[channel(m, mi) % stride];
                int cols = (rin - std::max(1, abs(mi)) + 1) * (horizontal ? 1 : 2);
                g.count += double(rows) * cols;
                g.bandCount += rows;
                g.tileCount += rows * ((cols + 31) / 32);
            }
        }
        return groups;
    }
    explicit Plan(const Config& c, double req, int storedOrder = 0, bool h = false, bool v = false) {
        rot = c.useSymmetry ? (c.mesh.present() ? c.mesh.order : 6) : 1;
        vertical = c.useSymmetry && (!c.mesh.present() || c.mesh.vertical);
        horizontal = c.useSymmetry && (!c.mesh.present() || c.mesh.horizontal);
        if (storedOrder) {
            rot = storedOrder;
            horizontal = h;
            vertical = v;
        }
        double radius = .5 * sqrt(1. + c.diameter * c.diameter);
        if (c.mesh.present()) {
            radius = 0.;
            for (const auto& f : c.mesh.panels) {
                if (f.rim >= 0) {
                    const auto& rim = c.mesh.rims[f.rim];
                    for (int j = 0; j < rim.count; ++j) {
                        auto v = rim.v[j];
                        radius = std::max(radius, sqrt(norm2(f.point(v.x, v.y))));
                    }
                    continue;
                }
                for (Vec v : {f.a, f.a + f.u, f.a + f.v}) radius = std::max(radius, sqrt(norm2(v)));
                if (!f.tri) radius = std::max(radius, sqrt(norm2(f.a + f.u + f.v)));
            }
        }
        // A starting band, not a convergence test. The PO kernel may have
        // especially fine structure in the direction of incidence.
        double x = c.sizes[0] * radius / req;
        double start = ceil(x + 3.5 * cbrt(x) + 2.);
        if (start > 1.e6 && !c.tm.lout) throw std::invalid_argument("specify finite multipole orders");
        rout = c.tm.lout ? c.tm.lout : int(start);
        rin = c.tm.lin ? c.tm.lin : rout;
        auto roundUp = [](int n, int step) { return ((n + step - 1) / step) * step; };
        int cell = rot * (vertical ? 2 : 1);
        nt = c.tm.nt ? c.tm.nt : roundUp(rin + 1, 2);
        np = c.tm.nphi ? c.tm.nphi : roundUp(2 * rin + 1, cell);
        no = c.tm.nout ? c.tm.nout : rout + 1;
        if (nt <= rin || np <= 2 * rin || no <= rout || (horizontal && (nt & 1)) || np % cell)
            throw std::invalid_argument("require nt > lin, nphi > 2 lin, nout > lout, even nt with "
                                        "horizontal reflection and nphi divisible by " +
                                        std::to_string(cell));
        ni = nt / (horizontal ? 2 : 1);
        ph = np / cell;
        polar = horizontal ? (rin + rout + 2) / 2 : rin + rout + 1;
        span = (rin + rout) / rot;
        // Count values, bands and projection tiles without constructing
        // a single mode. Use floating point for dry runs beyond int64.
        std::vector<double> cols(rot), bands(rot), tiles(rot);
        for (int m = -rin; m <= rin; m++) {
            int g = residue(m, rot);
            int n = (rin - std::max(1, abs(m)) + 1) * (horizontal ? 1 : 2);
            cols[g] += n;
            bands[g] += 1;
            tiles[g] += (n + 31) / 32;
        }
        count = bandCount = tileCount = 0.;
        for (int m = vertical ? 0 : -rout; m <= rout; m++) {
            int g = residue(m, rot);
            double rows = 2. * (rout - std::max(1, abs(m)) + 1);
            count += cols[g] * rows;
            bandCount += bands[g] * rows;
            tileCount += tiles[g] * rows;
        }
    }
    void report(std::ostream& out) const {
        out << "\"lin\":" << rin << ",\"lout\":" << rout << ",\"nt\":" << nt << ",\"nphi\":" << np
            << ",\"nout\":" << no << ",\"rotations\":" << rot << ",\"horizontal\":" << int(horizontal)
            << ",\"vertical\":" << int(vertical) << ",\"incidences\":" << int64_t(ni) * ph
            << ",\"detectors\":" << 2LL * no * no << ",\"stored_coefficients\":" << count
            << ",\"mean_polar\":" << polar << ",\"mean_bands\":" << (vertical ? span + 1 : 2 * span + 1);
    }
    bool indexable(bool construct) const {
        return rout <= 512 && int64_t(ni) * ph <= INT_MAX / 2 && 2LL * no * no <= INT_MAX / 4 &&
               int64_t(size(rout)) * no <= INT_MAX && int64_t(size(rout)) * ph <= INT_MAX &&
               (!construct || (rin <= 2048 && count <= INT_MAX && tileCount * 32 <= INT_MAX &&
                               (parts > 1 || int64_t(size(rin)) * ni <= INT_MAX)));
    }
    void check(bool construct) const {
        if (!indexable(construct))
            throw std::invalid_argument(
                "T-matrix exceeds the in-memory indexing range, use --dry-run or --fullauto");
    }
};
// Each band contains one output multipole and all allowed input degrees
// and polarizations at a single signed input order m. For a vertical
// reflection, use the row at -m_out to recover negative output orders.
struct Band {
    int row, m, first, n, col;
};
struct Row {
    int first, n;
};
struct Tile {
    int band, offset;
};
struct Layout {
    std::vector<Band> bands;
    std::vector<int> columns;
    std::vector<Row> rows;
    std::vector<Tile> tiles;
    int count = 0;
    explicit Layout(const Plan& p, bool construct = true) {
        if (!construct) return;
        bands.reserve(size_t(p.bandCount));
        columns.reserve(size(p.rin));
        rows.reserve(size(p.rout));
        tiles.reserve(size_t(p.tileCount));
        auto all = modes(p.rin);
        const int groups = p.rot * (p.horizontal ? 2 : 1);
        std::vector<std::map<int, std::vector<int>>> index(groups);
        auto group = [&](ModeKey k) {
            return residue(k.m, p.rot) + (p.horizontal ? p.rot * k.horizontal() : 0);
        };
        for (auto k : all) index[group(k)][k.m].push_back(k.id());
        std::vector<std::vector<Band>> pattern(groups);
        for (int g = 0; g < groups; ++g)
            for (auto& it : index[g]) {
                pattern[g].push_back({-1, it.first, 0, int(it.second.size()), int(columns.size())});
                columns.insert(columns.end(), it.second.begin(), it.second.end());
            }
        for (auto q : modes(p.rout)) {
            int first = int(bands.size());
            if (!p.vertical || q.m >= 0) {
                for (auto b : pattern[group(q)]) {
                    if (!p.keep(q.m, b.m)) continue;
                    b.row = q.id();
                    b.first = count;
                    count += b.n;
                    for (int i = 0; i < b.n; i += 32) tiles.push_back({int(bands.size()), i});
                    bands.push_back(b);
                }
            }
            rows.push_back({first, int(bands.size()) - first});
        }
        if (double(count) != p.count || double(tiles.size()) != p.tileCount ||
            double(bands.size()) != p.bandCount || int(columns.size()) != size(p.rin))
            throw std::logic_error("inconsistent block layout");
    }
};
} // namespace eik::tm
