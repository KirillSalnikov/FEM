// Coherent azimuthal integral at fixed incidence, including all Mueller entries.
// Only this optional FP64 probe links FFTW. It shares the actual transport,
// finite footprints, shadow convention and vector diffraction with FEM.
#include "multilevel.hpp"
#include <fftw3.h>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>
#include <iomanip>
#include <iostream>

using namespace eik;
namespace {

struct Spectrum {
    // Translation under exp(-i c . (cos phi, sin phi)), with c measured in radians.
    double x, y, r;
    int order;
    Z phase(double c, double s) const { return cis(x * c + y * s); }
};

int smooth(int n) {
    for (;; n++) {
        int i = n;
        for (int p : {2, 3, 5, 7})
            while (i % p == 0) i /= p;
        if (i == 1) return n;
    }
}
// Shift the periodic Fourier contour by sigma. The absolute bilateral
// tail beyond m is <= 2 exp(r sinh(sigma)-(m+1)sigma)/(1-exp(-sigma)).
int band(double r) {
    if (!(r >= 0. && r < 1.e6)) throw std::runtime_error("excessive or invalid angular bandwidth");
    if (r < 1.e-14) return 0;
    auto valid = [&](int m) {
        double t = acosh((m + 1.) / r);
        return (m + 1.) * t - r * sinh(t) + log(-expm1(-t)) > log(2.e13);
    };
    int hi = int(ceil(r + 16 * cbrt(1. + r) + 32)), lo = int(floor(r)) - 1;
    while (!valid(hi)) hi *= 2;
    while (hi > lo + 1) {
        int m = (lo + hi) / 2;
        if (valid(m))
            hi = m;
        else
            lo = m;
    }
    return hi;
}
// Miller recursion normalized by J0 + 2(J2+J4+...) = 1. The outgoing
// and incoming Jones rotations add at most two further harmonics.
void translate(const Spectrum& c, std::vector<Z>& v, std::vector<double>& b) {
    std::fill(v.begin(), v.end(), Z{});
    if (!c.order) {
        v[0] = {1, 0};
        return;
    }
    int l = c.order;
    int extra = 8 + int(ceil(2 * cbrt(c.r)));
    int m = l + extra;
    b.resize(m + 2);
    b[m + 1] = 0.;
    b[m] = 1.;
    for (int q = m; q > 0; --q) {
        b[q - 1] = (2. * q / c.r) * b[q] - b[q + 1];
        if (fabs(b[q - 1]) > 1.e240)
            for (int j = q - 1; j <= m + 1; ++j) b[j] *= 1.e-240;
    }
    double norm = b[0];
    for (int q = 2; q <= m; q += 2) norm += 2. * b[q];
    Z pos{-c.y / c.r, -c.x / c.r}, neg{c.y / c.r, -c.x / c.r};
    Z a{1. / norm, 0}, d = a;
    v[0] = a * b[0];
    for (int j = 1; j <= l; ++j) {
        a = a * pos;
        d = d * neg;
        v[j] = a * b[j];
        v[v.size() - j] = d * b[j];
    }
}

using Field = std::vector<Jones>;
static_assert(sizeof(Jones) == 4 * sizeof(fftw_complex) && sizeof(Z) == sizeof(fftw_complex));
struct FFT {
    std::map<std::tuple<int, int, int, int>, fftw_plan> plans;
    std::map<int, std::vector<UV>> nodes;
    size_t entries = 0;
    void startAngle() {
        if (entries * sizeof(UV) >= (size_t(32) << 20)) {
            nodes.clear();
            entries = 0;
        }
    }
    const std::vector<UV>& roots(int n) {
        auto& table = nodes[n];
        if (table.empty()) {
            entries += n;
            table.reserve(n);
            for (int t = 0; t < n; ++t) table.push_back({cos(2 * pi * t / n), sin(2 * pi * t / n)});
        }
        return table;
    }
    template <class T> void run(T* p, int n, int sign) {
        constexpr int howmany = sizeof(T) / sizeof(fftw_complex);
        fftw_plan& plan = plans[{n, sign, howmany, fftw_alignment_of(reinterpret_cast<double*>(p))}];
        auto out = reinterpret_cast<fftw_complex*>(p);
        if (!plan) {
            plan = fftw_plan_many_dft(1, &n, howmany, out, nullptr, howmany, 1, out, nullptr, howmany, 1,
                                      sign, FFTW_ESTIMATE);
            if (!plan) throw std::bad_alloc();
        }
        fftw_execute_dft(plan, out, out);
    }
    ~FFT() {
        for (auto& it : plans) fftw_destroy_plan(it.second);
    }
};

void add(Mueller& out, Jones a, double weight) {
    auto x = Mueller::from(a);
    for (int i = 0; i < 16; ++i) out.m[i] += weight * x.m[i];
}

struct Patch {
    const Face& face;
    const Mask& mask;
    const Source& w;
    Spectrum displacement{};
    double z;
    double full = 0.;
    int order = 0, samples = 0;
    void prepare(const Light& l, double s) {
        // The vertex mean is inside each convex aperture. All points of
        // the aperture therefore lie within the radius used for the tail.
        full = 0.;
        UV a[Mask::limit];
        double x = 0., y = 0.;
        for (int t = 0; t < mask.n; ++t) {
            Vec v = face.point(mask.v[t].x, mask.v[t].y);
            if (w.shadow) v = v - w.carrier * dot(w.carrier, v);
            a[t] = {s * dot(l.axes.p, v), s * dot(l.axes.s, v)};
            x += a[t].x;
            y += a[t].y;
            full = std::max(full, hypot(a[t].x, a[t].y));
        }
        x /= mask.n;
        y /= mask.n;
        double r = 0.;
        for (int t = 0; t < mask.n; ++t) r = std::max(r, hypot(a[t].x - x, a[t].y - y));
        double d = hypot(x, y);
        displacement = {x, y, d, band(d)};
        order = band(r) + 2;
        samples = smooth(2 * order + 1);
    }
    Jones at(const Detector& d, double kH) const { return d.finish(radiate(face, mask, w, d, kH), kH); }
    // Affine dependence on the two azimuth cosines at fixed theta.
    struct Form {
        double base, c, s;
        double operator()(UV t) const { return base + c * t.x + s * t.y; }
    };
    struct Factors {
        Form u, v, angle;
    };
    Factors factors(const Light& l, double st, double ct, double kH) const {
        auto project = [&](Vec r) {
            if (w.shadow) r = r - w.carrier * dot(r, w.carrier);
            return Form{kH * dot(w.carrier - l.d * ct, r), -kH * st * dot(l.axes.p, r),
                        -kH * st * dot(l.axes.s, r)};
        };
        auto angle = project(face.point(mask.v[0].x, mask.v[0].y));
        angle.base += kH * w.delay;
        angle.c += displacement.x;
        angle.s += displacement.y;
        return {project(face.u), project(face.v), angle};
    }
};

// Optional audit only. The actual integral does not store individual fields.
// For every Mueller entry, |M_ij(A+B)-M_ij(A)-M_ij(B)| <= 2 sqrt(I_A I_B)
// after integration (unitary Pauli matrices, then Cauchy-Schwarz).
struct Audit {
    double percent = 0., seconds = 0.;
    size_t tested = 0, large = 0, across = 0;
    std::vector<Field> rows;
    std::vector<double> z;
    std::vector<Mueller> self;
    void finish(Mueller total, double units) {
        auto start = Clock::now();
        if (rows.empty() || total.m[0] <= 0.) return;
        const double cut = total.m[0] * percent * .01;
        double scale = units * units / rows.front().size();
        // Sort by power, then stop as soon as the bound applies to the
        // entire remaining suffix. The aggregate still includes its phases.
        std::vector<size_t> byPower(rows.size());
        std::iota(byPower.begin(), byPower.end(), 0);
        std::sort(byPower.begin(), byPower.end(),
                  [&](size_t a, size_t b) { return self[a].m[0] > self[b].m[0]; });
        for (size_t p = 0; p < rows.size(); ++p) {
            size_t i = byPower[p];
            for (size_t q = p + 1; q < rows.size(); ++q) {
                size_t j = byPower[q];
                if (2. * sqrt(self[i].m[0] * self[j].m[0]) < cut * (1. - 1.e-10)) break;
                ++tested;
                Mueller both{};
                for (size_t t = 0; t < rows[i].size(); ++t) add(both, rows[i][t] + rows[j][t], scale);
                double signal = 0.;
                for (int s = 0; s < 16; ++s)
                    signal = std::max(signal, fabs(both.m[s] - self[i].m[s] - self[j].m[s]));
                if (signal >= cut) {
                    ++large;
                    across += z[i] != z[j];
                }
            }
        }
        seconds = ms(start) * .001;
    }
};

struct Measurement {
    Mueller total{}, self{}, families{};
    long long calls = 0, internal = 0;
    int groups = 0, n = 0, reference = 0;
    double seconds = 0.;
};

Measurement moments(std::vector<Patch>& patches, const Light& l, double theta, double kH, double units,
                    FFT& fft, bool folded, Audit& audit) {
    auto start = Clock::now();
    Measurement out;
    const double st = (theta == 0 || theta == pi) ? 0. : sin(theta);
    int order = 2;
    double radius = 0.;
    for (auto& patch : patches) {
        patch.prepare(l, st * kH);
        order = std::max(order, patch.order + patch.displacement.order);
        radius = std::max(radius, patch.full);
    }
    // A circular convolution of length > 2*(L_patch+L_translation)
    // is a linear convolution on [-L,L]. No winding of retained modes.
    out.reference = smooth(2 * (band(radius) + 2) + 1);
    // When the translation is summed exactly at the FFT roots there is no
    // extra truncation. The actual aperture radius bounds the total field.
    int n = folded ? out.reference : smooth(2 * order + 1);
    for (auto& f : patches) n = std::max(n, f.samples);
    if (n > 2000000) throw std::runtime_error("angular spectrum workspace exceeds limit");
    out.n = n;
    if (audit.percent > 0 && patches.size() > (size_t(512) << 20) / sizeof(Jones) / n)
        throw std::runtime_error("individual fields exceed the 512 MiB audit budget, omit --audit-pct");
    int inGroup = 0;
    Field total(n), block(n);
    std::vector<Z> shift(n), local(n), expanded(n);
    std::vector<double> b;
    auto& ring = fft.roots(n);
    Z scale{0., kH * kH / (4. * pi)};
    auto rotate = [](Jones a, UV d) { return a * Jones{{d.x, 0}, {-d.y, 0}, {d.y, 0}, {d.x, 0}}; };
    double z = -2.;
    auto flush = [&]() {
        for (int i = 0; i < n; ++i) {
            add(out.families, rotate(block[i], ring[i]), units * units / n);
            total[i] = total[i] + block[i];
            block[i] = {};
        }
    };
    for (auto& f : patches) {
        // This grouping only diagnoses internal vs external interference.
        // Every pair is retained in total, even for an arbitrary mesh.
        if (!out.groups || fabs(f.z - z) > 1.e-10) {
            if (out.groups) flush();
            z = f.z;
            ++out.groups;
            inGroup = 0;
        }
        out.internal += inGroup++;
        if (audit.percent > 0) {
            audit.rows.emplace_back(n);
            audit.z.push_back(z);
            audit.self.emplace_back();
        }
        int m = f.samples;
        out.calls += m;
        auto& c = f.displacement;
        // Output polarization is affine in cos(phi),sin(phi); apply the
        // common incident rotation once after the coherent sum.
        const double ct = cos(theta);
        auto& current = f.w.current;
        Jones p0 = current.project({l.d * (-st), {}}) * scale;
        Jones pc = current.project({l.axes.p * ct, l.axes.s}) * scale;
        Jones ps = current.project({l.axes.s * ct, l.axes.p * (-1.)}) * scale;
        auto map = [&](UV d, Z s) {
            auto e = [&](Z a, Z b, Z c) { return (a + b * d.x + c * d.y) * s; };
            return Jones{e(p0.a, pc.a, ps.a), e(p0.b, pc.b, ps.b), e(p0.c, pc.c, ps.c), e(p0.d, pc.d, ps.d)};
        };
        auto affine = f.factors(l, st, ct, kH);
        auto& nodes = fft.roots(m);
        for (int i = 0; i < m; ++i) {
            auto d = nodes[i];
            local[i] = cis(affine.angle(d)) * aperture(f.mask, affine.u(d), affine.v(d)) * f.w.jac;
            add(out.self, rotate(map(d, local[i]), d), units * units / m);
        }
        fft.run(local.data(), m, FFTW_FORWARD);
        std::fill(expanded.begin(), expanded.end(), Z{});
        for (int i = -f.order; i <= f.order; ++i)
            expanded[i < 0 ? n + i : i] = local[i < 0 ? m + i : i] * Z{1. / m, 0.};
        fft.run(expanded.data(), n, FFTW_BACKWARD);
        if (folded) {
            // Sum the Bessel translation analytically at each FFT root.
            for (int t = 0; t < n; ++t) shift[t] = c.phase(-ring[t].x, -ring[t].y);
        } else {
            translate(c, shift, b);
            fft.run(shift.data(), n, FFTW_BACKWARD);
        }
        for (int t = 0; t < n; ++t) {
            auto a = map(ring[t], expanded[t] * shift[t]);
            block[t] = block[t] + a;
            if (audit.percent > 0) {
                Jones e = rotate(a, ring[t]);
                audit.rows.back()[t] = e;
                add(audit.self.back(), e, units * units / n);
            }
        }
    }
    flush();
    // Parseval in the inverse-transform basis is the average, including
    // both conjugate terms of every unordered pair exactly once.
    for (int t = 0; t < n; ++t) add(out.total, rotate(total[t], ring[t]), units * units / n);
    out.seconds = ms(start) * .001;
    audit.finish(out.total, units);
    return out;
}

Measurement dense(const std::vector<Patch>& patches, const Light& l, double theta, double kH, double units,
                  int n) {
    auto start = Clock::now();
    Measurement out;
    out.n = n;
    for (int i = 0; i < n; ++i) {
        Detector d = Detector::make(l, theta, 2 * pi * (i + .375) / n);
        Jones y{};
        for (auto& f : patches) y = y + f.at(d, kH);
        add(out.total, y, units * units / n);
    }
    out.seconds = ms(start) * .001;
    out.calls = int64_t(n) * patches.size();
    return out;
}
void matrix(Mueller a) {
    std::cout << '[';
    for (int i = 0; i < 16; i++) std::cout << (i ? "," : "") << a.m[i];
    std::cout << ']';
}
double error(Mueller x, Mueller base) {
    double e = 0.;
    for (int j = 0; j < 16; ++j) e = std::max(e, fabs(x.m[j] - base.m[j]));
    return base.m[0] > 0 ? 100 * e / base.m[0] : e == 0. ? 0. : 1.e300;
}
} // namespace
int main(int argc, char** argv) try {
    if (argc == 1 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: fem_pairs [--check] [--folded] [--audit-pct P] --ka K --beta B --gamma G "
                     "--theta-range T T "
                  << "--depth D --diffraction projected [shape flags]\n"
                  << "FP64, one fixed incidence, one JSON line per theta, average over the full azimuth.\n";
        return 0;
    }
    bool check = false, folded = false;
    double auditPct = 0.;
    int k = 1;
    for (int j = 1; j < argc; ++j) {
        if (std::string(argv[j]) == "--check")
            check = true;
        else if (std::string(argv[j]) == "--folded")
            folded = true;
        else if (std::string(argv[j]) == "--audit-pct") {
            if (++j == argc || !((auditPct = number(argv[j])) > 0.))
                throw std::invalid_argument("specify a positive pair threshold in percent of M11");
        } else if (std::string(argv[j]) == "--output" || std::string(argv[j]) == "--threads")
            throw std::invalid_argument("one CPU thread, redirect the JSON lines on stdout");
        else
            argv[k++] = argv[j];
    }
    Config c(k, argv);
    if(c.kappa>0.)throw std::invalid_argument("the standalone azimuth expansion requires --ri N 0");
    if (c.sizes.size() != 1 || c.sweep || c.tm.enabled || c.azimuths != 1 || c.jones || c.phi != 0.)
        throw std::invalid_argument("specify one incidence without a fixed detector azimuth");
    omp_set_num_threads(1);
    Shape shape(c.n, c.diameter, c.mu, c.wholeCaps);
    auto all = c.mesh.panels;
    if (c.mesh.present()) {
        all.insert(all.end(), c.mesh.screen.begin(), c.mesh.screen.end());
        shape.attach(all.data(), int(c.mesh.panels.size()), c.mesh.req, c.mesh.rims.data());
    }
    Device d(true);
    TraceRows data(d);
    Transport t{};
    double kH = c.sizes[0] / shape.req, units = c.dimensionless ? 1. : c.lambda / (2 * pi);
    Light l(c.beta * pi / 180., c.gamma * pi / 180.);
    int n = 0;
    bool clipped = c.projected && c.wholeCaps;
    auto start = Clock::now();
    if (shape.n != 1.) {
        if (c.mesh.present())
            n = importedTransport(c, d, &shape, {l}, &l, {c.depth, 1, c.minFlux, c.minAperture}, data, t);
        else if (clipped)
            n = prism(d, &shape, &l, 1, c.depth, c.tau, data, t, c.minFlux, c.minAperture, faces, {}, c.tirCycles);
        else
            n = propagate(d, &shape, &l, 1, c.depth, c.tau, true, data, t, c.minFlux);
    }
    if (c.automatic && t.remaining) throw std::runtime_error("raise the depth cap or set --depth explicitly");
    std::vector<Patch> patches;
    std::unique_ptr<FarField> field;
    if (n) {
        field =
            std::make_unique<FarField>(d, &shape, data, n, 1, c.projected ? t.lastDirect : 0, c.minAperture,
                                       clipped || c.mesh.present(), &l, int(c.mesh.screen.size()));
        std::vector<int> idx(field->begin[1]);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(),
                         [&](int i, int j) { return field->src.p[i].carrier.z < field->src.p[j].carrier.z; });
        for (int i : idx) {
            auto& w = field->src.p[i];
            auto& m = field->rows[w.index].support;
            if (m.n >= 3) patches.push_back({shape.facet(w.face), m, w, {}, w.carrier.z});
        }
    }
    double prepare = ms(start) * .001;
    FFT fft;
    for (double deg : c.theta) {
        const double theta = deg * pi / 180.;
        fft.startAngle();
        Audit audit;
        audit.percent = auditPct;
        auto result = moments(patches, l, theta, kH, units, fft, folded, audit);
        long long count = patches.size();
        std::cout << std::setprecision(16) << "{\"ka\":" << c.sizes[0] << ",\"theta_deg\":" << deg
                  << ",\"beta_deg\":" << c.beta << ",\"gamma_deg\":" << c.gamma << ",\"beams\":" << count
                  << ",\"pairs\":" << count * (count - 1) / 2
                  << ",\"projected\":" << (c.projected ? "true" : "false") << ",\"depth_cap\":" << c.depth
                  << ",\"active_at_cap\":" << t.remaining << ",\"within_family_pairs\":" << result.internal
                  << ",\"groups\":" << result.groups << ",\"folded\":" << (folded ? "true" : "false")
                  << ",\"grid\":" << result.n << ",\"calls\":" << result.calls
                  << ",\"transport_s\":" << prepare << ",\"integral_s\":" << result.seconds
                  << ",\"diagonal_delta_pct\":" << error(result.self, result.total)
                  << ",\"family_delta_pct\":" << error(result.families, result.total) << ",\"mean\":";
        matrix(result.total);
        std::cout << ",\"diagonal\":";
        matrix(result.self);
        std::cout << ",\"families\":";
        matrix(result.families);
        if (auditPct > 0) {
            std::cout << ",\"audit_pct\":" << audit.percent << ",\"tested\":" << audit.tested
                      << ",\"large\":" << audit.large << ",\"large_across_families\":" << audit.across
                      << ",\"audit_s\":" << audit.seconds;
        }
        if (check) {
            auto coarse = dense(patches, l, theta, kH, units, 64);
            std::cout << ",\"sparse64_s\":" << coarse.seconds
                      << ",\"sparse64_delta_pct\":" << error(coarse.total, result.total);
            auto v = dense(patches, l, theta, kH, units, result.reference);
            std::cout << ",\"direct_grid\":" << v.n << ",\"direct_s\":" << v.seconds
                      << ",\"direct_calls\":" << v.calls
                      << ",\"direct_delta_pct\":" << error(result.total, v.total) << ",\"direct\":";
            matrix(v.total);
        }
        std::cout << "}\n" << std::flush;
        if (!std::cout) throw std::runtime_error("failed to write azimuth data");
    }
} catch (std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
