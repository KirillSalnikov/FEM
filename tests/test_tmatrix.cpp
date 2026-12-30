#include "tmatrix/mean.cuh"
#include <iostream>

using namespace eik;
namespace t = eik::tm;
static void check(bool valid, const char* why) {
    if (!valid) throw std::runtime_error(why);
}
// Direct evaluation in the laboratory frame. This test has no Wigner
// rotations, frequency selection, helicities or symmetry assumptions.
static std::vector<t::Pair> basis(double polar, double az, int L) {
    std::vector<t::Pair> b(t::size(L));
    t::meridian(polar, L, b.data());
    for (auto k : t::modes(L)) b[k.id()] = b[k.id()] * cis(k.m * az);
    return b;
}
static Mueller quadrature(const Config& c, const t::Matrix<double>& matrix, double theta) {
    auto& p = matrix.plan;
    int a = p.rin, b = p.rout;
    t::Rule rule(a + b + 2);
    int na = 2 * (a + b) + 3, nr = 2 * b + 5;
    Mueller answer{};
    for (int q = 0; q < int(rule.angle.size()); q++)
        for (int j = 0; j < na; j++) {
            double t = rule.angle[q], phi = (j + .21) * 2 * pi / na;
            Light light(pi - t, -phi);
            auto u = basis(t, phi, a);
            std::vector<t::Pair> coeff(t::size(b));
            for (auto g : matrix.layout.bands)
                for (int k = 0; k < g.n; k++)
                    coeff[g.row] = coeff[g.row] + u[matrix.layout.columns[g.col + k]].conj() *
                                                      matrix.value.p[g.first + k].wide();
            for (int r = 0; r < nr; r++) {
                double roll = (r + .31) * 2 * pi / nr;
                auto out = Detector::make(light, theta, roll);
                double ot = acos(std::clamp(out.d.z, -1., 1.)), op = atan2(out.d.y, out.d.x);
                Light frame(pi - ot, -op);
                auto v = basis(ot, op, b);
                Jones f{};
                for (int k = 0; k < t::size(b); k++) {
                    auto x = v[k], y = coeff[k];
                    f = f + Jones{x.p * y.p, x.p * y.s, x.s * y.p, x.s * y.s};
                }
                f = change(out.axes, frame.axes) * f *
                    change(light.axes, Detector::make(light, 0., roll).axes);
                auto m = Mueller::from(f * Z{0., -2. * c.lambda});
                for (int k = 0; k < 16; k++) answer.m[k] += rule.weight[q] * m.m[k] / (2. * na * nr);
            }
        }
    return answer;
}
static void mean() {
    char arg0[] = "test", arg1[] = "--ka", arg2[] = "1";
    char* argv[] = {arg0, arg1, arg2};
    Config c(3, argv);
    c.useSymmetry = false;
    c.tm.lin = 2;
    c.tm.lout = 3;
    c.theta = {0., 27.3, 90., 120., 180.};
    Device device(true);
    t::Plan plan(c, 1.);
    t::Matrix<double> matrix(device, plan);
    std::mt19937 rnd(19);
    std::uniform_real_distribution<double> h(-1., 1.);
    for (int j = 0; j < matrix.value.size; j++) matrix.value.p[j] = {h(rnd), h(rnd)};
    t::Timing time;
    std::vector<Mueller> result(c.theta.size());
    t::average(matrix, c, time, result);
    double worst = 0.;
    for (size_t a = 0; a < c.theta.size(); a++) {
        auto ref = quadrature(c, matrix, c.theta[a] * pi / 180.);
        for (int i = 0; i < 16; ++i) worst = std::max(worst, fabs(ref.m[i] - result[a].m[i]) / ref.m[0]);
    }
    std::cout << "T-matrix mean vs direct SO(3) quadrature " << worst << "\n";
    check(worst < 2.e-12, "wrong scattering-plane convention or orientation weights");
}
static void partitions() {
    char arg0[] = "test", arg1[] = "--ka", arg2[] = "2";
    char* argv[] = {arg0, arg1, arg2};
    Config c(3, argv);
    c.tm.lin = 10;
    c.tm.lout = 8;
    c.theta = {0., 27., 90., 111., 180.};
    Device d(true);
    for (bool sym : {false, true}) {
        c.useSymmetry = sym;
        t::Plan p(c, 1.);
        auto simulate = [&](int parts) {
            std::vector<Mueller> result(c.theta.size());
            double entries = 0.;
            int frequencies = 0;
            for (const auto& part : p.partitions(parts)) {
                t::Matrix<double> m(d, part);
                entries += m.value.size;
                frequencies += part.channels();
                for (auto band : m.layout.bands)
                    for (int j = 0; j < band.n; j++) {
                        int col = m.layout.columns[band.col + j];
                        int id = col + band.row * t::size(c.tm.lin);
                        m.value.p[band.first + j] = {sin(.32 * id), cos(.37 * id)};
                    }
                std::vector<Mueller> value(c.theta.size());
                t::Timing time;
                t::average(m, c, time, value);
                for (size_t j = 0; j < result.size(); j++)
                    for (int i = 0; i < 16; ++i) result[j].m[i] += value[j].m[i];
            }
            check(entries == p.count && frequencies == p.frequencies(), "incomplete frequency partition");
            return result;
        };
        auto ref = simulate(1);
        for (int parts : {2, 3, 4}) {
            auto result = simulate(parts);
            for (size_t j = 0; j < ref.size(); j++)
                for (int i = 0; i < 16; ++i)
                    check(std::abs(result[j].m[i] - ref[j].m[i]) < 2.e-12 * ref[j].m[0], "partitioned mean");
        }
    }
}
static void orthogonality() {
    int L = 12;
    t::Rule rule(L + 1);
    auto b = t::table(L, rule.angle);
    for (auto i : t::modes(L))
        for (auto j : t::modes(L)) {
            if (i.m != j.m) continue;
            Z a{};
            for (int k = 0; k <= L; k++) {
                auto u = b[k * t::size(L) + i.id()].conj(), v = b[k * t::size(L) + j.id()];
                a = a + (u.p * v.p + u.s * v.s) * (rule.weight[k] * 2. * pi);
            }
            check(fabs(a.r - double(i.id() == j.id())) < 1.e-12 && fabs(a.i) < 1.e-12, "harmonic norm");
        }
}
// On the prime meridian, a vertical reflection changes a component
// sign but must not mix degrees or polarizations, including at a pole.
static void reflection() {
    constexpr int L = 32;
    std::vector<t::Pair> b(t::size(L));
    for (double beta : {0., 0.25, 1.23, pi / 2., pi}) {
        t::meridian(beta, L, b.data());
        for (auto k : t::modes(L)) {
            auto direct = b[k.id()], ref = b[k.reflected()] * double(k.sign());
            check(ref.p.r == -direct.p.r && ref.p.i == -direct.p.i && ref.s.r == direct.s.r &&
                      ref.s.i == direct.s.i,
                  "meridian reflection");
        }
    }
}
static void rotations() {
    for (int L : {1, 4, 17, 64}) {
        int stride = t::dStart(L + 1);
        auto logs = t::logFactorials(2 * L);
        std::vector<t::Inclination> args;
        std::vector<double> angles = {0., 1.e-10, .171, pi / 2., 2.43, pi - 1.e-10, pi};
        std::vector<double> ref(angles.size() * stride), computed(ref.size(), NAN);
        std::vector<float> reduced(ref.size(), NAN);
        for (size_t j = 0; j < angles.size(); ++j) {
            args.push_back(t::Inclination::at(angles[j]));
            t::wigner(angles[j], L, ref.data() + j * stride);
        }
        t::Develop<double> full{args.data(), logs.data(), computed.data(), L, stride};
        t::Develop<float> mixed{args.data(), logs.data(), reduced.data(), L, stride};
        for (int i = 0; i < int(args.size()) * (2 * L + 1) * (L + 1); ++i) {
            full(i);
            mixed(i);
        }
        for (size_t j = 0; j < ref.size(); ++j) {
            check(std::abs(ref[j] - computed[j]) < 1.e-11, "Wigner rotation or symmetry");
            check(std::abs(ref[j] - reduced[j]) < 5.e-8, "mixed Wigner rotation");
        }
    }
}
int main() {
    partitions();
    rotations();
    reflection();
    orthogonality();
    mean();
}
