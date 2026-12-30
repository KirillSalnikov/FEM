#include "tmatrix/mean.cuh"
#include <iostream>
#include <random>
using namespace eik;
using namespace eik::tm;
// Independently perform both small real contractions on the CPU and
// compare the complex Jones amplitudes of every roll frequency.
template <class T> void compare(int L, int width) {
    Device d(true);
    std::mt19937 rng(7777 + L);
    std::uniform_real_distribution<double> h(-1, 1);
    std::vector<double> grid = {0., .017, .1, .75, 1.53, 1.64, 1.84091, 3.1241, pi};
    int rows = size(L), na = int(grid.size());
    std::vector<Polar<T>> matrix(rows * width);
    Buffer<Polar<T>> y(d);
    basis(y, L, grid);
    for (auto& v : matrix) v = {{T(h(rng)), T(h(rng))}, {T(h(rng)), T(h(rng))}};
    Parseval<T> ref{matrix.data(), y.p, nullptr, nullptr, L, rows, width, 1, false};
    int scope = 4 * na * width;
    std::vector<Complex<T>> x(4 * width * L), v(scope * 3);
    std::vector<T> real(2 * L * na);
    auto at = [&](int m) -> Complex<T>* {
        return m < -L || m > L ? nullptr : v.data() + ((m + L) % 3) * scope;
    };
    double worst = 0.;
    for (int m = -L; m <= L + 2; m++) {
        if (m <= L) {
            int first = std::max(1, abs(m)), count = L - first + 1;
            auto outgoing = OutgoingSpin<T>{matrix.data(), x.data(), m, first, count, width};
            auto meridian = RealMeridian<T>{y.p, real.data(), m, first, count, rows, na};
            for (int i = 0; i < width * count; ++i) outgoing(i);
            for (int i = 0; i < na * count; i++) meridian(i);
            for (int z = 0; z < 2; ++z)
                for (int a = 0; a < na; ++a)
                    for (int i = 0; i < 2 * width; ++i) {
                        Complex<T> sum{};
                        for (int j = 0; j < count; ++j)
                            sum = sum + x[(z * count + j) * 2 * width + i] * real[(z * na + a) * count + j];
                        at(m)[(z * na + a) * 2 * width + i] = sum;
                    }
        }
        auto pair = CoherenceSidebands<T>{at(m), at(m - 2), nullptr, nullptr, na, width, 1, 1, false};
        for (int a = 0; a < na; a++)
            for (int q = 0; q < width; ++q) {
                auto z = pair.jones(a, q);
                auto r = ref.term(a, m - 1, q);
                auto e = (z + r * Z{-1., 0.}).sq();
                if (!std::isfinite(e)) throw std::runtime_error("nonfinite helicity");
                worst = std::max(worst, sqrt(e / (1 + r.sq())));
            }
    }

    if (worst > (sizeof(T) == 4 ? 1.e-5 : 1.e-13)) throw std::runtime_error("bad helicity");
}
int main() {
    for (int L : {1, 3, 7, 20, 36}) {
        compare<double>(L, 19);
        compare<float>(L, 19);
    }
}
