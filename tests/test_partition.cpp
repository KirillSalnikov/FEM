#include "visibility.hpp"
#include <iostream>
#include <random>
using namespace eik;
int main() {
    std::mt19937_64 g(371);
    std::uniform_real_distribution<double> real(-1., 1.);
    int kept = 0;
    for (int q = 0; q < 100000; ++q) {
        Mask m{};
        m.full(q & 1);
        for (int i = 0; i < 3 && m.good(); ++i) m.crop({real(g), real(g), .65});
        if (!m.good()) continue;
        Silhouette s{};
        s.n = 6;
        for (int i = 0; i < s.n; ++i) {
            double scale = pow(10., 7. * real(g));
            Line h{real(g) * scale, real(g) * scale, real(g) * scale};
            if ((i + q) % 3 == 0) h.c -= h(m.v[g() % m.n]) + scale * real(g) * 1.e-13;
            if (shadowClass(m, h) != classifyShadow(m, h, true)) throw std::runtime_error("uncertain side");
            s.h[i] = h;
        }
        bool blocked = occludes(m, s);
        Visibility::Difference full{}, pieces{};
        Mask copy = m;
        if (blocked) subtract(copy, s, full);
        if (partitionShadow(m, s, pieces, true) != blocked) throw std::runtime_error("overlap");
        if (!blocked) continue;
        ++kept;
        if (full.n != pieces.n) throw std::runtime_error("count");
        for (int j = 0; j < full.n; ++j) {
            auto& a = full.fragments[j];
            auto& b = pieces.fragments[j];
            if (a.n != b.n) throw std::runtime_error("vertices");
            for (int k = 0; k < a.n; ++k)
                if (!Mask::coincident(a.v[k], b.v[k])) throw std::runtime_error("cut");
        }
    }
    if (kept < 5000) throw std::runtime_error("too few crossings");
    std::cout << "Visible splits verified: " << kept << "\n";
}
