#pragma once
#include "model.hpp"

namespace eik {
// Mixture of wrapped Cauchy lobes centered on the *escaping* air waves.
// For a sphere direction s on the cone, the denominator of a lobe is
// 1+R^2 |s-d|^2 = a+b sin^2((phi-phi0)/2).
struct BeamLobes {
    // At most 70% of the probability is taken by four peaks. The
    // uniform component has support on the full observation circle.
    static constexpr int limit = 4;
    struct Lobe {
        float x, y, a, w;
    };
    Lobe peak[limit];
    double offset;
    int count;
    EHD double draw(double u, double& c, double& s) const {
        if (!count) return 1.;
        double q = (u >= 1. ? u - 1. : u);
        Lobe chosen{1., 0., 1., 0.};
        double prob = 1.;
        for (int j = 0; j < count; ++j) {
            auto v = peak[j];
            if (q >= 0. && q < v.w) {
                chosen = v;
                prob = q / v.w;
            }
            q -= v.w;
        }
        if (!chosen.w) prob = q / (1. - total());
        double sh, ch;
#ifdef __CUDA_ARCH__
        sincospi(prob - .5, &sh, &ch);
#else
        sh = sin(pi * (prob - .5));
        ch = cos(pi * (prob - .5));
#endif
        sh *= chosen.a;
        double r = 1. / (ch * ch + sh * sh);
        double re = (ch * ch - sh * sh) * r, im = 2. * sh * ch * r;
        double norm = 1. / sqrt(double(chosen.x) * chosen.x + double(chosen.y) * chosen.y);
        c = (chosen.x * re - chosen.y * im) * norm;
        s = (chosen.y * re + chosen.x * im) * norm;
        // Normalize in double before using chord lengths. Tiny errors
        // in cos/sin matter once the forward peaks become very thin.
        double pdf = 1.;
        for (int j = 0; j < count; ++j) {
            auto v = peak[j];
            double f = 1. / sqrt(double(v.x) * v.x + double(v.y) * v.y);
            double dx = c - v.x * f, dy = s - v.y * f;
            double q = double(v.a) * v.a;
            pdf += v.w * (4. * v.a / (4. * q + (1. - q) * (dx * dx + dy * dy)) - 1.);
        }
        return 1. / pdf;
    }
    EHD double total() const {
        double mass = 0.;
        for (int j = 0; j < count; ++j) mass += peak[j].w;
        return mass;
    }
};

} // namespace eik
