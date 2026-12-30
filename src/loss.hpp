#pragma once
#include "mask.hpp"
#include "optics.hpp"

namespace eik {
// e^(-i wt). Jones amplitudes on real Snell rays. The normal component
// of the complex wave vector in the particle is chosen to decay. For an
// internal incidence above the real critical angle the ray model keeps
// the ordinary TIR phase and accounts for loss on the incoming segment.
EHD Z passiveRoot(double n, double kappa, double airCos) {
    double a = (n - 1.) * (n + 1.) + airCos * airCos - kappa * kappa, b = n * kappa;
    double m = sqrt(.5 * (hypot(a, 2. * b) + fabs(a)));
    if (m == 0.) return {};
    return a >= 0. ? Z{m, b / m} : Z{b / m, m};
}
struct Fresnel {
    Z rp, rs, tp, ts;
};
EHD Fresnel lossyInterface(double n, double kappa, double airCos, bool inside) {
    const Z m{n, kappa}, e = m * m, q = passiveRoot(n, kappa, airCos), c{airCos, 0.};
    const Z ip = Z{1., 0.} / (e * c + q), is = Z{1., 0.} / (c + q);
    double sign = inside ? -1. : 1.;
    const Z t = (inside ? q : c) * 2.;
    return {(e * c - q) * ip * sign, (c - q) * is * sign, m * t * ip, t * is};
}
EHD void absorbingFresnel(const Face& f, Vec d, double n, double kappa, Branch* b, int count) {
    if (count != 2) return;
    double dn = dot(f.n, d);
    bool ice = dn > 0.;
    const double c = ice ? fabs(dot(b[1].d, f.n)) : fabs(dn);
    auto h = lossyInterface(n, kappa, c, ice);
    Vec s = cross(f.n, d);
    s = norm2(s) > 1.e-24 ? unit(s) : frame(d).s;
    Jones from = change({cross(s, d), s}, frame(d));
    for (int j = 0; j < 2; ++j) {
        Vec v = b[j].d;
        Jones to = change(frame(v), {cross(s, v), s});
        Jones diagonal{j ? h.tp : h.rp, {}, {}, j ? h.ts : h.rs};
        b[j].F = to * diagonal * from;
    }
}
// The exponent on a face is -kH * loss(u,v). Continue the tangential
// gradient from the departure face and set the directional derivative
// to kappa in solid material, or zero in air. Restrict to the next face.
// No division by the receiving incidence angle appears in this formula.
EHD Line carryLoss(Line loss, const Face& f, const Face& g, Vec d, double slope) {
    Vec p = f.dualU * loss.a + f.dualV * loss.b;
    p = p + f.n * ((slope - dot(p, d)) / dot(f.n, d));
    return {dot(p, g.u), dot(p, g.v), loss.c + dot(p, g.a - f.a)};
}
EHD double maxTransmission(Line loss, const Mask& m, double minKH) {
    double a = loss(m.v[0]);
    for (int i = 1; i < m.n; ++i) a = fmin(a, loss(m.v[i]));
    return exp(-2. * minKH * fmax(0., a));
}
// Subtract the same constant from every edge average. Around a flat
// wavefront evaluate (integral exp(z) - exp(z0)) by a divided-difference
// series instead of cancelling nearly equal complex exponentials.
EHD Z dampedEdge(Z x, Z y, Z ea, Z eb, double ref, double eref) {
    if (x.sq() + y.sq() < .0625) {
        Z sum{}, h{1., 0.}, p = h;
        double inv = 1.;
        for (int j = 1; j <= 12; ++j) {
            p = p * y;
            h = h * x + p;
            inv /= double(j + 1);
            sum = sum + h * inv;
        }
        return sum * eref;
    }
    const Z w = y - x;
    if (w.sq() < .25) {
        const Z t = (x + y) * .5 + Z{ref, 0.}, v = w * w;
        Z poly{1., 0.};
        for (int j = 6; j >= 1; --j) poly = Z{1., 0.} + v * poly * (1. / (4. * (2 * j) * (2 * j + 1)));
        return cis(t.i) * exp(fmin(0., t.r)) * poly - Z{eref, 0.};
    }
    return (eb - ea) / w - Z{eref, 0.};
}
} // namespace eik
