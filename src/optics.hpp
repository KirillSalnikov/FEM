#pragma once
#include "model.hpp"

namespace eik {
// Complex scalar and Jones matrix shared by the host and CUDA kernels.
struct Z {
    double r, i;
    EHD Z operator+(Z b) const { return {r + b.r, i + b.i}; }
    EHD Z operator-(Z b) const { return {r - b.r, i - b.i}; }
    EHD Z operator*(Z b) const { return {r * b.r - i * b.i, r * b.i + i * b.r}; }
    EHD Z operator*(double a) const { return {r * a, i * a}; }
    EHD Z operator/(Z b) const {
        double a = 1. / (b.r * b.r + b.i * b.i);
        return {(r * b.r + i * b.i) * a, (i * b.r - r * b.i) * a};
    }
    EHD Z conj() const { return {r, -i}; }
    EHD double sq() const { return r * r + i * i; }
};
EHD Z cis(double t) {
    return {cos(t), sin(t)};
}
struct Jones {
    Z a, b, c, d;
    EHD Jones operator*(Jones z) const {
        return {a * z.a + b * z.c, a * z.b + b * z.d, c * z.a + d * z.c, c * z.b + d * z.d};
    }
    EHD Jones operator*(Z t) const { return {a * t, b * t, c * t, d * t}; }
    EHD Jones operator+(Jones z) const { return {a + z.a, b + z.b, c + z.c, d + z.d}; }
    EHD Jones operator-(Jones z) const { return {a - z.a, b - z.b, c - z.c, d - z.d}; }
    EHD double sq() const { return a.sq() + b.sq() + c.sq() + d.sq(); }
};
EHD Jones change(Frame out, Frame in) {
    return {{dot(out.p, in.p), 0}, {dot(out.p, in.s), 0}, {dot(out.s, in.p), 0}, {dot(out.s, in.s), 0}};
}
EHD Jones incident(const Light& l) {
    return change(frame(l.d), l.axes);
}
struct Branch {
    Vec d;   // unit outgoing direction
    Jones F; // Fresnel block in canonical frames without phase
    bool ice;
    double optical; // carrier shift / H, constant over the interface
};
// Fresnel coefficients refer to p=s x d. For total internal reflection
// use the positive imaginary normal component (time convention exp(-i wt)).
EHD int split(const Face& f, Vec d, double n, Branch* out, Arm arm = {0}, bool fast = false) {
    const double dn = dot(d, f.n);
    if (fabs(dn) < 1.e-12) return 0;
    const bool ice = dn > 0.;
    const double ni = ice ? n : 1., nt = ice ? 1. : n;
    const double ci = fabs(dn);
    Vec tang = d - f.n * dn, s = cross(f.n, d);
    s = norm2(s) > 1.e-24 ? unit(s) : frame(d).s;
    const double z = 1. - (ni * ni / (nt * nt)) * norm2(tang);
    const Z ct = z > 0 ? Z{sqrt(z), 0.} : Z{0., sqrt(-z)};
    const Z a{ni * ci, 0}, b{nt * ci, 0}, p = ct * ni, q = ct * nt;
    // Use single precision only away from grazing, critical and Brewster
    // angles. The carrier, Snell directions, basis choice and optical path
    // stay in double precision, including near the protected transitions.
    if (fast && z > 1.e-4 && ci > .01 && n < 8. && n > 1.01 && fabs(b.r - p.r) > 1.e-4) {
        const float ai = float(a.r), bi = float(b.r), po = float(p.r), qo = float(q.r);
        const float ip = 1.f / (bi + po), is = 1.f / (ai + qo);
        const Frame input = frame(arm.global(d));
        s = arm.global(s);
        const float ca = float(dot(s, input.s)), sa = float(dot(s, input.p));
        for (int k = 0; k < 2; ++k) {
            Vec v = k ? unit(tang * (ni / nt) + f.n * (ice ? ct.r : -ct.r)) : unit(d - f.n * (2. * dn));
            Vec global = arm.global(v);
            const Frame basis = frame(global);
            const float cb = float(dot(s, basis.s)), sb = float(dot(s, basis.p));
            const float am = (k ? 2.f * ai : bi - po) * ip, bm = (k ? 2.f * ai : ai - qo) * is;
            const float u = am * ca, w = -am * sa, e = bm * sa, y = bm * ca;
            Jones op{
                {u * cb + e * sb, 0.}, {w * cb + y * sb, 0.}, {e * cb - u * sb, 0.}, {y * cb - w * sb, 0.}};
            out[k] = {global, op, k ? !ice : ice, dot(d * ni - v * (k ? nt : ni), f.a)};
        }
        return 2;
    }
    // Each reflected/transmitted pair has a common Fresnel denominator.
    // The change between two oriented transverse frames is an SO(2)
    // rotation. Its second row determines the first one.
    const Z ip = Z{1., 0.} / (b + p), is = Z{1., 0.} / (a + q);
    const Z rp = (b - p) * ip, rs = (a - q) * is;
    const Z tp = ip * (2. * a.r), ts = is * (2. * a.r);
    Frame input = frame(arm.global(d));
    s = arm.global(s);
    double ca = dot(s, input.s), sa = dot(s, input.p);
    const int count = z > 1.e-24 ? 2 : 1;
    for (int k = 0; k < count; ++k) {
        Vec v = k ? unit(tang * (ni / nt) + f.n * (ice ? ct.r : -ct.r)) : unit(d - f.n * (2. * dn));
        Vec global = arm.global(v);
        Frame basis = frame(global);
        double cb = dot(s, basis.s), sb = dot(s, basis.p);
        Z am = k ? tp : rp, bm = k ? ts : rs;
        Z u = am * ca, w = am * (-sa), e = bm * sa, y = bm * ca;
        Jones op{u * cb + e * sb, w * cb + y * sb, e * cb - u * sb, y * cb - w * sb};
        out[k] = {global, op, k ? !ice : ice, dot(d * ni - v * (k ? nt : ni), f.a)};
    }
    return count;
}
// The interface response in the common scattering frame is obtained
// from the one local bullet operator. Rotate the polarization basis
// with each ray. A global basis at the boundary also lets rays return
// to a different arm after propagating in the air.
EHD int splitMesh(const Face* faces, int count, int from, Vec d, double index, Branch* out, bool shared,
                  bool fast = false) {
    if (!shared) return split(faces[from], d, index, out, {0}, fast);
    int stride = count / 6;
    Arm arm{from / stride};
    return split(faces[from % stride], arm.local(d), index, out, arm, fast);
}
} // namespace eik
