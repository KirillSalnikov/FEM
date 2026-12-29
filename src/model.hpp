#pragma once
// Dimensionless body frame. Lengths are in units of column height.
// The carrier phase at x is exp(i kH m d.x), m = n (ice) or 1 (air).
#include <algorithm>
#include <cmath>
#include <stdexcept>
#ifdef __CUDACC__
#define EHD __host__ __device__ inline
#else
#define EHD inline
#endif

namespace eik {
constexpr double pi = 3.14159265358979323846264338327950;
constexpr int faces = 18;
constexpr double hit_eps = 1e-10;
struct Vec {
    double x, y, z;
    EHD Vec operator+(Vec q) const { return {x + q.x, y + q.y, z + q.z}; }
    EHD Vec operator-(Vec q) const { return {x - q.x, y - q.y, z - q.z}; }
    EHD Vec operator-() const { return {-x, -y, -z}; }
    EHD Vec operator*(double a) const { return {x * a, y * a, z * a}; }
};
EHD double dot(Vec a, Vec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
EHD Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
EHD double norm2(Vec a) {
    return dot(a, a);
}
EHD Vec unit(Vec a) {
    return a * (1. / sqrt(norm2(a)));
}
EHD int lo(int a, int b) {
    return a < b ? a : b;
}
EHD int hi(int a, int b) {
    return a > b ? a : b;
}

struct UV {
    double x, y;
};
struct Face {
    Vec a, u, v, n, dualU, dualV;
    int tri;
    double area;
    EHD Vec point(double x, double y) const { return a + u * x + v * y; }
    EHD UV project(Vec x) const { return {dot(x - a, dualU), dot(x - a, dualV)}; }
    EHD bool inside(UV q) const {
        return q.x >= -hit_eps && q.y >= -hit_eps && q.x <= 1. + hit_eps && q.y <= 1. + hit_eps &&
               (!tri || q.x + q.y <= 1. + hit_eps);
    }
};
struct Shape {
    Face f[faces];
    double n, mu, req;
    // Search from a boundary point along a *single* segment. Skip the
    // starting face. The next normal points along the ray inside the ice.
    EHD int next(Vec x, Vec d, int skip, bool ice, Vec* point = nullptr) const {
        int g = -1;
        double best = 1.e20;
        for (int j = 0; j < faces; ++j) {
            if (j == skip) continue;
            const Face& t = f[j];
            const double c = dot(t.n, d);
            if ((ice ? c : -c) <= 1.e-12) continue;
            const double s = dot(t.a - x, t.n) / c;
            if (s > hit_eps && s < best && t.inside(t.project(x + d * s))) {
                best = s;
                g = j;
            }
        }
        if (g >= 0 && point) *point = x + d * best;
        return g;
    }
    Shape(double index, double diameter, double mu) : n(index), mu(mu) {
        if (!(n >= 1. && n <= 4. && diameter >= .1 && diameter <= 4. && mu >= 0. && mu < 1.))
            throw std::invalid_argument("expected 1 <= n <= 4, 0.1 <= D/H <= 4, 0 <= mu < 1");
        double r = diameter * .5, vol = 1.5 * sqrt(3.) * r * r * (1. - mu / 3.);
        req = cbrt(3. * vol / (4. * pi)); // equal-volume radius divided by H
        auto vertex = [r](int k, int side) {
            double angle = k * pi / 3.;
            return Vec{r * cos(angle), r * sin(angle), .5 * side};
        };
        auto add = [&](int id, Vec a, Vec b, Vec c, bool tri) {
            Face& f = this->f[id];
            f.a = a;
            f.u = b - a;
            f.v = c - a;
            Vec cr = cross(f.u, f.v);
            f.n = unit(cr);
            f.dualU = cross(f.v, cr) * (1. / norm2(cr));
            f.dualV = cross(cr, f.u) * (1. / norm2(cr));
            f.tri = tri;
            f.area = sqrt(norm2(cr)) * (tri ? .5 : 1.);
        };
        // Same numbering and orientation of the normals as type 10 in MBS.
        for (int i = 0; i < 6; ++i) add(i, vertex(i, 1), vertex(i + 1, 1), {0, 0, (1. - mu) * .5}, true);
        for (int i = 0; i < 6; ++i) add(6 + i, vertex(i + 1, 1), vertex(i, 1), vertex(i + 1, -1), false);
        for (int i = 0; i < 6; ++i)
            add(12 + i, vertex(1 - i, -1), vertex(-i, -1), {0, 0, -(1. - mu) * .5}, true);
    }
};
struct Frame {
    Vec p, s;
};
EHD Frame frame(Vec d) {
    Vec axis = fabs(d.z) < .87 ? Vec{0, 0, 1} : Vec{1, 0, 0};
    Vec s = unit(cross(axis, d));
    return {cross(s, d), s};
}
struct Light {
    Vec d;
    Frame axes;
    Light(double b, double g) {
        const double sb = sin(b), cb = cos(b), sg = sin(g), cg = cos(g);
        d = {sb * cg, -sb * sg, -cb};
        axes = {{-cb * cg, cb * sg, -sb}, {sg, cg, 0}};
    }
};
} // namespace eik
