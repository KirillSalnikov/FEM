#pragma once
#include "helicity.cuh"
namespace eik::tm {
// Remove the common phase from an outgoing pair. Store x+z and x-z
// of one polarization. The symmetry acts on the basis, not the body.
template <class T> struct OutWeights {
    const Polar<T>* in;
    const ModeKey* key;
    Complex<T>* weights;
    int pairs;
    EHD void operator()(int i) const {
        auto z = degreePhase<T>(key[2 * (i % pairs)].l).conj();
        auto v = in[2 * i];
        T x = (v.p * z).r, y = (v.s * z).i;
        weights[i] = {x + y, x - y};
    }
};
template <class T> struct OutPairs {
    const Complex<T>* fft;
    const Complex<T>* w;
    const ModeKey* key;
    Polar<T>* wave;
    int total, first, pairs, mus;
    EHD void operator()(int i) const {
        int u = i % pairs, pose = i / pairs, n = 2 * mus;
        auto k = key[2 * u];
        int b = k.m < 0 ? k.m + n : k.m;
        Polar<T> plus{}, minus{};
        for (int j = 0; j < mus; ++j) {
            int p = (pose * mus + j) * 4 * n + b;
            Complex<T> A = fft[p], B = fft[p + n], C = fft[p + 2 * n], D = fft[p + 3 * n];
            auto z = w[j * pairs + u];
            plus.p = plus.p + Complex<T>{A.r + C.i, A.i - C.r} * z.r;
            plus.s = plus.s + Complex<T>{B.r + D.i, B.i - D.r} * z.r;
            minus.p = minus.p + Complex<T>{A.r - C.i, A.i + C.r} * z.i;
            minus.s = minus.s + Complex<T>{B.r - D.i, B.i + D.r} * z.i;
        }
        auto f = degreePhase<T>(k.l).conj() * T(.5);
        int q = 2 * u * total + first + pose;
        wave[q] = (plus + minus) * f;
        wave[q + total] = (plus + minus * T(-1)) * f;
    }
};
#ifdef __CUDACC__
template <bool projected> struct FFTFields {
    const Packed* in;
    const int* offsets;
    const Detector* grid;
    Complex<float>* output;
    int width, len;
    EHD void operator()(int i) const {
#ifdef __CUDA_ARCH__
        int pose = i / width;
        const auto& d = grid[i % width];
        int lo = offsets[pose], hi = offsets[pose + 1];
        Jones z{};
        for (int first = lo; first < hi;) {
            int end = first + min(64, hi - first);
            z = z + integrate32<projected>(in, first, end, d);
            first = end;
        }
        int offset = (i / len) * 4 * len + i % len;
        output[offset] = Complex<float>::of(z.a);
        output[offset + len] = Complex<float>::of(z.b);
        output[offset + 2 * len] = Complex<float>::of(z.c);
        output[offset + 3 * len] = Complex<float>::of(z.d);
#else
        (void)i;
#endif
    }
};
#endif
} // namespace eik::tm
