#pragma once
#include "kernels.cuh"
#include <fstream>
#include <memory>

namespace eik::tm {
// One block carries 32 complex two-component fields. Quantization is
// opt-in; the full-precision cache just reshapes rows for the next pass.
struct WaveBlock {
    float scale;
    short values[32][4];
};
static_assert(sizeof(WaveBlock) == 260, "cache layout is one float plus 128 int16 values");
struct WaveBlock12 {
    float scale;
    // Keep both parts aligned. A lane owns the low 32 and high 16 bits.
    unsigned int lower[32];
    unsigned short upper[32];
};
static_assert(sizeof(WaveBlock12) == 196, "cache layout is one float plus 128 12-bit values");
inline double bytesPerRing(const Plan& p, const Config& c) {
    // The preview also accepts very large, non-indexable requests.
    double n = 2. * p.rout * (p.rout + 2.) * p.ph;
    if (c.tm.cacheBits)
        return std::ceil(n / 32.) * (c.tm.cacheBits == 12 ? sizeof(WaveBlock12) : sizeof(WaveBlock));
    return n * (c.mixed ? sizeof(Polar<float>) : sizeof(Polar<double>));
}
#ifdef __CUDACC__
template <bool write, class Block> struct TileWave {
    Block* codes;
    Polar<float>* wave;
    int cells, width, az;
    EHD void operator()(int i) const {
#ifdef __CUDA_ARCH__
        int lane = i & 31;
        Block& block = codes[i / 32];
        constexpr bool packed = std::is_same_v<Block, WaveBlock12>;
        int q = i < cells ? (i / az) * width + i % az : 0;
        if constexpr (write) {
            auto a = i < cells ? wave[q] : Polar<float>{};
            float norm = fmaxf(fmaxf(fabsf(a.p.r), fabsf(a.p.i)), fmaxf(fabsf(a.s.r), fabsf(a.s.i)));
            if (!isfinite(a.p.r) || !isfinite(a.p.i) || !isfinite(a.s.r) || !isfinite(a.s.i)) norm = INFINITY;
            for (int j = 16; j; j /= 2) norm = fmaxf(norm, __shfl_xor_sync(0xffffffffu, norm, j));
            float step = norm / (packed ? 2047.f : 32767.f);
            if (!lane) block.scale = step;
            {
                float factor = step >= 1.e-36f ? 1.f / step : 0.f;
                float v[] = {a.p.r, a.p.i, a.s.r, a.s.i};
                if constexpr (packed) {
                    unsigned u[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        u[j] = unsigned(2047 + max(-2047, min(2047, __float2int_rn(v[j] * factor))));
                    block.lower[lane] = u[0] | (u[1] << 12) | (u[2] << 24);
                    block.upper[lane] = static_cast<unsigned short>((u[2] >> 8) | (u[3] << 4));
                } else {
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        block.values[lane][j] = static_cast<short>(__float2int_rn(v[j] * factor));
                }
            }
        } else if (i < cells) {
            float d = block.scale;
            if constexpr (packed) {
                unsigned lo = block.lower[lane], hi = block.upper[lane];
                wave[q] = {{d * (int(lo & 4095) - 2047), d * (int((lo >> 12) & 4095) - 2047)},
                           {d * (int((lo >> 24) | ((hi & 15) << 8)) - 2047), d * (int(hi >> 4) - 2047)}};
            } else {
                const auto& b = block.values[lane];
                wave[q] = {{d * b[0], d * b[1]}, {d * b[2], d * b[3]}};
            }
        }
#else
        (void)i;
#endif
    }
};
#endif
struct WaveStats {
    int writes = 0, reads = 0;
    size_t host = 0;
    double ms = 0.;
};
template <class T> struct WaveCache {
    Device& d;
    int bits;
    int rings = 0, count = 0, ph = 0;
    size_t per = 0;
    int lastPart = 0;
    WaveStats stats;
    struct Ring {
        std::unique_ptr<Polar<T>[]> full;
        std::unique_ptr<WaveBlock[]> code;
        std::unique_ptr<WaveBlock12[]> packed;
    };
    std::vector<Ring> store;
    static size_t available() {
        std::ifstream in("/proc/meminfo");
        std::string label;
        size_t kib;
        while (in >> label >> kib) {
            if (label == "MemAvailable:") return kib * 1024;
            in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        }
        // The user-specified limit is the only bound on non-Linux hosts.
        return std::numeric_limits<size_t>::max() / 2;
    }
    WaveCache(Device& device, const Plan& p, const Config& c) : d(device), bits(c.tm.cacheBits) {
        if (!c.tm.waveCacheMiB || c.transparent()) return;
        lastPart = p.parts - 1;
        if (d.cpu || (bits && !std::is_same_v<T, float>))
            throw std::invalid_argument("wave cache requires CUDA, scaled storage needs mixed precision");
        size_t budget = std::min(size_t(c.tm.waveCacheMiB) << 20, available() / 4 * 3);
        count = cells(int64_t(size(p.rout)) * p.ph);
        ph = p.ph;
        per = size_t(bytesPerRing(p, c));
        if (bits && count > INT_MAX - 31) throw std::invalid_argument("scaled cache exceeds indexing limit");
        rings = int(std::min<size_t>(p.ni, budget / per));
        if (!rings) throw std::invalid_argument("wave cache too small for one polar ring");
        store.resize(rings);
    }
    int transfer(int part, int base, int nr, Polar<T>* waves) {
        int n = std::min(nr, rings - base);
        if (n <= 0) return 0;
#ifndef __CUDACC__
        (void)part;
#endif
#ifdef __CUDACC__
        auto start = Clock::now();
        Buffer<Polar<T>> image(d, bits ? 0 : count);
        Buffer<WaveBlock> code(d, bits == 16 ? (count + 31) / 32 : 0);
        Buffer<WaveBlock12> packed(d, bits == 12 ? (count + 31) / 32 : 0);
        const size_t row = sizeof(Polar<T>) * ph;
        for (int j = 0; j < n; ++j) {
            auto& host = store[base + j];
            auto* src = waves + j * ph;
            if (!part) {
                if (available() < per + (size_t(4) << 30)) {
                    rings = base + j;
                    break;
                }
                if (bits == 12)
                    host.packed.reset(new WaveBlock12[packed.size]);
                else if (bits == 16)
                    host.code.reset(new WaveBlock[code.size]);
                else
                    host.full.reset(new Polar<T>[count]);
                ++stats.writes;
                stats.host += per;
            } else
                ++stats.reads;
            if (!bits) {
                if (part) {
                    image.set(host.full.get());
                    CUDA_OK(
                        cudaMemcpy2D(src, row * nr, image.p, row, row, count / ph, cudaMemcpyDeviceToDevice));
                } else {
                    CUDA_OK(
                        cudaMemcpy2D(image.p, row, src, row * nr, row, count / ph, cudaMemcpyDeviceToDevice));
                    image.get(host.full.get(), count);
                }
            } else {
                if constexpr (std::is_same_v<T, float>) {
                    auto move = [&](auto& buf, auto* data) {
                        using Block = std::remove_pointer_t<decltype(data)>;
                        if (part) {
                            buf.set(data);
                            d.run(buf.size * 32, TileWave<false, Block>{buf.p, src, count, ph * nr, ph});
                        } else {
                            d.run(buf.size * 32, TileWave<true, Block>{buf.p, src, count, ph * nr, ph});
                            buf.get(data, buf.size);
                        }
                    };
                    if (bits == 12)
                        move(packed, host.packed.get());
                    else
                        move(code, host.code.get());
                }
            }
            // The support of later polar slabs is disjoint. Release a host
            // ring as soon as its final upload has finished.
            if (part && part == lastPart) host = Ring{};
        }
        d.sync();
        stats.ms += ms(start);
#else
        (void)waves;
#endif
        return part ? n : 0;
    }
    void report(std::ostream& out) const {
        out << ",\"ring_bytes\":" << per << ",\"cache_bytes\":" << stats.host
            << ",\"cache_reads\":" << stats.reads << ",\"cache_writes\":" << stats.writes
            << ",\"cache_ms\":" << stats.ms << ",\"scaled_cache\":" << int(bits != 0)
            << ",\"cache_bits\":" << bits;
    }
};
} // namespace eik::tm
