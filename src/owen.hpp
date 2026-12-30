#pragma once
#include <array>
#include <cstdint>

namespace eik {
// Random-access three-dimensional Sobol sequence with nested Owen
// scrambling. The index refers to the first nonzero Gray-code point,
// followed by the same prefix permutations as MBS-fast Sobol3D.
// Reference vectors in tests/test_lattice.cpp come from MBS-fast
// 6d466bb, src/math/Sobol.cpp (GPL-3.0). Each uint32_t represents
// an exact coordinate times 2^32, including the third azimuth.
struct Owen {
    using Node = std::array<uint32_t, 3>;
    static constexpr std::array<Node, 32> directions() {
        std::array<Node, 32> a{};
        a[0] = {1u << 31, 1u << 31, 1u << 31};
        a[1] = {1u << 30, 3u << 30, 3u << 30};
        for (int i = 2; i < 32; ++i) {
            uint32_t q = a[i - 1][1], r = a[i - 2][2];
            a[i] = {1u << (31 - i), q ^ (q >> 1), a[i - 1][2] ^ r ^ (r >> 2)};
        }
        return a;
    }
    static uint32_t scramble(uint32_t x, uint32_t seed, uint32_t axis) {
        auto join = [](uint32_t a, uint32_t b) { return a ^ ((a << 6) + (a >> 2) + b); };
        uint32_t base = join(seed ^ 0x9e3779b9u, axis + 0x85ebca6bu);
        uint32_t result = x;
        // The permutation at a node depends on the original prefix.
        // Shift a 64-bit value to include the root (empty prefix).
        for (unsigned j = 0; j < 32; ++j) {
            uint32_t prefix = uint32_t(uint64_t(x) >> (32 - j));
            uint32_t y = join(join(base, 0xc2b2ae35u + j), 0x27d4eb2fu + prefix);
            y = 0x7feb352du * (y ^ (y >> 16));
            y = 0x846ca68bu * (y ^ (y >> 15));
            result ^= ((y ^ (y >> 16)) & 1u) << (31 - j);
        }
        return result;
    }
    static Node point(uint32_t index, uint32_t seed) {
        static constexpr auto table = directions();
        uint32_t j = index + 1u;
        uint32_t gray = j ^ (j >> 1);
        Node x{};
        for (int bit = 0; gray; ++bit, gray >>= 1)
            if (gray & 1u)
                for (int d = 0; d < 3; ++d) x[d] ^= table[bit][d];
        for (int d = 0; d < 3; ++d) x[d] = scramble(x[d], seed, d);
        return x;
    }
};
} // namespace eik
