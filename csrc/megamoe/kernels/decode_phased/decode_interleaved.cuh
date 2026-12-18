// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace deep_gemm::mega::hcu::decode_pair32 {

// A fallback to 8-bit may be local to just one rank. Choose the count
// exchange protocol from shared shape and capacity, never local weights,
// batch length, or the selected tile height.
__host__ __device__ constexpr bool direct_topology(int topk, int experts, int ranks) {
    return ranks == 8 && ((topk == 6 && experts == 52) || (topk == 3 && experts == 20));
}

__host__ __device__ constexpr bool direct_capacity(int capacity) {
    return capacity == 32 || capacity == 4096;
}

struct RawGrid {
    uint32_t blocks;
    uint32_t waves;
};

// The two 64-CU schedules issue the same total wave count. Top-k 6
// groups eight waves per CTA for the larger expert set.
constexpr RawGrid small_raw_grid(uint32_t topk, uint32_t cus) {
    if (cus != 64) return {3 * cus, 4};
    return topk == 6 ? RawGrid{62, 8} : RawGrid{124, 4};
}

// A packet holds 32 columns x 128 K, split into 4 raw or 3 compact
// planes. Group 256 panels by K stage, then store each plane separately.
// Every offset below counts 16-byte vectors. The packer, compact encoder
// and both GEMMs use exactly the same permutation.
template <int N, bool Compact>
struct InterleavedLayout {
    static_assert(N == 4608 || N == 5120);
    static constexpr int panels = N / 32;
    static constexpr int stages = (N == 4608 ? 5120 : 2304) / 128;
    static constexpr int slab = 256;
    static constexpr int width = N == 4608 && !Compact ? 512 : 256;
    static constexpr int planes = Compact ? 3 : 4;
    static_assert((20 * panels * stages) % width == 0);
    static_assert((52 * panels * stages) % width == 0);

    __device__ static int first(int experts, int expert, int stage, int panel) {
        if constexpr (N == 4608) {
            // G1 reads two gate panels and the matching up panels per group.
            constexpr int half = panels / 2;
            panel = (panel % half / 2) * 4 + (panel / half) * 2 + panel % 2;
        }
        const int col = expert * panels + panel;
        const int start = col & -slab;
        const int rest = experts * panels - start;
        // The last partial group spans multiple K stages without padding.
        const int q = start * stages + stage * (rest < slab ? rest : slab) + (col & (slab - 1));
        const int packet = (q & -width) * planes + (q & (width - 1));
        if constexpr (Compact) return packet * 64;
        // Stripe the two 512-byte halves across 16 raw packets.
        return (packet & -16) * 64 + (packet & 15) * 32;
    }

    __device__ static constexpr int lane_offset(int lane) {
        if constexpr (Compact) return lane;
        return (lane / 32) * (16 * 32) + lane % 32;
    }

    __device__ static constexpr int offset(int plane) {
        return plane * width * 64;
    }
};

} // namespace deep_gemm::mega::hcu::decode_pair32
