// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Included inside decode_pair32 after the common packet and MMAC primitives.
extern "C" __device__ U32x4 load_grouped_vector(U32x4, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

__device__ __forceinline__ void wait_activation() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

// Four low and four high nibbles are interleaved per dword. One v_perm
// recovers four magnitudes. Restore sign bits separately, including -0.
// Cross-byte carries from either 64-bit shift fall outside its mask.
__device__ __forceinline__ Fragment expand_group(uint64_t codes, uint64_t table) {
    uint64_t high, sign;
    asm("v_lshrrev_b64 %0, 4, %1" : "=v"(high) : "v"(codes));
    asm("v_lshlrev_b64 %0, 4, %1" : "=v"(sign) : "v"(codes));
    Fragment out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int shift = (i / 2) * 32;
        const uint32_t src = (i % 2 ? high : codes) >> shift;
        const uint32_t signs = (i % 2 ? codes : sign) >> shift;
        uint32_t index, value;
        asm("v_and_b32 %0, %1, %2" : "=v"(index) : "s"(0x07070707u), "v"(src));
        const uint32_t bytes = __builtin_amdgcn_perm(table >> 32, uint32_t(table), index);
        asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(value)
            : "s"(0x80808080u), "v"(signs), "v"(bytes));
        out.words[i] = value;
    }
    return out;
}

// A wave produces a 32-column panel, with gate/up paired inside the wave.
// Double-buffer two K128 stages on short tiles. Larger tiles use one
// stage per buffer to leave room for the extra rows of accumulators.
template <int N, int K, int Rows, int Waves, bool SeparateScatter, bool SplitReads>
__device__ __forceinline__ void stream_grouped_fp8(
    F32x4 (&acc)[Rows / 16][2], const char* weights, U32x4 lhs, U32x4 rhs,
    uint32_t lds, int valid_rows, int expert, int experts, int panel, int wave, int lane) {
    using Layout = GroupedFP8<N>;
    constexpr int batch = Rows == 16 ? 2 : 1;
    constexpr int planes = batch * 2;
    constexpr int steps = Layout::stages / batch;
    static_assert(K == Layout::stages * kStepK && (Waves == 4 || Waves == 8));
    static_assert(!SplitReads || (Rows == 48 && planes == 2));
    const int rows = __builtin_amdgcn_readfirstlane(valid_rows);
    const int col = __builtin_amdgcn_readfirstlane(expert * Layout::panels + panel);
    const int width = __builtin_amdgcn_readfirstlane(Layout::width(experts, col));
    const int stride = width * 4096;
    int offsets[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p)
        offsets[p] = Layout::first(col, lane, p, width) * 16;
    const int id_base = Layout::selector_base(experts);
    const int page_size = Layout::selector_page(experts);
    const int slot = col * 64 + lane;
    auto selectors = [&](int page) {
        return load_grouped_vector(rhs, slot * 16, id_base + page * page_size, 0);
    };

    const int group = lane / 8;
    const int sub = ((lane % 8) ^ group) * 16;
    auto stage_a = [&](int buffer, int step) {
        #pragma unroll
        for (int first = 0; first < Rows; first += Waves * 8 / batch) {
            const int start = first + wave / batch * 8;
            if (start < rows) {
                const int src = (start + group) * K + (batch * step + wave % batch) * kStepK + sub;
                const int dst = lds + ((batch * buffer + wave % batch) * Rows + start) * kStepK;
                __builtin_amdgcn_raw_buffer_load_lds(lhs,
                    (__attribute__((address_space(3))) int*)dst, 16, src, 0, 0, 0);
            }
        }
    };
    U32x4 packets[2][planes];
    auto issue = [&](int buffer, int step) {
        const int first = batch == 2 ? 0 : buffer * planes;
        #pragma unroll
        for (int p = 0; p < planes; ++p)
            packets[buffer][p] = load_grouped_vector(rhs, offsets[first + p], (step * batch / 2) * stride, 0);
    };

    // Alignment leaves bits 3..6 clear for the table index.
    __shared__ __align__(128) uint64_t tables[16];
    if (threadIdx.x < 16) tables[threadIdx.x] = Layout::table(threadIdx.x);
    wait_activation();
    stage_a(0, 0);
    U32x4 ids = selectors(0);
    issue(0, 0);
    auto compute = [&](auto slot_tag, int step, auto last_tag) {
        constexpr int buffer = decltype(slot_tag)::value;
        constexpr bool last = decltype(last_tag)::value;
        wait_global();
        const uint32_t packed_ids = batch == 2 ? ids[0] : (ids[0] >> (buffer * 16));
        if constexpr (batch == 2 || buffer == 1)
            ids = __builtin_shufflevector(ids, ids, 1, 2, 3, 0);
        tile_barrier();
        if constexpr (!last) {
            stage_a(1 - buffer, step + 1);
            issue(1 - buffer, step + 1);
        }
        Fragment a[Rows / 16][planes];
        auto read_a = [&](int first, int end) {
            #pragma unroll
            for (int r = 0; r < Rows / 16; ++r) {
                #pragma unroll
                for (int p = first; p < end; ++p) {
                    const int row = r * 16 + lane % 16;
                    const int k = (lane / 16 + (p % 2) * 4) ^ (row % 8);
                    const int addr = lds + ((batch * buffer + p / 2) * Rows + row) * kStepK + k * 16;
                    asm volatile("ds_read_b128 %0, %1" : "=v"(a[r][p].words) : "v"(addr) : "memory");
                }
            }
        };
        read_a(0, SplitReads ? 1 : planes);
        if constexpr (!last) {
            const int stage = (step + 1) * batch;
            if (stage % 8 == 0) {
                if (N == 5120 && stage == 16) {
                    const auto* tail = weights + id_base + 2 * page_size;
                    ids[0] = reinterpret_cast<const uint32_t*>(tail)[slot];
                } else {
                    ids = selectors(stage / 8);
                }
            }
        }
        uint64_t table[2 * planes];
        #pragma unroll
        for (int i = 0; i < 2 * planes; ++i) {
            const uint32_t bits = i == 0 ? packed_ids << 3 : packed_ids >> (4 * i - 3);
            const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(tables));
            uint32_t addr;
            asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(addr) : "v"(bits), "s"(120), "v"(base));
            asm volatile("ds_read_b64 %0, %1" : "=v"(table[i]) : "v"(addr) : "memory");
        }
        auto consume = [&](auto plane_tag) {
            constexpr int p = decltype(plane_tag)::value;
            // The runtime expert fold needs more live registers. Release the
            // first three A fragments before loading the second K64 in BM48.
            if constexpr (SplitReads && p == 1) {
                __builtin_amdgcn_sched_barrier(0);
                read_a(1, planes);
            }
            // A loads precede the ordered LDS reads. Each MMAC
            // pair needs only its own two tables. Drain the last pair.
            asm volatile("s_waitcnt lgkmcnt(%c0)" :: "n"(2 * (planes - p - 1)) : "memory");
            Fragment b[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto v = packets[buffer][p];
                const uint64_t code = v[2 * j] | (uint64_t(v[2 * j + 1]) << 32);
                b[j] = expand_group(code, table[2 * p + j]);
            }
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int r = 0; r < Rows / 16; ++r) {
                        acc[r][j] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                            a[r][p].halves[k], b[j].halves[k], acc[r][j], 0, 0);
                    }
                }
            }
        };
        consume(std::integral_constant<int, 0>{});
        consume(std::integral_constant<int, 1>{});
        if constexpr (planes == 4) {
            consume(std::integral_constant<int, 2>{});
            consume(std::integral_constant<int, 3>{});
        }
    };
    using Even = std::integral_constant<int, 0>;
    using Odd = std::integral_constant<int, 1>;
    #pragma unroll 1
    for (int step = 0; step < steps - 2; step += 2) {
        compute(Even{}, step, std::false_type{});
        compute(Odd{}, step + 1, std::false_type{});
    }
    if constexpr (steps % 2 == 0) {
        compute(Even{}, steps - 2, std::false_type{});
        compute(Odd{}, steps - 1, std::true_type{});
    } else {
        compute(Even{}, steps - 1, std::true_type{});
    }
    if constexpr (!SeparateScatter && N == 5120) tile_barrier();
}
