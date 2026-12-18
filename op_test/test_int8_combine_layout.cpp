// Host-side regression for the exact address mapping used by the GPU scatter.
// g++ -std=c++17 -O2 op_test/test_int8_combine_layout.cpp -o /tmp/test_combine_layout
#include "../csrc/megamoe/kernels/int8_combine_layout.h"
#include <cassert>
#include <iostream>
#include <vector>

using deep_gemm::mega::hcu::Int8CombineLayoutHT;

template <int Hidden, int TileN, int Warps, int Capacity>
void check_layout() {
    using L = Int8CombineLayoutHT<Hidden, TileN, Warps, Capacity>;
    static_assert(L::kSupported);
    static_assert(L::kScratchBytes <= Capacity);
    static_assert((L::kBandRows / 16) * L::kBarriersPerMSubtile == 2);
    // Check every possible partial band, including empty/full bands. Every
    // live byte and group scale must be written once, and no dead row touched.
    for (int live = 0; live <= L::kBandRows; ++live) {
        std::vector<int> data(L::kBandRows * TileN);
        std::vector<int> scales(L::kBandRows * Warps);
        for (int warp = 0; warp < Warps; ++warp) {
            for (int lane = 0; lane < 64; ++lane) {
                for (int pass = 0; pass < L::kBandRows / 16; ++pass) {
                    const int row = L::scatter_row(warp, lane) + pass * 16;
                    const int col = L::scatter_chunk(warp, lane) * 16;
                    assert(row >= 0 && row < L::kBandRows);
                    assert(col >= 0 && col + 16 <= TileN);
                    if (row < live)
                        for (int i = 0; i < 16; ++i) ++data[row * TileN + col + i];
                }
                if (L::writes_scale(warp, lane)) {
                    const int row = L::scale_row(warp, lane);
                    const int group = L::scale_vec(lane) * 4;
                    assert(row >= 0 && row < L::kBandRows);
                    assert(group >= 0 && group + 4 <= Warps);
                    assert(row * L::kScaleStride + group + 4 <= L::kBandRows * L::kScaleStride);
                    if (row < live)
                        for (int i = 0; i < 4; ++i) ++scales[row * Warps + group + i];
                }
            }
        }
        for (int row = 0; row < L::kBandRows; ++row) {
            for (int col = 0; col < TileN; ++col)
                assert(data[row * TileN + col] == (row < live ? 1 : 0));
            for (int g = 0; g < Warps; ++g)
                assert(scales[row * Warps + g] == (row < live ? 1 : 0));
        }
    }
    // The final tile's scales must remain in the row's appended scale array.
    const int last_group = (Hidden - TileN) / L::kGroupSize + Warps;
    assert(last_group == L::kNumGroups);
}

int main() {
    check_layout<5120, 768, 12, 32768>();
    check_layout<5120, 512, 8, 32768>();
    check_layout<4096, 1024, 16, 24576>(); // Step5 W16: BF16 band would not fit.
    check_layout<4096, 512, 8, 24576>();
    check_layout<6144, 1024, 16, 24576>();
    check_layout<6144, 768, 12, 32768>();
    check_layout<8192, 1024, 16, 24576>();
    static_assert(!Int8CombineLayoutHT<16384, 1024, 16, 24576>::kSupported);
    static_assert(!Int8CombineLayoutHT<4096, 1024, 16, 17000>::kSupported);
    static_assert(!Int8CombineLayoutHT<4096, 512, 16, 24576>::kSupported);
    static_assert(!Int8CombineLayoutHT<4608, 768, 12, 32768>::kSupported);
    std::cout << "INT8 combine layout coverage and partial-band checks passed\n";
}
