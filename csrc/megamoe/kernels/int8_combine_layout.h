#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)
#define DG_COMBINE_HD __host__ __device__
#else
#define DG_COMBINE_HD
#endif

namespace deep_gemm::mega::hcu {

// The combine wire format is independent of the L1/L2 K-quantization
// group: each math warp produces one group of 64 output columns.
template <int Hidden, int TileN, int MathWarps, int LdsBytes>
struct Int8CombineLayoutHT {
    static constexpr int kGroupSize = 64;
    static constexpr int kNumGroups = Hidden / kGroupSize;
    static constexpr int kBandRows = MathWarps <= 12 ? 32 : 16;
    static constexpr int kBarriersPerMSubtile = 32 / kBandRows;
    static constexpr int kBandStride = TileN + 16;
    static constexpr int kScaleStride = 20;
    static constexpr int kScratchBytes =
        kBandRows * (kBandStride + kScaleStride * sizeof(float));
    static constexpr bool kSupported =
        (MathWarps == 8 || MathWarps == 12 || MathWarps == 16) &&
        TileN == MathWarps * kGroupSize && Hidden > 0 &&
        Hidden % 1024 == 0 && kNumGroups <= 128 &&
        LdsBytes >= kScratchBytes;

    DG_COMBINE_HD static constexpr int scatter_row(int warp, int lane) {
        return MathWarps == 12
            ? (warp < 8 ? warp * 2 + (lane >> 5) : (warp - 8) * 4 + (lane >> 4))
            : (MathWarps == 16 ? warp : warp * 2 + (lane >> 5));
    }
    DG_COMBINE_HD static constexpr int scatter_chunk(int warp, int lane) {
        return MathWarps == 12
            ? (warp < 8 ? (lane & 31) : 32 + (lane & 15))
            : (MathWarps == 16 ? lane : (lane & 31));
    }
    DG_COMBINE_HD static constexpr bool writes_scale(int warp, int lane) {
        return MathWarps == 8 ? warp == 0
            : warp < kBandRows / 16 && (lane & 3) < MathWarps / 4;
    }
    DG_COMBINE_HD static constexpr int scale_row(int warp, int lane) {
        return MathWarps == 8 ? lane >> 1 : warp * 16 + (lane >> 2);
    }
    DG_COMBINE_HD static constexpr int scale_vec(int lane) {
        return MathWarps == 8 ? lane & 1 : lane & 3;
    }
};

}  // namespace deep_gemm::mega::hcu

#undef DG_COMBINE_HD
