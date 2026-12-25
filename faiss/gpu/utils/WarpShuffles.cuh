/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 *
 * ---------------------------------------------------------------------------
 * Mars HTHPCC adaptation (warp shuffle -> cooperative_groups).
 *
 * Root cause: the raw CUDA `__shfl_*_sync(0xffffffff, val, x, width)` uses a
 * 32-bit `unsigned int` mask, which cannot name the 64 lanes of an htcore
 * warp. On-device probe (2026-12-25) confirmed:
 *   - raw  __shfl_xor_sync(0xffffffff, v, mask, 64)  -> WRONG (64 vs 2080)
 *   - cg::tiled_partition<64> + tile.shfl_xor        -> CORRECT (2080)
 * so all warp shuffles are routed through cooperative_groups, the supported
 * 64-lane warp path on Mars. `width` is retained for API compatibility; Mars
 * warp ops are full-warp (width == kWarpSize). Pointer overloads bit-cast
 * through long long; `half` overloads bit-cast through unsigned short.
 * ---------------------------------------------------------------------------
 */

#pragma once

#include <cuda.h>
#include <cooperative_groups.h>
#include <faiss/gpu/utils/DeviceDefs.cuh>

namespace cg = cooperative_groups;

// MARS: CG-based warp broadcast shuffle. Replaces the raw
// __shfl_sync(0xffffffff, ...) path (a 32-bit mask cannot address a 64-lane
// htcore warp). Consumed directly by WarpPackedBits.cuh / IVFInterleaved.cuh.
#define SHFL_SYNC(VAL, SRC_LANE, WIDTH) \
    cg::tiled_partition<kWarpSize>(cg::this_thread_block()).shfl((VAL), (SRC_LANE))

namespace faiss {
namespace gpu {

template <typename T>
inline __device__ T shfl(const T val, int srcLane, int width = kWarpSize) {
    (void)width; // Mars: full-warp (kWarpSize) shuffle via cooperative_groups
    auto tile = cg::tiled_partition<kWarpSize>(cg::this_thread_block());
    return tile.shfl(val, srcLane);
}

// CUDA SDK does not provide specializations for T*
template <typename T>
inline __device__ T* shfl(T* const val, int srcLane, int width = kWarpSize) {
    static_assert(sizeof(T*) == sizeof(long long), "pointer size");
    long long v = (long long)val;

    return (T*)shfl(v, srcLane, width);
}

template <typename T>
inline __device__ T
shfl_up(const T val, unsigned int delta, int width = kWarpSize) {
    (void)width;
    auto tile = cg::tiled_partition<kWarpSize>(cg::this_thread_block());
    return tile.shfl_up(val, delta);
}

// CUDA SDK does not provide specializations for T*
template <typename T>
inline __device__ T* shfl_up(
        T* const val,
        unsigned int delta,
        int width = kWarpSize) {
    static_assert(sizeof(T*) == sizeof(long long), "pointer size");
    long long v = (long long)val;

    return (T*)shfl_up(v, delta, width);
}

template <typename T>
inline __device__ T
shfl_down(const T val, unsigned int delta, int width = kWarpSize) {
    (void)width;
    auto tile = cg::tiled_partition<kWarpSize>(cg::this_thread_block());
    return tile.shfl_down(val, delta);
}

// CUDA SDK does not provide specializations for T*
template <typename T>
inline __device__ T* shfl_down(
        T* const val,
        unsigned int delta,
        int width = kWarpSize) {
    static_assert(sizeof(T*) == sizeof(long long), "pointer size");
    long long v = (long long)val;
    return (T*)shfl_down(v, delta, width);
}

template <typename T>
inline __device__ T shfl_xor(const T val, int laneMask, int width = kWarpSize) {
    (void)width;
    auto tile = cg::tiled_partition<kWarpSize>(cg::this_thread_block());
    return tile.shfl_xor(val, laneMask);
}

// CUDA SDK does not provide specializations for T*
template <typename T>
inline __device__ T* shfl_xor(
        T* const val,
        int laneMask,
        int width = kWarpSize) {
    static_assert(sizeof(T*) == sizeof(long long), "pointer size");
    long long v = (long long)val;
    return (T*)shfl_xor(v, laneMask, width);
}

// `half` shuffle: bit-cast through the underlying 16-bit storage so the CG
// integer shuffle path is used (avoids relying on a native half shuffle).
inline __device__ half shfl(half v, int srcLane, int width = kWarpSize) {
    (void)width;
    auto tile = cg::tiled_partition<kWarpSize>(cg::this_thread_block());
    unsigned int vu = tile.shfl((unsigned int)(unsigned short)*reinterpret_cast<unsigned short*>(&v), srcLane);
    half h;
    *reinterpret_cast<unsigned short*>(&h) = (unsigned short)vu;
    return h;
}

inline __device__ half shfl_xor(half v, int laneMask, int width = kWarpSize) {
    (void)width;
    auto tile = cg::tiled_partition<kWarpSize>(cg::this_thread_block());
    unsigned int vu = tile.shfl_xor((unsigned int)(unsigned short)*reinterpret_cast<unsigned short*>(&v), laneMask);
    half h;
    *reinterpret_cast<unsigned short*>(&h) = (unsigned short)vu;
    return h;
}

} // namespace gpu
} // namespace faiss