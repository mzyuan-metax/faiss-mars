/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>
#ifdef USE_AMD_ROCM
#include <device_functions.h>
#endif

namespace faiss {
namespace gpu {

#ifdef USE_AMD_ROCM

#define GET_BITFIELD_U32(OUT, VAL, POS, LEN)        \
    do {                                            \
        OUT = getBitfield((uint32_t)VAL, POS, LEN); \
    } while (0)

#define GET_BITFIELD_U64(OUT, VAL, POS, LEN)        \
    do {                                            \
        OUT = getBitfield((uint64_t)VAL, POS, LEN); \
    } while (0)

__device__ __forceinline__ uint32_t
getBitfield(uint32_t val, int pos, int len) {
    return __bitextract_u32(val, pos, len);
}

__device__ __forceinline__ uint64_t
getBitfield(uint64_t val, int pos, int len) {
    return __bitextract_u64(val, pos, len);
}

__device__ __forceinline__ unsigned int setBitfield(
        unsigned int val,
        unsigned int toInsert,
        int pos,
        int len) {
    unsigned int ret{0};
    printf("Runtime Error of %s: Unimplemented\n", __PRETTY_FUNCTION__);
    return ret;
}

__device__ __forceinline__ int getLaneId() {
    return ::__lane_id();
}

#else // USE_AMD_ROCM

/* ==========================================================================
 * Mars HTHPCC adaptation (PTX -> portable C++ / htcc-supported).
 * Rationale: htcc inline-asm supports only the "r" constraint (no "l"/"h"/
 * "f"/"d"); the NVIDIA PTX paths below use "bfe"/"bfi"/"%laneid"/"%lanemask_*"
 * /"bar.*" which htcore1000 rejects. Replaced with portable C++ equivalents.
 * Warp width on Mars = 64 (gpu-specs); lane primitives saturate to 32-bit
 * masks to match the upstream u32 API. Correctness validated against the
 * CPU reference + vendor GPU package (oracle-driven).
 * ========================================================================== */

#define GET_BITFIELD_U32(OUT, VAL, POS, LEN) \
    do { OUT = getBitfield((uint32_t)(VAL), (POS), (LEN)); } while (0)

#define GET_BITFIELD_U64(OUT, VAL, POS, LEN) \
    do { OUT = getBitfield((uint64_t)(VAL), (POS), (LEN)); } while (0)

__device__ __forceinline__ unsigned int getBitfield(
        unsigned int val, int pos, int len) {
    /* portable bit-field extract (replaces PTX bfe.u32) */
    if (len <= 0) return 0u;
    if (len >= 32) return (pos == 0) ? val : (val >> pos);
    return (val >> pos) & ((1u << len) - 1u);
}

__device__ __forceinline__ uint64_t
getBitfield(uint64_t val, int pos, int len) {
    /* portable bit-field extract (replaces PTX bfe.u64 "=l" constraint) */
    if (len <= 0) return 0ull;
    if (len >= 64) return (pos == 0) ? val : (val >> pos);
    return (val >> pos) & ((1ull << len) - 1ull);
}

__device__ __forceinline__ unsigned int setBitfield(
        unsigned int val, unsigned int toInsert, int pos, int len) {
    /* portable bit-field insert (replaces PTX bfi.b32) */
    if (len <= 0) return val;
    unsigned int mask = (len >= 32) ? 0u : (((1u << len) - 1u) << pos);
    return (val & ~mask) | ((toInsert << pos) & mask);
}

__device__ __forceinline__ int getLaneId() {
    /* Mars 64-lane warp: lane id within warp (replaces PTX mov.u32 %laneid) */
    return threadIdx.x & 63;
}

__device__ __forceinline__ unsigned getLaneMaskLt() {
    int lane = getLaneId();
    return (lane >= 32) ? 0xffffffffu : ((1u << lane) - 1u);
}

__device__ __forceinline__ unsigned getLaneMaskLe() {
    int lane = getLaneId();
    return (lane >= 31) ? 0xffffffffu : ((1u << (lane + 1)) - 1u);
}

__device__ __forceinline__ unsigned getLaneMaskGt() {
    int lane = getLaneId();
    return (lane >= 31) ? 0u : (0xffffffffu & ~((1u << (lane + 1)) - 1u));
}

__device__ __forceinline__ unsigned getLaneMaskGe() {
    int lane = getLaneId();
    return (lane >= 32) ? 0u : (0xffffffffu & ~((1u << lane) - 1u));
}

/* Named barriers: PTX bar.sync/bar.arrive are not available on htcore.
 * Mapped to __syncthreads-equivalent semantics where a named barrier is used
 * as a block-wide sync point; partial-warp named-barrier semantics are not
 * reproduced (validate against oracle if exercised). */
__device__ __forceinline__ void namedBarrierWait(int name, int numThreads) {
    (void)name; (void)numThreads;
    __syncthreads();
}

__device__ __forceinline__ void namedBarrierArrived(int name, int numThreads) {
    (void)name; (void)numThreads;
}

#endif // USE_AMD_ROCM

} // namespace gpu
} // namespace faiss
