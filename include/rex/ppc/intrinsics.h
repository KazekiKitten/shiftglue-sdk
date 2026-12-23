/**
 * @file        ppc/intrinsics.h
 * @brief       SIMD intrinsic helpers and vector lookup tables for PPC AltiVec emulation
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 *
 * @remarks     Based on XenonRecomp/UnleashedRecomp SIMD patterns and simde
 */

#pragma once

#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <simde/x86/avx.h>
#include <simde/x86/avx2.h>
#include <simde/x86/sse.h>
#include <simde/x86/sse4.1.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include <rex/types.h>

namespace rex::ppc {

//=============================================================================
// Vector Load/Store Mask Tables
//=============================================================================
// These tables are used for lvlx/lvrx (load vector left/right) and
// stvlx/stvrx (store vector left/right) instructions.

inline uint8_t VectorMaskL[] = {
    0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00,
    0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
    0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02,
    0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03,
    0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D, 0x0C,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E, 0x0D,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x0E,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F,
};

inline uint8_t VectorMaskR[] = {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
    0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF, 0xFF,
    0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF, 0xFF,
    0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00, 0xFF,
};

inline uint8_t VectorShiftTableL[] = {
    0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0x00,
    0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
    0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02,
    0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03,
    0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04,
    0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05,
    0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06,
    0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07,
    0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08,
    0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09,
    0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A,
    0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B,
    0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C,
    0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D,
    0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E,
    0x1E, 0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F,
};

inline uint8_t VectorShiftTableR[] = {
    0x1F, 0x1E, 0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10,
    0x1E, 0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F,
    0x1D, 0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E,
    0x1C, 0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D,
    0x1B, 0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C,
    0x1A, 0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B,
    0x19, 0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A,
    0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09,
    0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08,
    0x16, 0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07,
    0x15, 0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06,
    0x14, 0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05,
    0x13, 0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04,
    0x12, 0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03,
    0x11, 0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02,
    0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
};

//=============================================================================
// SIMD Helper Functions
//=============================================================================

// Xenon vmsum3fp128/vmsum4fp128 return QNaN when a dot product of finite
// inputs overflows its single-precision result. simde_mm_dp_ps instead returns
// +/-infinity, which changes ordered comparisons in guest collision code.
//
// Finite overflow (an infinite result from a finite accumulator) selects the
// canonical QNaN, and a zero exponent keeps only the sign, which flushes
// denormals and leaves +/-0 unchanged. The vmsum forms below use a vector copy
// of this narrowing; this scalar one is the documented reference for it.
inline float simde_mm_vmsum_narrow_result(double accumulator) noexcept {
  const float result = static_cast<float>(accumulator);
  const uint32_t result_bits = std::bit_cast<uint32_t>(result);
  const uint64_t accumulator_bits = std::bit_cast<uint64_t>(accumulator);

  const bool result_infinite = (result_bits & 0x7FFFFFFFu) == 0x7F800000u;
  const bool accumulator_infinite =
      (accumulator_bits & 0x7FFFFFFFFFFFFFFFull) == 0x7FF0000000000000ull;
  // The generated instruction path runs with FTZ/DAZ enabled. Keep the same
  // output behavior when the double accumulator narrows to a denormal.
  const uint32_t keep = (result_bits & 0x7F800000u) == 0 ? 0x80000000u : 0xFFFFFFFFu;
  const uint32_t bits =
      (result_infinite && !accumulator_infinite) ? 0x7FC00000u : (result_bits & keep);
  return std::bit_cast<float>(bits);
}

// Guest vector elements are reversed relative to host lanes, so guest x, y, z
// and w are host lanes 3, 2, 1 and 0. Each product of two floats is exact in
// double, and the reductions keep Xenia's hardware-verified order,
// (x + z) + y for vmsum3fp128 and (x + z) + (y + w) for vmsum4fp128, with one
// double rounding per step and one final narrowing, so the vector forms give
// the bits of the scalar-double code they replaced (NEAR_NATIVE_RESEARCH
// NN-1.7, tests/unit/ppc/vmsum_differential.h). The one open choice is which
// NaN comes out of a step with two NaN operands: IEEE 754 leaves it open and
// the compiler treats adds and multiplies as commutative, so the scalar code
// already picked either one depending on the call site.
//
// Both forms compute the lane pair sums (y + w, x + z) in one vector add; the
// vmsum3 form then discards y + w and adds y alone. Spare lanes can raise host
// FP exception flags the scalar code did not, which is harmless: the flags are
// masked and the guest FPSCR does not read them.
#if defined(__GNUC__) || defined(__clang__)
#define REX_VMSUM_ALWAYS_INLINE [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
#define REX_VMSUM_ALWAYS_INLINE __forceinline
#else
#define REX_VMSUM_ALWAYS_INLINE inline
#endif

namespace detail {

#if defined(__aarch64__) || defined(_M_ARM64)
// {products of host lanes 0 and 1 (w, z)} and {lanes 2 and 3 (y, x)}.
struct VmsumProducts {
  float64x2_t low;
  float64x2_t high;
};

REX_VMSUM_ALWAYS_INLINE VmsumProducts vmsum_products(simde__m128 a, simde__m128 b) noexcept {
  const float32x4_t va = simde__m128_to_neon_f32(a);
  const float32x4_t vb = simde__m128_to_neon_f32(b);
  return {vmulq_f64(vcvt_f64_f32(vget_low_f32(va)), vcvt_f64_f32(vget_low_f32(vb))),
          vmulq_f64(vcvt_high_f64_f32(va), vcvt_high_f64_f32(vb))};
}

// The accumulator is lane 0 of the result.
REX_VMSUM_ALWAYS_INLINE float64x2_t vmsum3_accumulate_vector(simde__m128 a, simde__m128 b) noexcept {
  const VmsumProducts p = vmsum_products(a, b);
  const float64x2_t pairs = vaddq_f64(p.high, p.low);    // (y + w, x + z)
  return vaddq_f64(vextq_f64(pairs, pairs, 1), p.high);  // lane 0: (x + z) + y
}

REX_VMSUM_ALWAYS_INLINE float64x2_t vmsum4_accumulate_vector(simde__m128 a, simde__m128 b) noexcept {
  const VmsumProducts p = vmsum_products(a, b);
  const float64x2_t pairs = vaddq_f64(p.high, p.low);   // (y + w, x + z)
  return vaddq_f64(vextq_f64(pairs, pairs, 1), pairs);  // lane 0: (x + z) + (y + w)
}

REX_VMSUM_ALWAYS_INLINE double vmsum_accumulator(float64x2_t accumulator) noexcept {
  return vgetq_lane_f64(accumulator, 0);
}

// simde_mm_vmsum_narrow_result on lane 0, broadcast to all four lanes.
// The constants are chosen to be MOVI immediates, so most need no load.
REX_VMSUM_ALWAYS_INLINE simde__m128 vmsum_narrow_broadcast(float64x2_t accumulator) noexcept {
  const float32x2_t narrowed = vcvt_f32_f64(accumulator);
  const uint32x2_t result = vreinterpret_u32_f32(narrowed);
  // +/-infinity is the only value whose bits shifted left once are FF000000.
  const uint32x2_t result_infinite = vceq_u32(vshl_n_u32(result, 1), vdup_n_u32(0xFF000000u));
  // accumulator - accumulator is 0 when finite and NaN when infinite.
  const uint32x2_t accumulator_finite = vmovn_u64(vceqzq_f64(vsubq_f64(accumulator, accumulator)));
  // |result| < FLT_MIN for zeros and denormals (FZ flushes the operand, with
  // the same answer); shifted right once the mask clears all but the sign.
  const uint32x2_t tiny = vcalt_f32(narrowed, vreinterpret_f32_u32(vdup_n_u32(0x00800000u)));
  const uint32x2_t flushed = vbic_u32(result, vshr_n_u32(tiny, 1));
  const uint32x2_t bits = vbsl_u32(vand_u32(result_infinite, accumulator_finite),
                                   vdup_n_u32(0x7FC00000u), flushed);
  return simde__m128_from_neon_f32(vreinterpretq_f32_u32(vdupq_lane_u32(bits, 0)));
}
#else
// {products of host lanes 0 and 1 (w, z)} and {lanes 2 and 3 (y, x)}.
struct VmsumProducts {
  simde__m128d low;
  simde__m128d high;
};

REX_VMSUM_ALWAYS_INLINE VmsumProducts vmsum_products(simde__m128 a, simde__m128 b) noexcept {
#if defined(__AVX__)
  const simde__m256d product =
      simde_mm256_mul_pd(simde_mm256_cvtps_pd(a), simde_mm256_cvtps_pd(b));
  return {simde_mm256_castpd256_pd128(product), simde_mm256_extractf128_pd(product, 1)};
#else
  return {simde_mm_mul_pd(simde_mm_cvtps_pd(a), simde_mm_cvtps_pd(b)),
          simde_mm_mul_pd(simde_mm_cvtps_pd(simde_mm_movehl_ps(a, a)),
                          simde_mm_cvtps_pd(simde_mm_movehl_ps(b, b)))};
#endif
}

// The accumulator is lane 0 of the result.
REX_VMSUM_ALWAYS_INLINE simde__m128d vmsum3_accumulate_vector(simde__m128 a, simde__m128 b) noexcept {
  const VmsumProducts p = vmsum_products(a, b);
  const simde__m128d pairs = simde_mm_add_pd(p.high, p.low);           // (y + w, x + z)
  return simde_mm_add_sd(simde_mm_unpackhi_pd(pairs, pairs), p.high);  // (x + z) + y
}

REX_VMSUM_ALWAYS_INLINE simde__m128d vmsum4_accumulate_vector(simde__m128 a, simde__m128 b) noexcept {
  const VmsumProducts p = vmsum_products(a, b);
  const simde__m128d pairs = simde_mm_add_pd(p.high, p.low);          // (y + w, x + z)
  return simde_mm_add_sd(simde_mm_unpackhi_pd(pairs, pairs), pairs);  // (x + z) + (y + w)
}

REX_VMSUM_ALWAYS_INLINE double vmsum_accumulator(simde__m128d accumulator) noexcept {
  return simde_mm_cvtsd_f64(accumulator);
}

// simde_mm_vmsum_narrow_result on lane 0, broadcast to all four lanes.
REX_VMSUM_ALWAYS_INLINE simde__m128 vmsum_narrow_broadcast(simde__m128d accumulator) noexcept {
  const simde__m128i result =
      simde_mm_castps_si128(simde_mm_cvtsd_ss(simde_mm_castpd_ps(accumulator), accumulator));
  const simde__m128i magnitude = simde_mm_set1_epi32(0x7FFFFFFF);
  const simde__m128i exponent = simde_mm_set1_epi32(0x7F800000);
  const simde__m128i result_infinite =
      simde_mm_cmpeq_epi32(simde_mm_and_si128(result, magnitude), exponent);
  const simde__m128d accumulator_magnitude = simde_mm_and_pd(
      accumulator, simde_mm_castsi128_pd(simde_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFll)));
  // The low 32 bits of the 64-bit lane 0 mask line up with float lane 0.
  const simde__m128i accumulator_finite = simde_mm_castpd_si128(simde_mm_cmplt_pd(
      accumulator_magnitude, simde_mm_set1_pd(std::numeric_limits<double>::infinity())));
  const simde__m128i exponent_zero =
      simde_mm_cmpeq_epi32(simde_mm_and_si128(result, exponent), simde_mm_setzero_si128());
  const simde__m128i flushed =
      simde_mm_andnot_si128(simde_mm_and_si128(exponent_zero, magnitude), result);
  const simde__m128i bits =
      simde_mm_blendv_epi8(flushed, simde_mm_set1_epi32(0x7FC00000),
                           simde_mm_and_si128(result_infinite, accumulator_finite));
  return simde_mm_castsi128_ps(simde_mm_shuffle_epi32(bits, 0));
}
#endif

REX_VMSUM_ALWAYS_INLINE double vmsum3_accumulate(simde__m128 a, simde__m128 b) noexcept {
  return vmsum_accumulator(vmsum3_accumulate_vector(a, b));
}

REX_VMSUM_ALWAYS_INLINE double vmsum4_accumulate(simde__m128 a, simde__m128 b) noexcept {
  return vmsum_accumulator(vmsum4_accumulate_vector(a, b));
}

}  // namespace detail

REX_VMSUM_ALWAYS_INLINE simde__m128 simde_mm_vmsum3fp128(simde__m128 a, simde__m128 b) noexcept {
  return detail::vmsum_narrow_broadcast(detail::vmsum3_accumulate_vector(a, b));
}

REX_VMSUM_ALWAYS_INLINE simde__m128 simde_mm_vmsum4fp128(simde__m128 a, simde__m128 b) noexcept {
  return detail::vmsum_narrow_broadcast(detail::vmsum4_accumulate_vector(a, b));
}

#undef REX_VMSUM_ALWAYS_INLINE

// rexglue ports (sasrt-nx, 2026-10-12): on AArch64 the helpers below are the one NEON instruction that does what the
// VMX instruction does, instead of the x86 emulation compiled through simde (vperm: two pshufb, each an AND and a TBL
// there, a shift and a blend; the float conversions: x86's "integer indefinite" result patched up with compares and
// blends, on top of simde's own emulation of that result). Same results for every input:
// sdk/tests/vmx_helpers_neon_test.cpp compares vperm, vctsxs and vctuxs with the x86 form through simde's model of
// the NEON instruction; sdk/tests/vmx_small_helpers_test.cpp compares the small ones (sa2-nx, 2026-10-12: saturating
// add, the signed averages, the unsigned compares, vcfux, the per-lane shifts) with a scalar statement of the NEON
// instruction, and the shifts with simde's model too. REX_VMX_HELPERS_X86_FORM keeps the x86 forms.
// vcfux as UCVTF rounds in the host's current mode, the x86 form to nearest: the same while the mode is to nearest,
// which is the only mode the vector unit of the 360 has and the mode vector code runs in.
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(REX_VMX_HELPERS_X86_FORM)
#define REX_VMX_HELPERS_NEON 1
#endif

// Unsigned 32-bit saturating add
inline simde__m128i simde_mm_adds_epu32(simde__m128i a, simde__m128i b) {
#if defined(REX_VMX_HELPERS_NEON)
  return simde__m128i_from_neon_u32(vqaddq_u32(simde__m128i_to_neon_u32(a), simde__m128i_to_neon_u32(b)));  // UQADD
#else
  return simde_mm_add_epi32(
      a, simde_mm_min_epu32(simde_mm_xor_si128(a, simde_mm_cmpeq_epi32(a, a)), b));
#endif
}

// Signed 8-bit average (rounds towards zero)
inline simde__m128i simde_mm_avg_epi8(simde__m128i a, simde__m128i b) {
#if defined(REX_VMX_HELPERS_NEON)
  return simde__m128i_from_neon_i8(vrhaddq_s8(simde__m128i_to_neon_i8(a), simde__m128i_to_neon_i8(b)));  // SRHADD
#else
  simde__m128i c = simde_mm_set1_epi8(char(128));
  return simde_mm_xor_si128(c,
                            simde_mm_avg_epu8(simde_mm_xor_si128(c, a), simde_mm_xor_si128(c, b)));
#endif
}

// Signed 16-bit average
inline simde__m128i simde_mm_avg_epi16(simde__m128i a, simde__m128i b) {
#if defined(REX_VMX_HELPERS_NEON)
  return simde__m128i_from_neon_i16(vrhaddq_s16(simde__m128i_to_neon_i16(a), simde__m128i_to_neon_i16(b)));
#else
  simde__m128i c = simde_mm_set1_epi16(short(32768));
  return simde_mm_xor_si128(c,
                            simde_mm_avg_epu16(simde_mm_xor_si128(c, a), simde_mm_xor_si128(c, b)));
#endif
}

// Signed 32-bit average
inline simde__m128i simde_mm_avg_epi32(simde__m128i a, simde__m128i b) {
#if defined(REX_VMX_HELPERS_NEON)
  return simde__m128i_from_neon_i32(vrhaddq_s32(simde__m128i_to_neon_i32(a), simde__m128i_to_neon_i32(b)));
#else
  simde__m128i sum = simde_mm_add_epi32(simde_mm_srai_epi32(a, 1), simde_mm_srai_epi32(b, 1));
  return simde_mm_add_epi32(sum,
                            simde_mm_and_si128(simde_mm_or_si128(a, b), simde_mm_set1_epi32(1)));
#endif
}

// Convert unsigned 32-bit integers to floats
inline simde__m128 simde_mm_cvtepu32_ps_(simde__m128i src1) {
#if defined(REX_VMX_HELPERS_NEON)
  return simde__m128_from_neon_f32(vcvtq_f32_u32(simde__m128i_to_neon_u32(src1)));  // UCVTF
#else
  simde__m128i xmm1 = simde_mm_add_epi32(src1, simde_mm_set1_epi32(127));
  simde__m128i xmm0 = simde_mm_slli_epi32(src1, 31 - 8);
  xmm0 = simde_mm_srli_epi32(xmm0, 31);
  xmm0 = simde_mm_add_epi32(xmm0, xmm1);
  xmm0 = simde_mm_srai_epi32(xmm0, 8);
  xmm0 = simde_mm_add_epi32(xmm0, simde_mm_set1_epi32(0x4F800000));
  simde__m128 xmm2 = simde_mm_cvtepi32_ps(src1);
  return simde_mm_blendv_ps(xmm2, simde_mm_castsi128_ps(xmm0), simde_mm_castsi128_ps(src1));
#endif
}

// Permute bytes from two vectors based on control vector
inline simde__m128i simde_mm_perm_epi8_(simde__m128i a, simde__m128i b, simde__m128i c) {
#if defined(REX_VMX_HELPERS_NEON)
  // Result byte i = (bit 4 of c[i] ? b : a)[15 - (c[i] & 15)]: with a and b as one 32-byte table that is entry
  // (c[i] & 0x1F) ^ 0x0F (the XOR is the 15 - x of the low four bits and leaves bit 4).
  const uint8x16x2_t table = {{simde__m128i_to_neon_u8(a), simde__m128i_to_neon_u8(b)}};
  const uint8x16_t index =
      veorq_u8(vandq_u8(simde__m128i_to_neon_u8(c), vdupq_n_u8(0x1F)), vdupq_n_u8(0x0F));
  return simde__m128i_from_neon_u8(vqtbl2q_u8(table, index));
#else
  simde__m128i d = simde_mm_set1_epi8(0xF);
  simde__m128i e = simde_mm_sub_epi8(d, simde_mm_and_si128(c, d));
  return simde_mm_blendv_epi8(simde_mm_shuffle_epi8(a, e), simde_mm_shuffle_epi8(b, e),
                              simde_mm_slli_epi32(c, 3));
#endif
}

// vperm with both sources the same vector (from sasrt-nx, 2026-10-14; sa2-nx's idea 8): byte i = a[15 - (c[i] & 15)],
// bit 4 of c[i] choosing between two equal halves. One one-register table lookup (TBL with one table register and
// the index (c & 0x0F) ^ 0x0F) instead of a two-register one, which needs a register pair. Exact: with a == b the
// two-source form above takes the same byte from either half. tools/vperm_one_source.py writes it (REX_VPERM1);
// sdk/tests/vmx_helpers_neon_test.cpp checks both forms against the two-source one.
inline simde__m128i simde_mm_perm1_epi8_(simde__m128i a, simde__m128i c) {
#if defined(REX_VMX_HELPERS_NEON)
  const uint8x16_t index =
      veorq_u8(vandq_u8(simde__m128i_to_neon_u8(c), vdupq_n_u8(0x0F)), vdupq_n_u8(0x0F));
  return simde__m128i_from_neon_u8(vqtbl1q_u8(simde__m128i_to_neon_u8(a), index));
#else
  simde__m128i d = simde_mm_set1_epi8(0xF);
  return simde_mm_shuffle_epi8(a, simde_mm_sub_epi8(d, simde_mm_and_si128(c, d)));
#endif
}

// Unsigned 8-bit compare greater than
inline simde__m128i simde_mm_cmpgt_epu8(simde__m128i a, simde__m128i b) {
#if defined(REX_VMX_HELPERS_NEON)
  return simde__m128i_from_neon_u8(vcgtq_u8(simde__m128i_to_neon_u8(a), simde__m128i_to_neon_u8(b)));  // CMHI
#else
  simde__m128i c = simde_mm_set1_epi8(char(128));
  return simde_mm_cmpgt_epi8(simde_mm_xor_si128(a, c), simde_mm_xor_si128(b, c));
#endif
}

// Unsigned 16-bit compare greater than
inline simde__m128i simde_mm_cmpgt_epu16(simde__m128i a, simde__m128i b) {
#if defined(REX_VMX_HELPERS_NEON)
  return simde__m128i_from_neon_u16(vcgtq_u16(simde__m128i_to_neon_u16(a), simde__m128i_to_neon_u16(b)));
#else
  simde__m128i c = simde_mm_set1_epi16(short(32768));
  return simde_mm_cmpgt_epi16(simde_mm_xor_si128(a, c), simde_mm_xor_si128(b, c));
#endif
}

// Vector Convert To Signed Fixed-Point Word Saturate
inline simde__m128i simde_mm_vctsxs(simde__m128 src1) {
#if defined(REX_VMX_HELPERS_NEON)
  // FCVTZS: truncation, saturated at both ends, NaN -> 0: what the x86 form below builds.
  return simde__m128i_from_neon_i32(vcvtq_s32_f32(simde__m128_to_neon_f32(src1)));
#else
  simde__m128 xmm2 = simde_mm_cmpunord_ps(src1, src1);
  simde__m128i xmm0 = simde_mm_cvttps_epi32(src1);
  simde__m128i xmm1 = simde_mm_cmpeq_epi32(xmm0, simde_mm_set1_epi32(INT_MIN));
  xmm1 = simde_mm_andnot_si128(simde_mm_castps_si128(src1), xmm1);
  simde__m128 dest = simde_mm_blendv_ps(simde_mm_castsi128_ps(xmm0),
                                        simde_mm_castsi128_ps(simde_mm_set1_epi32(INT_MAX)),
                                        simde_mm_castsi128_ps(xmm1));
  return simde_mm_andnot_si128(simde_mm_castps_si128(xmm2), simde_mm_castps_si128(dest));
#endif
}

// Vector Convert To Unsigned Fixed-Point Word Saturate
// Convert float to unsigned int with saturation to [0, UINT_MAX]
// NaN -> 0, negative -> 0, > UINT_MAX -> UINT_MAX
inline simde__m128i simde_mm_vctuxs(simde__m128 src1) {
#if defined(REX_VMX_HELPERS_NEON)
  // FCVTZU: truncation, negative -> 0, saturated at UINT_MAX, NaN -> 0.
  return simde__m128i_from_neon_u32(vcvtq_u32_f32(simde__m128_to_neon_f32(src1)));
#else
  simde__m128 nan_mask = simde_mm_cmpunord_ps(src1, src1);
  simde__m128 neg_mask = simde_mm_cmplt_ps(src1, simde_mm_setzero_ps());
  simde__m128 max_val = simde_mm_set1_ps(4294967295.0f);  // UINT_MAX as float
  simde__m128 overflow_mask = simde_mm_cmpge_ps(src1, max_val);

  // Clamp to [0, UINT_MAX]
  simde__m128 clamped = simde_mm_max_ps(src1, simde_mm_setzero_ps());
  clamped = simde_mm_min_ps(clamped, max_val);

  // Convert to signed int first (will handle values up to INT_MAX correctly)
  // For values > INT_MAX, we need special handling
  simde__m128 half_range = simde_mm_set1_ps(2147483648.0f);  // 2^31
  simde__m128 high_bit_mask = simde_mm_cmpge_ps(clamped, half_range);

  // For values >= 2^31, subtract 2^31 before conversion and add it back after
  simde__m128 adjusted = simde_mm_sub_ps(clamped, simde_mm_and_ps(high_bit_mask, half_range));
  simde__m128i low_bits = simde_mm_cvttps_epi32(adjusted);
  simde__m128i high_bit = simde_mm_and_si128(simde_mm_castps_si128(high_bit_mask),
                                             simde_mm_set1_epi32(int(0x80000000u)));
  simde__m128i result = simde_mm_or_si128(low_bits, high_bit);

  // Apply saturation: NaN -> 0, overflow -> UINT_MAX
  result = simde_mm_andnot_si128(simde_mm_castps_si128(nan_mask), result);
  result = simde_mm_andnot_si128(simde_mm_castps_si128(neg_mask), result);
  result = simde_mm_or_si128(
      simde_mm_andnot_si128(simde_mm_castps_si128(overflow_mask), result),
      simde_mm_and_si128(simde_mm_castps_si128(overflow_mask), simde_mm_set1_epi32(-1)));

  return result;
#endif
}

// Vector Shift Right
// Vector Shift Right - shift the whole 128-bit vector right by the low 3 bits
// of vB's last byte (big-endian byte 15, host index 0), carrying across the
// two 64-bit halves.
inline simde__m128i simde_mm_vsr(simde__m128i a, simde__m128i b) {
  int shift = simde_mm_extract_epi8(b, 0) & 0x7;
  if (shift == 0)
    return a;
  // Variable counts go through the vector-count forms: the immediate forms
  // need a constant on NEON.
  simde__m128i shifted = simde_mm_srl_epi64(a, simde_mm_cvtsi32_si128(shift));
  // The high half's low bits move into the low half's high bits.
  simde__m128i carry =
      simde_mm_srli_si128(simde_mm_sll_epi64(a, simde_mm_cvtsi32_si128(64 - shift)), 8);
  return simde_mm_or_si128(shifted, carry);
}

// Vector Shift Left - shift entire 128-bit vector left by bits in low 3 bits of b
inline simde__m128i simde_mm_vsl(simde__m128i a, simde__m128i b) {
  // The count is the low 3 bits of vB's last byte (big-endian byte 15, host
  // index 0), as the hardware reads it when the bytes disagree.
  int shift = simde_mm_extract_epi8(b, 0) & 0x7;
  if (shift == 0)
    return a;

#if defined(__x86_64__) || defined(_M_X64)
  // Split into high and low 64-bit parts
  simde__m128i low_shifted = simde_mm_slli_epi64(a, shift);
  simde__m128i high_carry = simde_mm_srli_epi64(a, 64 - shift);
  // Shift the carry from low qword to high qword position
  high_carry = simde_mm_slli_si128(high_carry, 8);
  return simde_mm_or_si128(low_shifted, high_carry);
#elif defined(__aarch64__) || defined(_M_ARM64)
  // ARM64 NEON implementation using vld1/vst1 for conversion
  uint64_t vals[2];
  uint64_t res[2] = {0, 0};

  // Store simde__m128i to memory
  simde_mm_store_si128((simde__m128i*)vals, a);

  // Load as NEON vector
  uint64x2_t va = vld1q_u64(vals);

  // vshlq_u64 accepts variable shift per lane
  int64x2_t shift_vector = vdupq_n_s64(shift);
  uint64x2_t low_shifted = vshlq_u64(va, shift_vector);

  // NEON vshl uses negative counts for right shifts.
  int64x2_t rshift_vector = vdupq_n_s64(shift - 64);
  uint64x2_t high_carry = vshlq_u64(va, rshift_vector);

  // Combine results
  uint64x2_t result_vec = vdupq_n_u64(0);
  result_vec = vsetq_lane_u64(vgetq_lane_u64(low_shifted, 0), result_vec, 0);
  result_vec =
      vsetq_lane_u64(vgetq_lane_u64(low_shifted, 1) | vgetq_lane_u64(high_carry, 0), result_vec, 1);

  // Store back to memory and reload as simde__m128i
  vst1q_u64(res, result_vec);
  return simde_mm_load_si128((simde__m128i*)res);
#else
#error "Unsupported architecture for simde_mm_vsl (only x86_64 and ARM64 supported)"
#endif
}

// Vector Maximum / Minimum Floating Point with the AltiVec rules the SSE
// min/max do not have: a NaN operand is the result (vA first), and between
// zeros of either sign the maximum is +0 and the minimum is -0.
// A denormal input is a signed zero to the hardware (non-Java mode), and a
// NaN result is quiet. The flush is explicit because DAZ only makes the
// compare treat a denormal as zero while its bits stay in the operand.
#if defined(__GNUC__) || defined(__clang__)
#define REX_INTRIN_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define REX_INTRIN_ALWAYS_INLINE inline
#endif

REX_INTRIN_ALWAYS_INLINE simde__m128 simde_mm_vflushfp(simde__m128 x) {
#if defined(__aarch64__) || defined(_M_ARM64)
  const float32x4_t vx = simde__m128_to_neon_f32(x);
  const uint32x4_t bits = vreinterpretq_u32_f32(vx);
  const uint32x4_t tiny = vcaltq_f32(vx, vreinterpretq_f32_u32(vdupq_n_u32(0x00800000u)));
  return simde__m128_from_neon_f32(vreinterpretq_f32_u32(vbicq_u32(bits, vshrq_n_u32(tiny, 1))));
#else
  simde__m128i bits = simde_mm_castps_si128(x);
  simde__m128i exponent = simde_mm_and_si128(bits, simde_mm_set1_epi32(0x7F800000));
  simde__m128i denormal = simde_mm_cmpeq_epi32(exponent, simde_mm_setzero_si128());
  simde__m128i sign = simde_mm_and_si128(bits, simde_mm_set1_epi32(int(0x80000000)));
  return simde_mm_castsi128_ps(simde_mm_blendv_epi8(bits, sign, denormal));
#endif
}

REX_INTRIN_ALWAYS_INLINE simde__m128 simde_mm_vquietnan(simde__m128 x) {
  simde__m128 nan = simde_mm_cmpunord_ps(x, x);
  simde__m128 quiet = simde_mm_or_ps(x, simde_mm_castsi128_ps(simde_mm_set1_epi32(0x00400000)));
  return simde_mm_blendv_ps(x, quiet, nan);
}

REX_INTRIN_ALWAYS_INLINE simde__m128 simde_mm_vmaxfp(simde__m128 a, simde__m128 b) {
#if defined(__aarch64__) || defined(_M_ARM64)
  // ARMv8 FMAX matches AltiVec vmaxfp for +/-0 (+0 wins) and NaN propagation
  // (NaN operand wins, quieted); explicit denormal flush preserves signed zero.
  const float32x4_t va = simde__m128_to_neon_f32(a);
  const float32x4_t vb = simde__m128_to_neon_f32(b);
  const float32x4_t min_norm = vreinterpretq_f32_u32(vdupq_n_u32(0x00800000u));
  const float32x4_t fa = vreinterpretq_f32_u32(
      vbicq_u32(vreinterpretq_u32_f32(va), vshrq_n_u32(vcaltq_f32(va, min_norm), 1)));
  const float32x4_t fb = vreinterpretq_f32_u32(
      vbicq_u32(vreinterpretq_u32_f32(vb), vshrq_n_u32(vcaltq_f32(vb, min_norm), 1)));
  return simde__m128_from_neon_f32(vmaxq_f32(fa, fb));
#else
  a = simde_mm_vflushfp(a);
  b = simde_mm_vflushfp(b);
  simde__m128 r = simde_mm_max_ps(a, b);
  // Equal values (both zeros among them): the sign bit of the result is set
  // only when both are negative, which the AND of the two gives.
  r = simde_mm_blendv_ps(r, simde_mm_and_ps(a, b), simde_mm_cmpeq_ps(a, b));
  r = simde_mm_blendv_ps(r, b, simde_mm_cmpunord_ps(b, b));
  r = simde_mm_blendv_ps(r, a, simde_mm_cmpunord_ps(a, a));
  return simde_mm_vquietnan(r);
#endif
}

REX_INTRIN_ALWAYS_INLINE simde__m128 simde_mm_vminfp(simde__m128 a, simde__m128 b) {
#if defined(__aarch64__) || defined(_M_ARM64)
  const float32x4_t va = simde__m128_to_neon_f32(a);
  const float32x4_t vb = simde__m128_to_neon_f32(b);
  const float32x4_t min_norm = vreinterpretq_f32_u32(vdupq_n_u32(0x00800000u));
  const float32x4_t fa = vreinterpretq_f32_u32(
      vbicq_u32(vreinterpretq_u32_f32(va), vshrq_n_u32(vcaltq_f32(va, min_norm), 1)));
  const float32x4_t fb = vreinterpretq_f32_u32(
      vbicq_u32(vreinterpretq_u32_f32(vb), vshrq_n_u32(vcaltq_f32(vb, min_norm), 1)));
  return simde__m128_from_neon_f32(vminq_f32(fa, fb));
#else
  a = simde_mm_vflushfp(a);
  b = simde_mm_vflushfp(b);
  simde__m128 r = simde_mm_min_ps(a, b);
  r = simde_mm_blendv_ps(r, simde_mm_or_ps(a, b), simde_mm_cmpeq_ps(a, b));
  r = simde_mm_blendv_ps(r, b, simde_mm_cmpunord_ps(b, b));
  r = simde_mm_blendv_ps(r, a, simde_mm_cmpunord_ps(a, a));
  return simde_mm_vquietnan(r);
#endif
}
#undef REX_INTRIN_ALWAYS_INLINE

// Vector Shift Left by Octet - shift entire vector left by bytes in bits [121:124] of vB
// In PPC big-endian byte 15 is at LSB position, which in x86 LE is at index 0
// Bits 121:124 within the byte are extracted as (byte >> 3) & 0xF
// PPC left shift = shift towards MSB (lower PPC addresses) = shift towards higher x86 addresses
inline simde__m128i simde_mm_vslo(simde__m128i a, simde__m128i b) {
  int shift_bytes = (simde_mm_extract_epi8(b, 0) >> 3) & 0xF;
  if (shift_bytes == 0)
    return a;
  if (shift_bytes >= 16)
    return simde_mm_setzero_si128();

#if defined(__x86_64__) || defined(_M_X64)
  alignas(16) uint8_t src[16], dst[16];
  simde_mm_store_si128((simde__m128i*)src, a);
  memset(dst, 0, sizeof(dst));
  memcpy(dst + shift_bytes, src, 16 - shift_bytes);
  return simde_mm_load_si128((simde__m128i*)dst);
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(REX_VSLO_MEMCPY)
  // Port 672 (renut-ultimate, exact): one NEON tbl lookup instead of stack store + variable-length memcpy + load.
  const simde__m128i iota = simde_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  return simde_mm_shuffle_epi8(a, simde_mm_sub_epi8(iota, simde_mm_set1_epi8(int8_t(shift_bytes))));
#elif defined(__aarch64__) || defined(_M_ARM64)
  // ARM64 NEON implementation using memory for conversion
  uint8_t src[16];
  uint8_t dst[16] = {0};

  simde_mm_store_si128((simde__m128i*)src, a);
  memcpy(dst + shift_bytes, src, 16 - shift_bytes);

  return simde_mm_load_si128((simde__m128i*)dst);
#else
#error "Unsupported architecture for simde_mm_vslo (only x86_64 and ARM64 supported)"
#endif
}

// Vector Shift Right by Octet - shift entire vector right by bytes in bits [121:124] of vB
// In PPC big-endian byte 15 is at LSB position, which in x86 LE is at index 0
// Bits 121:124 within the byte are extracted as (byte >> 3) & 0xF
// PPC right shift = shift towards LSB (higher PPC addresses) = shift towards lower x86 addresses
inline simde__m128i simde_mm_vsro(simde__m128i a, simde__m128i b) {
  int shift_bytes = (simde_mm_extract_epi8(b, 0) >> 3) & 0xF;
  if (shift_bytes == 0)
    return a;
  if (shift_bytes >= 16)
    return simde_mm_setzero_si128();

#if defined(__x86_64__) || defined(_M_X64)
  alignas(16) uint8_t src[16], dst[16];
  simde_mm_store_si128((simde__m128i*)src, a);
  memset(dst, 0, sizeof(dst));
  memcpy(dst, src + shift_bytes, 16 - shift_bytes);
  return simde_mm_load_si128((simde__m128i*)dst);
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(REX_VSLO_MEMCPY)
  // Port 672 (renut-ultimate, exact): one NEON tbl lookup instead of stack store + variable-length memcpy + load.
  const simde__m128i iota = simde_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  simde__m128i idx = simde_mm_add_epi8(iota, simde_mm_set1_epi8(int8_t(shift_bytes)));
  idx = simde_mm_or_si128(idx, simde_mm_cmpgt_epi8(idx, simde_mm_set1_epi8(15)));
  return simde_mm_shuffle_epi8(a, idx);
#elif defined(__aarch64__) || defined(_M_ARM64)
  // ARM64 NEON implementation using memory for conversion
  uint8_t src[16];
  uint8_t dst[16] = {0};

  simde_mm_store_si128((simde__m128i*)src, a);
  memcpy(dst, src + shift_bytes, 16 - shift_bytes);

  return simde_mm_load_si128((simde__m128i*)dst);
#else
#error "Unsupported architecture for simde_mm_vsro (only x86_64 and ARM64 supported)"
#endif
}

// Variable 16-bit shift left: widen to 32-bit, shift, narrow back
inline simde__m128i simde_mm_sllv_epi16(simde__m128i a, simde__m128i count) {
#if defined(REX_VMX_HELPERS_NEON)
  // USHL reads its count as the lane's low byte, signed: clamped to 16 it gives 0 for every count of 16 or more,
  // as the widened x86 form does.
  const uint16x8_t n = vminq_u16(simde__m128i_to_neon_u16(count), vdupq_n_u16(16));
  return simde__m128i_from_neon_u16(vshlq_u16(simde__m128i_to_neon_u16(a), vreinterpretq_s16_u16(n)));
#else
  simde__m128i zero = simde_mm_setzero_si128();
  simde__m128i a_lo = simde_mm_unpacklo_epi16(a, zero);
  simde__m128i a_hi = simde_mm_unpackhi_epi16(a, zero);
  simde__m128i s_lo = simde_mm_unpacklo_epi16(count, zero);
  simde__m128i s_hi = simde_mm_unpackhi_epi16(count, zero);
  simde__m128i r_lo = simde_mm_sllv_epi32(a_lo, s_lo);
  simde__m128i r_hi = simde_mm_sllv_epi32(a_hi, s_hi);
  simde__m128i mask16 = simde_mm_set1_epi32(0xFFFF);
  r_lo = simde_mm_and_si128(r_lo, mask16);
  r_hi = simde_mm_and_si128(r_hi, mask16);
  return simde_mm_packus_epi32(r_lo, r_hi);
#endif
}

// Variable 16-bit logical right shift: widen to 32-bit, shift, narrow back
inline simde__m128i simde_mm_srlv_epi16(simde__m128i a, simde__m128i count) {
#if defined(REX_VMX_HELPERS_NEON)
  const uint16x8_t n = vminq_u16(simde__m128i_to_neon_u16(count), vdupq_n_u16(16));
  return simde__m128i_from_neon_u16(
      vshlq_u16(simde__m128i_to_neon_u16(a), vnegq_s16(vreinterpretq_s16_u16(n))));  // USHL by -n: a right shift
#else
  simde__m128i zero = simde_mm_setzero_si128();
  simde__m128i a_lo = simde_mm_unpacklo_epi16(a, zero);
  simde__m128i a_hi = simde_mm_unpackhi_epi16(a, zero);
  simde__m128i s_lo = simde_mm_unpacklo_epi16(count, zero);
  simde__m128i s_hi = simde_mm_unpackhi_epi16(count, zero);
  simde__m128i r_lo = simde_mm_srlv_epi32(a_lo, s_lo);
  simde__m128i r_hi = simde_mm_srlv_epi32(a_hi, s_hi);
  return simde_mm_packus_epi32(r_lo, r_hi);
#endif
}

// Variable 16-bit arithmetic right shift: sign-extend to 32-bit, shift, narrow back
inline simde__m128i simde_mm_srav_epi16(simde__m128i a, simde__m128i count) {
#if defined(REX_VMX_HELPERS_NEON)
  // A count of 15 already gives the sign fill, which is what every larger count gives too.
  const uint16x8_t n = vminq_u16(simde__m128i_to_neon_u16(count), vdupq_n_u16(15));
  return simde__m128i_from_neon_i16(
      vshlq_s16(simde__m128i_to_neon_i16(a), vnegq_s16(vreinterpretq_s16_u16(n))));  // SSHL by -n
#else
  simde__m128i zero = simde_mm_setzero_si128();
  // Sign-extend a: duplicate each 16-bit lane, then arithmetic shift right by 16
  simde__m128i a_lo = simde_mm_srai_epi32(simde_mm_unpacklo_epi16(a, a), 16);
  simde__m128i a_hi = simde_mm_srai_epi32(simde_mm_unpackhi_epi16(a, a), 16);
  simde__m128i s_lo = simde_mm_unpacklo_epi16(count, zero);
  simde__m128i s_hi = simde_mm_unpackhi_epi16(count, zero);
  simde__m128i r_lo = simde_mm_srav_epi32(a_lo, s_lo);
  simde__m128i r_hi = simde_mm_srav_epi32(a_hi, s_hi);
  return simde_mm_packs_epi32(r_lo, r_hi);
#endif
}

// Variable 8-bit shift left: widen to 16-bit, shift, narrow back
inline simde__m128i simde_mm_sllv_epi8(simde__m128i a, simde__m128i count) {
#if defined(REX_VMX_HELPERS_NEON)
  const uint8x16_t n = vminq_u8(simde__m128i_to_neon_u8(count), vdupq_n_u8(8));
  return simde__m128i_from_neon_u8(vshlq_u8(simde__m128i_to_neon_u8(a), vreinterpretq_s8_u8(n)));
#else
  simde__m128i zero = simde_mm_setzero_si128();
  simde__m128i a_lo = simde_mm_unpacklo_epi8(a, zero);
  simde__m128i a_hi = simde_mm_unpackhi_epi8(a, zero);
  simde__m128i s_lo = simde_mm_unpacklo_epi8(count, zero);
  simde__m128i s_hi = simde_mm_unpackhi_epi8(count, zero);
  simde__m128i r_lo = simde_mm_sllv_epi16(a_lo, s_lo);
  simde__m128i r_hi = simde_mm_sllv_epi16(a_hi, s_hi);
  simde__m128i mask8 = simde_mm_set1_epi16(0xFF);
  r_lo = simde_mm_and_si128(r_lo, mask8);
  r_hi = simde_mm_and_si128(r_hi, mask8);
  return simde_mm_packus_epi16(r_lo, r_hi);
#endif
}

}  // namespace rex::ppc

//=============================================================================
// Global Aliases for Generated Code
//=============================================================================
// Vector mask tables accessible from global scope for generated code
using rex::ppc::VectorMaskL;
using rex::ppc::VectorMaskR;
using rex::ppc::VectorShiftTableL;
using rex::ppc::VectorShiftTableR;
