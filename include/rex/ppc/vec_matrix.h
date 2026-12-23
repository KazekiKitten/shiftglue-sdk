// renut-ultimate (2026-12-13, game-code ideas 147 and 148): the XDK's 4x4 matrix products without the transposition and
// without pairwise adds, bit for bit what its dot products give.
//
// Ported to sdk-fh1nx (Wave 7-2). Note: FH1-nx's generated code currently uses double-precision
// rex::ppc::simde_mm_vmsum3fp128 / simde_mm_vmsum4fp128, so dot_merge.py is NOT run on FH1-nx's vmsum calls.
// These helpers provide exact float32 pairwise-add matrix row products.
#pragma once

#include <simde/x86/sse4.1.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rex::ppc {

// B's lane J in every lane.
template <int J>
[[gnu::always_inline]] inline simde__m128 VecSplatLane(simde__m128 b) {
#if defined(__aarch64__)
  return simde__m128_from_neon_f32(vdupq_laneq_f32(simde__m128_to_neon_f32(b), J));
#else
  return simde_mm_shuffle_ps(b, b, SIMDE_MM_SHUFFLE(J, J, J, J));
#endif
}

// One row: the four dot products of b with the columns whose lanes j are r0, r1, r2, r3 (r[j][i]: lane j of column i).
[[gnu::always_inline]] inline simde__m128 VecMatRow(simde__m128 b, simde__m128 r0, simde__m128 r1, simde__m128 r2,
                                                    simde__m128 r3) {
  const simde__m128 t0 = simde_mm_add_ps(simde_mm_mul_ps(VecSplatLane<0>(b), r0), simde_mm_mul_ps(VecSplatLane<1>(b), r1));
  const simde__m128 t1 = simde_mm_add_ps(simde_mm_mul_ps(VecSplatLane<2>(b), r2), simde_mm_mul_ps(VecSplatLane<3>(b), r3));
  return simde_mm_add_ps(t0, t1);
}

// The same where b is the dot products' second operand (which operand's NaN a product takes).
[[gnu::always_inline]] inline simde__m128 VecMatRowSwapped(simde__m128 b, simde__m128 r0, simde__m128 r1, simde__m128 r2,
                                                           simde__m128 r3) {
  const simde__m128 t0 = simde_mm_add_ps(simde_mm_mul_ps(r0, VecSplatLane<0>(b)), simde_mm_mul_ps(r1, VecSplatLane<1>(b)));
  const simde__m128 t1 = simde_mm_add_ps(simde_mm_mul_ps(r2, VecSplatLane<2>(b)), simde_mm_mul_ps(r3, VecSplatLane<3>(b)));
  return simde_mm_add_ps(t0, t1);
}

}  // namespace rex::ppc
