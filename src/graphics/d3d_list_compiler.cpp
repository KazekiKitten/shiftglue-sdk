// DL-2.1 list compiler (Pinyon Shift docs/D3D_RENDERER_RESEARCH.md): nested
// indirect buffers, the title's display lists, run from a compiled form.
//
// A list is compiled the second time a buffer (address, size) runs: its
// packets are parsed once into operations (register runs, single-register
// runs, shader loads, draws, and generic packets for everything else) and a
// set of checks, the raw words the parse depended on (packet headers and the
// control words that pick the registers or the shader). At each run the
// checks are compared first; any difference means another write changed
// the list's structure, so the list is decoded as usual and recompiled at
// its next run. Lists whose structure changes repeatedly are left to the
// decoder for a while (volatile backoff).
//
// What the checks do not cover is read from the buffer at the run as it is:
// register values, draw words, inline microcode. A fixup (the title's patch
// of a list value before a run, through RunCommandBuffer's dispatcher) is
// therefore a binding, not a change. The replay calls the decoder's own
// register, shader-load and draw functions with the same arguments the
// packet handlers would, in the same order, so the state each list inherits
// from the stream (registers, bin mask and select, shaders) is the decoder's
// as usual: the replay has no state of its own. Generic packets run through
// ExecutePacket; if one opens a DL-1.2 window (a marker), the rest of the
// list is decoded.
//
// Verify mode compiles and models each list run (the register values the
// operations write, the shader loads, the draws) and then decodes it as
// usual, comparing the decoder's registers with the model at each draw and
// at the end, the loads and the number of draws. A generic packet that
// could write registers makes the rest of the run unmodelled.
//
// Attempt 2 (each part hot and separately switchable):
// - Page watch (gpu_d3d_list_watch): a list's pages are write-watched once it
//   compiles. While no guest write reached them, the list is as it was when
//   last validated, and the run reads none of its words to validate it. A
//   written list is checked word by word once (attempt 1's checks), then
//   watched again; one written about every run is left to the checks.
// - Host plan (gpu_d3d_list_host_regs): for a watched list, the register
//   runs are precomputed once in host order, split by register class, and
//   writes that repeat a value the list itself wrote earlier (with nothing
//   between that could change it) are dropped; the replay hands the runs to
//   WriteRegistersHost. The register file, its state hash and the backend's
//   dirty tracking end each draw as the PM4 path leaves them: a dropped write
//   stored the value the register already held.
// The page watch and the shader-load cache it was built with are in
// d3d_shader_cache.cpp.

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <xxhash.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#elif defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

#include <rex/cvar.h>
#include <rex/graphics/command_processor.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
#include <rex/memory.h>
#include <rex/perf/counter.h>
#include <rex/system/d3d_draw.h>

#include "d3d_census_decoder.h"
#include "d3d_list_compiler.h"

REXCVAR_DEFINE_INT32(gpu_d3d_list_compile, -1, "GPU",
                     "D3D_RENDERER_RESEARCH DL-2.1: run nested command buffers (display lists) "
                     "from a compiled form checked against their packet headers and control "
                     "words at each run (-1: follow pinyon_shift_d3d_slice; 0: off; 1: verify, "
                     "compile and model each run, then decode it and compare; 2: on). Read at "
                     "each swap. Off while the D3D census, the replay probe, IB statistics or "
                     "bin tracing are on")
    .range(-1, 2)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_INT32(gpu_d3d_list_watch, -1, "GPU",
                     "D3D_RENDERER_RESEARCH DL-2.1 attempt 2: with gpu_d3d_list_compile, "
                     "validate a compiled list (-1: CRC32C content hash = 2; 0: compare header "
                     "check words every run; 1: legacy page write-watch; 2: ARM64 CRC32C/XXH3 "
                     "full-buffer content hash, zero page faults). Read at each swap")
    .range(-1, 2)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_d3d_list_host_regs, -1, "GPU",
                     "D3D_RENDERER_RESEARCH DL-2.1 attempt 2: replay the register writes of a "
                     "validated compiled list from a precomputed plan (host order, split by "
                     "register class, repeated values dropped) instead of from its packets "
                     "(-1: on with watch/CRC validation; 0: off; 1: on). Compatible with "
                     "gpu_record_thread via PacketWriteRegistersHost. Read at each swap")
    .range(-1, 1)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_pack, true, "GPU",
                    "Pre-pack CRC32C-validated display-list host plans into flat RecordBatch "
                    "word chunks (kRecordRun/kRecordOne/kRecordLoadShader/kRecordDraw) for "
                    "single-memcpy Tile-0 replay under gpu_record_thread")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_same_swap_fast, true, "GPU",
                    "D1: allow O(1) 2-word fast clean on skip_mode == 0 for proven-immutable "
                    "static display lists (dirty==0, changes==0, stable_runs>=16) when none of "
                    "their page-hashed GPU write buckets changed since last_clean_swap")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_pack_floats, true, "GPU",
                    "D2: pack float constant runs (0x4000..0x47FF) directly into kWords using a "
                    "coarse 32-bit float shadow-dirty mask for uncompiled elision safety")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_lazy_shadow, true, "GPU",
                    "D3: keep only decoder-read registers in packed_end_regs and track all other "
                    "0x2000..0x4FFF writes in a coarse 192-bit shadow-dirty mask")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_pack_guest_shaders, true, "GPU",
                    "D4: cache resolved Shader* for Chunk::kShaderGuest (IM_LOAD) guarded by "
                    "page-bucket write epochs and a 3-word microcode probe")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_pack_predicated, true, "GPU",
                    "M3.2: pack predicated kOpDraw/kOpRegs (bin_select & bin_mask guarded) into "
                    "Chunk::kWords for zero-copy kRecordRef replay")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_vs_patch_probe, true, "GPU",
                    "W5-A2: validate packed guest VS microcode via exact vfetch patch offsets "
                    "(from GetVertexShaderPatchOffsets) + 3-word probe + page-bucket epoch, with "
                    "1-in-64 full CRC32C audit that auto-disables on mismatch")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_d3d_list_trust_interval, 4, "GPU",
                     "W5-A3: trust proven-immutable display lists (stable_runs >= 8, clean page "
                     "buckets) for up to N swaps between full/phase CRC32C audits using 4-word "
                     "sentinel validation (1: always hash)")
    .range(1, 16)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_d3d_list_depth1, false, "GPU",
                    "W6-B2: allow D3dListExecute to compile and replay static non-ring "
                    "Depth-1 indirect buffers (excluding primary ring, nested IBs, XE_SWAP, "
                    "SET_BIN_SELECT, and DL-1.2 slice markers)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DECLARE(bool, gpu_record_fused_draw_registers);
REXCVAR_DECLARE(int32_t, gpu_trace_bins_vblank);
REXCVAR_DECLARE(bool, gpu_ib_identity_stats);
REXCVAR_DECLARE(bool, gpu_template_stats);
REXCVAR_DECLARE(int32_t, gpu_replay_floor_probe);
REXCVAR_DECLARE(int32_t, gpu_trace_ib_writers);

namespace rex::graphics {

using namespace rex::graphics::xenos;
namespace d3d_draw = rex::system::d3d_draw;

namespace {

uint32_t Swap(uint32_t raw) { return rex::byte_swap(raw); }

// Four-way interleaved hardware CRC32C (64-bit fingerprint) on ARM64, XXH3_64bits elsewhere.
// Four independent accumulators hide Cortex-A57's 3-cycle crc32cx latency (1/cycle throughput).
// Covers every dword in [words, words + count) so a matching hash proves neither packet
// headers, register payloads, draw parameters, nor inline shader microcode changed.
inline uint64_t HashWordsCrc32c(const uint32_t* words, uint32_t count) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(words);
  const size_t bytes = size_t(count) * sizeof(uint32_t);
#if defined(__ARM_FEATURE_CRC32)
  uint32_t a = ~0u;
  uint32_t b = 0x6A09E667u ^ count;
  uint32_t c = 0xBB67AE85u ^ count;
  uint32_t d = 0x3C6EF372u ^ count;
  size_t k = 0;
  for (; k + 64 <= bytes; k += 64) {
    if (k + 256 < bytes) {
      __builtin_prefetch(p + k + 256);
    }
    uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
    std::memcpy(&v0, p + k + 0, 8);
    std::memcpy(&v1, p + k + 8, 8);
    std::memcpy(&v2, p + k + 16, 8);
    std::memcpy(&v3, p + k + 24, 8);
    a = __crc32cd(a, v0);
    b = __crc32cd(b, v1);
    c = __crc32cd(c, v2);
    d = __crc32cd(d, v3);
    std::memcpy(&v4, p + k + 32, 8);
    std::memcpy(&v5, p + k + 40, 8);
    std::memcpy(&v6, p + k + 48, 8);
    std::memcpy(&v7, p + k + 56, 8);
    a = __crc32cd(a, v4);
    b = __crc32cd(b, v5);
    c = __crc32cd(c, v6);
    d = __crc32cd(d, v7);
  }
  if (k + 32 <= bytes) {
    uint64_t v0, v1, v2, v3;
    std::memcpy(&v0, p + k + 0, 8);
    std::memcpy(&v1, p + k + 8, 8);
    std::memcpy(&v2, p + k + 16, 8);
    std::memcpy(&v3, p + k + 24, 8);
    a = __crc32cd(a, v0);
    b = __crc32cd(b, v1);
    c = __crc32cd(c, v2);
    d = __crc32cd(d, v3);
    k += 32;
  }
  if (k + 16 <= bytes) {
    uint64_t v0, v1;
    std::memcpy(&v0, p + k, 8);
    std::memcpy(&v1, p + k + 8, 8);
    a = __crc32cd(a, v0);
    b = __crc32cd(b, v1);
    k += 16;
  }
  if (k + 8 <= bytes) {
    uint64_t v0;
    std::memcpy(&v0, p + k, 8);
    c = __crc32cd(c, v0);
    k += 8;
  }
  if (k + 4 <= bytes) {
    uint32_t w;
    std::memcpy(&w, p + k, 4);
    d = __crc32cw(d, w);
  }
  a = __crc32cw(a, c);
  b = __crc32cw(b, d);
  return (uint64_t(a) << 32) | b;
#elif defined(__SSE4_2__)
  uint64_t a = ~uint64_t(0);
  uint64_t b = uint64_t(0x6A09E667u ^ count);
  uint64_t c = uint64_t(0xBB67AE85u ^ count);
  uint64_t d = uint64_t(0x3C6EF372u ^ count);
  size_t k = 0;
  for (; k + 64 <= bytes; k += 64) {
    uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
    std::memcpy(&v0, p + k + 0, 8);
    std::memcpy(&v1, p + k + 8, 8);
    std::memcpy(&v2, p + k + 16, 8);
    std::memcpy(&v3, p + k + 24, 8);
    a = _mm_crc32_u64(a, v0);
    b = _mm_crc32_u64(b, v1);
    c = _mm_crc32_u64(c, v2);
    d = _mm_crc32_u64(d, v3);
    std::memcpy(&v4, p + k + 32, 8);
    std::memcpy(&v5, p + k + 40, 8);
    std::memcpy(&v6, p + k + 48, 8);
    std::memcpy(&v7, p + k + 56, 8);
    a = _mm_crc32_u64(a, v4);
    b = _mm_crc32_u64(b, v5);
    c = _mm_crc32_u64(c, v6);
    d = _mm_crc32_u64(d, v7);
  }
  if (k + 32 <= bytes) {
    uint64_t v0, v1, v2, v3;
    std::memcpy(&v0, p + k + 0, 8);
    std::memcpy(&v1, p + k + 8, 8);
    std::memcpy(&v2, p + k + 16, 8);
    std::memcpy(&v3, p + k + 24, 8);
    a = _mm_crc32_u64(a, v0);
    b = _mm_crc32_u64(b, v1);
    c = _mm_crc32_u64(c, v2);
    d = _mm_crc32_u64(d, v3);
    k += 32;
  }
  if (k + 16 <= bytes) {
    uint64_t v0, v1;
    std::memcpy(&v0, p + k, 8);
    std::memcpy(&v1, p + k + 8, 8);
    a = _mm_crc32_u64(a, v0);
    b = _mm_crc32_u64(b, v1);
    k += 16;
  }
  if (k + 8 <= bytes) {
    uint64_t v0;
    std::memcpy(&v0, p + k, 8);
    c = _mm_crc32_u64(c, v0);
    k += 8;
  }
  if (k + 4 <= bytes) {
    uint32_t w;
    std::memcpy(&w, p + k, 4);
    d = _mm_crc32_u32(uint32_t(d), w);
  }
  const uint32_t hi = _mm_crc32_u32(uint32_t(a), uint32_t(c));
  const uint32_t lo = _mm_crc32_u32(uint32_t(b), uint32_t(d));
  return (uint64_t(hi) << 32) | lo;
#else
  return XXH3_64bits(p, bytes);
#endif
}

// 8-phase line-sampled CRC32C for proven-immutable Tile-0 display lists (count > 64):
// hashes head 16 words + tail 16 words + every 8th 64-byte line for `phase` (0..7).
inline uint64_t HashWordsPhaseCrc32c(const uint32_t* words, uint32_t count, uint32_t phase) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(words);
#if defined(__ARM_FEATURE_CRC32)
  uint32_t a = ~0u ^ phase;
  uint32_t b = 0x6A09E667u ^ count;
  uint32_t c = 0xBB67AE85u ^ count;
  uint32_t d = 0x3C6EF372u ^ count;
  auto mix64 = [&](const uint8_t* q) {
    uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
    std::memcpy(&v0, q + 0, 8);
    std::memcpy(&v1, q + 8, 8);
    std::memcpy(&v2, q + 16, 8);
    std::memcpy(&v3, q + 24, 8);
    a = __crc32cd(a, v0);
    b = __crc32cd(b, v1);
    c = __crc32cd(c, v2);
    d = __crc32cd(d, v3);
    std::memcpy(&v4, q + 32, 8);
    std::memcpy(&v5, q + 40, 8);
    std::memcpy(&v6, q + 48, 8);
    std::memcpy(&v7, q + 56, 8);
    a = __crc32cd(a, v4);
    b = __crc32cd(b, v5);
    c = __crc32cd(c, v6);
    d = __crc32cd(d, v7);
  };
  mix64(p);
  mix64(p + size_t(count - 16u) * 4u);
  const uint32_t mid_end = count - 16u;
  for (uint32_t w = 16u + phase * 16u; w + 16u <= mid_end; w += 128u) {
    mix64(p + size_t(w) * 4u);
  }
  a = __crc32cw(a, c);
  b = __crc32cw(b, d);
  return (uint64_t(a) << 32) | b;
#elif defined(__SSE4_2__)
  uint64_t a = uint64_t(~0u ^ phase);
  uint64_t b = uint64_t(0x6A09E667u ^ count);
  uint64_t c = uint64_t(0xBB67AE85u ^ count);
  uint64_t d = uint64_t(0x3C6EF372u ^ count);
  auto mix64 = [&](const uint8_t* q) {
    uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
    std::memcpy(&v0, q + 0, 8);
    std::memcpy(&v1, q + 8, 8);
    std::memcpy(&v2, q + 16, 8);
    std::memcpy(&v3, q + 24, 8);
    a = _mm_crc32_u64(a, v0);
    b = _mm_crc32_u64(b, v1);
    c = _mm_crc32_u64(c, v2);
    d = _mm_crc32_u64(d, v3);
    std::memcpy(&v4, q + 32, 8);
    std::memcpy(&v5, q + 40, 8);
    std::memcpy(&v6, q + 48, 8);
    std::memcpy(&v7, q + 56, 8);
    a = _mm_crc32_u64(a, v4);
    b = _mm_crc32_u64(b, v5);
    c = _mm_crc32_u64(c, v6);
    d = _mm_crc32_u64(d, v7);
  };
  mix64(p);
  mix64(p + size_t(count - 16u) * 4u);
  const uint32_t mid_end = count - 16u;
  for (uint32_t w = 16u + phase * 16u; w + 16u <= mid_end; w += 128u) {
    mix64(p + size_t(w) * 4u);
  }
  const uint32_t hi = _mm_crc32_u32(uint32_t(a), uint32_t(c));
  const uint32_t lo = _mm_crc32_u32(uint32_t(b), uint32_t(d));
  return (uint64_t(hi) << 32) | lo;
#else
  return HashWordsCrc32c(words, count);
#endif
}

constexpr uint32_t kConstantBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};

// Generic packets the verify model can step over: they write no compared
// register and do not change the bin mask or select (the model evaluates
// predicates as at the start of the run).
bool GenericKeepsRegisters(uint32_t packet) {
  if ((packet >> 30) != 3) return false;
  switch ((packet >> 8) & 0x7F) {
    case PM4_NOP:
    // Writes only COHER_STATUS_HOST (MakeCoherent), which is not compared.
    case PM4_WAIT_REG_MEM:
      return true;
    default:
      return false;
  }
}

// Parses the buffer into ops and checks; false if a packet is malformed or
// overruns the buffer (the decoder then reports it as usual).
template <typename List, typename Op>
bool CompileList(const uint32_t* words, uint32_t count, List& list) {
  list.ops.clear();
  list.checks.clear();
  list.draws = 0;
  auto check = [&](uint32_t offset) { list.checks.push_back({offset, words[offset]}); };
  auto op = [&](uint32_t kind, uint32_t offset, uint32_t first, uint32_t n, uint32_t payload,
                uint32_t packet) {
    list.ops.push_back(Op{kind, offset, first, n, payload, packet, UINT32_MAX});
  };
  uint32_t i = 0;
  while (i < count) {
    const uint32_t packet = Swap(words[i]);
    check(i);
    if (packet == 0) {
      ++i;
      continue;
    }
    switch (packet >> 30) {
      case 0: {
        const uint32_t n = ((packet >> 16) & 0x3FFF) + 1;
        if (uint64_t(i) + 1 + n > count) return false;
        const uint32_t first = packet & 0x7FFF;
        op((packet >> 15) & 1 ? 1u : 0u, i, first, n, i + 1, packet);
        i += 1 + n;
      } break;
      case 1:
        if (uint64_t(i) + 3 > count) return false;
        op(5, i, 0, 3, 0, packet);
        i += 3;
        break;
      case 2:
        ++i;
        break;
      case 3: {
        const uint32_t opcode = (packet >> 8) & 0x7F;
        const uint32_t n = ((packet >> 16) & 0x3FFF) + 1;
        if (uint64_t(i) + 1 + n > count) return false;
        const uint32_t size = 1 + n;
        const bool predicated = packet & 1;
        if (opcode == PM4_DRAW_INDX || opcode == PM4_DRAW_INDX_2) {
          op(4, i, opcode, n, i + 1, packet);
          ++list.draws;
        } else if (predicated && opcode != PM4_SET_CONSTANT && opcode != PM4_SET_CONSTANT2 &&
                   opcode != PM4_SET_SHADER_CONSTANTS && opcode != PM4_LOAD_ALU_CONSTANT) {
          // Register packets keep their predicate (checked at the run).
          op(5, i, 0, size, 0, packet);
        } else {
          switch (opcode) {
            case PM4_SET_CONSTANT: {
              const uint32_t offset_type = Swap(words[i + 1]);
              const uint32_t type = (offset_type >> 16) & 0xFF;
              check(i + 1);
              if (type < std::size(kConstantBase)) {
                op(0, i, kConstantBase[type] + (offset_type & 0x7FF), n - 1, i + 2, packet);
              } else {
                op(5, i, 0, size, 0, packet);
              }
            } break;
            case PM4_SET_CONSTANT2:
            case PM4_SET_SHADER_CONSTANTS:
              check(i + 1);
              op(0, i, Swap(words[i + 1]) & 0xFFFF, n - 1, i + 2, packet);
              break;
            case PM4_LOAD_ALU_CONSTANT: {
              // Constants from memory: address, offset and type, size.
              if (n < 3) return false;
              check(i + 1);
              check(i + 2);
              check(i + 3);
              const uint32_t offset_type = Swap(words[i + 2]);
              const uint32_t type = (offset_type >> 16) & 0xFF;
              if (type < std::size(kConstantBase)) {
                op(6, i, kConstantBase[type] + (offset_type & 0x7FF),
                   Swap(words[i + 3]) & 0xFFF, Swap(words[i + 1]) & 0x3FFFFFFF, packet);
              } else {
                op(5, i, 0, size, 0, packet);
              }
            } break;
            case PM4_IM_LOAD: {
              if (n < 2) return false;
              check(i + 1);
              check(i + 2);
              const uint32_t addr_type = Swap(words[i + 1]);
              const uint32_t type = addr_type & 3;
              if (type > 1) {
                op(5, i, 0, size, 0, packet);
              } else {
                op(2, i, type, Swap(words[i + 2]) & 0xFFFF, addr_type & ~uint32_t(3), packet);
              }
            } break;
            case PM4_IM_LOAD_IMMEDIATE: {
              if (n < 2) return false;
              check(i + 1);
              check(i + 2);
              const uint32_t type = Swap(words[i + 1]);
              const uint32_t dwords = Swap(words[i + 2]) & 0xFFFF;
              if (type > 1 || dwords > n - 2) {
                op(5, i, 0, size, 0, packet);
              } else {
                op(3, i, type, dwords, i + 3, packet);
              }
            } break;
            case PM4_NOP:
              // A three-word NOP may be a marker.
              if (n == 3) {
                check(i + 1);
                op(5, i, 0, size, 0, packet);
              }
              break;
            case PM4_INVALIDATE_STATE:
              break;
            case PM4_SET_BIN_MASK_LO:
            case PM4_SET_BIN_MASK_HI:
            case PM4_SET_BIN_SELECT_LO:
            case PM4_SET_BIN_SELECT_HI:
              op(7, i, opcode, 1, i + 1, packet);
              break;
            case PM4_SET_BIN_MASK:
              if (n != 2) return false;
              op(7, i, opcode, 2, i + 1, packet);
              break;
            default:
              op(5, i, 0, size, 0, packet);
              break;
          }
        }
        i += size;
      } break;
    }
  }
  return true;
}

}  // namespace

void CommandProcessor::ExecutePacketsFrom(const uint32_t* base, uint32_t count,
                                          uint32_t offset) {
  if (offset >= count) return;
  memory::RingBuffer reader(reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(base)),
                            count * sizeof(uint32_t));
  reader.set_write_offset(count * sizeof(uint32_t));
  reader.set_read_offset(offset * sizeof(uint32_t));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
      break;
    }
  } while (reader.read_count());
}

namespace {

// Writes the host plan never drops: they act on more than the register value,
// or are per-draw registers the draw packet writes itself.
bool PlanNeverElides(uint32_t index) {
  return (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) ||
         index == XE_GPU_REG_COHER_STATUS_HOST ||
         (index >= XE_GPU_REG_DC_LUT_RW_INDEX && index <= XE_GPU_REG_DC_LUT_30_COLOR) ||
         // CommandProcessor::IsPerDrawRegister's set.
         (index >= XE_GPU_REG_VGT_EVENT_INITIATOR && index <= XE_GPU_REG_VGT_DRAW_INITIATOR) ||
         (index >= XE_GPU_REG_COHER_SIZE_HOST && index <= XE_GPU_REG_COHER_STATUS_HOST) ||
         (index >= 0x01C0 && index <= 0x01FF) || (index >= 0x1800 && index <= 0x19FF) ||
         index >= 0x5000;
}

// The backends' register classes (float, fetch, bool and loop constants);
// a plan run never crosses one, so it takes one bulk path.
uint32_t RegisterClassEnd(uint32_t index) {
  static constexpr uint32_t kBoundaries[] = {0x4000, 0x4800, 0x48C0, 0x4900, 0x4928};
  for (uint32_t boundary : kBoundaries) {
    if (index < boundary) return boundary;
  }
  return UINT32_MAX;
}

template <typename Compiler>
void BuildPlan(Compiler& c, typename Compiler::List& list, const uint32_t* words) {
  using Op = typename Compiler::Op;
  using D3dListCompiler = Compiler;
  constexpr uint32_t kRegisters = RegisterFile::kRegisterCount;
  if (!c.plan_stamp) {
    c.plan_stamp.reset(new uint32_t[kRegisters]());
    c.plan_known.reset(new uint32_t[kRegisters]);
  }
  auto new_epoch = [&]() {
    if (++c.plan_epoch == 0) {
      std::memset(c.plan_stamp.get(), 0, kRegisters * sizeof(uint32_t));
      c.plan_epoch = 1;
    }
  };
  new_epoch();
  list.plan.clear();
  list.plan_values.clear();
  list.plan_draws.clear();
  list.plan_inline_shaders.clear();
  list.plan_aux_built = false;
  list.plan.reserve(list.ops.size());
  auto forget = [&](uint32_t first, uint32_t count) {
    for (uint32_t i = 0; i < count && first + i < kRegisters; ++i) c.plan_stamp[first + i] = 0;
  };
  uint32_t written = 0, elided = 0;
  // Values for [first, first + count): runs of the writes that change what
  // the list itself last wrote, split by register class.
  auto emit = [&](const Op& source, uint32_t first, const uint32_t* values, uint32_t count,
                  bool swapped) {
    uint32_t run_first = 0, run_count = 0, run_end = 0;
    auto flush = [&]() {
      if (!run_count) return;
      list.plan.push_back(Op{D3dListCompiler::kOpHost, source.offset, run_first, run_count,
                             uint32_t(list.plan_values.size() - run_count), source.packet,
                             UINT32_MAX});
      written += run_count;
      run_count = 0;
    };
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t index = first + i;
      const uint32_t value = swapped ? Swap(values[i]) : values[i];
      const bool never = PlanNeverElides(index);
      if (!never && c.plan_stamp[index] == c.plan_epoch && c.plan_known[index] == value) {
        flush();
        ++elided;
        continue;
      }
      if (never) {
        c.plan_stamp[index] = 0;
      } else {
        c.plan_stamp[index] = c.plan_epoch;
        c.plan_known[index] = value;
      }
      if (run_count && index >= run_end) flush();
      if (!run_count) {
        run_first = index;
        run_end = RegisterClassEnd(index);
      }
      list.plan_values.push_back(value);
      ++run_count;
    }
    flush();
  };
  for (const Op& op : list.ops) {
    switch (op.kind) {
      case D3dListCompiler::kOpRegs:
        if (D3dListCompiler::Predicated(op.packet) || uint64_t(op.first) + op.count > kRegisters) {
          list.plan.push_back(op);
          forget(op.first, op.count);
        } else {
          emit(op, op.first, words + op.payload, op.count, true);
        }
        if (op.first <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
            op.first + op.count > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
          new_epoch();
        }
        break;
      case D3dListCompiler::kOpRegsOne:
        if (!op.count) break;
        if (op.first >= kRegisters || PlanNeverElides(op.first)) {
          list.plan.push_back(op);
          forget(op.first, 1);
        } else {
          // Plain state: only the last value lands.
          emit(op, op.first, words + op.payload + op.count - 1, 1, true);
        }
        if (op.first == XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
          new_epoch();
        }
        break;
      case D3dListCompiler::kOpRegsMem:
        list.plan.push_back(op);
        forget(op.first, op.count);
        if (op.first <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
            op.first + op.count > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
          new_epoch();
        }
        break;
      case D3dListCompiler::kOpBin:
        list.plan.push_back(op);
        if (op.first == PM4_SET_BIN_SELECT_LO || op.first == PM4_SET_BIN_SELECT_HI) {
          new_epoch();
        }
        break;
      case D3dListCompiler::kOpPacket:
        list.plan.push_back(op);
        if (!GenericKeepsRegisters(op.packet)) new_epoch();
        break;
      default:
        list.plan.push_back(op);
        break;
    }
  }
  list.plan_written = written;
  list.plan_elided = elided;
  list.plan_valid = true;
  list.packed_valid = false;
  list.packed_attempted = false;
  list.packed_writes_window_offset = false;
  ++c.stats.plan_builds;
}

// Kept registers a later tile's replay writes with nothing but their value to it.
bool IsPlainKeptRegister(uint32_t reg) {
  return reg >= 0x2000 && reg < RegisterFile::kRegisterCount &&
         (reg < XE_GPU_REG_VGT_EVENT_INITIATOR || reg > XE_GPU_REG_VGT_DRAW_INITIATOR) &&
         (reg < XE_GPU_REG_SHADER_CONSTANT_000_X || reg > XE_GPU_REG_SHADER_CONSTANT_511_W);
}

// Whether all of [first, first + count) are scratch registers of `mask`.
bool InScratchMask(uint32_t first, uint32_t count, uint32_t mask) {
  if (first < XE_GPU_REG_SCRATCH_REG0 || uint64_t(first) + count > XE_GPU_REG_SCRATCH_REG7 + 1u) {
    return false;
  }
  const uint32_t run = ((UINT32_C(1) << count) - 1) << (first - XE_GPU_REG_SCRATCH_REG0);
  return (run & ~mask) == 0;
}

bool WritesScratchControl(uint32_t first, uint32_t count) {
  return first <= std::max<uint32_t>(XE_GPU_REG_SCRATCH_UMSK, XE_GPU_REG_SCRATCH_ADDR) &&
         uint64_t(first) + count >
             std::min<uint32_t>(XE_GPU_REG_SCRATCH_UMSK, XE_GPU_REG_SCRATCH_ADDR);
}

// List::skip3_fast from skip3_steps and the contents. Lists that write the window registers or a
// copy's RB_MODECONTROL in an unusual way keep the steps and their guards. `scratch_mask`: the scratch
// registers that are not written back.
template <typename Compiler>
void BuildSkip3Fast(typename Compiler::List& list, const uint32_t* words, uint32_t scratch_mask) {
  using List = typename Compiler::List;
  using Step = typename List::Skip3Step;
  using Guard = typename List::Skip3Guard;
  using Fast = typename List::Skip3Fast;
  using Builder = typename Compiler::TileStateBuilder;
  list.skip3_fast_hash = list.content_hash;
  list.skip3_fast_valid = false;
  list.skip3_fast_scratch_mask = 0;
  list.skip3_fast.clear();
  list.skip3_fast_values.clear();
  list.skip3_tile_states.clear();
  for (const Guard& guard : list.skip3_guards) {
    if (guard.kind == Guard::kMemWinYNonZero || guard.kind == Guard::kMemRbNotCopy) return;
    if (guard.kind == Guard::kWinYNonZero && !guard.predicated) return;
    if (guard.kind == Guard::kRbNotCopy && (Swap(words[guard.offset_or_addr]) & 0x7u) == 6u) return;
  }
  for (const Step& step : list.skip3_steps) {
    const uint32_t count = step.kind == Step::kRegsMem ? step.count_or_pkt : 1;
    if (step.kind != Step::kRegLive && step.kind != Step::kRegsMem) continue;
    if (WritesScratchControl(step.reg_or_first, count)) return;
    if (Builder::Window(step.reg_or_first, count) &&
        !(step.kind == Step::kRegLive && step.predicated)) {
      return;
    }
  }
  Builder builder;
  std::map<uint32_t, uint32_t> kept;  // since the last step
  auto put_kept = [&] {
    for (const auto& [reg, value] : kept) {
      Fast* const last = list.skip3_fast.empty() ? nullptr : &list.skip3_fast.back();
      if (last && last->reg < Fast::kTileState && last->reg + last->count == reg) {
        ++last->count;
      } else {
        list.skip3_fast.push_back({reg, 1});
      }
      list.skip3_fast_values.push_back(value);
    }
    kept.clear();
  };
  auto close = [&] {
    typename List::TileState state;
    if (builder.open() && builder.Close(state)) {
      list.skip3_fast.push_back({Fast::kTileState, uint32_t(list.skip3_tile_states.size())});
      list.skip3_tile_states.push_back(std::move(state));
    }
  };
  std::map<uint32_t, uint32_t> scratch;
  for (uint32_t i = 0; i < list.skip3_steps.size(); ++i) {
    const Step& step = list.skip3_steps[i];
    const uint32_t reg = step.reg_or_first;
    if (step.kind == Step::kBinMask) {
      builder.Mask(reg, Swap(words[step.word_or_addr]),
                   reg == PM4_SET_BIN_MASK ? Swap(words[step.word_or_addr + 1]) : 0, i);
      continue;
    }
    if (step.kind == Step::kRegLive && Builder::Window(reg, 1)) {
      builder.Predicated(reg, Swap(words[step.word_or_addr]), i);
      continue;
    }
    close();
    if (step.kind == Step::kRegLive && !step.predicated && IsPlainKeptRegister(reg)) {
      kept[reg] = Swap(words[step.word_or_addr]);
    } else if (step.kind == Step::kRegLive && InScratchMask(reg, 1, scratch_mask)) {
      scratch[reg] = Swap(words[step.word_or_addr]);
      list.skip3_fast_scratch_mask |= UINT32_C(1) << (reg - XE_GPU_REG_SCRATCH_REG0);
    } else {
      put_kept();
      list.skip3_fast.push_back({Fast::kStep, i});
    }
  }
  close();
  put_kept();
  kept = std::move(scratch);
  put_kept();
  list.skip3_fast_valid = true;
}

// Pre-decodes a validated display-list draw op (predicated or unpredicated) into a
// template DrawRecord so replay emits kRecordDraw directly without constructing a
// RingBuffer or re-swapping/parsing packet words. tiling_pass is filled at replay time.
template <typename Op, typename DrawRec>
bool DecodePlanDrawRecord(const Op& op, const uint32_t* words, DrawRec& out) {
  uint32_t pos = 0;
  uint32_t rem = op.count;
  const char* opcode_name = nullptr;
  if (op.first == PM4_DRAW_INDX) {
    if (!rem) return false;
    ++pos;  // viz_query_condition
    --rem;
    opcode_name = "PM4_DRAW_INDX";
  } else if (op.first == PM4_DRAW_INDX_2) {
    opcode_name = "PM4_DRAW_INDX_2";
  } else {
    return false;
  }
  if (!rem) return false;
  reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
  vgt_draw_initiator.value = Swap(words[op.payload + pos++]);
  --rem;
  DrawRec record{};
  record.packet = op.packet;
  record.initiator = vgt_draw_initiator.value;
  record.opcode_name = opcode_name;
  record.tiling_pass = 0;
  if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
    if (rem < 2) return false;
    const uint32_t dma_base = Swap(words[op.payload + pos++]);
    reg::VGT_DMA_SIZE vgt_dma_size;
    vgt_dma_size.value = Swap(words[op.payload + pos++]);
    const uint32_t index_size_bytes =
        vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16 ? sizeof(uint16_t)
                                                                    : sizeof(uint32_t);
    record.dma_base = dma_base;
    record.dma_size = vgt_dma_size.value;
    record.index_guest_base = dma_base & ~(index_size_bytes - 1);
    record.index_length = vgt_dma_size.num_words * index_size_bytes;
    record.index_count = vgt_draw_initiator.num_indices;
    record.set_flags(true, 3, vgt_draw_initiator.index_size, vgt_dma_size.swap_mode);
  } else if (vgt_draw_initiator.source_select == xenos::SourceSelect::kAutoIndex) {
    record.index_guest_base = 0;
    record.index_count = 0;
    record.index_length = 0;
    record.set_flags(false, 1, xenos::IndexFormat::kInt16, xenos::Endian::kNone);
  } else {
    return false;
  }
  out = record;
  return true;
}

}  // namespace

[[gnu::hot]] bool CommandProcessor::D3dListExecute(uint32_t ptr, uint32_t count) {
  D3dListCompiler& c = *d3d_lists_;  // made at the swap that set the mode
  using Op = D3dListCompiler::Op;
  ++c.stats.runs;
  if (count > D3dListCompiler::kMaxWords || !count) {
    ++c.stats.fallback[D3dListCompiler::kTooLarge];
    return false;
  }
  const uint64_t key = (uint64_t(ptr) << 32) | count;
  D3dListCompiler::List* existing = c.FindList(key);
  if (!existing && c.lists.size() >= D3dListCompiler::kMaxLists) {
    bool evicted_any = false;
    for (auto it = c.lists.begin(); it != c.lists.end();) {
      if (c.swaps - it->second.last_swap > 60u) {
        RetirePackedWords(std::move(it->second.packed_words));
        it = c.lists.erase(it);
        ++c.stats.evicted;
        evicted_any = true;
      } else {
        ++it;
      }
    }
    if (c.lists.size() >= D3dListCompiler::kMaxLists) {
      std::vector<uint32_t> ages;
      ages.reserve(c.lists.size());
      for (const auto& [k, l] : c.lists) {
        ages.push_back(l.last_swap);
      }
      const size_t evict_target = std::max<size_t>(1, c.lists.size() / 4);
      const size_t nth = std::min(evict_target - 1, ages.size() - 1);
      std::nth_element(ages.begin(), ages.begin() + nth, ages.end());
      const uint32_t cutoff = ages[nth];
      size_t evicted_now = 0;
      for (auto it = c.lists.begin(); it != c.lists.end() && evicted_now < evict_target;) {
        if (it->second.last_swap <= cutoff) {
          RetirePackedWords(std::move(it->second.packed_words));
          it = c.lists.erase(it);
          ++c.stats.evicted;
          ++evicted_now;
          evicted_any = true;
        } else {
          ++it;
        }
      }
    }
    if (evicted_any) {
      c.ClearFastCache();
      if (++c.table_epoch == 0) c.table_epoch = 1;
    }
  }
  D3dListCompiler::List& list = existing ? *existing : c.FindOrCreateList(key);
  list.last_swap = c.swaps;
  ++list.runs;
  const int32_t entry_skip_mode = SkipModeFast();
  c.PrefetchNext(list, entry_skip_mode >= 3, memory_->TranslatePhysical<const uint32_t*>(0));
  auto fallback = [&](uint32_t reason) {
    ++c.stats.fallback[reason];
    c.stats.fallback_draws[reason] += list.draws;
    return false;
  };
  if (int32_t(list.backoff_until - c.swaps) > 0) return fallback(D3dListCompiler::kBackoff);
  if (trace_ib_depth_ == 1 && list.depth1_rejected) {
    return fallback(D3dListCompiler::kUncompilable);
  }
  auto is_depth1_safe = [&](const D3dListCompiler::List& l, const uint32_t* w, uint32_t cnt) {
    for (const Op& sop : l.ops) {
      if (sop.kind == D3dListCompiler::kOpBin) {
        if (sop.first == PM4_SET_BIN_SELECT_LO || sop.first == PM4_SET_BIN_SELECT_HI) {
          return false;
        }
      } else if (sop.kind == D3dListCompiler::kOpPacket && (sop.packet >> 30) == 3) {
        const uint32_t opc = (sop.packet >> 8) & 0x7F;
        if (opc == PM4_XE_SWAP || opc == PM4_INDIRECT_BUFFER || opc == PM4_INDIRECT_BUFFER_PFD) {
          return false;
        }
        if (opc == PM4_NOP && sop.count == 4 && sop.offset + 1 < cnt) {
          const uint32_t magic = Swap(w[sop.offset + 1]);
          if (magic == system::d3d_draw::kMarkerMagic ||
              magic == system::d3d_draw::kReplaceMagic) {
            return false;
          }
        }
      }
    }
    return true;
  };
  const uint32_t* words = memory_->TranslatePhysical<const uint32_t*>(ptr);
  if (trace_ib_depth_ == 1 && list.compiled && !is_depth1_safe(list, words, count)) {
    list.depth1_rejected = true;
    list.compiled = false;
    list.watched = false;
    list.plan_valid = false;
    list.plan_aux_built = false;
    list.packed_valid = false;
    list.packed_attempted = false;
    list.skip3_pure_skippable = false;
    RetirePackedWords(std::move(list.packed_words));
    D3dListCompiler::FreeListVectors(list);
    return fallback(D3dListCompiler::kUncompilable);
  }

  // The scratch registers whose writes only change the register (PacketWriteRegister).
  auto quiet_scratch_mask = [&]() -> uint32_t {
    return coalesce_scratch_ ? ~decode_register_file_->values[XE_GPU_REG_SCRATCH_UMSK] & 0xFFu : 0;
  };
  using TileState = D3dListCompiler::List::TileState;
  // What `state` leaves behind under the current bin select, or null if it has to be replayed.
  auto eval_tile_state = [&](TileState& state) -> const TileState::Eval* {
    if (!state.known) return nullptr;
    TileState::Eval& eval = state.evals[TilingPassOfSelect() & 1];
    const uint8_t key = untile_select_all_ ? 3 : 1;
    if (eval.key == key && eval.select == bin_select_) [[likely]] return &eval;
    eval = TileState::Eval{};
    eval.key = key;
    eval.select = bin_select_;
    const uint64_t entry_mask = bin_mask_;
    for (const TileState::Write& write : state.writes) {
      bin_mask_ = write.bin_mask;
      if (PredicatedOut(1u, PM4_SET_CONSTANT)) continue;
      const uint8_t bit = uint8_t(1u << write.reg);
      if ((eval.written & bit) && eval.values[write.reg] != write.value) eval.mixed = true;
      eval.written |= bit;
      eval.values[write.reg] = write.value;
      if (write.reg == 0 && !((write.value >> 16) & 0x7FFF)) eval.window_y_zero = true;
    }
    bin_mask_ = entry_mask;
    return &eval;
  };
  // Whether replaying it would record nothing: the registers hold its values already.
  auto tile_state_holds = [&](const TileState::Eval& eval) {
    if (eval.mixed || !elide_unchanged_registers_) return false;
    const uint32_t* const values = decode_register_file_->values + TileState::kFirstReg;
    for (uint32_t i = 0; i < TileState::kRegs; ++i) {
      if (((eval.written >> i) & 1) &&
          (values[i] != eval.values[i] || RegShadowDirty(TileState::kFirstReg + i))) {
        return false;
      }
    }
    return true;
  };

  // O(1) later-tile fast path (skip_mode >= 3): a compiled list whose ops are all safe under
  // mode 3 needs only its header/control check words validated — zero full-buffer CRC32C hash
  // and zero skippable op loop. Only the compact non-skippable steps (kept registers >= 0x2000,
  // bin mask updates, rare non-skippable LOAD_ALU_CONSTANT, PM4_WAIT_REG_MEM/PM4_EVENT_WRITE)
  // and final VS/PS shader loads execute, reading live values directly from `words`.
  if (d3d_list_mode_ != d3d_draw::kSliceVerify && list.compiled && list.skip3_pure_skippable &&
      entry_skip_mode >= 3 && !decoder_capture_hook_ && !record_cost_enabled_ && !d3d_draw_open_ &&
      (decode_regs().values[XE_GPU_REG_RB_MODECONTROL] & 0x7u) != 6u) {
    ++c.stats.checked;
    bool skip3_same_swap_clean = false;
    const uint64_t skip3_cur_bucket_sum = SumPageBucketEpochs(list.page_bucket_range);
    {
      const D3dListCompiler::Check* ck = list.checks.data();
      const size_t n_ck = list.checks.size();
      uint32_t diff = 0;
      const bool same_swap_clean =
          list.last_clean_swap == c.swaps &&
          skip3_cur_bucket_sum == list.last_clean_bucket_sum &&
          list.dirty == 0 && list.changes == 0 && n_ck >= 2;
      skip3_same_swap_clean = same_swap_clean;
      if (same_swap_clean) [[likely]] {
        c.stats.check_words += 2 + list.skip3_guards.size();
        diff = (words[ck[0].offset] ^ ck[0].raw) |
               (words[ck[n_ck - 1].offset] ^ ck[n_ck - 1].raw);
      } else {
        c.stats.check_words += n_ck + list.skip3_guards.size();
        size_t i = 0;
        for (; i + 4 <= n_ck; i += 4) {
          if (i + 8 < n_ck) {
            __builtin_prefetch(words + ck[i + 8].offset);
          }
          diff |= (words[ck[i].offset] ^ ck[i].raw) |
                  (words[ck[i + 1].offset] ^ ck[i + 1].raw) |
                  (words[ck[i + 2].offset] ^ ck[i + 2].raw) |
                  (words[ck[i + 3].offset] ^ ck[i + 3].raw);
        }
        for (; i < n_ck; ++i) {
          diff |= words[ck[i].offset] ^ ck[i].raw;
        }
        if (diff == 0) {
          // Record skip3 full check-word clean for same-swap subsequent skip3 runs only;
          // do NOT claim CRC-clean so a later skip_mode == 0 run in the same swap still verifies payloads.
          list.last_clean_swap = c.swaps;
          list.last_clean_bucket_sum = skip3_cur_bucket_sum;
          list.last_clean_mem_epoch = mem_write_epoch_;
          list.last_clean_was_crc = false;
        }
      }
      if (diff != 0) [[unlikely]] {
        list.last_clean_swap = UINT32_MAX;
        list.last_clean_was_crc = false;
        list.compiled = false;
        list.skip3_pure_skippable = false;
        list.skip3_steps.clear();
        list.skip3_guards.clear();
        list.watched = false;
        list.plan_valid = false;
        list.plan_aux_built = false;
        list.skip3_last_vs_shader = nullptr;
        list.skip3_last_ps_shader = nullptr;
        list.skip3_shader_swap = UINT32_MAX;
        list.packed_valid = false;
        list.packed_attempted = false;
        list.packed_writes_window_offset = false;
        list.has_content_hash = false;
        if (++list.changes >= D3dListCompiler::kVolatileChanges) {
          list.backoff_until = c.swaps + D3dListCompiler::kBackoffSwaps;
        }
        return fallback(D3dListCompiler::kChanged);
      }
    }
    // The contents are those of content_hash: the steps with their values worked out.
    bool skip3_fast = false;
    if (record_split_ && skip3_same_swap_clean && list.last_clean_was_crc && list.stable_runs >= 4u) {
      if (list.skip3_fast_hash != list.content_hash) {
        BuildSkip3Fast<D3dListCompiler>(list, words, quiet_scratch_mask());
      }
      skip3_fast = list.skip3_fast_valid &&
                   !(list.skip3_fast_scratch_mask &
                     decode_register_file_->values[XE_GPU_REG_SCRATCH_UMSK]);
      for (TileState& state : list.skip3_tile_states) {
        if (!skip3_fast) break;
        const TileState::Eval* const eval = eval_tile_state(state);
        // As the guards: a window at the top may be the first tile's.
        if (!eval || eval->window_y_zero) skip3_fast = false;
      }
    }
    bool skip3_ok = true;
    uint32_t guard_fail_kind = 0;
    uint64_t sim_bin_mask = bin_mask_;
    const uint64_t sel = bin_select_;
    using Guard = D3dListCompiler::List::Skip3Guard;
    for (const Guard& g : list.skip3_guards) {
      if (skip3_fast) break;
      if (g.kind >= Guard::kBinMaskLo) {
        const uint64_t v = Swap(words[g.offset_or_addr]);
        if (g.kind == Guard::kBinMaskLo) {
          sim_bin_mask = (sim_bin_mask & 0xFFFFFFFF00000000ull) | v;
        } else if (g.kind == Guard::kBinMaskHi) {
          sim_bin_mask = (sim_bin_mask & 0xFFFFFFFFull) | (v << 32);
        } else {
          sim_bin_mask = (v << 32) | Swap(words[g.offset_or_addr + 1]);
        }
        continue;
      }
      // Under entry_skip_mode >= 3, TilingPassOfSelect() > 0, so PredicatedOut is !(sim_bin_mask & bin_select_).
      if (g.predicated && (sim_bin_mask & sel) == 0) {
        continue;
      }
      switch (g.kind) {
        case Guard::kWinYNonZero:
          if (((Swap(words[g.offset_or_addr]) >> 16) & 0x7FFFu) == 0) skip3_ok = false;
          break;
        case Guard::kRbNotCopy:
          if ((Swap(words[g.offset_or_addr]) & 0x7u) == 6u) skip3_ok = false;
          break;
        case Guard::kMemWinYNonZero: {
          const uint32_t* p = memory_->TranslatePhysical<const uint32_t*>(g.offset_or_addr);
          if (((Swap(*p) >> 16) & 0x7FFFu) == 0) skip3_ok = false;
        } break;
        case Guard::kMemRbNotCopy: {
          const uint32_t* p = memory_->TranslatePhysical<const uint32_t*>(g.offset_or_addr);
          if ((Swap(*p) & 0x7u) == 6u) skip3_ok = false;
        } break;
        default:
          break;
      }
      if (!skip3_ok) {
        guard_fail_kind = uint32_t(g.kind);
        break;
      }
    }
    if (!skip3_ok) {
      // Per-run fallback only: a guest fixup may set window_y == 0 or RB_MODECONTROL == kCopy on
      // one invocation while later-tile runs remain skip3-safe. Keep skip3_pure_skippable intact.
      ++c.stats.skip3_guard_fallbacks;
      if (guard_fail_kind < 4) ++c.stats.skip3_guard_hits[guard_fail_kind];
    } else {
      ++c.stats.replayed;
      ++c.stats.skip3_fast_runs;
      c.stats.ops += list.ops.size();
      c.stats.draws += list.draws;
      if (list.draws) {
        const int32_t pass = TilingPassOfSelect();
        const uint32_t tile = pass < 0 ? 0 : (pass == 0 ? 1 : 2);
        c.stats.tile_draws[tile] += list.draws;
        untile_skipped_draws_ += list.draws;
        c.stats.tile_untile_skipped[tile] += list.draws;
      }
      using Step = D3dListCompiler::List::Skip3Step;
      uint32_t* const skip3_shadow = record_split_ ? decode_register_file_->values : nullptr;
      auto write_kept_reg = [&](uint32_t reg, uint32_t val) {
        uint32_t& slot = skip3_shadow[reg];
        const bool shadow_dirty = RegShadowDirty(reg);
        if (!elide_unchanged_registers_ || shadow_dirty || slot != val) {
          slot = val;
          if (shadow_dirty) ClearRegShadowDirty(reg);
          last_constant_run_batch_ = nullptr;
          RecordWords& dst_w = record_batch_->words;
          uint32_t* dst = dst_w.Alloc(3);
          dst[0] = kRecordOne;
          dst[1] = reg;
          dst[2] = val;
          if (dst_w.size() >= 65536) {
            PublishRecordBatch();
          }
        }
      };
      // False: a bad packet ends the buffer.
      auto run_step = [&](const Step& step) -> bool {
        switch (step.kind) {
          case Step::kRegLive: {
            if (step.predicated && PredicatedOut(1u, step.opcode)) break;
            const uint32_t val = Swap(words[step.word_or_addr]);
            const uint32_t reg = step.reg_or_first;
            if (skip3_shadow && IsPlainKeptRegister(reg)) [[likely]] {
              write_kept_reg(reg, val);
            } else if (reg >= 0x2000 && reg != XE_GPU_REG_VGT_EVENT_INITIATOR) {
              PacketWriteRegistersHost(reg, &val, 1);
            } else {
              PacketWriteRegister(reg, val);
            }
          } break;
          case Step::kBinMask: {
            const uint64_t value = Swap(words[step.word_or_addr]);
            if (step.reg_or_first == PM4_SET_BIN_MASK_LO) {
              bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | value;
            } else if (step.reg_or_first == PM4_SET_BIN_MASK_HI) {
              bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (value << 32);
            } else {  // PM4_SET_BIN_MASK
              bin_mask_ = (value << 32) | Swap(words[step.word_or_addr + 1]);
            }
          } break;
          case Step::kRegsMem: {
            if (step.predicated && PredicatedOut(1u, step.opcode)) break;
            const uint32_t* src = memory_->TranslatePhysical<const uint32_t*>(step.word_or_addr);
            PacketWriteRegistersFromMem(step.reg_or_first, src, step.count_or_pkt);
          } break;
          case Step::kEventWrite:
            if (!SkipsDeadFlushRegisters()) {
              PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR,
                                  Swap(words[step.word_or_addr]) & 0x3Fu);
            }
            break;
          case Step::kWaitRegMem: {
            if (!ExecuteWaitRegMemInline(words + step.word_or_addr + 1)) {
              ++c.stats.generic_ops;
              ++c.generic[D3dListCompiler::GenericKey(step.count_or_pkt)];
              memory::RingBuffer reader(
                  reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(words + step.word_or_addr)),
                  6 * sizeof(uint32_t));
              reader.set_write_offset(6 * sizeof(uint32_t));
              if (!ExecutePacket(&reader)) {
                REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute skip3 wait packet.");
                return false;
              }
            }
          } break;
          case Step::kPacket: {
            ++c.stats.generic_ops;
            ++c.generic[D3dListCompiler::GenericKey(step.count_or_pkt)];
            const uint32_t size = 2 + ((step.count_or_pkt >> 16) & 0x3FFF);
            memory::RingBuffer reader(
                reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(words + step.word_or_addr)),
                size * sizeof(uint32_t));
            reader.set_write_offset(size * sizeof(uint32_t));
            if (!ExecutePacket(&reader)) {
              REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute skip3 packet.");
              return false;
            }
          } break;
        }
        return true;
      };
      if (skip3_fast) {
        using Fast = D3dListCompiler::List::Skip3Fast;
        const uint32_t* values = list.skip3_fast_values.data();
        for (const Fast& fast : list.skip3_fast) {
          if (fast.reg == Fast::kTileState) {
            TileState& state = list.skip3_tile_states[fast.count];
            if (tile_state_holds(*eval_tile_state(state))) [[likely]] {
              bin_mask_ = state.bin_mask;
              continue;
            }
            for (uint32_t i = state.op_begin; i < state.op_end; ++i) {
              if (!run_step(list.skip3_steps[i])) return true;
            }
          } else if (fast.reg == Fast::kStep) {
            if (!run_step(list.skip3_steps[fast.count])) return true;
          } else if (fast.reg <= XE_GPU_REG_SCRATCH_REG7) {
            // As PacketWriteRegister: recorded at the next flush.
            std::copy_n(values, fast.count, skip3_shadow + fast.reg);
            values += fast.count;
          } else {
            uint32_t diff = 0;
            for (uint32_t i = 0; i < fast.count; ++i) diff |= skip3_shadow[fast.reg + i] ^ values[i];
            if (diff || !elide_unchanged_registers_ || RangeShadowDirty(fast.reg, fast.count)) {
              for (uint32_t i = 0; i < fast.count; ++i) write_kept_reg(fast.reg + i, values[i]);
            }
            values += fast.count;
          }
        }
        decode_pending_scratch_ |= list.skip3_fast_scratch_mask;
      } else {
        for (const Step& step : list.skip3_steps) {
          if (!run_step(step)) return true;
        }
      }
    auto apply_skip3_shader = [&](uint32_t op_idx) {
      const Op& sop = list.ops[op_idx];
      const auto shader_type = xenos::ShaderType(sop.first);
      if (sop.kind == D3dListCompiler::kOpShaderGuest) {
        if (!record_split_ || SupportsDecoderShaderIdentity()) {
          const bool is_ps = shader_type == xenos::ShaderType::kPixel;
          d3d_skipped_load_[is_ps] = {
              true, shader_type, sop.payload,
              memory_->TranslatePhysical<uint32_t*>(sop.payload), sop.count, false};
          ++d3d_skipped_load_seq_[is_ps];
          d3d_skipped_loads_pending_ = true;
        } else {
          LoadGuestShader(shader_type, sop.payload, sop.count);
        }
      } else {
        const uint32_t* ucode = words + sop.payload;
        if (!record_split_ || SupportsDecoderShaderIdentity()) {
          const bool is_ps = shader_type == xenos::ShaderType::kPixel;
          Shader* identified = nullptr;
          if (record_split_ && SupportsDecoderShaderIdentity() && skip3_same_swap_clean) {
            if (list.skip3_shader_swap != c.swaps ||
                list.skip3_shader_bucket_sum != skip3_cur_bucket_sum) {
              list.skip3_last_vs_shader = nullptr;
              list.skip3_last_ps_shader = nullptr;
              list.skip3_shader_swap = c.swaps;
              list.skip3_shader_mem_epoch = mem_write_epoch_;
              list.skip3_shader_bucket_sum = skip3_cur_bucket_sum;
            }
            Shader*& slot = is_ps ? list.skip3_last_ps_shader : list.skip3_last_vs_shader;
            if (!slot) {
              slot = IdentifyShaderOnDecoder(shader_type, 0u, ucode, sop.count);
            }
            identified = slot;
          }
          d3d_skipped_load_[is_ps] = {true, shader_type, 0u, ucode, sop.count, true, identified};
          ++d3d_skipped_load_seq_[is_ps];
          d3d_skipped_loads_pending_ = true;
        } else {
          LoadInlineShader(shader_type, uint32_t(uintptr_t(ucode)), ucode, sop.count);
          d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
        }
      }
    };
    const uint32_t vs_idx = list.skip3_last_vs_op;
    const uint32_t ps_idx = list.skip3_last_ps_op;
    if (vs_idx != UINT32_MAX && ps_idx != UINT32_MAX) {
      if (vs_idx < ps_idx) {
        apply_skip3_shader(vs_idx);
        apply_skip3_shader(ps_idx);
      } else {
        apply_skip3_shader(ps_idx);
        apply_skip3_shader(vs_idx);
      }
    } else if (vs_idx != UINT32_MAX) {
      apply_skip3_shader(vs_idx);
    } else if (ps_idx != UINT32_MAX) {
      apply_skip3_shader(ps_idx);
    }
    return true;
    }
  }

  // Validation:
  // - CRC32C content hash (d3d_list_crc_watch_, default): hashes all dwords in [words, words+count)
  //   with two-way interleaved ARM64 __crc32cd (XXH3_64bits elsewhere), zero page faults, safe with
  //   gpu_record_thread. Matching hash proves both structure and payloads are unchanged -> host plan!
  // - Legacy page watch (d3d_list_watch_): page write-watch (opt-in via gpu_d3d_list_watch = 1).
  // - Check-words only (watch = 0 or volatile-dirty list): compares header/control words only.
  const bool crc_watchable =
      d3d_list_crc_watch_ && int32_t(list.watch_off_until - c.swaps) <= 0;
  const bool watchable =
      d3d_list_watch_ && int32_t(list.watch_off_until - c.swaps) <= 0;
  auto snapshot_and_arm = [&]() {
    D3dPageWatch& watch = *d3d_page_watch_;
    const uint32_t physical = ptr & 0x1FFFFFFFu;
    list.page_first = physical >> D3dPageWatch::kPageShift;
    list.page_count =
        ((physical + count * 4 - 1) >> D3dPageWatch::kPageShift) - list.page_first + 1;
    list.page_gens.resize(list.page_count);
    for (uint32_t i = 0; i < list.page_count; ++i) {
      list.page_gens[i] = watch.Gen(list.page_first + i);
    }
    watch.Arm(list.page_first, list.page_count);
  };
  bool clean = false;
  list.hash_clean = false;
  if (list.compiled) {
    if (crc_watchable && list.has_content_hash) {
      const uint64_t cur_bucket_sum = SumPageBucketEpochs(list.page_bucket_range);
      const bool buckets_clean = (cur_bucket_sum == list.last_clean_bucket_sum);
      bool fast_clean = false;
      // Same-swap O(1) 2-word shortcut:
      // - Always allowed on later-tile replays (entry_skip_mode >= 3).
      // - On skip_mode == 0 (D1), allowed only when gpu_d3d_list_same_swap_fast is enabled AND
      //   the list is proven static/immutable (dirty==0, changes==0, stable_runs>=16), CRC-clean
      //   in this swap, and none of its page buckets received a GPU write.
      const bool allow_fast_clean =
          (entry_skip_mode >= 3) ||
          (d3d_list_same_swap_fast_ && list.stable_runs >= 4u);
      if (allow_fast_clean && list.last_clean_swap == c.swaps && list.last_clean_was_crc &&
          buckets_clean && list.dirty == 0 && list.changes == 0 &&
          list.checks.size() >= 2) {
        const auto& ck0 = list.checks.front();
        const auto& ckn = list.checks.back();
        if (words[ck0.offset] == ck0.raw && words[ckn.offset] == ckn.raw) [[likely]] {
          fast_clean = true;
        }
      }
      if (fast_clean) {
        clean = true;
        list.hash_clean = true;
      } else if (d3d_list_mode_ != d3d_draw::kSliceVerify && d3d_list_trust_interval_ > 1 &&
                 list.stable_runs >= 8u && list.dirty == 0 && list.changes == 0 &&
                 buckets_clean && list.last_clean_swap != c.swaps && list.checks.size() >= 2 &&
                 (((c.swaps + uint32_t((key >> 36) ^ (key & 0xFFFFu))) %
                   uint32_t(d3d_list_trust_interval_)) != 0u) &&
                 ([&]() {
                   const auto& ck0 = list.checks.front();
                   const auto& ck_mid = list.checks[list.checks.size() >> 1];
                   const auto& ckn = list.checks.back();
                   return words[ck0.offset] == ck0.raw && words[ck_mid.offset] == ck_mid.raw &&
                          words[ckn.offset] == ckn.raw &&
                          words[count >> 1] == list.mid_payload_word;
                 })()) [[likely]] {
        clean = true;
        list.hash_clean = true;
        list.last_clean_swap = c.swaps;
        list.last_clean_was_crc = true;
        list.last_clean_bucket_sum = cur_bucket_sum;
        list.last_clean_mem_epoch = mem_write_epoch_;
      } else if (list.has_phase_hashes && list.dirty == 0 && list.changes == 0 && count > 64 &&
                 list.last_clean_swap != c.swaps && buckets_clean) {
        const uint32_t phase = c.swaps & 7u;
        if (HashWordsPhaseCrc32c(words, count, phase) == list.phase_hashes[phase]) [[likely]] {
          clean = true;
          list.hash_clean = true;
          list.last_clean_swap = c.swaps;
          list.last_clean_was_crc = true;
          list.last_clean_bucket_sum = cur_bucket_sum;
          list.last_clean_mem_epoch = mem_write_epoch_;
        } else {
          list.stable_runs = 0;
          list.has_phase_hashes = false;
          list.last_clean_swap = UINT32_MAX;
          list.last_clean_was_crc = false;
          ++c.stats.dirty;
          list.plan_valid = false;
          list.plan_aux_built = false;
          list.skip3_last_vs_shader = nullptr;
          list.skip3_last_ps_shader = nullptr;
          list.skip3_shader_swap = UINT32_MAX;
          list.packed_valid = false;
          list.packed_attempted = false;
          const uint64_t full_hash = HashWordsCrc32c(words, count);
          if (++list.dirty >= D3dListCompiler::kVolatileDirty) {
            list.watch_off_until = c.swaps + D3dListCompiler::kWatchOffSwaps;
            list.has_content_hash = false;
            ++c.stats.watch_off;
          } else {
            list.content_hash = full_hash;
          }
        }
      } else {
        const uint64_t hash = HashWordsCrc32c(words, count);
        if (hash == list.content_hash) {
          clean = true;
          list.hash_clean = true;
          list.mid_payload_word = words[count >> 1];
          const bool once_per_swap = (list.last_clean_swap != c.swaps || !list.last_clean_was_crc);
          list.last_clean_swap = c.swaps;
          list.last_clean_was_crc = true;
          list.last_clean_bucket_sum = cur_bucket_sum;
          list.last_clean_mem_epoch = mem_write_epoch_;
          if (once_per_swap && list.dirty == 0 && list.changes == 0) {
            if (++list.stable_runs >= 4u && count > 64 && !list.has_phase_hashes) {
              for (uint32_t ph = 0; ph < 8u; ++ph) {
                list.phase_hashes[ph] = HashWordsPhaseCrc32c(words, count, ph);
              }
              list.has_phase_hashes = true;
            }
          } else if (!once_per_swap && (list.dirty != 0 || list.changes != 0)) {
            list.stable_runs = 0;
            list.has_phase_hashes = false;
          }
        } else {
          list.stable_runs = 0;
          list.has_phase_hashes = false;
          list.last_clean_swap = UINT32_MAX;
          list.last_clean_was_crc = false;
          ++c.stats.dirty;
          list.plan_valid = false;
          list.plan_aux_built = false;
          list.skip3_last_vs_shader = nullptr;
          list.skip3_last_ps_shader = nullptr;
          list.skip3_shader_swap = UINT32_MAX;
          list.packed_valid = false;
          list.packed_attempted = false;
          if (++list.dirty >= D3dListCompiler::kVolatileDirty) {
            // Payload patched repeatedly: stop full-buffer hashing and use check words only.
            list.watch_off_until = c.swaps + D3dListCompiler::kWatchOffSwaps;
            list.has_content_hash = false;
            ++c.stats.watch_off;
          } else {
            // Record the new content hash; if it stabilizes on the next run, plan rebuilds then.
            list.content_hash = hash;
          }
        }
      }
    } else if (list.watched && d3d_list_watch_) {
      clean = true;
      for (uint32_t i = 0; i < list.page_count; ++i) {
        if (d3d_page_watch_->Gen(list.page_first + i) != list.page_gens[i]) {
          clean = false;
          break;
        }
      }
      if (!clean) {
        ++c.stats.dirty;
        if (++list.dirty >= D3dListCompiler::kVolatileDirty) {
          // Written about every run: the watch costs a fault each time.
          list.watch_off_until = c.swaps + D3dListCompiler::kWatchOffSwaps;
          ++c.stats.watch_off;
        }
      }
      if (clean && d3d_list_mode_ == d3d_draw::kSliceVerify) {
        // The watch must agree with the words.
        for (const D3dListCompiler::Check& check : list.checks) {
          if (words[check.offset] != check.raw) {
            ++c.stats.watch_misses;
            clean = false;
            if (c.logs < 64) {
              ++c.logs;
              REXGPU_INFO("DL-2.1 list watch miss: list {:08X}+{} word {} changed unseen", ptr,
                          count, check.offset);
            }
            break;
          }
        }
      }
    }
    if (clean) {
      ++c.stats.clean;
    } else {
      list.watched = false;
      list.plan_valid = false;
      list.plan_aux_built = false;
      list.skip3_last_vs_shader = nullptr;
      list.skip3_last_ps_shader = nullptr;
      list.skip3_shader_swap = UINT32_MAX;
      list.packed_valid = false;
      list.packed_attempted = false;
      list.packed_writes_window_offset = false;
      const bool rewatch = watchable && int32_t(list.watch_off_until - c.swaps) <= 0;
      if (rewatch) snapshot_and_arm();
      ++c.stats.checked;
      c.stats.check_words += list.checks.size();
      for (const D3dListCompiler::Check& check : list.checks) {
        if (words[check.offset] != check.raw) {
          // Another write changed the structure: decode, recompile next run.
          list.compiled = false;
          list.skip3_pure_skippable = false;
          list.skip3_steps.clear();
          list.skip3_guards.clear();
          list.has_content_hash = false;
          if (++list.changes >= D3dListCompiler::kVolatileChanges) {
            list.backoff_until = c.swaps + D3dListCompiler::kBackoffSwaps;
          }
          return fallback(D3dListCompiler::kChanged);
        }
      }
      list.watched = rewatch;
      if (d3d_list_crc_watch_ && !list.has_content_hash &&
          int32_t(list.watch_off_until - c.swaps) <= 0) {
        list.content_hash = HashWordsCrc32c(words, count);
        list.mid_payload_word = words[count >> 1];
        list.has_content_hash = true;
        list.last_clean_swap = c.swaps;
        list.last_clean_was_crc = true;
        list.last_clean_bucket_sum = SumPageBucketEpochs(list.page_bucket_range);
        list.last_clean_mem_epoch = mem_write_epoch_;
      }
    }
  } else {
    if (list.runs < 2) return fallback(D3dListCompiler::kFirstRun);
    if (list.uncompilable) return fallback(D3dListCompiler::kUncompilable);
    list.watched = false;
    list.plan_valid = false;
    list.plan_aux_built = false;
    list.packed_valid = false;
    list.packed_attempted = false;
    list.packed_writes_window_offset = false;
    list.has_content_hash = false;
    list.skip3_pure_skippable = false;
    list.skip3_steps.clear();
    list.skip3_guards.clear();
    list.skip3_last_vs_op = UINT32_MAX;
    list.skip3_last_ps_op = UINT32_MAX;
    list.skip3_last_vs_shader = nullptr;
    list.skip3_last_ps_shader = nullptr;
    list.skip3_shader_swap = UINT32_MAX;
    if (watchable) snapshot_and_arm();
    ++c.stats.compiles;
    if (!CompileList<D3dListCompiler::List, Op>(words, count, list)) {
      list.uncompilable = true;
      RetirePackedWords(std::move(list.packed_words));
      D3dListCompiler::FreeListVectors(list);
      return fallback(D3dListCompiler::kUncompilable);
    }
    if (trace_ib_depth_ == 1 && !is_depth1_safe(list, words, count)) {
      list.depth1_rejected = true;
      RetirePackedWords(std::move(list.packed_words));
      D3dListCompiler::FreeListVectors(list);
      return fallback(D3dListCompiler::kUncompilable);
    }
    list.compiled = true;
    list.stable_runs = 0;
    list.has_phase_hashes = false;
    list.last_clean_was_crc = false;
    list.page_bucket_range = ComputePageBucketRange(ptr, count);
    list.last_clean_bucket_sum = SumPageBucketEpochs(list.page_bucket_range);
    list.watched = watchable;
    MarkCompiledListPages(ptr, count);
    bool pure_skip3 = true;
    uint32_t skip3_abort_reason = 5;
    Op skip3_abort_op{};
    uint32_t last_vs_op = UINT32_MAX;
    uint32_t last_ps_op = UINT32_MAX;
    constexpr size_t kMaxSkip3Steps = 512;
    using Step = D3dListCompiler::List::Skip3Step;
    using Guard = D3dListCompiler::List::Skip3Guard;
    std::vector<Step> steps;
    std::vector<Guard> skip3_guards;
    size_t dedup_floor = 0;
    auto record_kept_reg = [&](uint32_t reg, uint32_t word_offset, bool pred,
                               uint8_t opcode) -> bool {
      if (reg >= RegisterFile::kRegisterCount) {
        skip3_abort_reason = 0;
        return false;
      }
      if (reg == XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
        skip3_guards.push_back({Guard::kWinYNonZero, uint8_t(pred ? 1u : 0u), word_offset});
      } else if (reg == XE_GPU_REG_RB_MODECONTROL) {
        skip3_guards.push_back({Guard::kRbNotCopy, uint8_t(pred ? 1u : 0u), word_offset});
      }
      const bool side_effect = (reg < 0x2000 || reg == XE_GPU_REG_VGT_EVENT_INITIATOR);
      if (!pred && !side_effect) {
        for (size_t k = dedup_floor; k < steps.size(); ++k) {
          if (steps[k].kind == Step::kRegLive && !steps[k].predicated &&
              steps[k].reg_or_first == reg) {
            steps[k].word_or_addr = word_offset;
            return true;
          }
        }
      }
      if (steps.size() >= kMaxSkip3Steps) {
        skip3_abort_reason = 2;
        return false;
      }
      Step st{};
      st.kind = Step::kRegLive;
      st.predicated = pred ? 1u : 0u;
      st.opcode = opcode;
      st.reg_or_first = reg;
      st.word_or_addr = word_offset;
      steps.push_back(st);
      if (pred || side_effect) dedup_floor = steps.size();
      return true;
    };
    for (uint32_t idx = 0; idx < list.ops.size(); ++idx) {
      const Op& sop = list.ops[idx];
      switch (sop.kind) {
        case D3dListCompiler::kOpRegs:
          if (sop.count && !D3dCensusSkippableRange(sop.first, sop.count, 3)) {
            const bool pred = D3dListCompiler::Predicated(sop.packet);
            const uint8_t opc = uint8_t((sop.packet >> 8) & 0x7F);
            for (uint32_t i = 0; i < sop.count; ++i) {
              const uint32_t reg = sop.first + i;
              if (D3dCensusSkippableRange(reg, 1, 3)) continue;
              if (!record_kept_reg(reg, sop.payload + i, pred, opc)) {
                pure_skip3 = false;
                break;
              }
            }
          }
          break;
        case D3dListCompiler::kOpRegsMem:
          if (sop.count && !D3dCensusSkippableRange(sop.first, sop.count, 3)) {
            if (steps.size() >= kMaxSkip3Steps) {
              skip3_abort_reason = 2;
              pure_skip3 = false;
            } else if (sop.first < 0x2000 ||
                       uint64_t(sop.first) + sop.count > RegisterFile::kRegisterCount) {
              skip3_abort_reason = 0;
              pure_skip3 = false;
            } else {
              const uint8_t pred_mem = D3dListCompiler::Predicated(sop.packet) ? 1u : 0u;
              if (sop.first <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                  sop.first + sop.count > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
                skip3_guards.push_back(
                    {Guard::kMemWinYNonZero, pred_mem,
                     sop.payload + (XE_GPU_REG_PA_SC_WINDOW_OFFSET - sop.first) * 4u});
              }
              if (sop.first <= XE_GPU_REG_RB_MODECONTROL &&
                  sop.first + sop.count > XE_GPU_REG_RB_MODECONTROL) {
                skip3_guards.push_back(
                    {Guard::kMemRbNotCopy, pred_mem,
                     sop.payload + (XE_GPU_REG_RB_MODECONTROL - sop.first) * 4u});
              }
              Step st{};
              st.kind = Step::kRegsMem;
              st.predicated = pred_mem;
              st.opcode = uint8_t((sop.packet >> 8) & 0x7F);
              st.reg_or_first = sop.first;
              st.word_or_addr = sop.payload;
              st.count_or_pkt = sop.count;
              steps.push_back(st);
              dedup_floor = steps.size();
            }
          }
          break;
        case D3dListCompiler::kOpRegsOne:
          if (sop.count && !D3dCensusSkippableRange(sop.first, 1, 3)) {
            const bool pred = D3dListCompiler::Predicated(sop.packet);
            const uint8_t opc = uint8_t((sop.packet >> 8) & 0x7F);
            const bool all_writes = (sop.first < 0x2000 ||
                                     sop.first == XE_GPU_REG_VGT_EVENT_INITIATOR ||
                                     sop.first == XE_GPU_REG_PA_SC_WINDOW_OFFSET ||
                                     sop.first == XE_GPU_REG_RB_MODECONTROL);
            if (all_writes) {
              for (uint32_t i = 0; i < sop.count; ++i) {
                if (!record_kept_reg(sop.first, sop.payload + i, pred, opc)) {
                  pure_skip3 = false;
                  break;
                }
              }
            } else if (!record_kept_reg(sop.first, sop.payload + sop.count - 1, pred, opc)) {
              pure_skip3 = false;
            }
          }
          break;
        case D3dListCompiler::kOpBin:
          if (sop.first == PM4_SET_BIN_MASK_LO || sop.first == PM4_SET_BIN_MASK_HI ||
              sop.first == PM4_SET_BIN_MASK) {
            if (steps.size() >= kMaxSkip3Steps) {
              skip3_abort_reason = 2;
              pure_skip3 = false;
            } else {
              const Guard::Kind gk = sop.first == PM4_SET_BIN_MASK_LO
                                         ? Guard::kBinMaskLo
                                         : (sop.first == PM4_SET_BIN_MASK_HI ? Guard::kBinMaskHi
                                                                             : Guard::kBinMaskFull);
              skip3_guards.push_back({gk, 0, sop.payload});
              Step st{};
              st.kind = Step::kBinMask;
              st.reg_or_first = sop.first;
              st.word_or_addr = sop.payload;
              steps.push_back(st);
              dedup_floor = steps.size();
            }
          } else {
            // PM4_SET_BIN_SELECT_LO/HI can change SkipModeFast().
            skip3_abort_reason = 3;
            pure_skip3 = false;
          }
          break;
        case D3dListCompiler::kOpDraw:
          break;
        case D3dListCompiler::kOpShaderGuest:
        case D3dListCompiler::kOpShaderInline:
          if (sop.first == uint32_t(xenos::ShaderType::kVertex)) {
            last_vs_op = idx;
          } else if (sop.first == uint32_t(xenos::ShaderType::kPixel)) {
            last_ps_op = idx;
          } else {
            skip3_abort_reason = 5;
            pure_skip3 = false;
          }
          break;
        case D3dListCompiler::kOpPacket: {
          if ((sop.packet >> 30) != 3) {
            skip3_abort_reason = 4;
            pure_skip3 = false;
            break;
          }
          const uint32_t opc = (sop.packet >> 8) & 0x7F;
          const uint32_t pkt_cnt = ((sop.packet >> 16) & 0x3FFF) + 1;
          const bool pkt_pred = (sop.packet & 1) != 0;
          if (opc == PM4_NOP) {
            if (sop.count == 4 && sop.offset + 1 < count) {
              const uint32_t magic = Swap(words[sop.offset + 1]);
              if (magic == system::d3d_draw::kMarkerMagic ||
                  magic == system::d3d_draw::kReplaceMagic) {
                skip3_abort_reason = 4;
                pure_skip3 = false;
              }
            }
          } else if (opc == PM4_EVENT_WRITE && !pkt_pred && pkt_cnt == 1) {
            if (steps.size() >= kMaxSkip3Steps) {
              skip3_abort_reason = 2;
              pure_skip3 = false;
            } else {
              Step st{};
              st.kind = Step::kEventWrite;
              st.word_or_addr = sop.offset + 1;
              steps.push_back(st);
              dedup_floor = steps.size();
            }
          } else if (opc == PM4_WAIT_REG_MEM && !pkt_pred && pkt_cnt == 5) {
            if (steps.size() >= kMaxSkip3Steps) {
              skip3_abort_reason = 2;
              pure_skip3 = false;
            } else {
              Step st{};
              st.kind = Step::kWaitRegMem;
              st.word_or_addr = sop.offset;
              st.count_or_pkt = sop.packet;
              steps.push_back(st);
              dedup_floor = steps.size();
            }
          } else if (opc == PM4_WAIT_REG_MEM || opc == PM4_EVENT_WRITE) {
            if (steps.size() >= kMaxSkip3Steps) {
              skip3_abort_reason = 2;
              pure_skip3 = false;
            } else {
              Step st{};
              st.kind = Step::kPacket;
              st.word_or_addr = sop.offset;
              st.count_or_pkt = sop.packet;
              steps.push_back(st);
              dedup_floor = steps.size();
            }
          } else {
            skip3_abort_reason = 4;
            pure_skip3 = false;
          }
        } break;
        default:
          skip3_abort_reason = 5;
          pure_skip3 = false;
          break;
      }
      if (!pure_skip3) {
        skip3_abort_op = sop;
        break;
      }
    }
    list.skip3_pure_skippable = pure_skip3;
    if (pure_skip3) {
      // Prune bin-mask simulation entries that have no subsequent predicated guard.
      size_t last_pred_guard = 0;
      bool any_pred_guard = false;
      for (size_t i = 0; i < skip3_guards.size(); ++i) {
        if (skip3_guards[i].kind < Guard::kBinMaskLo && skip3_guards[i].predicated) {
          any_pred_guard = true;
          last_pred_guard = i;
        }
      }
      if (!any_pred_guard) {
        std::erase_if(skip3_guards, [](const Guard& g) { return g.kind >= Guard::kBinMaskLo; });
      } else {
        std::vector<Guard> compacted;
        compacted.reserve(skip3_guards.size());
        for (size_t i = 0; i < skip3_guards.size(); ++i) {
          if (skip3_guards[i].kind >= Guard::kBinMaskLo && i > last_pred_guard) continue;
          compacted.push_back(skip3_guards[i]);
        }
        skip3_guards = std::move(compacted);
      }
      list.skip3_steps = std::move(steps);
      list.skip3_guards = std::move(skip3_guards);
      list.skip3_last_vs_op = last_vs_op;
      list.skip3_last_ps_op = last_ps_op;
      list.skip3_last_vs_shader = nullptr;
      list.skip3_last_ps_shader = nullptr;
    } else {
      ++c.stats.skip3_aborts[skip3_abort_reason];
      if (c.skip3_abort_logs < 8) {
        ++c.skip3_abort_logs;
        REXGPU_INFO(
            "DL-2.1 skip3 abort #{}: list {:08X}+{} reason {} op(kind={}, first={:04X}, count={}, "
            "pkt={:08X})",
            c.skip3_abort_logs, ptr, count, skip3_abort_reason, skip3_abort_op.kind,
            skip3_abort_op.first, skip3_abort_op.count, skip3_abort_op.packet);
      }
      list.skip3_steps.clear();
      list.skip3_guards.clear();
      list.skip3_last_vs_op = UINT32_MAX;
      list.skip3_last_ps_op = UINT32_MAX;
    }
    if (crc_watchable) {
      list.content_hash = HashWordsCrc32c(words, count);
      list.mid_payload_word = words[count >> 1];
      list.has_content_hash = true;
      list.hash_clean = true;
      list.last_clean_swap = c.swaps;
      list.last_clean_was_crc = true;
      list.last_clean_bucket_sum = SumPageBucketEpochs(list.page_bucket_range);
      list.last_clean_mem_epoch = mem_write_epoch_;
    }
  }
  // The host plan holds pre-swapped values as validated (by CRC32C content hash or page watch).
  // Compatible with both record_split_ (via PacketWriteRegistersHost) and single-threaded mode.
  const bool use_plan = d3d_list_host_regs_ && (list.hash_clean || list.watched);
  if (use_plan && !list.plan_valid) BuildPlan(c, list, words);
  const std::vector<Op>& ops = use_plan ? list.plan : list.ops;
  const uint32_t* plan_values = list.plan_values.data();

  if (d3d_list_mode_ == d3d_draw::kSliceVerify) {
    // Model the run; the decoder then runs it and D3dListVerify* compare.
    if (d3d_list_verify_depth_ != ~0u) return false;  // nested: one at a time
    D3dListCompiler::Model& m = c.model;
    if (!m.values) {
      m.values.reset(new uint32_t[RegisterFile::kRegisterCount]);
      m.stamp.reset(new uint32_t[RegisterFile::kRegisterCount]());
    }
    if (++m.epoch == 0) {
      std::memset(m.stamp.get(), 0, RegisterFile::kRegisterCount * sizeof(uint32_t));
      m.epoch = 1;
    }
    m.touched.clear();
    m.draws.clear();
    m.loads.clear();
    m.seen_loads.clear();
    m.modelled_draws = 0;
    m.seen_draws = 0;
    m.mismatches = 0;
    m.opaque = false;
    m.key = key;
    if (use_plan) {
      ++c.stats.plan_runs;
      c.stats.plan_registers += list.plan_written;
      c.stats.plan_elided += list.plan_elided;
    }
    // The model evaluates predicates with the bin state the run would have:
    // the list's own bin packets change the decoder's for the walk, which
    // is restored after it.
    const uint64_t saved_mask = bin_mask_, saved_select = bin_select_;
    for (const Op& op : ops) {
      if (m.opaque) break;
      switch (op.kind) {
        case D3dListCompiler::kOpRegs:
          if (D3dListCompiler::Predicated(op.packet) &&
              PredicatedOut(op.packet, (op.packet >> 8) & 0x7F)) {
            break;
          }
          for (uint32_t i = 0; i < op.count; ++i) {
            c.ModelWrite(op.first + i, Swap(words[op.payload + i]));
          }
          break;
        case D3dListCompiler::kOpHost:
          for (uint32_t i = 0; i < op.count; ++i) {
            c.ModelWrite(op.first + i, plan_values[op.payload + i]);
          }
          break;
        case D3dListCompiler::kOpRegsMem: {
          if (D3dListCompiler::Predicated(op.packet) &&
              PredicatedOut(op.packet, (op.packet >> 8) & 0x7F)) {
            break;
          }
          const uint32_t* values = memory_->TranslatePhysical<const uint32_t*>(op.payload);
          for (uint32_t i = 0; i < op.count; ++i) c.ModelWrite(op.first + i, Swap(values[i]));
        } break;
        case D3dListCompiler::kOpRegsOne:
          for (uint32_t i = 0; i < op.count; ++i) {
            c.ModelWrite(op.first, Swap(words[op.payload + i]));
          }
          break;
        case D3dListCompiler::kOpShaderGuest:
          m.loads.push_back({op.first, op.payload, op.count});
          break;
        case D3dListCompiler::kOpShaderInline:
          m.loads.push_back({op.first, 0, op.count});
          break;
        case D3dListCompiler::kOpDraw: {
          auto& checkpoint = m.draws.emplace_back();
          checkpoint.reserve(m.touched.size());
          for (uint32_t index : m.touched) checkpoint.emplace_back(index, m.values[index]);
          ++m.modelled_draws;
        } break;
        case D3dListCompiler::kOpBin: {
          const uint64_t value = Swap(words[op.payload]);
          switch (op.first) {
            case PM4_SET_BIN_MASK_LO:
              bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | value;
              break;
            case PM4_SET_BIN_MASK_HI:
              bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (value << 32);
              break;
            case PM4_SET_BIN_SELECT_LO:
              bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | value;
              break;
            case PM4_SET_BIN_SELECT_HI:
              bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (value << 32);
              break;
            default:  // PM4_SET_BIN_MASK: high word, low word
              bin_mask_ = (value << 32) | Swap(words[op.payload + 1]);
              break;
          }
        } break;
        case D3dListCompiler::kOpPacket:
          if (!GenericKeepsRegisters(op.packet)) {
            m.opaque = true;
            ++c.generic[D3dListCompiler::GenericKey(op.packet)];
          }
          break;
      }
    }
    bin_mask_ = saved_mask;
    bin_select_ = saved_select;
    d3d_list_verify_depth_ = trace_ib_depth_;
    return false;
  }

  // Replay.
  ++c.stats.replayed;
  c.stats.ops += ops.size();
  c.stats.draws += list.draws;
  if (use_plan) {
    ++c.stats.plan_runs;
    c.stats.plan_registers += list.plan_written;
    c.stats.plan_elided += list.plan_elided;
    if (record_split_ && !list.plan_aux_built) {
      list.plan_draws.clear();
      list.plan_inline_shaders.clear();
      for (Op& pop : list.plan) {
        pop.aux = UINT32_MAX;
        if (pop.kind == D3dListCompiler::kOpDraw) {
          DrawRecord rec{};
          if (DecodePlanDrawRecord(pop, words, rec)) {
            pop.aux = uint32_t(list.plan_draws.size());
            list.plan_draws.push_back(rec);
          }
        } else if (pop.kind == D3dListCompiler::kOpShaderInline) {
          const uint32_t* ucode = words + pop.payload;
          Shader* shader = IdentifyShaderOnDecoder(xenos::ShaderType(pop.first),
                                                   uint32_t(uintptr_t(ucode)), ucode, pop.count);
          if (shader) {
            pop.aux = uint32_t(list.plan_inline_shaders.size());
            list.plan_inline_shaders.push_back(shader);
          }
        }
      }
      list.plan_aux_built = true;
    }
  }
  int32_t skip_mode = entry_skip_mode;
  const bool use_fast_regs =
      record_split_ && elide_unchanged_registers_ && !decoder_capture_hook_ && !record_cost_enabled_;
  const bool use_fast_draw =
      use_plan && record_split_ && d3d_list_fused_draw_ &&
      !decoder_capture_hook_ && !record_cost_enabled_ && !d3d_draw_open_ &&
      !d3d_census_decoder::Active();
  const bool use_fast_inline_shader =
      use_plan && record_split_ && !decoder_capture_hook_ && !record_cost_enabled_;

  auto replay_plan_op = [&](const Op& op) -> bool {
    switch (op.kind) {
      case D3dListCompiler::kOpHost:
        if (skip_mode && D3dCensusSkippableRange(op.first, op.count, skip_mode)) {
          break;
        }
        PacketWriteRegistersHost(op.first, plan_values + op.payload, op.count);
        if (op.first <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
            op.first + op.count > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
          skip_mode = SkipModeFast();
        }
        break;
      case D3dListCompiler::kOpRegs:
        if (D3dListCompiler::Predicated(op.packet) &&
            PredicatedOut(op.packet, (op.packet >> 8) & 0x7F)) {
          break;
        }
        if (skip_mode && D3dCensusSkippableRange(op.first, op.count, skip_mode)) {
          break;
        }
        if (use_fast_regs) {
          PacketWriteRegistersFromMemFast(op.first, words + op.payload, op.count);
        } else {
          PacketWriteRegistersFromMem(op.first, words + op.payload, op.count);
        }
        if (op.first <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
            op.first + op.count > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
          skip_mode = SkipModeFast();
        }
        break;
      case D3dListCompiler::kOpRegsMem:
        if (D3dListCompiler::Predicated(op.packet) &&
            PredicatedOut(op.packet, (op.packet >> 8) & 0x7F)) {
          break;
        }
        if (skip_mode && D3dCensusSkippableRange(op.first, op.count, skip_mode)) {
          break;
        }
        if (use_fast_regs) {
          PacketWriteRegistersFromMemFast(
              op.first, memory_->TranslatePhysical<const uint32_t*>(op.payload), op.count);
        } else {
          PacketWriteRegistersFromMem(op.first, memory_->TranslatePhysical<const uint32_t*>(op.payload),
                                      op.count);
        }
        if (op.first <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
            op.first + op.count > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
          skip_mode = SkipModeFast();
        }
        break;
      case D3dListCompiler::kOpRegsOne:
        if (skip_mode && D3dCensusSkippableRange(op.first, 1, skip_mode)) {
          break;
        }
        for (uint32_t i = 0; i < op.count; ++i) {
          PacketWriteRegister(op.first, Swap(words[op.payload + i]));
        }
        if (op.first == XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
          skip_mode = SkipModeFast();
        }
        break;
      case D3dListCompiler::kOpShaderGuest:
        if (skip_mode && (!record_split_ || SupportsDecoderShaderIdentity())) {
          const auto shader_type = xenos::ShaderType(op.first);
          const bool is_ps = shader_type == xenos::ShaderType::kPixel;
          d3d_skipped_load_[is_ps] = {
              true, shader_type, op.payload,
              memory_->TranslatePhysical<uint32_t*>(op.payload), op.count};
          ++d3d_skipped_load_seq_[is_ps];
          d3d_skipped_loads_pending_ = true;
        } else {
          LoadGuestShader(xenos::ShaderType(op.first), op.payload, op.count);
        }
        break;
      case D3dListCompiler::kOpShaderInline: {
        if (use_fast_inline_shader && op.aux != UINT32_MAX) {
          d3d_skipped_load_[op.first == uint32_t(xenos::ShaderType::kPixel)].valid = false;
          RecordIdentifiedShaderPointer(xenos::ShaderType(op.first),
                                        list.plan_inline_shaders[op.aux]);
          d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
          ++c.stats.plan_cached_inline_shaders;
        } else {
          const uint32_t* ucode = words + op.payload;
          LoadInlineShader(xenos::ShaderType(op.first), uint32_t(uintptr_t(ucode)), ucode,
                           op.count);
          d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
        }
      } break;
      case D3dListCompiler::kOpDraw: {
        // DL-2.2 statistics: replayed draws by tiling pass (-1 untiled, 0
        // the first tile, 1 and up a later one), those the bin predicate
        // culled, and those the backend dropped for the untile pass.
        const int32_t pass = TilingPassOfSelect();
        const uint32_t tile = pass < 0 ? 0 : (pass == 0 ? 1 : 2);
        ++c.stats.tile_draws[tile];
        if ((op.packet & 1) && PredicatedOut(op.packet, op.first)) {
          ++c.stats.tile_culled[tile];
          break;
        }
        if (skip_mode && (decode_regs().values[XE_GPU_REG_RB_MODECONTROL] & 0x7u) != 6u) {
          ++untile_skipped_draws_;
          ++c.stats.tile_untile_skipped[tile];
          break;
        }
        if (use_fast_draw && op.aux != UINT32_MAX) {
          PERF_counter_inc(kGpuDecodedDraws);
          if (d3d_skipped_loads_pending_) {
            FlushSkippedShaderLoads();
          }
          DrawRecord record = list.plan_draws[op.aux];
          record.tiling_pass = pass;
          uint32_t* const shadow = decode_register_file_->values;
          shadow[XE_GPU_REG_VGT_DRAW_INITIATOR] = record.initiator;
          if (record.is_indexed()) {
            shadow[XE_GPU_REG_VGT_DMA_BASE] = record.dma_base;
            shadow[XE_GPU_REG_VGT_DMA_SIZE] = record.dma_size;
          }
          RecordDraw(record);
          ++c.stats.plan_fast_draws;
          break;
        }
        const uint64_t untile_before = untile_skipped_draws_;
        memory::RingBuffer reader(
            reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(words + op.payload)),
            op.count * sizeof(uint32_t));
        reader.set_write_offset(op.count * sizeof(uint32_t));
        if (op.first == PM4_DRAW_INDX) {
          ExecutePacketType3_DRAW_INDX(&reader, op.packet, op.count);
        } else {
          ExecutePacketType3_DRAW_INDX_2(&reader, op.packet, op.count);
        }
        c.stats.tile_untile_skipped[tile] += untile_skipped_draws_ - untile_before;
      } break;
      case D3dListCompiler::kOpBin: {
        const uint64_t value = Swap(words[op.payload]);
        switch (op.first) {
          case PM4_SET_BIN_MASK_LO:
            bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | value;
            break;
          case PM4_SET_BIN_MASK_HI:
            bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (value << 32);
            break;
          case PM4_SET_BIN_SELECT_LO:
            bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | value;
            skip_mode = SkipModeFast();
            break;
          case PM4_SET_BIN_SELECT_HI:
            bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (value << 32);
            skip_mode = SkipModeFast();
            break;
          default:  // PM4_SET_BIN_MASK: high word, low word
            bin_mask_ = (value << 32) | Swap(words[op.payload + 1]);
            break;
        }
      } break;
      case D3dListCompiler::kOpPacket: {
        ++c.stats.generic_ops;
        ++c.generic[D3dListCompiler::GenericKey(op.packet)];
        const uint32_t size =
            (op.packet >> 30) == 1 ? 3 : 2 + ((op.packet >> 16) & 0x3FFF);
        memory::RingBuffer reader(
            reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(words + op.offset)),
            size * sizeof(uint32_t));
        reader.set_write_offset(size * sizeof(uint32_t));
        if (!ExecutePacket(&reader)) {
          // As the decoder: a bad packet ends the buffer.
          REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
          return false;
        }
        if (d3d_draw_open_) {
          // A marker opened a DL-1.2 window: decode the rest.
          ++c.stats.bailed;
          ExecutePacketsFrom(words, count, op.offset + size);
          return false;
        }
        skip_mode = SkipModeFast();
      } break;
    }
    return true;
  };

  if (use_plan && record_split_ && skip_mode == 0 && d3d_list_pack_ &&
      d3d_list_fused_draw_ && !decoder_capture_hook_ &&
      !record_cost_enabled_ && !d3d_draw_open_ &&
      !d3d_census_decoder::Active()) {
    static_assert(std::is_trivially_copyable_v<DrawRecord>);
    if (!list.packed_attempted) {
      list.packed_attempted = true;
      list.packed_valid = false;
      list.packed_writes_window_offset = false;
      RetirePackedWords(std::move(list.packed_words));
      list.packed_words.clear();
      list.packed_chunks.clear();
      list.packed_guest_shaders.clear();
      list.packed_draw_word_offsets.clear();
      list.packed_end_regs.clear();
      list.packed_dirty_words.clear();
      list.packed_tile_states.clear();
      list.packed_scratch_mask = 0;
      const int32_t build_tiling_pass = TilingPassOfSelect();
      D3dListCompiler::TileStateBuilder tile_states;
      // Scratch registers that are not written back are markers of D3D's: a chunk leaves their
      // last values pending, as PacketWriteRegister would.
      uint32_t fold_scratch = quiet_scratch_mask();
      for (const Op& op : ops) {
        const uint32_t written = op.kind == D3dListCompiler::kOpRegsOne ? 1 : op.count;
        if ((op.kind == D3dListCompiler::kOpHost || op.kind == D3dListCompiler::kOpRegs ||
             op.kind == D3dListCompiler::kOpRegsOne || op.kind == D3dListCompiler::kOpRegsMem) &&
            WritesScratchControl(op.first, written)) {
          fold_scratch = 0;
        }
      }
      constexpr uint32_t kRegisters = RegisterFile::kRegisterCount;
      std::array<uint64_t, kShadowDirtyWords> chunk_dirty_bits{};
      uint16_t chunk_dirty_touched[kShadowDirtyWords];
      uint32_t chunk_dirty_touched_n = 0;
      auto mark_chunk_dirty_range = [&](uint32_t start_reg, uint32_t cnt) {
        if (!cnt || start_reg >= kShadowDirtyEnd) return;
        const uint32_t last_reg = start_reg + cnt - 1u;
        if (last_reg < kShadowDirtyBase) return;
        const uint32_t s = (start_reg < kShadowDirtyBase ? kShadowDirtyBase : start_reg) - kShadowDirtyBase;
        const uint32_t l = (last_reg >= kShadowDirtyEnd ? (kShadowDirtyEnd - 1u) : last_reg) - kShadowDirtyBase;
        const uint32_t w0 = s >> 6;
        const uint32_t w1 = l >> 6;
        const uint64_t m0 = ~uint64_t(0) << (s & 63u);
        const uint64_t m1 = ~uint64_t(0) >> (63u - (l & 63u));
        auto add_word = [&](uint32_t w, uint64_t m) {
          if (!chunk_dirty_bits[w]) {
            chunk_dirty_touched[chunk_dirty_touched_n++] = uint16_t(w);
          }
          chunk_dirty_bits[w] |= m;
        };
        if (w0 == w1) {
          add_word(w0, m0 & m1);
          return;
        }
        add_word(w0, m0);
        for (uint32_t w = w0 + 1u; w < w1; ++w) {
          add_word(w, ~uint64_t(0));
        }
        add_word(w1, m1);
      };
      auto is_decoder_read_reg = [](uint32_t reg_idx) -> bool {
        return reg_idx < 0x2000u ||
               reg_idx == XE_GPU_REG_RB_SURFACE_INFO ||
               reg_idx == XE_GPU_REG_PA_SC_WINDOW_OFFSET ||
               reg_idx == XE_GPU_REG_RB_MODECONTROL ||
               reg_idx == XE_GPU_REG_PA_SC_VIZ_QUERY ||
               reg_idx == XE_GPU_REG_RB_SAMPLE_COUNT_ADDR ||
               (reg_idx >= XE_GPU_REG_VGT_EVENT_INITIATOR &&
                reg_idx <= XE_GPU_REG_VGT_DRAW_INITIATOR) ||
               reg_idx >= 0x5000u;
      };
      if (!c.plan_stamp) {
        c.plan_stamp.reset(new uint32_t[kRegisters]());
        c.plan_known.reset(new uint32_t[kRegisters]);
      }
      auto advance_epoch = [&]() {
        if (++c.plan_epoch == 0) {
          std::memset(c.plan_stamp.get(), 0, kRegisters * sizeof(uint32_t));
          c.plan_epoch = 1;
        }
      };
      advance_epoch();
      std::vector<uint32_t> touched_regs;
      touched_regs.reserve(64);
      auto touch_end_reg = [&](uint32_t reg_idx, uint32_t reg_val) {
        if (reg_idx >= kRegisters) return;
        if (c.plan_stamp[reg_idx] != c.plan_epoch) {
          c.plan_stamp[reg_idx] = c.plan_epoch;
          touched_regs.push_back(reg_idx);
        }
        c.plan_known[reg_idx] = reg_val;
      };
      using Chunk = D3dListCompiler::List::PackedChunk;
      bool chunk_open = false;
      bool pack_aborted = false;
      bool writes_window_offset = false;
      uint32_t pack_abort_reason = 5;
      Op pack_abort_op{};
      Chunk cur_chunk{};
      uint32_t words_chunk_count = 0;
      size_t last_words_chunk_idx = SIZE_MAX;
      auto flush_deferred_shadow = [&]() {
        if (touched_regs.empty() || last_words_chunk_idx == SIZE_MAX) {
          touched_regs.clear();
          advance_epoch();
          return;
        }
        Chunk& target = list.packed_chunks[last_words_chunk_idx];
        target.end_reg_begin = uint32_t(list.packed_end_regs.size());
        for (uint32_t reg_idx : touched_regs) {
          list.packed_end_regs.push_back({reg_idx, c.plan_known[reg_idx]});
        }
        target.end_reg_end = uint32_t(list.packed_end_regs.size());
        last_words_chunk_idx = SIZE_MAX;
        touched_regs.clear();
        advance_epoch();
      };
      auto flush_words_chunk = [&]() {
        if (chunk_open) {
          cur_chunk.word_count = uint32_t(list.packed_words.size()) - cur_chunk.word_offset;
          if (cur_chunk.word_count || cur_chunk.scratch_mask) {
            cur_chunk.tiling_offset_end = uint32_t(list.packed_draw_word_offsets.size());
            cur_chunk.dirty_word_begin = uint32_t(list.packed_dirty_words.size());
            for (uint32_t ti = 0; ti < chunk_dirty_touched_n; ++ti) {
              const uint16_t w = chunk_dirty_touched[ti];
              list.packed_dirty_words.push_back({w, chunk_dirty_bits[w]});
              chunk_dirty_bits[w] = 0;
            }
            chunk_dirty_touched_n = 0;
            cur_chunk.dirty_word_end = uint32_t(list.packed_dirty_words.size());
            last_words_chunk_idx = list.packed_chunks.size();
            list.packed_chunks.push_back(cur_chunk);
            ++words_chunk_count;
          } else {
            for (uint32_t ti = 0; ti < chunk_dirty_touched_n; ++ti) {
              chunk_dirty_bits[chunk_dirty_touched[ti]] = 0;
            }
            chunk_dirty_touched_n = 0;
          }
          chunk_open = false;
        }
        // Self-containment rule: ALWAYS flush touched_regs onto the closing Chunk::kWords
        // so any later Chunk::kWords fallback sees up-to-date shadow registers.
        flush_deferred_shadow();
      };
      auto ensure_words_chunk = [&](uint32_t op_idx) {
        if (!chunk_open) {
          cur_chunk = Chunk{};
          cur_chunk.kind = Chunk::kWords;
          cur_chunk.word_offset = uint32_t(list.packed_words.size());
          cur_chunk.tiling_offset_begin = uint32_t(list.packed_draw_word_offsets.size());
          cur_chunk.plan_op_begin = op_idx;
          cur_chunk.plan_op_end = op_idx + 1u;
          cur_chunk.guest_shader_begin = uint32_t(list.packed_guest_shaders.size());
          cur_chunk.guest_shader_end = cur_chunk.guest_shader_begin;
          chunk_open = true;
        }
      };
      auto touches_window_offset = [](uint32_t first, uint32_t cnt) -> bool {
        return cnt && first <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
               uint64_t(first) + cnt > XE_GPU_REG_PA_SC_WINDOW_OFFSET;
      };
      uint32_t total_draws = 0;
      auto close_tile_state = [&]() {
        TileState state;
        if (!tile_states.open() || !tile_states.Close(state)) return;
        flush_words_chunk();
        Chunk tc{};
        tc.kind = Chunk::kTileState;
        tc.plan_op_index = uint32_t(list.packed_tile_states.size());
        list.packed_chunks.push_back(tc);
        list.packed_tile_states.push_back(std::move(state));
      };
      auto fold_scratch_write = [&](uint32_t op_idx, uint32_t reg, uint32_t value) {
        ensure_words_chunk(op_idx);
        cur_chunk.plan_op_end = op_idx + 1u;
        cur_chunk.scratch_mask |= uint8_t(1u << (reg - XE_GPU_REG_SCRATCH_REG0));
        list.packed_scratch_mask |= cur_chunk.scratch_mask;
        touch_end_reg(reg, value);
      };
      for (uint32_t op_idx = 0; op_idx < ops.size() && !pack_aborted; ++op_idx) {
        const Op& op = ops[op_idx];
        if (op.kind == D3dListCompiler::kOpBin &&
            (op.first == PM4_SET_BIN_MASK_LO || op.first == PM4_SET_BIN_MASK_HI ||
             op.first == PM4_SET_BIN_MASK)) {
          tile_states.Mask(op.first, Swap(words[op.payload]),
                           op.first == PM4_SET_BIN_MASK ? Swap(words[op.payload + 1]) : 0, op_idx);
          continue;
        }
        if (op.kind == D3dListCompiler::kOpRegs && op.count &&
            D3dListCompiler::Predicated(op.packet) && op.first >= TileState::kFirstReg &&
            uint64_t(op.first) + op.count <= TileState::kFirstReg + TileState::kRegs) {
          writes_window_offset |= touches_window_offset(op.first, op.count);
          for (uint32_t i = 0; i < op.count; ++i) {
            tile_states.Predicated(op.first + i, Swap(words[op.payload + i]), op_idx);
          }
          continue;
        }
        close_tile_state();
        if (op.kind == D3dListCompiler::kOpHost || op.kind == D3dListCompiler::kOpRegs ||
            op.kind == D3dListCompiler::kOpRegsOne || op.kind == D3dListCompiler::kOpRegsMem) {
          if (D3dListCompiler::TileStateBuilder::Window(op.first, op.count)) tile_states.Forget();
        }
        switch (op.kind) {
          case D3dListCompiler::kOpHost: {
            if (!op.count) {
              if (chunk_open) cur_chunk.plan_op_end = op_idx + 1u;
              break;
            }
            if (SkipsDeadFlushRegisters() &&
                ((op.first == XE_GPU_REG_VGT_EVENT_INITIATOR && op.count == 1) ||
                 (op.first >= 0x5000 && uint64_t(op.first) + op.count <= 0x5003))) {
              if (chunk_open) cur_chunk.plan_op_end = op_idx + 1u;
              break;
            }
            if (touches_window_offset(op.first, op.count)) {
              writes_window_offset = true;
            }
            const bool pure_float_const =
                op.first >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                uint64_t(op.first) + op.count <= XE_GPU_REG_SHADER_CONSTANT_511_W + 1u;
            const uint32_t* vals = plan_values + op.payload;
            if (pure_float_const && d3d_list_pack_floats_) {
              // D2: pack float constants directly into kWords as [kRecordRun, reg, count, values...]
              // and mark their exact 1-bit-per-register dirty bits so uncompiled float writers never
              // elide against stale decode_register_file_->values and recover elision once overwritten.
              ensure_words_chunk(op_idx);
              cur_chunk.plan_op_end = op_idx + 1u;
              mark_chunk_dirty_range(op.first, op.count);
              list.packed_words.push_back(kRecordRun);
              list.packed_words.push_back(op.first);
              list.packed_words.push_back(op.count);
              list.packed_words.insert(list.packed_words.end(), vals, vals + op.count);
              if (list.packed_words.size() - cur_chunk.word_offset >= 32768) {
                flush_words_chunk();
              }
              break;
            }
            // Side-effect registers (< 0x2000), extended registers, and (when pack_floats is off)
            // float constants go through host chunks to preserve side effects / elision.
            const bool use_host_chunk =
                op.first < 0x2000 || uint64_t(op.first) + op.count > kRegisters ||
                (op.first <= XE_GPU_REG_SHADER_CONSTANT_511_W &&
                 uint64_t(op.first) + op.count > XE_GPU_REG_SHADER_CONSTANT_000_X);
            if (InScratchMask(op.first, op.count, fold_scratch)) {
              for (uint32_t i = 0; i < op.count; ++i) {
                fold_scratch_write(op_idx, op.first + i, vals[i]);
              }
              break;
            }
            if (use_host_chunk) {
              flush_words_chunk();
              Chunk fc{};
              fc.kind = pure_float_const ? Chunk::kFloatConst : Chunk::kHostRegs;
              fc.guest_addr = op.first;
              fc.dword_count = op.count;
              fc.word_offset = op.payload;
              list.packed_chunks.push_back(fc);
              break;
            }
            ensure_words_chunk(op_idx);
            cur_chunk.plan_op_end = op_idx + 1u;
            for (uint32_t i = 0; i < op.count; ++i) {
              const uint32_t reg_idx = op.first + i;
              if (!d3d_list_lazy_shadow_ || is_decoder_read_reg(reg_idx)) {
                touch_end_reg(reg_idx, vals[i]);
              } else {
                mark_chunk_dirty_range(reg_idx, 1u);
              }
            }
            if (op.count == 1) {
              list.packed_words.push_back(kRecordOne);
              list.packed_words.push_back(op.first);
              list.packed_words.push_back(vals[0]);
            } else {
              list.packed_words.push_back(kRecordRun);
              list.packed_words.push_back(op.first);
              list.packed_words.push_back(op.count);
              list.packed_words.insert(list.packed_words.end(), vals, vals + op.count);
            }
            if (list.packed_words.size() - cur_chunk.word_offset >= 32768) {
              flush_words_chunk();
            }
          } break;
          case D3dListCompiler::kOpRegs: {
            if (!op.count) {
              if (chunk_open) cur_chunk.plan_op_end = op_idx + 1u;
              break;
            }
            if (touches_window_offset(op.first, op.count)) {
              writes_window_offset = true;
            }
            const bool pure_float_const =
                op.first >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                uint64_t(op.first) + op.count <= XE_GPU_REG_SHADER_CONSTANT_511_W + 1u;
            const bool touches_float_const =
                op.first <= XE_GPU_REG_SHADER_CONSTANT_511_W &&
                uint64_t(op.first) + op.count > XE_GPU_REG_SHADER_CONSTANT_000_X;
            const bool can_pack_pred =
                d3d_list_pack_predicated_ && D3dListCompiler::Predicated(op.packet) &&
                op.first >= 0x2000u && uint64_t(op.first) + op.count <= kRegisters &&
                !touches_window_offset(op.first, op.count) &&
                (!touches_float_const || (pure_float_const && d3d_list_pack_floats_));
            if (can_pack_pred) {
              if (SkipsDeadFlushRegisters() &&
                  ((op.first == XE_GPU_REG_VGT_EVENT_INITIATOR && op.count == 1) ||
                   (op.first >= 0x5000 && uint64_t(op.first) + op.count <= 0x5003))) {
                if (chunk_open) cur_chunk.plan_op_end = op_idx + 1u;
                break;
              }
              ensure_words_chunk(op_idx);
              cur_chunk.has_predicated = true;
              cur_chunk.plan_op_end = op_idx + 1u;
              const uint32_t* const src = words + op.payload;
              if (pure_float_const) {
                mark_chunk_dirty_range(op.first, op.count);
              } else {
                for (uint32_t i = 0; i < op.count; ++i) {
                  const uint32_t reg_idx = op.first + i;
                  if (!d3d_list_lazy_shadow_ || is_decoder_read_reg(reg_idx)) {
                    touch_end_reg(reg_idx, Swap(src[i]));
                  } else {
                    mark_chunk_dirty_range(reg_idx, 1u);
                  }
                }
              }
              if (op.count == 1) {
                list.packed_words.push_back(kRecordOne);
                list.packed_words.push_back(op.first);
                list.packed_words.push_back(Swap(src[0]));
              } else {
                list.packed_words.push_back(kRecordRun);
                list.packed_words.push_back(op.first);
                list.packed_words.push_back(op.count);
                const size_t base_off = list.packed_words.size();
                list.packed_words.resize(base_off + op.count);
                uint32_t* const dst = list.packed_words.data() + base_off;
                for (uint32_t i = 0; i < op.count; ++i) {
                  dst[i] = Swap(src[i]);
                }
              }
              if (list.packed_words.size() - cur_chunk.word_offset >= 32768) {
                flush_words_chunk();
              }
              break;
            }
            flush_words_chunk();
            Chunk rc{};
            rc.kind = Chunk::kPredRegs;
            rc.guest_addr = op.first;
            rc.dword_count = op.count;
            rc.word_offset = op.payload;
            rc.plan_op_index = op.packet;
            list.packed_chunks.push_back(rc);
          } break;
          case D3dListCompiler::kOpRegsMem: {
            if (!op.count) break;
            if (touches_window_offset(op.first, op.count)) {
              writes_window_offset = true;
            }
            flush_words_chunk();
            Chunk mc{};
            mc.kind = Chunk::kRegsMem;
            mc.guest_addr = op.first;
            mc.dword_count = op.count;
            mc.word_offset = op.payload;
            mc.plan_op_index = op.packet;
            list.packed_chunks.push_back(mc);
          } break;
          case D3dListCompiler::kOpRegsOne: {
            if (!op.count) {
              if (chunk_open) cur_chunk.plan_op_end = op_idx + 1u;
              break;
            }
            if (InScratchMask(op.first, 1, fold_scratch)) {
              fold_scratch_write(op_idx, op.first, Swap(words[op.payload + op.count - 1u]));
              break;
            }
            if (op.first == XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
              writes_window_offset = true;
            }
            const bool is_float_const =
                op.first >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                op.first <= XE_GPU_REG_SHADER_CONSTANT_511_W;
            const bool is_pred = D3dListCompiler::Predicated(op.packet);
            const bool can_pack_one =
                op.first >= 0x2000u && op.first < kRegisters &&
                !PlanNeverElides(op.first) &&
                op.first != XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                (!is_pred || d3d_list_pack_predicated_) &&
                (!is_float_const || d3d_list_pack_floats_);
            if (can_pack_one) {
              if (SkipsDeadFlushRegisters() &&
                  ((op.first == XE_GPU_REG_VGT_EVENT_INITIATOR && op.count == 1) ||
                   (op.first >= 0x5000 && op.first <= 0x5002))) {
                if (chunk_open) cur_chunk.plan_op_end = op_idx + 1u;
                break;
              }
              ensure_words_chunk(op_idx);
              if (is_pred) cur_chunk.has_predicated = true;
              cur_chunk.plan_op_end = op_idx + 1u;
              const uint32_t* const src = words + op.payload;
              const uint32_t last_val = Swap(src[op.count - 1u]);
              if (is_float_const) {
                mark_chunk_dirty_range(op.first, 1u);
              } else if (!d3d_list_lazy_shadow_ || is_decoder_read_reg(op.first)) {
                touch_end_reg(op.first, last_val);
              } else {
                mark_chunk_dirty_range(op.first, 1u);
              }
              for (uint32_t i = 0; i < op.count; ++i) {
                list.packed_words.push_back(kRecordOne);
                list.packed_words.push_back(op.first);
                list.packed_words.push_back(Swap(src[i]));
              }
              if (list.packed_words.size() - cur_chunk.word_offset >= 32768) {
                flush_words_chunk();
              }
              break;
            }
            flush_words_chunk();
            Chunk oc{};
            oc.kind = Chunk::kRegsOne;
            oc.guest_addr = op.first;
            oc.dword_count = op.count;
            oc.word_offset = op.payload;
            list.packed_chunks.push_back(oc);
          } break;
          case D3dListCompiler::kOpShaderInline: {
            if (op.aux == UINT32_MAX) {
              pack_abort_reason = 1;
              pack_aborted = true;
              break;
            }
            Shader* const sh = list.plan_inline_shaders[op.aux];
            const bool is_ps = op.first == uint32_t(xenos::ShaderType::kPixel);
            ensure_words_chunk(op_idx);
            cur_chunk.plan_op_end = op_idx + 1u;
            const uint8_t sh_bit = uint8_t(is_ps ? 2u : 1u);
            Shader*& cur_sh = is_ps ? cur_chunk.last_ps_shader : cur_chunk.shader_ptr;
            // Pack kRecordLoadShader(kIdentifiedLoad) directly inside kWords so shader loads
            // never break zero-copy kRecordRef slices or ExecuteRecordRegisterRun loops; skip
            // redundant consecutive loads of the exact same Shader* within the same kWords chunk.
            if (!(cur_chunk.shader_load_mask & sh_bit) || cur_sh != sh) {
              cur_sh = sh;
              cur_chunk.shader_load_mask |= sh_bit;
              const uint64_t pointer = uint64_t(reinterpret_cast<uintptr_t>(sh));
              const size_t base_off = list.packed_words.size();
              list.packed_words.resize(base_off + 1 + kLoadShaderRecordWords, 0u);
              uint32_t* const dst = list.packed_words.data() + base_off;
              dst[0] = kRecordLoadShader;
              dst[1] = op.first;
              dst[2] = 0u;
              dst[3] = kIdentifiedLoad;
              std::memcpy(dst + 4, &pointer, sizeof(pointer));
              if (list.packed_words.size() - cur_chunk.word_offset >= 32768) {
                flush_words_chunk();
              }
            }
          } break;
          case D3dListCompiler::kOpShaderGuest: {
            if (d3d_list_pack_guest_shaders_ && record_split_ && !decoder_capture_hook_ &&
                SupportsDecoderShaderIdentity() && op.count > 0) {
              const uint32_t* const ucode =
                  memory_->TranslatePhysical<const uint32_t*>(op.payload);
              const auto shader_type = xenos::ShaderType(op.first);
              Shader* const sh =
                  ucode ? IdentifyShaderOnDecoder(shader_type, op.payload, ucode, op.count)
                        : nullptr;
              if (sh != nullptr) {
                ensure_words_chunk(op_idx);
                const bool is_ps = shader_type == xenos::ShaderType::kPixel;
                D3dListCompiler::List::PackedGuestShader guard{};
                guard.guest_addr = op.payload;
                guard.dword_count = op.count;
                guard.shader_type = uint8_t(op.first);
                guard.shader_ptr = sh;
                guard.page_bucket_range = ComputePageBucketRange(op.payload, op.count);
                guard.bucket_epoch_sum = SumPageBucketEpochs(guard.page_bucket_range);
                guard.first_word = ucode[0];
                guard.mid_word = ucode[op.count >> 1];
                guard.last_word = ucode[op.count - 1u];
                if (!is_ps) {
                  guard.ucode_hash = HashWordsCrc32c(ucode, op.count);
                  uint32_t n_off = 0;
                  if (d3d_list_vs_patch_probe_ &&
                      GetVertexShaderPatchOffsets(
                          sh, op.count, guard.patch_offsets,
                          D3dListCompiler::List::PackedGuestShader::kMaxVsPatchTriplets,
                          &n_off)) {
                    guard.patch_count = uint8_t(n_off);
                    guard.has_patch_probe = 1;
                    for (uint32_t k = 0; k < n_off; ++k) {
                      const uint32_t off = guard.patch_offsets[k];
                      guard.patch_words[k * 3 + 0] = ucode[off + 0];
                      guard.patch_words[k * 3 + 1] = ucode[off + 1];
                      guard.patch_words[k * 3 + 2] = ucode[off + 2];
                    }
                  }
                }
                // Always record the guard BEFORE deduplicating consecutive identical Shader* loads.
                // A chunk checks its guards together: one per microcode is enough.
                const bool guarded = std::any_of(
                    list.packed_guest_shaders.begin() + cur_chunk.guest_shader_begin,
                    list.packed_guest_shaders.end(), [&](const auto& other) {
                      return other.guest_addr == guard.guest_addr &&
                             other.dword_count == guard.dword_count &&
                             other.shader_type == guard.shader_type &&
                             other.shader_ptr == guard.shader_ptr;
                    });
                if (!guarded) list.packed_guest_shaders.push_back(guard);
                cur_chunk.guest_shader_end = uint32_t(list.packed_guest_shaders.size());
                cur_chunk.plan_op_end = op_idx + 1u;
                const uint8_t sh_bit = uint8_t(is_ps ? 2u : 1u);
                Shader*& cur_sh = is_ps ? cur_chunk.last_ps_shader : cur_chunk.shader_ptr;
                if (!(cur_chunk.shader_load_mask & sh_bit) || cur_sh != sh) {
                  cur_sh = sh;
                  cur_chunk.shader_load_mask |= sh_bit;
                  const uint64_t pointer = uint64_t(reinterpret_cast<uintptr_t>(sh));
                  const size_t base_off = list.packed_words.size();
                  list.packed_words.resize(base_off + 1 + kLoadShaderRecordWords, 0u);
                  uint32_t* const dst = list.packed_words.data() + base_off;
                  dst[0] = kRecordLoadShader;
                  dst[1] = op.first;
                  dst[2] = 0u;
                  dst[3] = kIdentifiedLoad;
                  std::memcpy(dst + 4, &pointer, sizeof(pointer));
                  if (list.packed_words.size() - cur_chunk.word_offset >= 32768) {
                    flush_words_chunk();
                  }
                }
                break;
              }
            }
            flush_words_chunk();
            Chunk sc{};
            sc.kind = Chunk::kShaderGuest;
            sc.shader_type = uint8_t(op.first);
            sc.guest_addr = op.payload;
            sc.dword_count = op.count;
            list.packed_chunks.push_back(sc);
          } break;
          case D3dListCompiler::kOpBin: {
            // PM4_SET_BIN_SELECT_LO/HI can change skip_mode / tiling pass.
            pack_abort_reason = 3;
            pack_aborted = true;
          } break;
          case D3dListCompiler::kOpDraw: {
            if (op.aux == UINT32_MAX) {
              pack_abort_reason = 2;
              pack_aborted = true;
              break;
            }
            if ((op.packet & 1) && !d3d_list_pack_predicated_) {
              flush_words_chunk();
              Chunk pc{};
              pc.kind = Chunk::kPredDraw;
              pc.plan_op_index = op.aux;
              pc.guest_addr = op.packet;
              pc.dword_count = op.first;
              list.packed_chunks.push_back(pc);
              ++total_draws;
              break;
            }
            DrawRecord record = list.plan_draws[op.aux];
            record.tiling_pass = build_tiling_pass;
            touch_end_reg(XE_GPU_REG_VGT_DRAW_INITIATOR, record.initiator);
            if (record.is_indexed()) {
              touch_end_reg(XE_GPU_REG_VGT_DMA_BASE, record.dma_base);
              touch_end_reg(XE_GPU_REG_VGT_DMA_SIZE, record.dma_size);
            }
            ensure_words_chunk(op_idx);
            if (op.packet & 1) {
              cur_chunk.has_predicated = true;
            }
            cur_chunk.plan_op_end = op_idx + 1u;
            list.packed_words.push_back(kRecordDraw);
            const uint32_t rec_word_offset = uint32_t(list.packed_words.size());
            list.packed_words.resize(rec_word_offset + kDrawRecordWords, 0);
            std::memcpy(list.packed_words.data() + rec_word_offset, &record, sizeof(record));
            list.packed_draw_word_offsets.push_back(rec_word_offset);
            ++cur_chunk.draw_count;
            ++total_draws;
            if (cur_chunk.draw_count >= 32 ||
                list.packed_words.size() - cur_chunk.word_offset >= 32768) {
              flush_words_chunk();
            }
          } break;
          case D3dListCompiler::kOpPacket: {
            if ((op.packet >> 30) != 3) {
              pack_abort_reason = 4;
              pack_aborted = true;
              break;
            }
            const uint32_t opc = (op.packet >> 8) & 0x7F;
            const uint32_t pkt_cnt = ((op.packet >> 16) & 0x3FFF) + 1;
            const bool pkt_pred = (op.packet & 1) != 0;
            if (opc == PM4_NOP) {
              if (op.count == 4 && op.offset + 1 < count) {
                const uint32_t magic = Swap(words[op.offset + 1]);
                if (magic == system::d3d_draw::kMarkerMagic ||
                    magic == system::d3d_draw::kReplaceMagic) {
                  pack_abort_reason = 4;
                  pack_aborted = true;
                  break;
                }
              }
              if (chunk_open) cur_chunk.plan_op_end = op_idx + 1u;
            } else if (opc == PM4_EVENT_WRITE && !pkt_pred && pkt_cnt == 1) {
              if (!SkipsDeadFlushRegisters()) {
                const uint32_t event_val = Swap(words[op.offset + 1]) & 0x3Fu;
                touch_end_reg(XE_GPU_REG_VGT_EVENT_INITIATOR, event_val);
                ensure_words_chunk(op_idx);
                cur_chunk.plan_op_end = op_idx + 1u;
                list.packed_words.push_back(kRecordOne);
                list.packed_words.push_back(XE_GPU_REG_VGT_EVENT_INITIATOR);
                list.packed_words.push_back(event_val);
                if (list.packed_words.size() - cur_chunk.word_offset >= 32768) {
                  flush_words_chunk();
                }
              } else if (chunk_open) {
                cur_chunk.plan_op_end = op_idx + 1u;
              }
            } else if (opc == PM4_WAIT_REG_MEM && !pkt_pred && pkt_cnt == 5) {
              flush_words_chunk();
              Chunk wc{};
              wc.kind = Chunk::kWaitRegMem;
              wc.word_offset = op.offset;
              wc.guest_addr = op.packet;
              list.packed_chunks.push_back(wc);
            } else if (opc == PM4_WAIT_REG_MEM || opc == PM4_EVENT_WRITE) {
              flush_words_chunk();
              Chunk fb{};
              fb.kind = Chunk::kFallbackOp;
              fb.word_offset = op.offset;
              fb.guest_addr = op.packet;
              list.packed_chunks.push_back(fb);
            } else {
              pack_abort_reason = 4;
              pack_aborted = true;
            }
          } break;
          default:
            pack_abort_reason = 5;
            pack_aborted = true;
            break;
        }
        if (pack_aborted) {
          pack_abort_op = op;
        }
      }
      if (!pack_aborted) {
        close_tile_state();
        flush_words_chunk();
      }
      if (!pack_aborted && !list.packed_chunks.empty() &&
          (words_chunk_count > 0 || total_draws > 0)) {
        list.packed_tiling_pass = build_tiling_pass;
        list.packed_draws = total_draws;
        list.packed_writes_window_offset = writes_window_offset;
        list.packed_valid = true;
        ++c.stats.packed_builds;
      } else {
        ++c.stats.packed_aborts[pack_abort_reason];
        if (pack_aborted && c.pack_abort_logs < 8) {
          ++c.pack_abort_logs;
          REXGPU_INFO(
              "DL-2.1 packed abort #{}: list {:08X}+{} reason {} op(kind={}, first={:04X}, "
              "count={}, pkt={:08X})",
              c.pack_abort_logs, ptr, count, pack_abort_reason, pack_abort_op.kind,
              pack_abort_op.first, pack_abort_op.count, pack_abort_op.packet);
        }
        list.packed_words.clear();
        list.packed_chunks.clear();
        list.packed_guest_shaders.clear();
        list.packed_draw_word_offsets.clear();
        list.packed_end_regs.clear();
        list.packed_dirty_words.clear();
      }
    }
    const int32_t current_pass = TilingPassOfSelect();
    if (list.packed_valid &&
        !(list.packed_scratch_mask & decode_register_file_->values[XE_GPU_REG_SCRATCH_UMSK]) &&
        (!list.packed_writes_window_offset || (!d3d_skip_visible_ && current_pass <= 0))) {
      if (decode_pending_scratch_) {
        FlushPendingScratchWrites();
      }
      last_constant_run_batch_ = nullptr;
      const bool patch_tiling = (current_pass != list.packed_tiling_pass);
      const uint32_t tile = current_pass < 0 ? 0 : (current_pass == 0 ? 1 : 2);
      const uint32_t* const packed_data = list.packed_words.data();
      const D3dListCompiler::List::EndReg* const end_regs = list.packed_end_regs.data();
      uint32_t* const shadow = decode_register_file_->values;
      uint64_t words_copied = 0;
      uint64_t draws_copied = 0;
      bool invalidate_packed = false;
      using Chunk = D3dListCompiler::List::PackedChunk;
      for (Chunk& chunk : list.packed_chunks) {
        switch (chunk.kind) {
          case Chunk::kWords: {
            bool need_fallback = chunk.has_predicated && (bin_select_ & bin_mask_) == 0;
            if (!need_fallback && chunk.guest_shader_begin < chunk.guest_shader_end) {
              for (uint32_t gi = chunk.guest_shader_begin; gi < chunk.guest_shader_end; ++gi) {
                auto& g = list.packed_guest_shaders[gi];
                const uint32_t* const ucode =
                    memory_->TranslatePhysical<const uint32_t*>(g.guest_addr);
                if (!ucode) {
                  need_fallback = true;
                  invalidate_packed = true;
                  break;
                }
                const uint64_t cur_sum = SumPageBucketEpochs(g.page_bucket_range);
                const bool is_ps = g.shader_type == uint8_t(xenos::ShaderType::kPixel);
                if (is_ps) {
                  const uint32_t mid_idx = g.dword_count >> 1;
                  const uint32_t last_idx = g.dword_count - 1u;
                  if (cur_sum == g.bucket_epoch_sum && ucode[0] == g.first_word &&
                      ucode[mid_idx] == g.mid_word && ucode[last_idx] == g.last_word) [[likely]] {
                    continue;
                  }
                  Shader* const fresh = IdentifyShaderOnDecoder(
                      xenos::ShaderType(g.shader_type), g.guest_addr, ucode, g.dword_count);
                  if (fresh == g.shader_ptr) {
                    g.bucket_epoch_sum = cur_sum;
                    g.first_word = ucode[0];
                    g.mid_word = ucode[mid_idx];
                    g.last_word = ucode[last_idx];
                    continue;
                  }
                } else if (d3d_list_vs_patch_probe_ && g.has_patch_probe) {
                  const uint32_t mid_idx = g.dword_count >> 1;
                  const uint32_t last_idx = g.dword_count - 1u;
                  bool probe_ok =
                      (cur_sum == g.bucket_epoch_sum && ucode[0] == g.first_word &&
                       ucode[mid_idx] == g.mid_word && ucode[last_idx] == g.last_word);
                  if (probe_ok) {
                    uint32_t pdiff = 0;
                    for (uint32_t k = 0; k < g.patch_count; ++k) {
                      const uint32_t off = g.patch_offsets[k];
                      pdiff |= (ucode[off + 0] ^ g.patch_words[k * 3 + 0]) |
                               (ucode[off + 1] ^ g.patch_words[k * 3 + 1]) |
                               (ucode[off + 2] ^ g.patch_words[k * 3 + 2]);
                    }
                    probe_ok = (pdiff == 0);
                  }
                  if (probe_ok && ((++g.audit_counter) & 63u) != 0u) [[likely]] {
                    continue;
                  }
                  const uint64_t cur_hash = HashWordsCrc32c(ucode, g.dword_count);
                  if (cur_sum == g.bucket_epoch_sum && cur_hash == g.ucode_hash) {
                    continue;
                  }
                  if (probe_ok) {
                    // Probe missed a real mutation on a 1-in-64 audit: permanently disable probe.
                    g.has_patch_probe = 0;
                  }
                  Shader* const fresh = IdentifyShaderOnDecoder(
                      xenos::ShaderType(g.shader_type), g.guest_addr, ucode, g.dword_count);
                  if (fresh == g.shader_ptr) {
                    g.bucket_epoch_sum = cur_sum;
                    g.ucode_hash = cur_hash;
                    g.first_word = ucode[0];
                    g.mid_word = ucode[mid_idx];
                    g.last_word = ucode[last_idx];
                    if (g.has_patch_probe) {
                      for (uint32_t k = 0; k < g.patch_count; ++k) {
                        const uint32_t off = g.patch_offsets[k];
                        g.patch_words[k * 3 + 0] = ucode[off + 0];
                        g.patch_words[k * 3 + 1] = ucode[off + 1];
                        g.patch_words[k * 3 + 2] = ucode[off + 2];
                      }
                    }
                    continue;
                  }
                } else {
                  const uint64_t cur_hash = HashWordsCrc32c(ucode, g.dword_count);
                  if (cur_sum == g.bucket_epoch_sum && cur_hash == g.ucode_hash) [[likely]] {
                    continue;
                  }
                  Shader* const fresh = IdentifyShaderOnDecoder(
                      xenos::ShaderType(g.shader_type), g.guest_addr, ucode, g.dword_count);
                  if (fresh == g.shader_ptr) {
                    g.bucket_epoch_sum = cur_sum;
                    g.ucode_hash = cur_hash;
                    continue;
                  }
                }
                need_fallback = true;
                invalidate_packed = true;
                break;
              }
            }
            if (need_fallback) {
              last_constant_run_batch_ = nullptr;
              for (uint32_t oi = chunk.plan_op_begin; oi < chunk.plan_op_end; ++oi) {
                ++c.stats.packed_fallback_ops;
                if (!replay_plan_op(ops[oi])) {
                  if (invalidate_packed) {
                    list.packed_valid = false;
                    list.packed_attempted = false;
                    list.packed_writes_window_offset = false;
                    RetirePackedWords(std::move(list.packed_words));
                    list.packed_words.clear();
                    list.packed_chunks.clear();
                    list.packed_guest_shaders.clear();
                    list.packed_draw_word_offsets.clear();
                    list.packed_end_regs.clear();
                    list.packed_dirty_words.clear();
                  }
                  return true;
                }
              }
              break;
            }
            if (d3d_skipped_loads_pending_ && chunk.draw_count) {
              FlushSkippedShaderLoads();
            }
            last_constant_run_batch_ = nullptr;
            RecordWords& dst_words = record_batch_->words;
            if (!decoder_capture_hook_ && !record_cost_enabled_ && chunk.word_count >= 8) [[likely]] {
              // Zero-copy reference into immutable list.packed_words (retired safely via RetirePackedWords).
              const uint64_t ref_addr =
                  uint64_t(reinterpret_cast<uintptr_t>(packed_data + chunk.word_offset));
              uint32_t* const dst = dst_words.Alloc(1 + kRecordRefWords);
              dst[0] = kRecordRef;
              dst[1] = uint32_t(ref_addr);
              dst[2] = uint32_t(ref_addr >> 32);
              dst[3] = chunk.word_count | (chunk.draw_count ? kRecordRefHasDraws : 0u);
              dst[4] = uint32_t(patch_tiling ? current_pass : kTilingPassNoOverride);
              words_copied += chunk.word_count;
            } else {
              uint32_t* const dst = dst_words.Alloc(chunk.word_count);
              std::memcpy(dst, packed_data + chunk.word_offset,
                          size_t(chunk.word_count) * sizeof(uint32_t));
              words_copied += chunk.word_count;
              if (patch_tiling && chunk.draw_count) {
                for (uint32_t d = chunk.tiling_offset_begin; d < chunk.tiling_offset_end; ++d) {
                  const uint32_t rel = list.packed_draw_word_offsets[d] - chunk.word_offset;
                  std::memcpy(
                      reinterpret_cast<uint8_t*>(dst + rel) + offsetof(DrawRecord, tiling_pass),
                      &current_pass, sizeof(current_pass));
                }
              }
            }
            if (chunk.shader_load_mask) {
              if (chunk.shader_load_mask & 1u) {
                d3d_skipped_load_[0].valid = false;
                decode_last_shader_load_[0] = {
                    true, uint64_t(reinterpret_cast<uintptr_t>(chunk.shader_ptr)),
                    kIdentifiedLoad};
              }
              if (chunk.shader_load_mask & 2u) {
                d3d_skipped_load_[1].valid = false;
                decode_last_shader_load_[1] = {
                    true, uint64_t(reinterpret_cast<uintptr_t>(chunk.last_ps_shader)),
                    kIdentifiedLoad};
              }
              d3d_skipped_loads_pending_ =
                  d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
            }
            if (chunk.draw_count) {
              PERF_counter_add(kGpuDecodedDraws, chunk.draw_count);
              record_batch_draws_ += chunk.draw_count;
              draws_copied += chunk.draw_count;
              c.stats.tile_draws[tile] += chunk.draw_count;
            }
            if (chunk.dirty_word_begin < chunk.dirty_word_end) {
              shadow_dirty_any_ = true;
              const auto* dirty_words = list.packed_dirty_words.data();
              for (uint32_t d = chunk.dirty_word_begin; d < chunk.dirty_word_end; ++d) {
                shadow_dirty_bits_[dirty_words[d].word] |= dirty_words[d].mask;
              }
            }
            for (uint32_t e = chunk.end_reg_begin; e < chunk.end_reg_end; ++e) {
              const uint32_t ridx = end_regs[e].index;
              shadow[ridx] = end_regs[e].value;
              ClearRegShadowDirty(ridx);
            }
            decode_pending_scratch_ |= chunk.scratch_mask;
            if (record_batch_draws_ >= kRecordBatchDraws || dst_words.size() >= 65536) {
              PublishRecordBatch();
            }
          } break;
          case Chunk::kFloatConst:
            PacketWriteFloatConstantsHost(chunk.guest_addr, plan_values + chunk.word_offset,
                                          chunk.dword_count);
            break;
          case Chunk::kHostRegs:
            PacketWriteRegistersHost(chunk.guest_addr, plan_values + chunk.word_offset,
                                     chunk.dword_count);
            break;
          case Chunk::kPredRegs:
            if (D3dListCompiler::Predicated(chunk.plan_op_index) &&
                PredicatedOut(chunk.plan_op_index, (chunk.plan_op_index >> 8) & 0x7F)) {
              break;
            }
            if (use_fast_regs) {
              PacketWriteRegistersFromMemFast(chunk.guest_addr, words + chunk.word_offset,
                                              chunk.dword_count);
            } else {
              PacketWriteRegistersFromMem(chunk.guest_addr, words + chunk.word_offset,
                                          chunk.dword_count);
            }
            break;
          case Chunk::kRegsMem: {
            if (D3dListCompiler::Predicated(chunk.plan_op_index) &&
                PredicatedOut(chunk.plan_op_index, (chunk.plan_op_index >> 8) & 0x7F)) {
              break;
            }
            const uint32_t* src = memory_->TranslatePhysical<const uint32_t*>(chunk.word_offset);
            if (use_fast_regs) {
              PacketWriteRegistersFromMemFast(chunk.guest_addr, src, chunk.dword_count);
            } else {
              PacketWriteRegistersFromMem(chunk.guest_addr, src, chunk.dword_count);
            }
          } break;
          case Chunk::kRegsOne:
            last_constant_run_batch_ = nullptr;
            for (uint32_t i = 0; i < chunk.dword_count; ++i) {
              PacketWriteRegister(chunk.guest_addr, Swap(words[chunk.word_offset + i]));
            }
            break;
          case Chunk::kTileState: {
            TileState& state = list.packed_tile_states[chunk.plan_op_index];
            const TileState::Eval* const eval = eval_tile_state(state);
            if (eval && tile_state_holds(*eval)) [[likely]] {
              bin_mask_ = state.bin_mask;
              break;
            }
            for (uint32_t oi = state.op_begin; oi < state.op_end; ++oi) {
              replay_plan_op(ops[oi]);
            }
          } break;
          case Chunk::kPredDraw: {
            ++c.stats.tile_draws[tile];
            if (PredicatedOut(chunk.guest_addr, chunk.dword_count)) {
              ++c.stats.tile_culled[tile];
              break;
            }
            if (d3d_skipped_loads_pending_) {
              FlushSkippedShaderLoads();
            }
            last_constant_run_batch_ = nullptr;
            PERF_counter_inc(kGpuDecodedDraws);
            DrawRecord record = list.plan_draws[chunk.plan_op_index];
            record.tiling_pass = current_pass;
            shadow[XE_GPU_REG_VGT_DRAW_INITIATOR] = record.initiator;
            if (record.is_indexed()) {
              shadow[XE_GPU_REG_VGT_DMA_BASE] = record.dma_base;
              shadow[XE_GPU_REG_VGT_DMA_SIZE] = record.dma_size;
            }
            RecordDraw(record);
            words_copied += 1 + kDrawRecordWords;
            ++draws_copied;
          } break;
          case Chunk::kShaderInline:
            last_constant_run_batch_ = nullptr;
            d3d_skipped_load_[chunk.shader_type == uint8_t(xenos::ShaderType::kPixel)].valid =
                false;
            d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
            RecordIdentifiedShaderPointer(xenos::ShaderType(chunk.shader_type), chunk.shader_ptr);
            break;
          case Chunk::kShaderGuest: {
            last_constant_run_batch_ = nullptr;
            if (d3d_list_pack_guest_shaders_ && record_split_ && !decoder_capture_hook_ &&
                SupportsDecoderShaderIdentity() && chunk.dword_count > 0) {
              const auto shader_type = xenos::ShaderType(chunk.shader_type);
              const bool is_ps = shader_type == xenos::ShaderType::kPixel;
              const uint32_t* ucode =
                  memory_->TranslatePhysical<const uint32_t*>(chunk.guest_addr);
              if (ucode) {
                if (is_ps) {
                  // Pixel shaders are never patched in-place by Xbox 360 D3D9: page-bucket epoch
                  // plus 3-word probe catches buffer reuse safely.
                  const uint32_t mid_idx = chunk.dword_count >> 1;
                  const uint32_t last_idx = chunk.dword_count - 1u;
                  const uint64_t cur_sum = SumPageBucketEpochs(chunk.guest_page_bucket_range);
                  if (chunk.shader_ptr != nullptr &&
                      cur_sum == chunk.guest_bucket_epoch_sum &&
                      ucode[0] == chunk.guest_first_word &&
                      ucode[mid_idx] == chunk.guest_mid_word &&
                      ucode[last_idx] == chunk.guest_last_word) [[likely]] {
                    d3d_skipped_load_[1].valid = false;
                    d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid;
                    RecordIdentifiedShaderPointer(shader_type, chunk.shader_ptr);
                    break;
                  }
                  Shader* sh = IdentifyShaderOnDecoder(shader_type, chunk.guest_addr, ucode,
                                                       chunk.dword_count);
                  if (sh) {
                    chunk.shader_ptr = sh;
                    chunk.guest_first_word = ucode[0];
                    chunk.guest_mid_word = ucode[mid_idx];
                    chunk.guest_last_word = ucode[last_idx];
                    chunk.guest_page_bucket_range =
                        ComputePageBucketRange(chunk.guest_addr, chunk.dword_count);
                    chunk.guest_bucket_epoch_sum =
                        SumPageBucketEpochs(chunk.guest_page_bucket_range);
                    d3d_skipped_load_[1].valid = false;
                    d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid;
                    RecordIdentifiedShaderPointer(shader_type, sh);
                    break;
                  }
                  chunk.shader_ptr = nullptr;
                } else {
                  // Vertex shaders may have vfetch instructions patched in-place by the guest CPU
                  // (which does not bump GPU page epochs): validate the full microcode via HW CRC32C.
                  const uint64_t ucode_crc = HashWordsCrc32c(ucode, chunk.dword_count);
                  if (chunk.shader_ptr != nullptr && ucode_crc == chunk.guest_shader_crc) [[likely]] {
                    d3d_skipped_load_[0].valid = false;
                    d3d_skipped_loads_pending_ = d3d_skipped_load_[1].valid;
                    RecordIdentifiedShaderPointer(shader_type, chunk.shader_ptr);
                    break;
                  }
                  Shader* sh = IdentifyShaderOnDecoder(shader_type, chunk.guest_addr, ucode,
                                                       chunk.dword_count);
                  if (sh) {
                    chunk.shader_ptr = sh;
                    chunk.guest_shader_crc = ucode_crc;
                    d3d_skipped_load_[0].valid = false;
                    d3d_skipped_loads_pending_ = d3d_skipped_load_[1].valid;
                    RecordIdentifiedShaderPointer(shader_type, sh);
                    break;
                  }
                  chunk.shader_ptr = nullptr;
                }
              }
            }
            LoadGuestShader(xenos::ShaderType(chunk.shader_type), chunk.guest_addr,
                            chunk.dword_count);
            d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
          } break;
          case Chunk::kWaitRegMem: {
            last_constant_run_batch_ = nullptr;
            if (!ExecuteWaitRegMemInline(words + chunk.word_offset + 1)) {
              ++c.stats.generic_ops;
              ++c.stats.packed_fallback_ops;
              ++c.generic[D3dListCompiler::GenericKey(chunk.guest_addr)];
              memory::RingBuffer reader(
                  reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(words + chunk.word_offset)),
                  6 * sizeof(uint32_t));
              reader.set_write_offset(6 * sizeof(uint32_t));
              if (!ExecutePacket(&reader)) {
                REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packed wait packet.");
                return true;
              }
            }
          } break;
          case Chunk::kFallbackOp: {
            last_constant_run_batch_ = nullptr;
            ++c.stats.generic_ops;
            ++c.stats.packed_fallback_ops;
            ++c.generic[D3dListCompiler::GenericKey(chunk.guest_addr)];
            const uint32_t size = 2 + ((chunk.guest_addr >> 16) & 0x3FFF);
            memory::RingBuffer reader(
                reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(words + chunk.word_offset)),
                size * sizeof(uint32_t));
            reader.set_write_offset(size * sizeof(uint32_t));
            if (!ExecutePacket(&reader)) {
              REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packed packet.");
              return true;
            }
          } break;
        }
      }
      if (invalidate_packed) {
        list.packed_valid = false;
        list.packed_attempted = false;
        list.packed_writes_window_offset = false;
        RetirePackedWords(std::move(list.packed_words));
        list.packed_words.clear();
        list.packed_chunks.clear();
        list.packed_guest_shaders.clear();
        list.packed_draw_word_offsets.clear();
        list.packed_end_regs.clear();
        list.packed_dirty_words.clear();
      }
      ++c.stats.packed_runs;
      c.stats.packed_words_copied += words_copied;
      c.stats.packed_draws += draws_copied;
      return true;
    }
  }

  for (const Op& op : ops) {
    if (!replay_plan_op(op)) {
      return true;
    }
  }
  return true;
}

void CommandProcessor::D3dListVerifyDraw() {
  D3dListCompiler& c = *d3d_lists_;
  D3dListCompiler::Model& m = c.model;
  const uint32_t draw = m.seen_draws++;
  if (draw >= m.modelled_draws || draw >= m.draws.size()) return;
  ++c.stats.verified_draws;
  const RegisterFile& regs = decode_regs();
  for (const auto& [index, value] : m.draws[draw]) {
    if (IsPerDrawRegister(index)) continue;
    ++c.stats.verified_registers;
    if (regs.values[index] != value) {
      ++m.mismatches;
      ++c.stats.register_mismatches;
      if (c.logs < 64) {
        ++c.logs;
        REXGPU_INFO("DL-2.1 list verify: list {:08X}+{} draw {} register {:04X} modelled {:08X} "
                    "decoded {:08X}",
                    uint32_t(m.key >> 32), uint32_t(m.key), draw, index, value,
                    regs.values[index]);
      }
    }
  }
}

void CommandProcessor::D3dListVerifyLoad(uint32_t type, uint32_t address, uint32_t dwords) {
  d3d_lists_->model.seen_loads.push_back({type, address, dwords});
}

void CommandProcessor::D3dListVerifyEnd() {
  D3dListCompiler& c = *d3d_lists_;
  D3dListCompiler::Model& m = c.model;
  d3d_list_verify_depth_ = ~0u;
  ++c.stats.verified;
  if (m.opaque) ++c.stats.opaque;
  const RegisterFile& regs = decode_regs();
  if (!m.opaque) {
    for (uint32_t index : m.touched) {
      if (IsPerDrawRegister(index)) continue;
      ++c.stats.verified_registers;
      if (regs.values[index] != m.values[index]) {
        ++m.mismatches;
        ++c.stats.register_mismatches;
        if (c.logs < 64) {
          ++c.logs;
          REXGPU_INFO("DL-2.1 list verify: list {:08X}+{} end register {:04X} modelled {:08X} "
                      "decoded {:08X}",
                      uint32_t(m.key >> 32), uint32_t(m.key), index, m.values[index],
                      regs.values[index]);
        }
      }
    }
    if (m.seen_draws != m.modelled_draws) {
      ++c.stats.draw_count_mismatches;
      ++m.mismatches;
      if (c.logs < 64) {
        ++c.logs;
        REXGPU_INFO("DL-2.1 list verify: list {:08X}+{} modelled {} draws, decoded {}",
                    uint32_t(m.key >> 32), uint32_t(m.key), m.modelled_draws, m.seen_draws);
      }
    }
  }
  // Loads: the modelled ones must open the decoded sequence.
  bool loads_match = m.seen_loads.size() >= m.loads.size() &&
                     (m.opaque || m.seen_loads.size() == m.loads.size());
  for (size_t i = 0; loads_match && i < m.loads.size(); ++i) {
    const auto& a = m.loads[i];
    const auto& b = m.seen_loads[i];
    loads_match = a.type == b.type && a.dwords == b.dwords && (!a.address || a.address == b.address);
  }
  if (!loads_match) {
    ++c.stats.load_mismatches;
    ++m.mismatches;
    if (c.logs < 64) {
      ++c.logs;
      REXGPU_INFO("DL-2.1 list verify: list {:08X}+{} modelled {} shader loads, decoded {}",
                  uint32_t(m.key >> 32), uint32_t(m.key), m.loads.size(), m.seen_loads.size());
    }
  }
  if (m.mismatches) ++c.stats.mismatch_lists;
}

void CommandProcessor::D3dListSwap() {
  int32_t mode = REXCVAR_GET(gpu_d3d_list_compile);
  if (mode < 0) mode = int32_t(d3d_draw::GetSliceMode());
  // The compiled path assumes the decoder's per-packet hooks are idle.
  if (mode && (d3d_census_decoder::Active() || packet_recorder_ ||
               REXCVAR_GET(gpu_trace_bins_vblank) >= 0 || REXCVAR_GET(gpu_ib_identity_stats) ||
               REXCVAR_GET(gpu_template_stats) || REXCVAR_GET(gpu_replay_floor_probe))) {
    mode = 0;
  }
  d3d_list_mode_ = uint32_t(mode);
  int32_t watch = REXCVAR_GET(gpu_d3d_list_watch);
  if (watch < 0) watch = 2;
  int32_t host_regs = REXCVAR_GET(gpu_d3d_list_host_regs);
  if (host_regs < 0) host_regs = 1;
  d3d_list_watch_ = mode && (watch == 1);
  d3d_list_crc_watch_ = mode && (watch == 2);
  d3d_list_host_regs_ = (d3d_list_watch_ || d3d_list_crc_watch_) && host_regs;
  d3d_list_pack_ = mode && REXCVAR_GET(gpu_d3d_list_pack);
  const bool new_same_swap_fast = mode && REXCVAR_GET(gpu_d3d_list_same_swap_fast);
  const bool new_pack_floats = mode && REXCVAR_GET(gpu_d3d_list_pack_floats);
  const bool new_lazy_shadow = mode && REXCVAR_GET(gpu_d3d_list_lazy_shadow);
  const bool new_pack_guest_shaders = mode && REXCVAR_GET(gpu_d3d_list_pack_guest_shaders);
  const bool new_pack_predicated = mode && REXCVAR_GET(gpu_d3d_list_pack_predicated);
  const bool new_vs_patch_probe = mode && REXCVAR_GET(gpu_d3d_list_vs_patch_probe);
  const int32_t new_trust_interval =
      std::clamp<int32_t>(REXCVAR_GET(gpu_d3d_list_trust_interval), 1, 16);
  const bool pack_cvars_changed =
      new_pack_floats != d3d_list_pack_floats_ || new_lazy_shadow != d3d_list_lazy_shadow_ ||
      new_pack_guest_shaders != d3d_list_pack_guest_shaders_ ||
      new_pack_predicated != d3d_list_pack_predicated_ ||
      new_vs_patch_probe != d3d_list_vs_patch_probe_;
  d3d_list_same_swap_fast_ = new_same_swap_fast;
  d3d_list_pack_floats_ = new_pack_floats;
  d3d_list_lazy_shadow_ = new_lazy_shadow;
  d3d_list_pack_guest_shaders_ = new_pack_guest_shaders;
  d3d_list_pack_predicated_ = new_pack_predicated;
  d3d_list_vs_patch_probe_ = new_vs_patch_probe;
  d3d_list_depth1_ = mode && REXCVAR_GET(gpu_d3d_list_depth1);
  d3d_list_trust_interval_ = new_trust_interval;
  d3d_list_fused_draw_ = mode && REXCVAR_GET(gpu_record_fused_draw_registers);
  fuse_draw_registers_ = REXCVAR_GET(gpu_record_fused_draw_registers);
  trace_ib_writers_ = REXCVAR_GET(gpu_trace_ib_writers) != 0;
  if (mode && !d3d_lists_) d3d_lists_ = std::make_unique<D3dListCompiler>();
  if (!d3d_lists_) return;
  if (pack_cvars_changed) {
    D3dListResetPacked();
  }
  D3dListCompiler& c = *d3d_lists_;
  if (d3d_list_watch_) D3dPageWatchGet();
  ++c.swaps;
  ReclaimRetiredPackedWords();
  if (++c.sweep_swaps < D3dListCompiler::kSweepSwaps) return;
  c.sweep_swaps = 0;
  bool evicted_any = false;
  for (auto it = c.lists.begin(); it != c.lists.end();) {
    it->second.changes = 0;
    it->second.dirty = 0;
    if (c.swaps - it->second.last_swap > D3dListCompiler::kSweepSwaps) {
      RetirePackedWords(std::move(it->second.packed_words));
      it = c.lists.erase(it);
      ++c.stats.evicted;
      evicted_any = true;
    } else {
      ++it;
    }
  }
  if (evicted_any) {
    c.ClearFastCache();
    if (++c.table_epoch == 0) c.table_epoch = 1;
  }
  const auto& s = c.stats;
  if (s.runs) {
    std::string fallback;
    for (uint32_t i = 0; i < D3dListCompiler::kFallbackCount; ++i) {
      if (s.fallback[i]) {
        fallback += fmt::format(" {} {} ({} draws),", D3dListCompiler::kFallbackName[i],
                                s.fallback[i], s.fallback_draws[i]);
      }
    }
    REXGPU_INFO(
        "DL-2.1 lists ({} swaps, mode {}): {} nested runs, {} replayed ({} draws, {} ops, {} "
        "generic, {} bailed to decode), {} compiles, {} lists held, {} evicted; decoded:{}",
        D3dListCompiler::kSweepSwaps, d3d_list_mode_, s.runs, s.replayed, s.draws, s.ops,
        s.generic_ops, s.bailed, s.compiles, c.lists.size(), s.evicted,
        fallback.empty() ? " none" : fallback);
    uint64_t faults = 0, fault_pages = 0, arms = 0, arm_pages = 0;
    if (d3d_page_watch_) {
      // Arms include the shader cache's.
      D3dPageWatch& w = *d3d_page_watch_;
      faults = w.faults.exchange(0, std::memory_order_relaxed);
      fault_pages = w.fault_pages.exchange(0, std::memory_order_relaxed);
      arms = w.arms;
      arm_pages = w.arm_pages;
      w.arms = w.arm_pages = 0;
    }
    const char* watch_desc = d3d_list_crc_watch_ ? "crc32c" : (d3d_list_watch_ ? "page" : "off");
    REXGPU_INFO(
        "DL-2.1 list validation (watch {}, plan {}): {} clean, {} checked ({} "
        "words), {} written since validated, {} put on checks, {} watch misses; watch: {} "
        "arms ({} pages), {} writes dropped a watch ({} pages); plan: {} runs, {} builds, {} "
        "registers written, {} dropped, {} fast draws, {} cached inline shaders; packed: {} runs, "
        "{} builds, {} draws, {} words, {} fallback ops (aborts {}/{}/{}/{}/{}/{}); skip3 fast: {} "
        "runs, {} guard fallbacks (guards {}/{}/{}/{}, aborts {}/{}/{}/{}/{}/{})",
        watch_desc, d3d_list_host_regs_, s.clean, s.checked, s.check_words, s.dirty,
        s.watch_off, s.watch_misses, arms, arm_pages, faults, fault_pages, s.plan_runs,
        s.plan_builds, s.plan_registers, s.plan_elided, s.plan_fast_draws,
        s.plan_cached_inline_shaders, s.packed_runs, s.packed_builds, s.packed_draws,
        s.packed_words_copied, s.packed_fallback_ops, s.packed_aborts[0], s.packed_aborts[1],
        s.packed_aborts[2], s.packed_aborts[3], s.packed_aborts[4], s.packed_aborts[5],
        s.skip3_fast_runs, s.skip3_guard_fallbacks, s.skip3_guard_hits[0], s.skip3_guard_hits[1],
        s.skip3_guard_hits[2], s.skip3_guard_hits[3], s.skip3_aborts[0], s.skip3_aborts[1],
        s.skip3_aborts[2], s.skip3_aborts[3], s.skip3_aborts[4], s.skip3_aborts[5]);
    if (s.tile_draws[1] || s.tile_draws[2]) {
      REXGPU_INFO(
          "DL-2.2 list draws by tiling pass (replayed / culled by the bin predicate / dropped "
          "for the untile pass): untiled {} / {} / {}, first tile {} / {} / {}, later tiles {} / "
          "{} / {}",
          s.tile_draws[0], s.tile_culled[0], s.tile_untile_skipped[0], s.tile_draws[1],
          s.tile_culled[1], s.tile_untile_skipped[1], s.tile_draws[2], s.tile_culled[2],
          s.tile_untile_skipped[2]);
    }
    if (s.verified) {
      REXGPU_INFO(
          "DL-2.1 list verify: {} runs ({} unmodelled after a generic packet), {} draws, {} "
          "registers checked; {} runs mismatching: {} registers, {} draw counts, {} load "
          "sequences",
          s.verified, s.opaque, s.verified_draws, s.verified_registers, s.mismatch_lists,
          s.register_mismatches, s.draw_count_mismatches, s.load_mismatches);
    }
  }
  std::string top;
  for (uint32_t key = 0; key < std::size(c.generic); ++key) {
    const uint64_t n = c.generic[key];
    if (!n) continue;
    top += key == 0x200 ? fmt::format(" type1x{}", n)
                        : fmt::format(" {}{:02X}x{}", key & 0x100 ? "p" : "", key & 0xFF, n);
    c.generic[key] = 0;
  }
  if (!top.empty()) REXGPU_INFO("DL-2.1 lists: generic packets by opcode:{}", top);
  c.stats = {};
}

uint64_t CommandProcessor::HashDwordsCrc32c(const uint32_t* words, uint32_t count) {
  return HashWordsCrc32c(words, count);
}

void CommandProcessor::ApplySkip3DeferredShader(void* list_ptr, const uint32_t* words,
                                                bool /*is_ps*/, uint32_t op_idx) {
  auto& list = *static_cast<D3dListCompiler::List*>(list_ptr);
  D3dListCompiler& c = *d3d_lists_;
  const auto& sop = list.ops[op_idx];
  const auto shader_type = xenos::ShaderType(sop.first);
  if (sop.kind == D3dListCompiler::kOpShaderGuest) {
    if (!record_split_ || SupportsDecoderShaderIdentity()) {
      const bool is_ps = shader_type == xenos::ShaderType::kPixel;
      d3d_skipped_load_[is_ps] = {
          true, shader_type, sop.payload,
          memory_->TranslatePhysical<uint32_t*>(sop.payload), sop.count, false};
      ++d3d_skipped_load_seq_[is_ps];
      d3d_skipped_loads_pending_ = true;
    } else {
      LoadGuestShader(shader_type, sop.payload, sop.count);
    }
  } else {
    const uint32_t* ucode = words + sop.payload;
    if (!record_split_ || SupportsDecoderShaderIdentity()) {
      const bool is_ps = shader_type == xenos::ShaderType::kPixel;
      Shader* identified = nullptr;
      const uint64_t skip3_cur_bucket_sum = SumPageBucketEpochs(list.page_bucket_range);
      const bool skip3_same_swap_clean =
          (list.last_clean_swap == c.swaps && list.dirty == 0 && list.changes == 0 &&
           skip3_cur_bucket_sum == list.last_clean_bucket_sum);
      if (record_split_ && SupportsDecoderShaderIdentity() && skip3_same_swap_clean) {
        if (list.skip3_shader_swap != c.swaps ||
            list.skip3_shader_bucket_sum != skip3_cur_bucket_sum) {
          list.skip3_last_vs_shader = nullptr;
          list.skip3_last_ps_shader = nullptr;
          list.skip3_shader_swap = c.swaps;
          list.skip3_shader_mem_epoch = mem_write_epoch_;
          list.skip3_shader_bucket_sum = skip3_cur_bucket_sum;
        }
        Shader*& slot = is_ps ? list.skip3_last_ps_shader : list.skip3_last_vs_shader;
        if (!slot) {
          slot = IdentifyShaderOnDecoder(shader_type, 0u, ucode, sop.count);
        }
        identified = slot;
      }
      d3d_skipped_load_[is_ps] = {true, shader_type, 0u, ucode, sop.count, true, identified};
      ++d3d_skipped_load_seq_[is_ps];
      d3d_skipped_loads_pending_ = true;
    } else {
      LoadInlineShader(shader_type, uint32_t(uintptr_t(ucode)), ucode, sop.count);
      d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
    }
  }
}

void CommandProcessor::D3dListResetPacked() {
  ResetDecoderShaderCaches();
  if (!d3d_lists_) return;
  for (auto& [key, list] : d3d_lists_->lists) {
    list.packed_valid = false;
    list.packed_attempted = false;
    list.packed_writes_window_offset = false;
    RetirePackedWords(std::move(list.packed_words));
    list.packed_words.clear();
    list.packed_chunks.clear();
    list.packed_guest_shaders.clear();
    list.packed_draw_word_offsets.clear();
    list.packed_end_regs.clear();
    list.packed_dirty_words.clear();
    list.plan_aux_built = false;
    list.plan_draws.clear();
    list.plan_inline_shaders.clear();
    list.skip3_last_vs_shader = nullptr;
    list.skip3_last_ps_shader = nullptr;
    list.skip3_shader_swap = UINT32_MAX;
    for (auto& op : list.plan) {
      op.aux = UINT32_MAX;
    }
  }
}

}  // namespace rex::graphics
