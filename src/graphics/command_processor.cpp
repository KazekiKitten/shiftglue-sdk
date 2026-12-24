/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <xxhash.h>

#include <rex/cvar.h>
#include <rex/dbg.h>
#include <rex/perf/counter.h>
#include <rex/platform.h>
#include <rex/chrono/clock.h>
#include <rex/graphics/command_processor.h>
#include <rex/graphics/flags.h>
#include <rex/graphics/graphics_system.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/pipeline/texture/info.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/memory.h>
#include <rex/memory/ring_buffer.h>
#include <rex/stream.h>
#include <rex/session_probe.h>
#include <rex/cs_scheduler.h>
#include <rex/system/d3d_census.h>
#include <rex/system/d3d_draw.h>
#include <rex/system/d3d_program.h>
#include <rex/system/gpu_write_signal.h>
#include <rex/system/kernel_state.h>
#include <rex/system/thread_state.h>
#include <rex/system/user_module.h>

#if REX_ARCH_AMD64
#include <immintrin.h>
#elif REX_ARCH_ARM64
#include <arm_neon.h>
#endif

#include "d3d_census_decoder.h"
#include "d3d_draw_window.h"
#include "d3d_list_compiler.h"

REXCVAR_DEFINE_INT32(gpu_trace_bins_vblank, -1, "GPU",
                     "Diagnostics: log the bin masks, bin selects, screen extent writes, draws, "
                     "interrupts and indirect buffers of the frame after this many swaps, and "
                     "with the Vulkan FH1 executor the tiling registers of its draws and "
                     "resolves (-1: off)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(vsync, true, "GPU", "Enable vertical sync");
REXCVAR_DEFINE_BOOL(gpu_log_shader_sources, false, "GPU",
                    "Diagnostics: log each guest shader the first time a session loads it, "
                    "with its hash, guest address and the memory around it, to find where "
                    "the title keeps or builds its shaders")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

#if defined(REXGLUE_ENABLE_CS_PROBES)
REXCVAR_DECLARE(bool, gpu_async_fence_probe);
REXCVAR_DEFINE_BOOL(gpu_async_fence_completion, false, "GPU",
                    "CS-0.4: publish guest fences and interrupts after GPU completion without a CPU wait")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_true_fence_completion, false, "GPU",
                    "CS-0.4 probe: submit and await host GPU work before guest fence writes, "
                    "scratch writebacks, command-stream interrupts and WAIT_FOR_IDLE")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
#endif
// FH1's race polls through WAIT_REG_MEM about 1.5 ms per frame on the GPU
// commands thread, its bottleneck; yielding first ends those waits sooner
// (NP-9.3: race frames 16.76-16.92 against 17.05-17.23 ms mean over three
// interleaved pairs).
REXCVAR_DEFINE_BOOL(gpu_record_thread, false, "GPU",
                    "Split the GPU commands thread: decode the guest's command stream on one "
                    "thread while a second applies register writes and records draws "
                    "(backends that support it; Vulkan)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(gpu_type3_bin_mask_fast, true, "GPU",
                    "SET_BIN_MASK_LO/HI, SET_CONSTANT/2, LOAD_ALU_CONSTANT and IM_LOAD run before the type-3 "
                    "prologue, which concerns none of them unpredicated (the same result; false: the old path)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_prefetch_ib_bytes, 2048, "GPU",
                     "How much of each indirect buffer is asked for into the L2 cache before its first packet, and "
                     "how far ahead the decoder keeps asking (half that) while it runs: FH1's command stream is about "
                     "4 MB a frame, cold, and the decoder waited on each packet's first load. 0: only the first "
                     "192 bytes and the line ahead (as before)")
    .range(0, 16384)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_record_elide_unchanged_registers, true, "GPU",
                    "With gpu_record_thread, the decoder drops register writes that leave a "
                    "plain state register or shader constant unchanged, so the recorder neither "
                    "applies them nor invalidates what depends on them")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(wait_reg_mem_yield_us, -1, "GPU",
                     "With vsync or configured short sleeps, how long a WAIT_REG_MEM poll yields "
                     "before sleeping; 0 sleeps at once, -1 chooses by platform and game rate")
    .range(-1, 16000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_record_fused_draw_registers, true, "GPU",
                    "With gpu_record_thread, a draw record carries its packet's "
                    "VGT_DRAW_INITIATOR, VGT_DMA_BASE and VGT_DMA_SIZE instead of the decoder "
                    "recording them as single-register entries (RECORDER_PER_DRAW_BACKLOG PD-1.1)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_record_shader_load_entries, true, "GPU",
                    "With gpu_record_thread, IM_LOAD is recorded as a data entry rather than a "
                    "closure, and not at all when it repeats the type's last hashed load "
                    "(RECORDER_PER_DRAW_BACKLOG PD-1.2)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_record_coalesce_scratch, true, "GPU",
                    "With gpu_record_thread, scratch register writes that do not write back are "
                    "recorded once with their latest value before the next batch, call, scratch "
                    "range run or scratch control write (RECORDER_PER_DRAW_BACKLOG PD-1.6)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_decode_compare_runs_wide, true, "GPU",
                    "With gpu_record_thread, the decoder compares a register run with the "
                    "register file four registers at a time when the run holds no register "
                    "whose write always matters (constants and most state)");
REXCVAR_DEFINE_BOOL(gpu_record_merge_constant_runs, true, "GPU",
                    "With gpu_record_thread, the decoder extends the last recorded float "
                    "constant run over a gap of up to 16 registers (their current values) "
                    "instead of recording another run, so the recorder handles fewer runs")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_d3d_program, 0, "GPU",
                     "NA-2.4 (issue #753): draw the command buffers the game marks as pilot "
                     "lists from an owned draw program: the backend keeps each draw's derived "
                     "state (shaders, primitive processing, translations, pipeline, viewport) "
                     "and reuses it while the draw's state hash, shaders and draw words hold "
                     "(0: off; 1: shadow, derive as usual and compare with the program; 2: "
                     "performance, draw from the program; 3: baseline, record and count but "
                     "derive as usual, for A/B runs; 4: timed only, the lists bracketed and "
                     "timed but no program looked up, the reference for the complete cost). "
                     "Read at each swap; Vulkan")
    .range(0, 4)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_template_stats, false, "GPU",
                    "Diagnostics (DR-4.2): with gpu_record_thread, compare every draw's "
                    "signature (register state, shaders, used fetch constants, draw packet) "
                    "with the same position in the same indirect buffer's previous execution "
                    "and log every 600 frames how many draws a compiled replay could reuse")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_ib_identity_stats, false, "GPU",
                    "Diagnostics: hash every indirect buffer the commands thread executes and log "
                    "every 600 frames how many buffers, dwords and draws repeat byte for byte "
                    "from the previous execution at the same address (the display-list "
                    "compiler's potential hit rate)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(gpu_replay_floor_probe, 0, "GPU",
                     "Diagnostics (NN-0.10, G0; FR-3 M2 at 3): without gpu_record_thread, capture the exit "
                     "state (registers, bins, shaders) of every indirect buffer, at any depth, "
                     "whose bytes repeat its previous execution and, at 2, skip a buffer whose "
                     "bytes and nested buffers match its capture and "
                     "that holds only state, constants, shader loads and draws, applying the "
                     "exit state instead: its draws are dropped (a wrong image), so the CPU "
                     "left is the floor of re-executing recorded lists. 1 captures and counts "
                     "only (the census). With gpu_record_thread, 3 captures such a buffer's "
                     "record entries (none that are calls) and the decoder's exit registers, "
                     "and replays a repeat by appending the entries and writing the exit "
                     "registers to the decoder's shadow: its draws are recorded, the decode "
                     "is skipped (registers the capture elided against its entry state may "
                     "be missing on the recorder: an image may be wrong); 1 counts")
    .range(0, 3)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_trace_ib_writers, 0, "GPU",
                     "Diagnostics (NN-0.10): watch the pages of the first N indirect buffers "
                     "called from another buffer (display lists) and of the first N outermost "
                     "ones, re-armed each time they execute, and log the guest threads (and "
                     "their link register) that write them")
    .range(0, 4096)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(gpu_d3d_census_skip_visible, 0, "GPU",
                     "Diagnostics (D3D_RENDERER_RESEARCH DL-1.1, wrong image): with "
                     "pinyon_shift_d3d_census on, skip the decoder's work for the draws the "
                     "census counts as visible to an API-level renderer (draw calls, and lists "
                     "unchanged or changed only by fixups). 1: their draw packets (EDRAM copies "
                     "still run) and shader loads (done at the next draw that runs); 2: also "
                     "their ALU constant packets; 3: also every register packet that touches "
                     "no control, render-target, window, copy or resolve register (or fetch "
                     "constant 0, which resolves read). Events, waits, memory writes, nested "
                     "buffers and EDRAM copies are always executed")
    .range(0, 3)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_skip_later_tiles, 3, "GPU",
                     "When the backend drops a later tile's draws (untiled predicated tiling): skip the decoder's "
                     "work for them, as gpu_d3d_census_skip_visible does for its buffers. 0 off; 1 the draw packets "
                     "and shader loads (the last load of each type done at the next draw that runs); 2 also the ALU "
                     "constant packets; 3 also every register packet that touches no control, render-target, window, "
                     "copy or resolve register. A later tile replays the first tile's stream, so what it would leave "
                     "is what the first tile left. Events, waits, memory writes, nested buffers and EDRAM copies "
                     "always run")
    .range(0, 3)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_depth1_tile_tape, true, "GPU",
                    "Per-frame Depth-1 later-tile fast-skip tape: records the compact non-skippable ops of a "
                    "Depth-1 tiling indirect buffer on Tile 0 (or Tile 1) so later tiles replay only kept "
                    "state/nested-IB ops without re-decoding skippable dwords")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_depth1_tape_collapse_skip3, true, "GPU",
                    "Collapse pure-skip3 nested display lists inside ReplayDepth1TileTape using cached "
                    "List* pointers and deferred VS/PS shader loads (bit-exact with D3dListExecute)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(gpu_trace_ib_writers_rearm, false, "GPU",
                    "Diagnostics (DL-0.1): with gpu_trace_ib_writers, watch a written page again "
                    "at the decoder's next indirect buffer instead of at that buffer's next "
                    "execution, so later writes between two runs are seen too (one fault each)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// FH1-nx (2026-11-14), after Pinyon Shift's DR-1.2 (measured there, kept out of tree). D3D's GPU-to-CPU callback
// (InsertCallback) is: scratch registers written back to memory (the CPU mask, the callback, its context), a
// WAIT_REG_MEM for those write-backs, INTERRUPT, a wait for the handler to clear the mask. With gpu_record_thread the
// write-backs and the interrupt were the recorder's, in order, so at every callback the decoder slept until the
// recorder had recorded everything before it: FH1 runs one per tile of its predicated tiling (the callback queues the
// next tile's replay), 12 a frame, and the game's render thread, the decoder and the recorder took turns.
REXCVAR_DEFINE_BOOL(gpu_decode_time_callbacks, false, "GPU",
                    "With gpu_record_thread: scratch register write-backs are stored and INTERRUPT callbacks are "
                    "dispatched by the decoder when it reaches them, as the console's command processor does, instead "
                    "of by the recorder after the draws before them (the decoder then does not wait for the recorder "
                    "at each D3D callback). Fences (EVENT_WRITE_SHD) stay the recorder's")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(gpu_decode_time_max_lag, 96, "GPU",
                     "With gpu_decode_time_callbacks: a write-back or interrupt callback at decode time waits while the "
                     "recorder is more than this many published batches behind (a batch is up to 65,536 words or 64 "
                     "calls), so the game is not told the GPU reached a point while the recorder "
                     "still has draws before it that read guest memory the game may then reuse. 0: no limit")
    .range(0, 4096)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
// FH1-nx (2026-12-19, Wave C2-1): decode_timing_ samples per-packet decoder time for 1 s every 10 s and used to
// force linear_unified_eligible off for the whole sample window, wasting ~9.6 % of GPU Commands CPU in the
// packet decode loop. Keep the linear unified decoder on during samples unless a per-packet breakdown is profiling.
REXCVAR_DEFINE_BOOL(gpu_decode_time_break_linear, false, "GPU",
                    "Diagnostics: while the decoder timing sample is on (gpu_decode_timing / fh1_dk_medir_decodificador), "
                    "disable the linear unified packet decoder for the sample window so each packet is timed in "
                    "isolation (costs ~9.6 % of GPU Commands CPU while sampling); off keeps the fast decoder on")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(gpu_wait_sees_pending_fences, true, "GPU",
                    "With gpu_record_thread: a WAIT_REG_MEM on a word an earlier EVENT_WRITE_SHD of the stream "
                    "writes sees that value at once, instead of waiting for the recorder to store it (the "
                    "recorder still stores it in order); off: the decoder waits for the recorder")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(gpu_trace_wait_reg_mem_writers, false, "GPU",
                    "Diagnostics: while WAIT_REG_MEM waits on a guest memory word, watch its "
                    "page and log the guest threads (and their link register) that write it")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(gpu_log_long_wait_reg_mem_ms, 0, "GPU",
                     "Diagnostics: log each WAIT_REG_MEM that waits at least this many "
                     "milliseconds (what it polled, the compare, the value before and after); "
                     "0 turns it off")
    .range(0, 100000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_idle_spin_count, 500, "GPU",
                     "How many times the GPU commands thread yields, when the ring is empty, "
                     "before it waits for the guest to write more (each yield is a busy spin "
                     "when no other thread wants the core)")
    .range(0, 100000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(gpu_read_pointer_publish_dwords, 0, "GPU",
                     "Write the ring read pointer back every this many dwords inside a "
                     "burst, not only at its end, and wake guest threads waiting on GPU "
                     "writes whenever it moves. For titles whose D3D layer polls the read "
                     "pointer while it waits for ring space (FH2); 0 keeps the end-of-burst "
                     "writeback only")
    .range(0, 1 << 20)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_INT32(wait_reg_mem_sleep_us, -1, "GPU",
                     "How long each WAIT_REG_MEM sleep after the yield period lasts, even without vsync; "
                     "0 retains busy polling without vsync, or uses the packet interval with vsync. Short sleeps "
                     "stop the commands thread spinning for power without the millisecond's "
                     "latency; -1 chooses by platform and game rate")
    .range(-1, 16000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace {
// Decoder-only counter: memory writes that made the decoder wait for the recorder to drain (RecordSync).
thread_local uint64_t g_decoder_record_syncs = 0;

struct WaitRegMemPolicy {
  int32_t yield_us;
  int32_t sleep_us;
};

// The WAIT_REG_MEM yield and sleep, -1 in either setting chosen here (LS-2.1,
// LS-2.2). POSIX sleeps are fine-grained: short sleeps instead of a busy
// yield, for power (Snapdragon 8 Elite: a third less CPU on the commands
// thread, same frames); Linux and the Steam Deck share it. On Windows, at a
// game rate of 60 or less, 100 us sleeps on a high-resolution waitable timer
// after a 200 us yield took 2.3-3.5 ms less decoder CPU a race frame than
// the former 2 ms yield, with a p95 about 0.9 ms lower, on 16, 8 and 4
// threads of a Ryzen 7 5800X. Above 60 the wake-up latency cost 3 % of the
// frame rate at 120, so faster rates keep the 2 ms yield (NP-9.3). macOS
// takes the Windows choice: its short sleeps overshoot under load, and on an
// M4 Pro free-roam drive the 100 us sleeps gave 187 frames over 25 ms and a
// p99 of 41.8 ms against 23 frames and 19.8 ms with the 2 ms yield.
WaitRegMemPolicy CurrentWaitRegMemPolicy() {
  WaitRegMemPolicy policy{REXCVAR_GET(wait_reg_mem_yield_us), REXCVAR_GET(wait_reg_mem_sleep_us)};
#if REX_PLATFORM_WIN32 || REX_PLATFORM_MAC
  if (policy.yield_us < 0 || policy.sleep_us < 0) {
    // The game rate's settings live in other modules: read them by name,
    // at most twice a second (the decoder thread is the only caller).
    thread_local bool fast = false;
    thread_local std::chrono::steady_clock::time_point next_read{};
    const auto now = std::chrono::steady_clock::now();
    if (now >= next_read) {
      next_read = now + std::chrono::milliseconds(500);
      const int limit = std::atoi(rex::cvar::GetFlagByName("pinyon_shift_fh1_render_fps_limit").c_str());
      const double rate = limit > 0 ? double(limit)
                                    : std::atof(rex::cvar::GetFlagByName("video_mode_refresh_rate").c_str());
      fast = rate > 61.0;
    }
    if (policy.yield_us < 0) policy.yield_us = fast ? 2000 : 200;
    if (policy.sleep_us < 0) policy.sleep_us = fast ? 0 : 100;
  }
#else
  if (policy.yield_us < 0) policy.yield_us = 100;
  if (policy.sleep_us < 0) policy.sleep_us = 100;
#endif
  return policy;
}
}  // namespace

REXCVAR_DEFINE_STRING(fh1_debug_skip_draws, "", "GPU",
                      "Diagnostics: skip the draws with these indices in every frame, as "
                      "<first>-<last>[,<first>-<last>...] counted from each frame's first draw "
                      "(bisecting a rendering fault in a frame replay)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(gpu_skip_pixel_shaders, "", "GPU",
                      "Comma-separated guest pixel shader hashes (16 hex digits) whose draws are "
                      "dropped, for a replacement that does their work itself (issue #5 SR-21: "
                      "the game's bloom when the composite's POST builds its own)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(fh1_debug_null_fetch, "", "GPU",
                      "Diagnostics: <draw>:<fetch constant> - that draw of every frame sees "
                      "the texture fetch constant as invalid (a null texture)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(fh1_debug_log_draws, false, "GPU",
                    "Diagnostics: log every draw's index in its frame, primitive type, index "
                    "count and vertex and pixel shader hashes (for frame replays)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(gpu_pixel_constant_fixups, "", "GPU",
                      "Title fixes for pixel shader constants, as comma-separated "
                      "<ucode hash>:<constant>.<x|y|z|w>:<bits>=<bits> entries in hex (the "
                      "constant in decimal): while a draw uses that pixel shader and the "
                      "component holds the first bits, it sees the second")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(clear_memory_page_state, true, "GPU",
                    "Refresh page-valid state from GPU-written memory at frame end. "
                    "Disable for minor CPU overhead reduction, but may break memory coherency.")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(occlusion_query_enable, true, "GPU", "Enable host occlusion query handling")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_STRING(readback_resolve, "none", "GPU",
                      "Controls CPU readback of render-to-texture resolve results.\n"
                      " none: Disable readback (default)\n"
                      " fast: Read previous frame (delayed, copy every frame)\n"
                      " some: Read previous frame (delayed, copy on cache miss)\n"
                      " full: Immediate sync readback (accurate but stalls)")
    .allowed({"none", "fast", "some", "full"})
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

#if REX_HAS_VULKAN
REXCVAR_DEFINE_BOOL(readback_resolve_half_pixel_offset, false, "GPU",
                    "When draw resolution scaling is active, sample from the center of each "
                    "scaled block during resolve readback downscale")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(readback_memexport, true, "GPU",
                    "Enable CPU readback of shader memexport writes for guest memory "
                    "coherency (can reduce correctness issues, but may add GPU/CPU sync cost)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(readback_memexport_fast, true, "GPU",
                    "Use fast double-buffered memexport readback when possible, with "
                    "automatic fallback to full synchronous readback")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
#endif  // REX_HAS_VULKAN

REXCVAR_DEFINE_INT32(query_occlusion_fake_sample_count, 1000, "GPU",
                     "Fake sample count for occlusion queries")
    .range(1, 100000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(async_shader_compilation, true, "GPU",
                    "Compile shaders and create pipelines asynchronously in background "
                    "threads. This reduces stutter but may cause brief visual artifacts while "
                    "pipelines are being prepared.")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

#if REX_PLATFORM_SWITCH
extern "C" {
bool RexSwitchWaitIfEqual(volatile uint32_t* word, uint32_t value, int64_t ns);
void RexSwitchWakeAddress(volatile uint32_t* word, int32_t count);
void RexSwitchSampleCoreIdle(void);
}
#endif

namespace rex::graphics {

using namespace rex::graphics::xenos;

namespace {

ReadbackResolveMode ParseReadbackResolveMode(std::string_view value) {
  if (value == "fast") {
    return ReadbackResolveMode::kFast;
  }
  if (value == "some") {
    return ReadbackResolveMode::kSome;
  }
  if (value == "full") {
    return ReadbackResolveMode::kFull;
  }
  return ReadbackResolveMode::kDisabled;
}

}  // namespace

CommandProcessor::CommandProcessor(GraphicsSystem* graphics_system,
                                   system::KernelState* kernel_state)
    : memory_(graphics_system->memory()),
      kernel_state_(kernel_state),
      graphics_system_(graphics_system),
      register_file_(graphics_system_->register_file()),
      worker_running_(true),
      write_ptr_index_event_(rex::thread::Event::CreateAutoResetEvent(false)),
      vblank_event_(rex::thread::Event::CreateAutoResetEvent(false)),
      write_ptr_index_(0) {
  assert_not_null(write_ptr_index_event_);
  assert_not_null(vblank_event_);
}

CommandProcessor::~CommandProcessor() = default;

bool CommandProcessor::Initialize() {
  // Initialize the gamma ramps to their default (linear) values - taken from
  // what games set when starting with the sRGB (return value 1)
  // VdGetCurrentDisplayGamma.
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t value = i * 0x3FF / 0xFF;
    reg::DC_LUT_30_COLOR& gamma_ramp_entry = gamma_ramp_256_entry_table_[i];
    gamma_ramp_entry.color_10_blue = value;
    gamma_ramp_entry.color_10_green = value;
    gamma_ramp_entry.color_10_red = value;
  }
  for (uint32_t i = 0; i < 128; ++i) {
    reg::DC_LUT_PWL_DATA gamma_ramp_entry = {};
    gamma_ramp_entry.base = (i * 0xFFFF / 0x7F) & ~UINT32_C(0x3F);
    gamma_ramp_entry.delta = i < 0x7F ? 0x200 : 0;
    for (uint32_t j = 0; j < 3; ++j) {
      gamma_ramp_pwl_rgb_[i][j] = gamma_ramp_entry;
    }
  }

  worker_running_ = true;
  worker_thread_ = system::object_ref<system::XHostThread>(
      new system::XHostThread(kernel_state_, 128 * 1024, 0, [this]() {
        WorkerThreadMain();
        return 0;
      }));
  worker_thread_->set_name("GPU Commands");
  worker_thread_->Create();
  worker_thread_->MarkLatencyCritical();

  return true;
}

void CommandProcessor::Shutdown() {
  worker_running_ = false;
  {
    // A paused worker (the app closed from the background) must wake to exit.
    std::lock_guard<std::mutex> lock(pause_mutex_);
    worker_paused_ = false;
  }
  pause_signal_.notify_all();
  write_ptr_index_event_->Set();
  if (vblank_event_) {
    vblank_event_->Set();
  }
  worker_thread_->Wait(0, 0, 0, nullptr);
  worker_thread_.reset();
}

void CommandProcessor::InitializeShaderStorage(const std::filesystem::path& cache_root,
                                               uint32_t title_id, bool blocking) {}

void CommandProcessor::CallInThread(std::function<void()> fn) {
  cs_scheduler::Actor scheduled(cs_scheduler::kMain);
  if (!pending_any_ && system::XThread::IsInThread(worker_thread_.get())) {
    fn();
  } else {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_fns_.push({std::move(fn), false});
    pending_any_ = true;
#if REX_PLATFORM_SWITCH
    // Also wake up for internal work, even if the ring does not change.
    write_ptr_index_event_->Set();
#endif
  }
}

void CommandProcessor::CallInWorkerThread(std::function<void()> fn) {
  cs_scheduler::Actor scheduled(cs_scheduler::kMain);
  std::lock_guard<std::mutex> lock(pending_mutex_);
  pending_fns_.push({std::move(fn), true});
  pending_any_ = true;
}

void CommandProcessor::RestoreFrameDumpRegisters(std::span<const uint32_t> registers) {
  assert_true(registers.size() == RegisterFile::kRegisterCount);
  for (uint32_t i = 0; i < registers.size(); ++i) {
    if (!IsPerDrawRegister(i) &&
        !(i >= XE_GPU_REG_SHADER_CONSTANT_000_X && i <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31)) {
      state_hash_ ^= StateHashTerm(i, register_file_->values[i]) ^ StateHashTerm(i, registers[i]);
    }
  }
  ++state_epoch_;
  ++render_state_epoch_;
  std::memcpy(register_file_->values, registers.data(), registers.size_bytes());
  ClearAllShadowDirty();
  active_vertex_shader_ = nullptr;
  active_pixel_shader_ = nullptr;
}

void CommandProcessor::ClearCaches() {}

void CommandProcessor::InvalidateGpuMemory() {}

ReadbackResolveMode CommandProcessor::GetReadbackResolveMode(
    bool legacy_readback_resolve_enabled) const {
  ReadbackResolveMode shared_mode = ParseReadbackResolveMode(REXCVAR_GET(readback_resolve));
  bool shared_mode_overrides_legacy = shared_mode != ReadbackResolveMode::kDisabled ||
                                      rex::cvar::HasNonDefaultValue("readback_resolve");
  if (shared_mode_overrides_legacy) {
    return shared_mode;
  }
  return legacy_readback_resolve_enabled ? ReadbackResolveMode::kFast
                                         : ReadbackResolveMode::kDisabled;
}

#if REX_HAS_VULKAN
bool CommandProcessor::IsReadbackMemexportEnabled(bool legacy_backend_flag) const {
  if (legacy_readback_memexport_cvar_name_ &&
      rex::cvar::HasNonDefaultValue(legacy_readback_memexport_cvar_name_)) {
    return legacy_backend_flag;
  }
  return REXCVAR_GET(readback_memexport);
}
#endif  // REX_HAS_VULKAN

void CommandProcessor::SetDesiredSwapPostEffect(SwapPostEffect swap_post_effect) {
  if (swap_post_effect_desired_ == swap_post_effect) {
    return;
  }
  swap_post_effect_desired_ = swap_post_effect;
  CallInThread([this, swap_post_effect]() { swap_post_effect_actual_ = swap_post_effect; });
}

void CommandProcessor::WorkerThreadMain() {
  cs_scheduler::Actor scheduled(cs_scheduler::kGpu);
  if (session_probe::Enabled()) session_probe::SetHostRole(3);
  if (!SetupContext()) {
    rex::FatalError("Unable to setup command processor internal state");
    return;
  }
  if (REXCVAR_GET(gpu_record_thread) && SupportsRecordThread()) {
    StartRecordThread();
  }

  int64_t decoder_cpu_ns = 0;
  while (worker_running_) {
    if (ring_reset_pending_.exchange(false, std::memory_order_seq_cst)) {
      read_ptr_index_ = 0;  // torchlight: ring reset (InitializeRingBuffer), applied by this thread alone
    }
    while (pending_any_) {
      PendingCall call;
      {
        std::lock_guard<std::mutex> lock(pending_mutex_);
        if (pending_fns_.empty()) {
          pending_any_ = false;
          break;
        }
        call = std::move(pending_fns_.front());
        pending_fns_.pop();
        pending_any_ = !pending_fns_.empty();
      }
      if (record_split_ && !call.on_worker) {
        RecordCall(std::move(call.fn));
        PublishRecordBatch();
      } else {
        call.fn();
      }
    }

    {
      const int64_t cpu_ns = perf::CurrentThreadCpuTimeNs();
      if (decoder_cpu_ns && cpu_ns >= decoder_cpu_ns) {
        PERF_counter_add(kGpuDecoderCpuNs, cpu_ns - decoder_cpu_ns);
      }
      decoder_cpu_ns = cpu_ns;
    }
    uint32_t write_ptr_index = write_ptr_index_.load();
    if (write_ptr_index == 0xBAADF00D || read_ptr_index_ == write_ptr_index) {
      SCOPE_profile_cpu_i("gpu", "rex::graphics::CommandProcessor::Stall");
      // We've run out of commands to execute.
      // We spin here waiting for new ones, as the overhead of waiting on our
      // event is too high.
      PublishRecordBatch();
      if (!record_split_) {
        PrepareForWait();
      }
      const auto idle_start = std::chrono::steady_clock::now();
#if !REX_PLATFORM_SWITCH
      uint32_t loop_count = 0;
#endif
      do {
#if REX_PLATFORM_SWITCH
        // UpdateWritePointer and CallInThread signal the event. Announce waiting (seq_cst) before
        // re-checking write_ptr_index_ / pending_any_ so UpdateWritePointer only pays Event::Set()
        // when the decoder is actually about to sleep (zero lost wakeups via Dekker seq_cst pair).
        write_ptr_waiting_.store(true, std::memory_order_seq_cst);
        write_ptr_index = write_ptr_index_.load(std::memory_order_seq_cst);
        if (!worker_running_ || pending_any_.load(std::memory_order_seq_cst) ||
            (write_ptr_index != 0xBAADF00D && read_ptr_index_ != write_ptr_index)) {
          write_ptr_waiting_.store(false, std::memory_order_relaxed);
          break;
        }
        rex::thread::Wait(write_ptr_index_event_.get(), true, std::chrono::milliseconds(5));
        write_ptr_waiting_.store(false, std::memory_order_relaxed);
#else
        if (cs_scheduler::InActor()) {
          cs_scheduler::Point(0, cs_scheduler::PointKind::kWait, true, 1000000);
        } else {
        // If we spin around too much, revert to a "low-power" state.
        if (loop_count > uint32_t(REXCVAR_GET(gpu_idle_spin_count))) {
          const int wait_time_ms = 5;
          rex::thread::Wait(write_ptr_index_event_.get(), true,
                            std::chrono::milliseconds(wait_time_ms));
        }

        rex::thread::MaybeYield();
        loop_count++;
        }
#endif
        write_ptr_index = write_ptr_index_.load();
      } while (worker_running_ && !pending_any_ &&
               (write_ptr_index == 0xBAADF00D || read_ptr_index_ == write_ptr_index));
      PERF_counter_add(kGpuThreadIdleNs,
                       std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - idle_start)
                           .count());
      decoder_idle_ns_.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - idle_start)
                                              .count()),
                                 std::memory_order_relaxed);
      if (!record_split_) {
        ReturnFromWait();
      }
      if (!worker_running_ || pending_any_) {
        continue;
      }
    }
    if (ring_reset_pending_.exchange(false, std::memory_order_seq_cst)) {
      read_ptr_index_ = 0;  // reset during the wait: read the write pointer again
      continue;
    }
    assert_true(read_ptr_index_ != write_ptr_index);

    // Execute. Note that we handle wraparound transparently.
    read_ptr_index_ = ExecutePrimaryBuffer(read_ptr_index_, write_ptr_index);
    if (ring_reset_pending_.exchange(false, std::memory_order_seq_cst)) {
      read_ptr_index_ = 0;  // reset during the execution: the position reached no longer holds
    }

    // TODO(benvanik): use reader->Read_update_freq_ and only issue after moving
    //     that many indices.
    if (read_ptr_writeback_ptr_) {
      memory::store_and_swap<uint32_t>(memory_->TranslatePhysical(read_ptr_writeback_ptr_),
                                       read_ptr_index_);
      if (REXCVAR_GET(gpu_read_pointer_publish_dwords) > 0) system::SignalGpuWrite();
    }

    // FIXME: We're supposed to process the WAIT_UNTIL register at this point,
    // but no games seem to actually use it.
  }

  StopRecordThread();
  ShutdownContext();
}

void CommandProcessor::StartRecordThread() {
  decode_register_file_ = std::make_unique<RegisterFile>();
  std::memcpy(decode_register_file_->values, register_file_->values,
              sizeof(decode_register_file_->values));
  ClearAllShadowDirty();
  decode_extended_register_values_ = extended_register_values_;
  record_batch_ = std::make_unique<RecordBatch>();
  {
    std::lock_guard<std::mutex> lock(pending_fences_mutex_);
    pending_fences_.reserve(64);
  }
  record_ring_head_.store(0, std::memory_order_relaxed);
  record_ring_tail_.store(0, std::memory_order_relaxed);
  record_recorder_sleeping_.store(0, std::memory_order_relaxed);
  record_return_head_.store(0, std::memory_order_relaxed);
  record_return_tail_.store(0, std::memory_order_relaxed);
  for (uint32_t i = 0; i < 16; ++i) {
    record_return_ring_[i] = new RecordBatch();
  }
  record_return_head_.store(16, std::memory_order_release);
  record_stop_atomic_.store(false, std::memory_order_relaxed);
  record_sync_waiters_atomic_.store(0, std::memory_order_relaxed);
  record_published_ = 0;
  record_completed_.store(0, std::memory_order_relaxed);
  record_thread_ = system::object_ref<system::XHostThread>(
      new system::XHostThread(kernel_state_, 128 * 1024, 0, [this]() {
        RecordThreadMain();
        return 0;
      }));
  record_thread_->set_name("GPU Recorder");
  record_thread_->Create();
  record_thread_->MarkLatencyCritical();
  elide_unchanged_registers_ = REXCVAR_GET(gpu_record_elide_unchanged_registers);
  compare_runs_wide_ = REXCVAR_GET(gpu_decode_compare_runs_wide);
  merge_constant_runs_ = REXCVAR_GET(gpu_record_merge_constant_runs);
  coalesce_scratch_ = REXCVAR_GET(gpu_record_coalesce_scratch);
  fuse_draw_registers_ = REXCVAR_GET(gpu_record_fused_draw_registers);
  wants_record_ref_fast_ = WantsRecordRefFast();
  decode_time_callbacks_ = REXCVAR_GET(gpu_decode_time_callbacks);
  decode_time_max_lag_ = uint32_t(REXCVAR_GET(gpu_decode_time_max_lag));
  gpu_decode_time_break_linear_ = REXCVAR_GET(gpu_decode_time_break_linear);
  record_split_ = true;
  REXGPU_INFO("GPU commands: decoding and recording on separate threads{}",
              decode_time_callbacks_ ? "; scratch write-backs and interrupt callbacks at decode time" : "");
}

void CommandProcessor::StopRecordThread() {
  if (!record_split_) {
    return;
  }
  RecordSync();
  record_stop_atomic_.store(true, std::memory_order_seq_cst);
#if REX_PLATFORM_SWITCH
  RexSwitchWakeAddress(reinterpret_cast<volatile uint32_t*>(&record_ring_head_), 1);
#else
  {
    std::lock_guard<std::mutex> lock(record_mutex_);
  }
  record_ready_.notify_all();
#endif
  record_thread_->Wait(0, 0, 0, nullptr);
  record_thread_.reset();
  // Drain and free any pooled/remaining RecordBatch instances after the recorder has exited.
  uint32_t tail = record_ring_tail_.load(std::memory_order_relaxed);
  const uint32_t head = record_ring_head_.load(std::memory_order_relaxed);
  while (tail != head) {
    delete record_ring_[tail & kRecordRingMask];
    record_ring_[tail & kRecordRingMask] = nullptr;
    ++tail;
  }
  uint32_t rtail = record_return_tail_.load(std::memory_order_relaxed);
  const uint32_t rhead = record_return_head_.load(std::memory_order_relaxed);
  while (rtail != rhead) {
    delete record_return_ring_[rtail & kRecordRingMask];
    record_return_ring_[rtail & kRecordRingMask] = nullptr;
    ++rtail;
  }
  for (auto& entry : retired_packed_words_) {
    OnPackedWordsRetired(entry.second.data(), entry.second.size());
  }
  retired_packed_words_.clear();
  record_split_ = false;
}

void CommandProcessor::RetirePackedWords(std::vector<uint32_t>&& words) {
  if (words.empty()) {
    ReclaimRetiredPackedWords();
    return;
  }
  if (!record_split_) {
    OnPackedWordsRetired(words.data(), words.size());
    std::vector<uint32_t>().swap(words);
    return;
  }
  // Safe sequence: current batch (record_published_ + 1) may already reference these words.
  retired_packed_words_.emplace_back(record_published_ + 1, std::move(words));
  ReclaimRetiredPackedWords();
}

void CommandProcessor::ReclaimRetiredPackedWords() {
  if (retired_packed_words_.empty()) {
    return;
  }
  const uint64_t completed = record_completed_.load(std::memory_order_acquire);
  while (!retired_packed_words_.empty() && retired_packed_words_.front().first <= completed) {
    auto& vec = retired_packed_words_.front().second;
    OnPackedWordsRetired(vec.data(), vec.size());
    retired_packed_words_.pop_front();
  }
}

void CommandProcessor::RecordThreadMain() {
  if (session_probe::Enabled()) session_probe::SetHostRole(4);
  // The thread's CPU time is a system call (GetThreadTimes cost 2 % of the
  // recorder when read around every batch), and it does not advance while the
  // thread waits, so read it before waiting and at most once a millisecond.
  // On Switch AArch64, read cntpct_el0 directly instead of steady_clock::now()
  // (~300-400 syscalls/frame in RecordThreadMain).
#if defined(__aarch64__) && REX_PLATFORM_SWITCH
  const uint64_t tick_freq = rex::chrono::Clock::QueryHostTickFrequency();
  const uint64_t one_ms_ticks = tick_freq / 1000;
  auto ticks_to_ns = [tick_freq](uint64_t dt) -> uint64_t {
    return uint64_t((__uint128_t(dt) * UINT64_C(1000000000)) / tick_freq);
  };
  auto now_tick = []() -> uint64_t { return DecodeTimingTick(); };
#else
  const uint64_t one_ms_ticks = UINT64_C(1000000);
  auto ticks_to_ns = [](uint64_t dt) -> uint64_t { return dt; };
  auto now_tick = []() -> uint64_t {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
  };
#endif
  int64_t cpu_read_ns = perf::CurrentThreadCpuTimeNs();
  uint64_t cpu_read_tick = now_tick();
  auto read_cpu = [&](uint64_t now) {
    const int64_t cpu_ns = perf::CurrentThreadCpuTimeNs();
    if (cpu_ns >= cpu_read_ns) {
      PERF_counter_add(kGpuRecorderCpuNs, cpu_ns - cpu_read_ns);
    }
    cpu_read_ns = cpu_ns;
    cpu_read_tick = now;
  };
  // Lock-free SPSC consumer loop (zero mutex acquisitions on steady-state batches).
  uint32_t tail = record_ring_tail_.load(std::memory_order_relaxed);
  uint32_t ret_head = record_return_head_.load(std::memory_order_relaxed);
  uint64_t completed_local = record_completed_.load(std::memory_order_relaxed);
  for (;;) {
    uint32_t head = record_ring_head_.load(std::memory_order_acquire);
    if (head == tail) {
      if (record_stop_atomic_.load(std::memory_order_acquire)) {
        return;
      }
      read_cpu(now_tick());
      const uint64_t espera_ini = now_tick();
      record_recorder_sleeping_.store(1, std::memory_order_seq_cst);
      head = record_ring_head_.load(std::memory_order_seq_cst);
      if (head == tail && !record_stop_atomic_.load(std::memory_order_acquire)) {
#if REX_PLATFORM_SWITCH
        RexSwitchWaitIfEqual(reinterpret_cast<volatile uint32_t*>(&record_ring_head_), tail, 5000000);
#else
        std::unique_lock<std::mutex> lock(record_mutex_);
        record_ready_.wait(lock, [this, tail]() {
          return record_stop_atomic_.load(std::memory_order_acquire) ||
                 record_ring_head_.load(std::memory_order_acquire) != tail;
        });
#endif
      }
      record_recorder_sleeping_.store(0, std::memory_order_relaxed);
      recorder_idle_ns_.fetch_add(ticks_to_ns(now_tick() - espera_ini), std::memory_order_relaxed);
      head = record_ring_head_.load(std::memory_order_acquire);
      if (head == tail) {
        if (record_stop_atomic_.load(std::memory_order_acquire)) {
          return;
        }
        continue;
      }
    }
    RecordBatch* batch = record_ring_[tail & kRecordRingMask];
    record_ring_[tail & kRecordRingMask] = nullptr;
    ++tail;
    record_ring_tail_.store(tail, std::memory_order_release);
#if defined(__GNUC__) || defined(__clang__)
    if (head != tail) {
      if (RecordBatch* next = record_ring_[tail & kRecordRingMask]) {
        __builtin_prefetch(next, 0, 1);
      }
    }
    if (!batch->words.empty()) {
      __builtin_prefetch(batch->words.data(), 0, 1);
      if (batch->words.size() > 96) {
        __builtin_prefetch(batch->words.data() + 96, 0, 0);
      }
    }
#endif

    const uint64_t busy_start = now_tick();
    ExecuteRecordBatch(*batch);
    const uint64_t busy_end = now_tick();
    const uint64_t busy_ns = ticks_to_ns(busy_end - busy_start);
    PERF_counter_add(kGpuRecorderBusyNs, int64_t(busy_ns));
    record_batch_ns_ += busy_ns;
    if (busy_end - cpu_read_tick >= one_ms_ticks) {
      read_cpu(busy_end);
    }
    batch->words.clear();
    batch->fns.clear();
    // Return finished batch to lock-free return ring (or free if pool is full).
    if (ret_head - record_return_tail_.load(std::memory_order_acquire) < kRecordRingSize) {
      record_return_ring_[ret_head & kRecordRingMask] = batch;
      ++ret_head;
      record_return_head_.store(ret_head, std::memory_order_release);
    } else {
      delete batch;
    }
    // Single-writer monotonic increment: stlr store instead of ldaxr/stlxr RMW loop.
    record_completed_.store(++completed_local, std::memory_order_seq_cst);
    if (record_sync_waiters_atomic_.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
      {
        std::lock_guard<std::mutex> lock(record_mutex_);
      }
      record_done_.notify_all();
    }
  }
}

[[gnu::hot]] void CommandProcessor::ExecuteRecordWordSlice(RecordBatch& batch,
                                                             const uint32_t* words, size_t count,
                                                             int32_t tiling_override) {
  size_t next_pf = 0;
  for (size_t i = 0; i < count;) {
#if defined(__GNUC__) || defined(__clang__)
    // Port 713 (renut_stage_peek_lead / _far): throttled prefetch +384B & +768B ahead every 16 words.
    if (i >= next_pf) {
      if (i + 96 < count) {
        __builtin_prefetch(words + i + 96, 0, 1);
        if (i + 192 < count) {
          __builtin_prefetch(words + i + 192, 0, 0);
        }
      }
      next_pf = i + 16;
    }
#endif
    const uint32_t op = words[i];
    if (op <= kRecordOne || op == kRecordDraw ||
        (op == kRecordLoadShader && i + 3 < count && words[i + 3] == kIdentifiedLoad)) {
      if (const size_t consumed =
              ExecuteRecordWordSliceFast(words + i, count - i, tiling_override)) {
        i += consumed;
        continue;
      }
      if (op != kRecordDraw) {
        if (const size_t consumed = ExecuteRecordRegisterRun(words + i, count - i)) {
          i += consumed;
          continue;
        }
      }
    }
    switch (op) {
      case kRecordRun: {
        const uint32_t start = words[i + 1];
        const uint32_t run = words[i + 2];
        WriteRegistersHost(start, words + i + 3, run);
        i += 3 + run;
      } break;
      case kRecordOne:
        WriteRegister(words[i + 1], words[i + 2]);
        i += 3;
        break;
      case kRecordCall:
        batch.fns[words[i + 1]]();
        i += 2;
        break;
      case kRecordDraw: {
        // Consecutive draws are the common case in a batch: stay in this tight loop
        // instead of re-entering the switch for every draw.
        do {
          DrawRecord record;
          std::memcpy(&record, words + i + 1, sizeof(record));
          if (tiling_override != kTilingPassNoOverride) {
            record.tiling_pass = tiling_override;
          }
          ExecuteDrawRecord(record);
          i += 1 + kDrawRecordWords;
          if (i >= count || words[i] != kRecordDraw) {
            break;
          }
          if (i + 16 < count) {
            __builtin_prefetch(words + i + 16, 0, 1);
          }
        } while (true);
      } break;
      case kRecordLoadShader:
        ExecuteLoadShaderRecord(words + i + 1);
        i += 1 + kLoadShaderRecordWords;
        break;
      case kRecordEventWriteShd:
        ExecuteEventWriteShdRecord(words + i + 1);
        i += 1 + kEventWriteShdRecordWords;
        break;
      case kRecordXeSwap:
        ExecuteXeSwapRecord(words[i + 1], words[i + 2], words[i + 3]);
        i += 1 + kXeSwapRecordWords;
        break;
      case kRecordEventWriteZpd:
        ExecuteEventWriteZpd(words[i + 1], words[i + 2] != 0);
        i += 1 + kEventWriteZpdRecordWords;
        break;
      case kRecordRef: {
        const uint64_t addr = uint64_t(words[i + 1]) | (uint64_t(words[i + 2]) << 32);
        const uint32_t raw_count = words[i + 3];
        const uint32_t ref_count = raw_count & ~kRecordRefHasDraws;
        const int32_t ref_tiling = int32_t(words[i + 4]);
        const auto* slice = reinterpret_cast<const uint32_t*>(uintptr_t(addr));
        // The next reference's first lines, while this one's draws run: the slice's own loop only asks 64 words ahead.
        size_t next = i + 1 + kRecordRefWords;
        for (uint32_t ops = 0; ops < 4 && next < count; ++ops) {
          if (words[next] == kRecordRef) {
            const auto* const next_slice = reinterpret_cast<const uint32_t*>(
                uintptr_t(uint64_t(words[next + 1]) | (uint64_t(words[next + 2]) << 32)));
            for (uint32_t w = 0; w < 64; w += 16) {
              __builtin_prefetch(next_slice + w);
            }
            break;
          }
          if (words[next] == kRecordRun) {
            next += 3 + words[next + 2];
          } else if (words[next] == kRecordOne) {
            next += 3;
          } else if (words[next] == kRecordLoadShader) {
            next += 1 + kLoadShaderRecordWords;
          } else {
            break;
          }
        }
        if (wants_record_ref_fast_ && (raw_count & kRecordRefHasDraws) &&
            TryExecuteRecordRefFast(slice, ref_count, ref_tiling)) {
          i += 1 + kRecordRefWords;
          break;
        }
        ExecuteRecordWordSlice(batch, slice, ref_count, ref_tiling);
        i += 1 + kRecordRefWords;
      } break;
      default:
        assert_always();
        return;
    }
  }
}

void CommandProcessor::ExecuteRecordBatch(RecordBatch& batch) {
  if (record_cost_enabled_) {
    ExecuteRecordBatchTimed(batch);
    return;
  }
  ExecuteRecordWordSlice(batch, batch.words.data(), batch.words.size(), kTilingPassNoOverride);
}

uint32_t CommandProcessor::RecordRunClass(uint32_t start_index) {
  if (start_index >= 0x2000 && start_index < 0x2400) return 0;
  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      start_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    return 1;
  }
  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
      start_index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    return 2;
  }
  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
      start_index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    return 3;
  }
  return 4;
}

void CommandProcessor::ExecuteRecordBatchTimed(RecordBatch& batch) {
  // ExecuteRecordBatch with each entry kind's time (RR-0.1's coverage).
  auto elapsed = [](uint64_t start) { return CostTicks() - start; };
  const uint64_t batch_start = CostTicks();
  const uint32_t* words = batch.words.data();
  const size_t count = batch.words.size();
  if (!record_census_) {
    record_census_ = std::make_unique<RecordCensus>();
  }
  RecordCensus* census = record_census_.get();
  ++census->batches;
  for (size_t i = 0; i < count;) {
    const uint64_t start = CostTicks();
    ++record_entries_;
    switch (words[i]) {
      case kRecordRun: {
        const uint32_t first = words[i + 1];
        const uint32_t run = words[i + 2];
        WriteRegistersHost(first, words + i + 3, run);
        i += 3 + run;
        const uint32_t run_class = RecordRunClass(first);
        ++census->runs[run_class];
        census->run_registers[run_class] += run;
      } break;
      case kRecordOne:
        if (words[i + 1] >= XE_GPU_REG_SCRATCH_REG0 && words[i + 1] <= XE_GPU_REG_SCRATCH_REG7) {
          census->scratch_same += register_file_->values[words[i + 1]] == words[i + 2];
          census->scratch_writeback +=
              (register_file_->values[XE_GPU_REG_SCRATCH_UMSK] >>
               (words[i + 1] - XE_GPU_REG_SCRATCH_REG0)) & 1;
        }
        WriteRegister(words[i + 1], words[i + 2]);
        if (words[i + 1] < RegisterFile::kRegisterCount) {
          ++census->ones[words[i + 1]];
        } else {
          ++census->ones_other;
        }
        i += 3;
        record_ones_ns_ += elapsed(start);
        break;
      case kRecordCall:
        batch.fns[words[i + 1]]();
        i += 2;
        record_calls_ns_ += elapsed(start);
        ++census->calls;
        break;
      case kRecordDraw: {
        DrawRecord record;
        std::memcpy(&record, words + i + 1, sizeof(record));
        ExecuteDrawRecord(record);
        i += 1 + kDrawRecordWords;
        record_draws_ns_ += elapsed(start);
        ++census->draws;
      } break;
      case kRecordLoadShader:
        ExecuteLoadShaderRecord(words + i + 1);
        i += 1 + kLoadShaderRecordWords;
        record_calls_ns_ += elapsed(start);
        ++census->calls;
        break;
      case kRecordEventWriteShd:
        ExecuteEventWriteShdRecord(words + i + 1);
        i += 1 + kEventWriteShdRecordWords;
        record_calls_ns_ += elapsed(start);
        ++census->calls;
        break;
      case kRecordXeSwap:
        ExecuteXeSwapRecord(words[i + 1], words[i + 2], words[i + 3]);
        i += 1 + kXeSwapRecordWords;
        record_calls_ns_ += elapsed(start);
        ++census->calls;
        break;
      case kRecordEventWriteZpd:
        ExecuteEventWriteZpd(words[i + 1], words[i + 2] != 0);
        i += 1 + kEventWriteZpdRecordWords;
        record_calls_ns_ += elapsed(start);
        ++census->calls;
        break;
      case kRecordRef: {
        const uint64_t addr = uint64_t(words[i + 1]) | (uint64_t(words[i + 2]) << 32);
        const uint32_t ref_count = words[i + 3] & ~kRecordRefHasDraws;
        const int32_t ref_tiling = int32_t(words[i + 4]);
        const auto* slice = reinterpret_cast<const uint32_t*>(uintptr_t(addr));
        ExecuteRecordWordSlice(batch, slice, ref_count, ref_tiling);
        i += 1 + kRecordRefWords;
        ++census->calls;
      } break;
      default:
        assert_always();
        return;
    }
  }
  record_batch_ticks_ += CostTicks() - batch_start;
}

namespace {
// Registers whose write does something beyond storing the value, whatever the
// value: scratch writeback, the coherency status, the gamma ramp (its index
// auto-increments on the recorder only), and the event and draw initiators.
bool RegisterWriteAlwaysMatters(uint32_t index) {
  return (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) ||
         index == XE_GPU_REG_COHER_STATUS_HOST ||
         (index >= XE_GPU_REG_DC_LUT_RW_INDEX && index <= XE_GPU_REG_DC_LUT_30_COLOR) ||
         (index >= XE_GPU_REG_VGT_EVENT_INITIATOR && index <= XE_GPU_REG_VGT_DRAW_INITIATOR);
}

// Whether [start, end) holds a register RegisterWriteAlwaysMatters names. Most
// runs (float and fetch constants, most state) hold none, so their registers
// can be compared without asking per register.
bool RunHasRegisterWriteAlwaysMatters(uint32_t start, uint32_t end) {
  auto overlaps = [&](uint32_t first, uint32_t last) { return start <= last && end > first; };
  return overlaps(XE_GPU_REG_SCRATCH_REG0, XE_GPU_REG_SCRATCH_REG7) ||
         overlaps(XE_GPU_REG_COHER_STATUS_HOST, XE_GPU_REG_COHER_STATUS_HOST) ||
         overlaps(XE_GPU_REG_DC_LUT_RW_INDEX, XE_GPU_REG_DC_LUT_30_COLOR) ||
         overlaps(XE_GPU_REG_VGT_EVENT_INITIATOR, XE_GPU_REG_VGT_DRAW_INITIATOR);
}

#if REX_ARCH_ARM64
// Byte-swap each 32-bit half of a 64-bit integer in one ARM64 `rev32` instruction.
inline uint64_t ByteSwap32x2(uint64_t v) {
  uint64_t out;
  asm("rev32 %0, %1" : "=r"(out) : "r"(v));
  return out;
}
#endif

// The first index in [i, count) whose value differs from the shadow register
// (kChanged) or equals it (!kChanged), or count. When kSwap is true, `src` is
// guest (big-endian) data; when false, `src` is already in host byte order.
template <bool kChanged, bool kSwap = true>
inline uint32_t FindRegisterChange(const uint32_t* shadow, const uint32_t* src, uint32_t i,
                                   uint32_t count) {
#if REX_ARCH_AMD64
  const __m128i swap = _mm_set_epi8(0x0C, 0x0D, 0x0E, 0x0F, 0x08, 0x09, 0x0A, 0x0B, 0x04, 0x05,
                                    0x06, 0x07, 0x00, 0x01, 0x02, 0x03);
  for (; i + 4 <= count; i += 4) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m128i value = kSwap ? _mm_shuffle_epi8(raw, swap) : raw;
    const __m128i current = _mm_loadu_si128(reinterpret_cast<const __m128i*>(shadow + i));
    const int equal = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(value, current)));
    const int hit = kChanged ? (~equal & 0xF) : equal;
    if (hit) {
      return i + uint32_t(std::countr_zero(uint32_t(hit)));
    }
  }
#elif REX_ARCH_ARM64
  if constexpr (kChanged) {
    // Pure 64-bit integer GPR + rev32 comparison: zero Cortex-A57 vminvq_u32/umov cross-domain stalls,
    // and exact lane resolution directly from d0..d3 without reloading or re-swapping src.
    for (; i + 8 <= count; i += 8) {
      uint64_t s0, s1, s2, s3, c0, c1, c2, c3;
      std::memcpy(&s0, src + i, 8);
      std::memcpy(&s1, src + i + 2, 8);
      std::memcpy(&s2, src + i + 4, 8);
      std::memcpy(&s3, src + i + 6, 8);
      if constexpr (kSwap) {
        s0 = ByteSwap32x2(s0);
        s1 = ByteSwap32x2(s1);
        s2 = ByteSwap32x2(s2);
        s3 = ByteSwap32x2(s3);
      }
      std::memcpy(&c0, shadow + i, 8);
      std::memcpy(&c1, shadow + i + 2, 8);
      std::memcpy(&c2, shadow + i + 4, 8);
      std::memcpy(&c3, shadow + i + 6, 8);
      const uint64_t d0 = s0 ^ c0;
      const uint64_t d1 = s1 ^ c1;
      const uint64_t d2 = s2 ^ c2;
      const uint64_t d3 = s3 ^ c3;
      if ((d0 | d1 | d2 | d3) != 0) {
        if (d0) return i + (uint32_t(d0) != 0 ? 0u : 1u);
        if (d1) return i + 2u + (uint32_t(d1) != 0 ? 0u : 1u);
        if (d2) return i + 4u + (uint32_t(d2) != 0 ? 0u : 1u);
        return i + 6u + (uint32_t(d3) != 0 ? 0u : 1u);
      }
    }
    if (i + 4 <= count) {
      uint64_t s0, s1, c0, c1;
      std::memcpy(&s0, src + i, 8);
      std::memcpy(&s1, src + i + 2, 8);
      if constexpr (kSwap) {
        s0 = ByteSwap32x2(s0);
        s1 = ByteSwap32x2(s1);
      }
      std::memcpy(&c0, shadow + i, 8);
      std::memcpy(&c1, shadow + i + 2, 8);
      const uint64_t d0 = s0 ^ c0;
      const uint64_t d1 = s1 ^ c1;
      if ((d0 | d1) != 0) {
        if (d0) return i + (uint32_t(d0) != 0 ? 0u : 1u);
        return i + 2u + (uint32_t(d1) != 0 ? 0u : 1u);
      }
      i += 4;
    }
  } else {
    for (; i + 4 <= count; i += 4) {
      uint64_t s0, s1, c0, c1;
      std::memcpy(&s0, src + i, 8);
      std::memcpy(&s1, src + i + 2, 8);
      if constexpr (kSwap) {
        s0 = ByteSwap32x2(s0);
        s1 = ByteSwap32x2(s1);
      }
      std::memcpy(&c0, shadow + i, 8);
      std::memcpy(&c1, shadow + i + 2, 8);
      const uint64_t d0 = s0 ^ c0;
      const uint64_t d1 = s1 ^ c1;
      if (uint32_t(d0) == 0) return i;
      if (uint32_t(d0 >> 32) == 0) return i + 1;
      if (uint32_t(d1) == 0) return i + 2;
      if (uint32_t(d1 >> 32) == 0) return i + 3;
    }
  }
#endif
  for (; i < count; ++i) {
    const uint32_t v = kSwap ? rex::byte_swap(src[i]) : src[i];
    if ((shadow[i] != v) == kChanged) {
      return i;
    }
  }
  return count;
}
inline void CopyU32Inline(uint32_t* __restrict dst, const uint32_t* __restrict src, uint32_t n) {
  uint32_t k = 0;
#if REX_ARCH_ARM64
  for (; k + 8 <= n; k += 8) {
    const uint32x4_t v0 = vld1q_u32(src + k);
    const uint32x4_t v1 = vld1q_u32(src + k + 4);
    vst1q_u32(dst + k, v0);
    vst1q_u32(dst + k + 4, v1);
  }
  if (k + 4 <= n) {
    vst1q_u32(dst + k, vld1q_u32(src + k));
    k += 4;
  }
#endif
  for (; k < n; ++k) {
    dst[k] = src[k];
  }
}

#if REX_ARCH_ARM64
// Advances `end` in 4-word (16-byte) steps while copying changed registers into `shadow` in pure 64-bit GPRs
// (zero Cortex-A57 vminvq_u32/vmaxvq_u32 SIMD-to-GPR cross-domain stalls).
// - is_float_const == true: stops only when all 4 words of the vec4 match shadow (coalesces partial vec4 updates).
// - is_float_const == false: stops when any word in the 4-word group matches shadow.
template <bool kSwap>
inline uint32_t CopyChangedRun4Arm64(uint32_t* __restrict shadow, const uint32_t* __restrict base,
                                     uint32_t end, uint32_t num_registers, bool is_float_const) {
  if (is_float_const) {
    for (; end + 4 <= num_registers; end += 4) {
      uint64_t v0, v1, c0, c1;
      std::memcpy(&v0, base + end, 8);
      std::memcpy(&v1, base + end + 2, 8);
      if constexpr (kSwap) {
        v0 = ByteSwap32x2(v0);
        v1 = ByteSwap32x2(v1);
      }
      std::memcpy(&c0, shadow + end, 8);
      std::memcpy(&c1, shadow + end + 2, 8);
      if (((v0 ^ c0) | (v1 ^ c1)) == 0) {
        break;
      }
      std::memcpy(shadow + end, &v0, 8);
      std::memcpy(shadow + end + 2, &v1, 8);
    }
  } else {
    for (; end + 4 <= num_registers; end += 4) {
      uint64_t v0, v1, c0, c1;
      std::memcpy(&v0, base + end, 8);
      std::memcpy(&v1, base + end + 2, 8);
      if constexpr (kSwap) {
        v0 = ByteSwap32x2(v0);
        v1 = ByteSwap32x2(v1);
      }
      std::memcpy(&c0, shadow + end, 8);
      std::memcpy(&c1, shadow + end + 2, 8);
      const uint64_t d0 = v0 ^ c0;
      const uint64_t d1 = v1 ^ c1;
      if (uint32_t(d0) == 0 || uint32_t(d0 >> 32) == 0 ||
          uint32_t(d1) == 0 || uint32_t(d1 >> 32) == 0) {
        break;
      }
      std::memcpy(shadow + end, &v0, 8);
      std::memcpy(shadow + end + 2, &v1, 8);
    }
  }
  return end;
}

// Single-pass ARM64 fused diff + copy into both `shadow` and `dst` (eliminates Pass 3 re-read of shadow).
template <bool kSwap>
[[gnu::always_inline]] inline uint32_t CopyChangedRun4FusedArm64(uint32_t* __restrict shadow,
                                                                 uint32_t* __restrict dst,
                                                                 const uint32_t* __restrict base,
                                                                 uint32_t start,
                                                                 uint32_t num_registers,
                                                                 bool is_float_const) {
  uint32_t end = start;
  if (is_float_const) {
    for (; end + 4 <= num_registers; end += 4) {
      uint64_t v0, v1, c0, c1;
      std::memcpy(&v0, base + end, 8);
      std::memcpy(&v1, base + end + 2, 8);
      if constexpr (kSwap) {
        v0 = ByteSwap32x2(v0);
        v1 = ByteSwap32x2(v1);
      }
      std::memcpy(&c0, shadow + end, 8);
      std::memcpy(&c1, shadow + end + 2, 8);
      if (((v0 ^ c0) | (v1 ^ c1)) == 0) {
        break;
      }
      std::memcpy(shadow + end, &v0, 8);
      std::memcpy(shadow + end + 2, &v1, 8);
      std::memcpy(dst + (end - start), &v0, 8);
      std::memcpy(dst + (end - start) + 2, &v1, 8);
    }
  } else {
    for (; end + 4 <= num_registers; end += 4) {
      uint64_t v0, v1, c0, c1;
      std::memcpy(&v0, base + end, 8);
      std::memcpy(&v1, base + end + 2, 8);
      if constexpr (kSwap) {
        v0 = ByteSwap32x2(v0);
        v1 = ByteSwap32x2(v1);
      }
      std::memcpy(&c0, shadow + end, 8);
      std::memcpy(&c1, shadow + end + 2, 8);
      const uint64_t d0 = v0 ^ c0;
      const uint64_t d1 = v1 ^ c1;
      if (uint32_t(d0) == 0 || uint32_t(d0 >> 32) == 0 ||
          uint32_t(d1) == 0 || uint32_t(d1 >> 32) == 0) {
        break;
      }
      std::memcpy(shadow + end, &v0, 8);
      std::memcpy(shadow + end + 2, &v1, 8);
      std::memcpy(dst + (end - start), &v0, 8);
      std::memcpy(dst + (end - start) + 2, &v1, 8);
    }
  }
  return end;
}
#endif

[[gnu::always_inline]] inline bool IsDeadFlushRegister(uint32_t index) noexcept {
  return index == XE_GPU_REG_VGT_EVENT_INITIATOR || (index >= 0x5000 && index <= 0x5002);
}

[[gnu::always_inline]] inline bool IsDeadRecordRegister(uint32_t index) noexcept {
  if (index < 0x2000) {
    return index < 0x1800 || index >= 0x1A00;
  }
  return IsDeadFlushRegister(index);
}
}  // namespace

static_assert(XE_GPU_REG_SCRATCH_REG7 < 0x2000 && XE_GPU_REG_SCRATCH_UMSK < 0x2000 &&
                  XE_GPU_REG_SCRATCH_ADDR < 0x2000 && XE_GPU_REG_COHER_STATUS_HOST < 0x2000 &&
                  XE_GPU_REG_DC_LUT_30_COLOR < 0x2000 &&
                  XE_GPU_REG_VGT_EVENT_INITIATOR >= 0x2000 &&
                  XE_GPU_REG_VGT_DRAW_INITIATOR < 0x2200,
              "fast-path >= 0x2000 (excluding VGT_EVENT..VGT_DRAW) assumes all other side-effect/scratch/always-matters registers are < 0x2000");

void CommandProcessor::FlushPendingScratchWrites() {
  uint32_t pending = decode_pending_scratch_;
  if (!pending) {
    return;
  }
  decode_pending_scratch_ = 0;
  RecordWords& words = record_batch_->words;
  uint32_t scratch;
  while (rex::bit_scan_forward(pending, &scratch)) {
    pending &= ~(UINT32_C(1) << scratch);
    const uint32_t index = XE_GPU_REG_SCRATCH_REG0 + scratch;
    uint32_t* dst = words.Alloc(3);
    dst[0] = kRecordOne;
    dst[1] = index;
    dst[2] = decode_register_file_->values[index];
    decode_scratch_recorded_.store(decode_scratch_recorded_.load(std::memory_order_relaxed) + 1,
                                   std::memory_order_relaxed);
  }
}

namespace {
// gpu_replay_floor_probe (decoder thread only, unsplit decoding).
struct ReplayProbeIb {
  // The last execution's hash: the buffer's bytes, then those of the buffers
  // it called at its capture, in call order.
  uint64_t hash = 0;
  // The capture, valid while the hash and the entry state match it.
  uint64_t capture_hash = 0;
  uint64_t entry_bin_select = 0, entry_bin_mask = 0;
  bool entry_select_all = false;
  bool skippable = false;
  uint32_t drawn_draws = 0;
  std::vector<std::pair<uint32_t, uint32_t>> nested;
  std::vector<std::pair<uint32_t, uint32_t>> exit_registers;
  uint64_t exit_bin_select = 0, exit_bin_mask = 0;
  Shader* exit_vertex_shader = nullptr;
  Shader* exit_pixel_shader = nullptr;
  // Split decoding (mode 3): the record entries the buffer appended, and the
  // decoder's last shader load of each type at the buffer's end.
  std::vector<uint32_t> words;
  bool words_ok = false;
  bool exit_shader_valid[2] = {};
  uint64_t exit_shader_hash[2] = {};
  uint32_t exit_shader_dwords[2] = {};
};
struct ReplayProbeCapture {
  bool skippable = true;
  // Split decoding: entries appended so far (earlier batches) and where the
  // capture starts in the current batch; false once a call is recorded.
  std::vector<uint32_t> words;
  size_t word_offset = 0;
  bool words_ok = true;
  uint32_t generation = 0;
  std::vector<uint32_t> touched_generation;
  std::vector<uint32_t> touched;
  std::vector<std::pair<uint32_t, uint32_t>> nested;
};
struct ReplayProbe {
  std::unordered_map<uint64_t, ReplayProbeIb> ibs;
  // Buffers being captured, outermost first; `capturing` is whether any is.
  std::vector<ReplayProbeCapture> levels;
  uint32_t active = 0;
  bool capturing = false;
  // Enclosing buffers that repeated: a draw counts once, in the outermost
  // repeating buffer around it.
  uint32_t repeat_depth = 0;
  // Drawn draws of skipped buffers (they count in their callers' draws).
  uint64_t replayed_draws = 0;
  // LOAD_ALU_CONSTANT sources: the data hash at the last load and the swap
  // count it was last used in.
  struct ConstantSource {
    uint64_t hash = 0;
    uint32_t swap = UINT32_MAX;
  };
  std::unordered_map<uint64_t, ConstantSource> constant_sources;
};
ReplayProbe replay_probe;

void ReplayProbeMarkUnskippable() {
  for (uint32_t level = 0; level < replay_probe.active; ++level) {
    replay_probe.levels[level].skippable = false;
  }
}

void ReplayProbeTouch(uint32_t start_index, uint32_t count) {
  if (uint64_t(start_index) + count > RegisterFile::kRegisterCount) {
    ReplayProbeMarkUnskippable();
    return;
  }
  for (uint32_t level = 0; level < replay_probe.active; ++level) {
    ReplayProbeCapture& capture = replay_probe.levels[level];
    if (capture.touched_generation.empty()) {
      capture.touched_generation.resize(RegisterFile::kRegisterCount);
    }
    uint32_t* generations = capture.touched_generation.data();
    for (uint32_t i = start_index; i < start_index + count; ++i) {
      if (generations[i] != capture.generation) {
        generations[i] = capture.generation;
        capture.touched.push_back(i);
      }
    }
  }
}

// Whether a register was written inside the innermost open capture (or no
// capture is open): a capture may elide or merge against it, since a replay
// of the capture sets it itself.
bool ReplayProbeWritten(uint32_t index) {
  if (!replay_probe.active) return true;
  const ReplayProbeCapture& capture = replay_probe.levels[replay_probe.active - 1];
  return index < capture.touched_generation.size() &&
         capture.touched_generation[index] == capture.generation;
}

// Returns the new capture's level; levels may move when a nested one starts.
uint32_t ReplayProbeBegin() {
  if (replay_probe.levels.size() <= replay_probe.active) {
    replay_probe.levels.emplace_back();
  }
  const uint32_t level = replay_probe.active++;
  ReplayProbeCapture& capture = replay_probe.levels[level];
  replay_probe.capturing = true;
  capture.skippable = true;
  if (!++capture.generation) {
    std::fill(capture.touched_generation.begin(), capture.touched_generation.end(), 0);
    capture.generation = 1;
  }
  capture.touched.clear();
  capture.nested.clear();
  capture.words.clear();
  capture.word_offset = 0;
  capture.words_ok = true;
  return level;
}

uint64_t ReplayProbeHash(memory::Memory* memory, uint32_t ptr, uint32_t count,
                         const std::vector<std::pair<uint32_t, uint32_t>>& nested) {
  uint64_t hash = XXH3_64bits(memory->TranslatePhysical(ptr), size_t(count) * sizeof(uint32_t));
  for (const auto& [nested_ptr, nested_count] : nested) {
    hash = XXH3_64bits_withSeed(memory->TranslatePhysical(nested_ptr),
                                size_t(nested_count) * sizeof(uint32_t), hash);
  }
  return hash;
}

// gpu_trace_ib_writers: buffers watched, by page; the callback runs on the
// writing guest thread.
struct IbWriterTrace {
  std::mutex mutex;
  // Page -> (buffer address << 32 | bytes), depth in the top bit of bytes.
  std::unordered_map<uint32_t, uint64_t> pages;
  std::unordered_map<uint64_t, bool> watched;
  uint32_t watched_lists = 0, watched_outer = 0;
  std::unordered_map<uint64_t, uint32_t> logged;
  std::atomic<uint32_t> logs{0};
  std::atomic<uint32_t> swaps{0};
  // gpu_trace_ib_writers_rearm: written watched pages to watch again.
  std::vector<uint32_t> rearm_pages;
  std::atomic<bool> rearm_pending{false};
};
IbWriterTrace ib_writer_trace;

void LogIbWrite(void*, uint32_t physical_address, uint32_t length, bool is_write) {
  if (!is_write) {
    return;
  }
  const auto* thread_state = runtime::ThreadState::Get();
  const PPCContext* context = thread_state ? thread_state->context() : nullptr;
  const uint32_t lr = context ? uint32_t(context->lr) : 0u;
  uint64_t buffer = 0;
  uint32_t count = 0;
  const bool rearm = REXCVAR_GET(gpu_trace_ib_writers_rearm);
  {
    std::lock_guard<std::mutex> lock(ib_writer_trace.mutex);
    auto it = ib_writer_trace.pages.find(physical_address >> 12);
    if (it != ib_writer_trace.pages.end()) {
      buffer = it->second;
      if (rearm && ib_writer_trace.rearm_pages.size() < 65536) {
        ib_writer_trace.rearm_pages.push_back(physical_address >> 12);
        ib_writer_trace.rearm_pending.store(true, std::memory_order_release);
      }
    }
    // Each writer once per buffer, then every 64th write.
    count = ib_writer_trace.logged[(uint64_t(lr) << 32) ^ buffer]++;
  }
  // DL-0.1: the writer's class by the guest code its lr is in (fixup, stream
  // load, clone or other), counted per window by the D3D census.
  if (buffer && rex::system::d3d_census::Enabled()) {
    rex::system::d3d_census::NoteBufferWrite(uint32_t(buffer >> 32),
                                             (buffer & 0x80000000u) != 0,
                                             rex::system::d3d_census::ClassifyWriter(lr), lr);
  }
  if ((count && count % 64) ||
      ib_writer_trace.logs.fetch_add(1, std::memory_order_relaxed) >= 4000) {
    return;
  }
  REXGPU_INFO(
      "IB writer: {} {:08X}+{:X} page {:08X}+{:X} written at {:08X} (write {}) in swap {} by "
      "thread 0x{:X}, guest lr {:08X} r3 {:08X} r4 {:08X} r31 {:08X}",
      (buffer & 0x80000000u) ? "list" : "outer", uint32_t(buffer >> 32),
      uint32_t(buffer) & 0x7FFFFFFFu, physical_address, length,
      memory::CurrentAccessFaultVirtualAddress(), count + 1,
      ib_writer_trace.swaps.load(std::memory_order_relaxed), rex::thread::current_thread_id(), lr,
      context ? context->r3.u32 : 0u, context ? context->r4.u32 : 0u,
      context ? context->r31.u32 : 0u);
}

int64_t ReplayProbeNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

uint32_t CommandProcessor::Fh1SceneWindowRegister(uint32_t index, uint32_t value,
                                                  uint32_t surface_info) const {
  const uint32_t size = fh1_scene_size_.load(std::memory_order_relaxed);
  const uint32_t width = size & 0xFFFF, height = size >> 16;
  if (!size || (surface_info & 0x3FFF) != width) return value;
  // The 720p bands are rows 0-256, 256-512 and 512-720 (0-512 and 512-720
  // with 2x MSAA); the scaled bands never share those values.
  const auto row = [height](uint32_t y, bool bottom) {
    if (y == 256 || y == 512) return y * height / 720;
    return bottom && y == 720 ? height : y;
  };
  switch (index) {
    case XE_GPU_REG_PA_SC_WINDOW_OFFSET: {
      const int32_t y = int32_t(value << 1) >> 17;
      if (y != -256 && y != -512) return value;
      const int32_t scaled = y * int32_t(height) / 720;
      return (value & ~(0x7FFFu << 16)) | ((uint32_t(scaled) & 0x7FFF) << 16);
    }
    case XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL:
      return (value & ~(0x3FFFu << 16)) | (row((value >> 16) & 0x3FFF, false) << 16);
    case XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR: {
      const uint32_t x = value & 0x7FFF;
      return (value & ~0x3FFF7FFFu) | (x == 1280 ? width : x) |
             (row((value >> 16) & 0x3FFF, true) << 16);
    }
    default:
      return value;
  }
}

void CommandProcessor::PacketWriteRegister(uint32_t index, uint32_t value) {
  if (decoder_capture_hook_) [[unlikely]] {
    OnDecoderRegisterWrite(index, 1);
  }
  if (index >= XE_GPU_REG_PA_SC_WINDOW_OFFSET && index <= XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR &&
      fh1_scene_size_.load(std::memory_order_relaxed)) [[unlikely]] {
    value = Fh1SceneWindowRegister(index, value, decode_regs().values[XE_GPU_REG_RB_SURFACE_INFO]);
  }
  bool may_elide = true;
  if (replay_probe.capturing) [[unlikely]] {
    may_elide = ReplayProbeWritten(index);
    ReplayProbeTouch(index, 1);
  }
  if (!record_split_) {
    WriteRegister(index, value);
    return;
  }
  // All side-effect/scratch/always-matters registers are < 0x2200 (static_assert above).
  if (index >= 0x2200 && index < RegisterFile::kRegisterCount) [[likely]] {
    uint32_t& slot = decode_register_file_->values[index];
    const bool dirty = RegShadowDirty(index);
    if (elide_unchanged_registers_ && may_elide && !dirty && slot == value) {
      return;
    }
    slot = value;
    if (dirty) ClearRegShadowDirty(index);
    if (SkipsDeadFlushRegisters() && IsDeadFlushRegister(index)) {
      return;
    }
    uint32_t* dst = record_batch_->words.Alloc(3);
    dst[0] = kRecordOne;
    dst[1] = index;
    dst[2] = value;
    return;
  }
  if (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) {
    const uint32_t scratch = index - XE_GPU_REG_SCRATCH_REG0;
    if (record_cost_enabled_) [[unlikely]] {
      decode_scratch_writes_.store(decode_scratch_writes_.load(std::memory_order_relaxed) + 1,
                                   std::memory_order_relaxed);
    }
    if (coalesce_scratch_ &&
        !((decode_register_file_->values[XE_GPU_REG_SCRATCH_UMSK] >> scratch) & 1)) {
      // No write back: only the register holds it, and nothing on the
      // recorder reads it before the pending value is recorded.
      decode_register_file_->values[index] = value;
      decode_pending_scratch_ |= UINT32_C(1) << scratch;
      return;
    }
    FlushPendingScratchWrites();
    if (record_cost_enabled_) [[unlikely]] {
      decode_scratch_recorded_.store(decode_scratch_recorded_.load(std::memory_order_relaxed) + 1,
                                     std::memory_order_relaxed);
    }
    if (decode_time_callbacks_ && ((decode_register_file_->values[XE_GPU_REG_SCRATCH_UMSK] >> scratch) & 1)) {
      // gpu_decode_time_callbacks: the write-back now (the recorder's WriteRegister then skips it).
      RecordLagGuard();
      const uint32_t mem_addr = decode_register_file_->values[XE_GPU_REG_SCRATCH_ADDR] + scratch * 4;
      memory::store_and_swap<uint32_t>(memory_->TranslatePhysical(mem_addr), value);
      system::SignalGpuWrite();
      ++decode_time_writebacks_;
    }
  } else if (index == XE_GPU_REG_SCRATCH_UMSK || index == XE_GPU_REG_SCRATCH_ADDR) {
    FlushPendingScratchWrites();
  }
  if (elide_unchanged_registers_ && may_elide && index < RegisterFile::kRegisterCount &&
      !RegShadowDirty(index) && decode_register_file_->values[index] == value &&
      !RegisterWriteAlwaysMatters(index)) {
    // The recorder's register file already holds this value.
    return;
  }
  if (index < RegisterFile::kRegisterCount) {
    uint32_t shadow_value = value;
    if (index == XE_GPU_REG_COHER_STATUS_HOST) {
      // As CommandProcessor::WriteRegister: dirty until WAIT_REG_MEM syncs.
      shadow_value |= UINT32_C(0x80000000);
    }
    decode_register_file_->values[index] = shadow_value;
    ClearRegShadowDirty(index);
  } else {
    decode_extended_register_values_.insert_or_assign(index, value);
  }
  if ((SkipsDeadRecordRegisters() && IsDeadRecordRegister(index)) ||
      (SkipsDeadFlushRegisters() && IsDeadFlushRegister(index))) {
    return;
  }
  uint32_t* dst = record_batch_->words.Alloc(3);
  dst[0] = kRecordOne;
  dst[1] = index;
  dst[2] = value;
}

void CommandProcessor::PacketWriteRegistersFromMem(uint32_t start_index, const uint32_t* base,
                                                   uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  if (decoder_capture_hook_) [[unlikely]] {
    OnDecoderRegisterWrite(start_index, num_registers);
  }
  // set_fh1_scene_size: a run through the window registers is rewritten in
  // a copy (base is guest memory, big-endian).
  uint32_t scene_run[32];
  if (start_index <= XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR &&
      start_index + num_registers > XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
      fh1_scene_size_.load(std::memory_order_relaxed)) [[unlikely]] {
    if (num_registers > 32) {
      // A long run: write it in three parts around the window registers.
      const uint32_t window = XE_GPU_REG_PA_SC_WINDOW_OFFSET;
      const uint32_t window_end = XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR + 1;
      const uint32_t end = start_index + num_registers;
      const uint32_t first = std::max(start_index, window);
      const uint32_t last = std::min(end, window_end);
      if (first > start_index) PacketWriteRegistersFromMem(start_index, base, first - start_index);
      PacketWriteRegistersFromMem(first, base + (first - start_index), last - first);
      if (end > last) PacketWriteRegistersFromMem(last, base + (last - start_index), end - last);
      return;
    }
    uint32_t surface_info = decode_regs().values[XE_GPU_REG_RB_SURFACE_INFO];
    for (uint32_t i = 0; i < num_registers; ++i) {
      const uint32_t index = start_index + i;
      uint32_t value = rex::byte_swap(base[i]);
      if (index == XE_GPU_REG_RB_SURFACE_INFO) surface_info = value;
      if (index >= XE_GPU_REG_PA_SC_WINDOW_OFFSET && index <= XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR) {
        value = Fh1SceneWindowRegister(index, value, surface_info);
      }
      scene_run[i] = rex::byte_swap(value);
    }
    base = scene_run;
  }
  bool run_may_elide = true;
  if (replay_probe.capturing) [[unlikely]] {
    for (uint32_t i = 0; i < num_registers && run_may_elide; ++i) {
      run_may_elide = ReplayProbeWritten(start_index + i);
    }
    ReplayProbeTouch(start_index, num_registers);
  }
  if (!record_split_) {
    WriteRegistersFromMem(start_index, const_cast<uint32_t*>(base), num_registers);
    return;
  }
  // Fast path for single-register Type-0 packets in the state/constant range (>= 0x2000):
  // skips scratch checks, prefetch loops, wide scan dispatch, and memcpy overhead.
  if (num_registers == 1 && start_index >= 0x2000 && start_index < RegisterFile::kRegisterCount) {
    const uint32_t value = rex::byte_swap(base[0]);
    uint32_t& slot = decode_register_file_->values[start_index];
    if (elide_unchanged_registers_ && run_may_elide) {
      if (record_cost_enabled_) [[unlikely]] {
        decode_source_runs_.store(decode_source_runs_.load(std::memory_order_relaxed) + 1,
                                  std::memory_order_relaxed);
      }
      if (!RegShadowDirty(start_index) && slot == value &&
          !(start_index >= XE_GPU_REG_VGT_EVENT_INITIATOR &&
            start_index <= XE_GPU_REG_VGT_DRAW_INITIATOR)) {
        return;
      }
      if (record_cost_enabled_) [[unlikely]] {
        decode_sub_runs_.store(decode_sub_runs_.load(std::memory_order_relaxed) + 1,
                               std::memory_order_relaxed);
      }
    }
    slot = value;
    ClearRegShadowDirty(start_index);
    if (SkipsDeadFlushRegisters() && IsDeadFlushRegister(start_index)) {
      return;
    }
    if (start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
        start_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
      RecordRegisterRun(start_index, 1);
      return;
    }
    RecordWords& words = record_batch_->words;
    uint32_t* dst = words.Alloc(3);
    dst[0] = kRecordOne;
    dst[1] = start_index;
    dst[2] = value;
    if (words.size() >= 65536) {
      PublishRecordBatch();
    }
    return;
  }
  // All side-effect/scratch/always-matters registers are < 0x2200 (static_assert above).
  const bool sin_efectos_laterales =
      start_index >= 0x2200 && uint64_t(start_index) + num_registers <= RegisterFile::kRegisterCount;
  if (!sin_efectos_laterales) {
    if (decode_pending_scratch_ && start_index <= XE_GPU_REG_SCRATCH_REG7 &&
        uint64_t(start_index) + num_registers > XE_GPU_REG_SCRATCH_UMSK) {
      FlushPendingScratchWrites();
    }
    if (decode_time_callbacks_ && start_index <= XE_GPU_REG_SCRATCH_REG7 &&
        uint64_t(start_index) + num_registers > XE_GPU_REG_SCRATCH_REG0 &&
        uint64_t(start_index) + num_registers <= RegisterFile::kRegisterCount) {
      // gpu_decode_time_callbacks: a run over the scratch registers goes one register at a time, so each write-back is
      // stored by the decoder (the recorder no longer stores them; without this the decoder's own WAIT_REG_MEM for the
      // write-back never ended and the game stalled at start-up, 2026-11-14).
      for (uint32_t i = 0; i < num_registers; ++i) {
        PacketWriteRegister(start_index + i, memory::load_and_swap<uint32_t>(base + i));
      }
      return;
    }
    if (uint64_t(start_index) + num_registers > RegisterFile::kRegisterCount) {
      // Out of the register file: one at a time, as the unsplit path does.
      for (uint32_t i = 0; i < num_registers; ++i) {
        PacketWriteRegister(start_index + i, memory::load_and_swap<uint32_t>(base + i));
      }
      return;
    }
  }
  if (elide_unchanged_registers_ && run_may_elide && !RangeShadowDirty(start_index, num_registers)) {
    // Record only the sub-runs that change a register (or whose write always
    // matters); the rest would leave the recorder's register file as it is.
    uint32_t* shadow = decode_register_file_->values + start_index;
    // Prefetch upcoming cache lines for larger runs (first line is already adjacent to the packet header).
    if (num_registers > 16) {
      for (uint32_t k = 16; k < num_registers && k < 128; k += 16) {
        __builtin_prefetch(base + k);
      }
    }
    uint32_t i = 0;
    if (record_cost_enabled_) [[unlikely]] {
      decode_source_runs_.store(decode_source_runs_.load(std::memory_order_relaxed) + 1,
                                std::memory_order_relaxed);
    }
    if (compare_runs_wide_ &&
        (sin_efectos_laterales || !RunHasRegisterWriteAlwaysMatters(start_index, start_index + num_registers))) {
      // Single-pass changed-run scan: finds each changed sub-run and writes swapped words into shadow in one pass.
#if REX_ARCH_ARM64
      const bool is_float_const =
          merge_constant_runs_ && start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
          start_index + num_registers - 1 <= XE_GPU_REG_SHADER_CONSTANT_511_W;
#endif
      i = FindRegisterChange<true>(shadow, base, 0, num_registers);
      while (i < num_registers) {
        uint32_t end = i;
#if REX_ARCH_ARM64
        end = CopyChangedRun4Arm64<true>(shadow, base, end, num_registers, is_float_const);
#endif
        while (end < num_registers) {
          const uint32_t val = rex::byte_swap(base[end]);
          if (shadow[end] == val) {
            break;
          }
          shadow[end] = val;
          ++end;
        }
        if (record_cost_enabled_) [[unlikely]] {
          decode_sub_runs_.store(decode_sub_runs_.load(std::memory_order_relaxed) + 1,
                                 std::memory_order_relaxed);
        }
        RecordRegisterRun(start_index + i, end - i);
        i = FindRegisterChange<true>(shadow, base, end, num_registers);
      }
      return;
    }
    while (i < num_registers) {
      const uint32_t swapped = rex::byte_swap(base[i]);
      if (shadow[i] == swapped && !RegisterWriteAlwaysMatters(start_index + i)) {
        ++i;
        continue;
      }
      uint32_t end = i;
      shadow[end++] = swapped;
      while (end < num_registers) {
        const uint32_t next_val = rex::byte_swap(base[end]);
        if (shadow[end] == next_val && !RegisterWriteAlwaysMatters(start_index + end)) {
          break;
        }
        shadow[end++] = next_val;
      }
      if (start_index + i <= XE_GPU_REG_COHER_STATUS_HOST &&
          start_index + end > XE_GPU_REG_COHER_STATUS_HOST) {
        decode_register_file_->values[XE_GPU_REG_COHER_STATUS_HOST] |= UINT32_C(0x80000000);
      }
      if (record_cost_enabled_) [[unlikely]] {
        decode_sub_runs_.store(decode_sub_runs_.load(std::memory_order_relaxed) + 1,
                               std::memory_order_relaxed);
      }
      RecordRegisterRun(start_index + i, end - i);
      i = end;
    }
    return;
  }
  memory::copy_and_swap(decode_register_file_->values + start_index, base, num_registers);
  ClearRangeShadowDirty(start_index, num_registers);
  if (!sin_efectos_laterales && start_index <= XE_GPU_REG_COHER_STATUS_HOST &&
      start_index + num_registers > XE_GPU_REG_COHER_STATUS_HOST) {
    decode_register_file_->values[XE_GPU_REG_COHER_STATUS_HOST] |= UINT32_C(0x80000000);
  }
  RecordRegisterRun(start_index, num_registers);
}

[[gnu::hot]] void CommandProcessor::PacketWriteRegistersHost(uint32_t start_index,
                                                             const uint32_t* base,
                                                             uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  if (decoder_capture_hook_) [[unlikely]] {
    OnDecoderRegisterWrite(start_index, num_registers);
  }
  if (replay_probe.capturing) [[unlikely]] {
    ReplayProbeTouch(start_index, num_registers);
  }
  if (!record_split_) {
    WriteRegistersHost(start_index, base, num_registers);
    return;
  }
  if (num_registers == 1 && start_index >= 0x2000 && start_index < RegisterFile::kRegisterCount) {
    const uint32_t value = base[0];
    uint32_t& slot = decode_register_file_->values[start_index];
    if (elide_unchanged_registers_) {
      if (!RegShadowDirty(start_index) && slot == value &&
          !(start_index >= XE_GPU_REG_VGT_EVENT_INITIATOR &&
            start_index <= XE_GPU_REG_VGT_DRAW_INITIATOR)) {
        return;
      }
    }
    slot = value;
    ClearRegShadowDirty(start_index);
    if (SkipsDeadFlushRegisters() && IsDeadFlushRegister(start_index)) {
      return;
    }
    if (start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
        start_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
      RecordRegisterRun(start_index, 1);
      return;
    }
    RecordWords& words = record_batch_->words;
    uint32_t* dst = words.Alloc(3);
    dst[0] = kRecordOne;
    dst[1] = start_index;
    dst[2] = value;
    if (words.size() >= 65536) {
      PublishRecordBatch();
    }
    return;
  }
  const bool sin_efectos_laterales =
      start_index >= 0x2000 && uint64_t(start_index) + num_registers <= RegisterFile::kRegisterCount &&
      (start_index + num_registers <= XE_GPU_REG_VGT_EVENT_INITIATOR ||
       start_index > XE_GPU_REG_VGT_DRAW_INITIATOR);
  if (!sin_efectos_laterales) {
    if (decode_pending_scratch_ && start_index <= XE_GPU_REG_SCRATCH_REG7 &&
        uint64_t(start_index) + num_registers > XE_GPU_REG_SCRATCH_UMSK) {
      FlushPendingScratchWrites();
    }
    if ((decode_time_callbacks_ && start_index <= XE_GPU_REG_SCRATCH_REG7 &&
         uint64_t(start_index) + num_registers > XE_GPU_REG_SCRATCH_REG0 &&
         uint64_t(start_index) + num_registers <= RegisterFile::kRegisterCount) ||
        uint64_t(start_index) + num_registers > RegisterFile::kRegisterCount) {
      for (uint32_t i = 0; i < num_registers; ++i) {
        PacketWriteRegister(start_index + i, base[i]);
      }
      return;
    }
  }
  if (elide_unchanged_registers_ && !RangeShadowDirty(start_index, num_registers)) {
    uint32_t* shadow = decode_register_file_->values + start_index;
    if (sin_efectos_laterales && num_registers <= 4) {
      uint32_t i = 0;
      while (i < num_registers) {
        const uint32_t v = base[i];
        if (shadow[i] == v) {
          ++i;
          continue;
        }
        uint32_t end = i;
        shadow[end++] = v;
        while (end < num_registers) {
          const uint32_t nv = base[end];
          if (shadow[end] == nv) {
            break;
          }
          shadow[end++] = nv;
        }
        RecordRegisterRun(start_index + i, end - i);
        i = end;
      }
      return;
    }
    if (compare_runs_wide_ &&
        (sin_efectos_laterales || !RunHasRegisterWriteAlwaysMatters(start_index, start_index + num_registers))) {
      if (num_registers > 16) {
        for (uint32_t k = 16; k < num_registers && k < 128; k += 16) {
          __builtin_prefetch(base + k);
        }
      }
#if REX_ARCH_ARM64
      const bool is_float_const =
          merge_constant_runs_ && start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
          start_index + num_registers - 1 <= XE_GPU_REG_SHADER_CONSTANT_511_W;
#endif
      uint32_t i = FindRegisterChange<true, false>(shadow, base, 0, num_registers);
#if REX_ARCH_ARM64
      if (i < num_registers && !replay_probe.capturing) {
        constexpr uint32_t kConstantRunMergeGap = 16;
        RecordWords& words = record_batch_->words;
        while (i < num_registers) {
          const uint32_t run_reg = start_index + i;
          bool merged = false;
          if (is_float_const && last_constant_run_batch_ == record_batch_.get() &&
              last_constant_run_end_ == words.size()) {
            const uint32_t prev_end =
                words[last_constant_run_offset_ + 1] + words[last_constant_run_offset_ + 2];
            if (run_reg >= prev_end && run_reg - prev_end <= kConstantRunMergeGap &&
                !RangeShadowDirty(prev_end, run_reg - prev_end)) {
              const uint32_t gap = run_reg - prev_end;
              words.Reserve(words.size() + gap + (num_registers - i));
              uint32_t* dst_gap = words.buf + words.len;
              if (gap) {
                CopyU32Inline(dst_gap, decode_register_file_->values + prev_end, gap);
              }
              uint32_t* dst = dst_gap + gap;
              uint32_t end =
                  CopyChangedRun4FusedArm64<false>(shadow, dst, base, i, num_registers, true);
              while (end < num_registers) {
                const uint32_t val = base[end];
                if (shadow[end] == val) break;
                shadow[end] = val;
                dst[end - i] = val;
                ++end;
              }
              const uint32_t run_len = end - i;
              words.len += gap + run_len;
              words[last_constant_run_offset_ + 2] += gap + run_len;
              last_constant_run_end_ = words.len;
              if (words.len >= 65536) PublishRecordBatch();
              i = FindRegisterChange<true, false>(shadow, base, end, num_registers);
              merged = true;
            }
          }
          if (!merged) {
            words.Reserve(words.size() + 3 + (num_registers - i));
            const size_t offset = words.len;
            uint32_t* hdr = words.buf + offset;
            uint32_t* dst = hdr + 3;
            uint32_t end = CopyChangedRun4FusedArm64<false>(shadow, dst, base, i, num_registers,
                                                            is_float_const);
            while (end < num_registers) {
              const uint32_t val = base[end];
              if (shadow[end] == val) break;
              shadow[end] = val;
              dst[end - i] = val;
              ++end;
            }
            const uint32_t run_len = end - i;
            hdr[0] = kRecordRun;
            hdr[1] = run_reg;
            hdr[2] = run_len;
            words.len = offset + 3 + run_len;
            if (is_float_const) {
              last_constant_run_batch_ = record_batch_.get();
              last_constant_run_offset_ = offset;
              last_constant_run_end_ = words.len;
            }
            if (words.len >= 65536) PublishRecordBatch();
            i = FindRegisterChange<true, false>(shadow, base, end, num_registers);
          }
        }
        return;
      }
#endif
      while (i < num_registers) {
        uint32_t end = i;
#if REX_ARCH_ARM64
        end = CopyChangedRun4Arm64<false>(shadow, base, end, num_registers, is_float_const);
#endif
        while (end < num_registers) {
          const uint32_t val = base[end];
          if (shadow[end] == val) {
            break;
          }
          shadow[end] = val;
          ++end;
        }
        RecordRegisterRun(start_index + i, end - i);
        i = FindRegisterChange<true, false>(shadow, base, end, num_registers);
      }
      return;
    }
    uint32_t i = 0;
    while (i < num_registers) {
      const uint32_t val = base[i];
      if (shadow[i] == val && !RegisterWriteAlwaysMatters(start_index + i)) {
        ++i;
        continue;
      }
      uint32_t end = i;
      shadow[end++] = val;
      while (end < num_registers) {
        const uint32_t next_val = base[end];
        if (shadow[end] == next_val && !RegisterWriteAlwaysMatters(start_index + end)) {
          break;
        }
        shadow[end++] = next_val;
      }
      if (start_index + i <= XE_GPU_REG_COHER_STATUS_HOST &&
          start_index + end > XE_GPU_REG_COHER_STATUS_HOST) {
        decode_register_file_->values[XE_GPU_REG_COHER_STATUS_HOST] |= UINT32_C(0x80000000);
      }
      RecordRegisterRun(start_index + i, end - i);
      i = end;
    }
    return;
  }
  std::memcpy(decode_register_file_->values + start_index, base, size_t(num_registers) * sizeof(uint32_t));
  ClearRangeShadowDirty(start_index, num_registers);
  if (!sin_efectos_laterales && start_index <= XE_GPU_REG_COHER_STATUS_HOST &&
      start_index + num_registers > XE_GPU_REG_COHER_STATUS_HOST) {
    decode_register_file_->values[XE_GPU_REG_COHER_STATUS_HOST] |= UINT32_C(0x80000000);
  }
  RecordRegisterRun(start_index, num_registers);
}

[[gnu::hot]] void CommandProcessor::PacketWriteFloatConstantsHost(uint32_t start_index,
                                                                   const uint32_t* base,
                                                                   uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  if (decoder_capture_hook_ || replay_probe.capturing || !record_split_ ||
      !elide_unchanged_registers_) [[unlikely]] {
    PacketWriteRegistersHost(start_index, base, num_registers);
    return;
  }
  assert_true(start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
              start_index + num_registers - 1 <= XE_GPU_REG_SHADER_CONSTANT_511_W);
  uint32_t* const regs = decode_register_file_->values;
  uint32_t* const shadow = regs + start_index;
  if (RangeShadowDirty(start_index, num_registers)) {
    // D2: a packed replay wrote into this float range without updating shadow;
    // copy, clear exact dirty bits so subsequent draws elide normally, and emit.
    std::memcpy(shadow, base, size_t(num_registers) * sizeof(uint32_t));
    ClearRangeShadowDirty(start_index, num_registers);
    RecordRegisterRun(start_index, num_registers);
    return;
  }
  constexpr uint32_t kConstantRunMergeGap = 16;
  auto record_run = [&](uint32_t run_start, uint32_t run_len) {
    RecordWords& words = record_batch_->words;
    if (merge_constant_runs_ && last_constant_run_batch_ == record_batch_.get() &&
        last_constant_run_end_ == words.size()) {
      const uint32_t prev_end =
          words[last_constant_run_offset_ + 1] + words[last_constant_run_offset_ + 2];
      if (run_start >= prev_end && run_start - prev_end <= kConstantRunMergeGap &&
          !RangeShadowDirty(prev_end, run_start - prev_end)) {
        const uint32_t gap = run_start - prev_end;
        words.Reserve(words.size() + gap + run_len);
        uint32_t* dst = words.buf + words.len;
        if (gap) {
          CopyU32Inline(dst, regs + prev_end, gap);
        }
        const uint32_t rel = run_start - start_index;
        if (run_len <= 64) {
          CopyU32Inline(dst + gap, shadow + rel, run_len);
        } else {
          std::memcpy(dst + gap, shadow + rel, sizeof(uint32_t) * run_len);
        }
        words.len += gap + run_len;
        words[last_constant_run_offset_ + 2] += gap + run_len;
        last_constant_run_end_ = words.len;
        if (words.len >= 65536) {
          PublishRecordBatch();
        }
        return;
      }
    }
    const size_t offset = words.len;
    words.Reserve(offset + 3 + run_len);
    uint32_t* dst = words.buf + offset;
    dst[0] = kRecordRun;
    dst[1] = run_start;
    dst[2] = run_len;
    const uint32_t rel = run_start - start_index;
    if (run_len <= 64) {
      CopyU32Inline(dst + 3, shadow + rel, run_len);
    } else {
      std::memcpy(dst + 3, shadow + rel, sizeof(uint32_t) * run_len);
    }
    words.len = offset + 3 + run_len;
    last_constant_run_batch_ = record_batch_.get();
    last_constant_run_offset_ = offset;
    last_constant_run_end_ = words.len;
    if (words.len >= 65536) {
      PublishRecordBatch();
    }
  };
  if (num_registers == 4) {
    uint64_t s0, s1, b0, b1;
    std::memcpy(&s0, shadow, 8);
    std::memcpy(&s1, shadow + 2, 8);
    std::memcpy(&b0, base, 8);
    std::memcpy(&b1, base + 2, 8);
    if (((s0 ^ b0) | (s1 ^ b1)) == 0) {
      return;
    }
    std::memcpy(shadow, &b0, 8);
    std::memcpy(shadow + 2, &b1, 8);
    record_run(start_index, 4);
    return;
  }
  if (num_registers < 4) {
    uint32_t i = 0;
    while (i < num_registers) {
      if (shadow[i] == base[i]) {
        ++i;
        continue;
      }
      uint32_t end = i;
      shadow[end] = base[end];
      ++end;
      while (end < num_registers && shadow[end] != base[end]) {
        shadow[end] = base[end];
        ++end;
      }
      record_run(start_index + i, end - i);
      i = end;
    }
    return;
  }
  if (num_registers > 16) {
    for (uint32_t k = 16; k < num_registers && k < 128; k += 16) {
      __builtin_prefetch(base + k);
    }
  }
  uint32_t i = FindRegisterChange<true, false>(shadow, base, 0, num_registers);
#if REX_ARCH_ARM64
  while (i < num_registers) {
    const uint32_t run_reg = start_index + i;
    bool merged = false;
    {
      RecordWords& words = record_batch_->words;
      if (merge_constant_runs_ && last_constant_run_batch_ == record_batch_.get() &&
          last_constant_run_end_ == words.size()) {
        const uint32_t prev_end =
            words[last_constant_run_offset_ + 1] + words[last_constant_run_offset_ + 2];
        if (run_reg >= prev_end && run_reg - prev_end <= kConstantRunMergeGap &&
            !RangeShadowDirty(prev_end, run_reg - prev_end)) {
          const uint32_t gap = run_reg - prev_end;
          words.Reserve(words.size() + gap + (num_registers - i));
          uint32_t* dst_gap = words.buf + words.len;
          if (gap) {
            CopyU32Inline(dst_gap, regs + prev_end, gap);
          }
          uint32_t* dst = dst_gap + gap;
          uint32_t end =
              CopyChangedRun4FusedArm64<false>(shadow, dst, base, i, num_registers, true);
          while (end < num_registers) {
            const uint32_t val = base[end];
            if (shadow[end] == val) break;
            shadow[end] = val;
            dst[end - i] = val;
            ++end;
          }
          const uint32_t run_len = end - i;
          words.len += gap + run_len;
          words[last_constant_run_offset_ + 2] += gap + run_len;
          last_constant_run_end_ = words.len;
          if (words.len >= 65536) PublishRecordBatch();
          i = FindRegisterChange<true, false>(shadow, base, end, num_registers);
          merged = true;
        }
      }
    }
    if (!merged) {
      RecordWords& words = record_batch_->words;
      words.Reserve(words.size() + 3 + (num_registers - i));
      const size_t offset = words.len;
      uint32_t* hdr = words.buf + offset;
      uint32_t* dst = hdr + 3;
      uint32_t end =
          CopyChangedRun4FusedArm64<false>(shadow, dst, base, i, num_registers, true);
      while (end < num_registers) {
        const uint32_t val = base[end];
        if (shadow[end] == val) break;
        shadow[end] = val;
        dst[end - i] = val;
        ++end;
      }
      const uint32_t run_len = end - i;
      hdr[0] = kRecordRun;
      hdr[1] = run_reg;
      hdr[2] = run_len;
      words.len = offset + 3 + run_len;
      last_constant_run_batch_ = record_batch_.get();
      last_constant_run_offset_ = offset;
      last_constant_run_end_ = words.len;
      if (words.len >= 65536) PublishRecordBatch();
      i = FindRegisterChange<true, false>(shadow, base, end, num_registers);
    }
  }
#else
  while (i < num_registers) {
    uint32_t end = i;
    shadow[end] = base[end];
    ++end;
    while (end < num_registers && shadow[end] != base[end]) {
      shadow[end] = base[end];
      ++end;
    }
    record_run(start_index + i, end - i);
    i = FindRegisterChange<true, false>(shadow, base, end, num_registers);
  }
#endif
}

[[gnu::hot]] void CommandProcessor::PacketWriteRegistersFromMemFast(uint32_t start_index,
                                                                    const uint32_t* base,
                                                                    uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  if (num_registers == 1 && start_index >= 0x2000 && start_index < RegisterFile::kRegisterCount) {
    const uint32_t value = rex::byte_swap(base[0]);
    uint32_t& slot = decode_register_file_->values[start_index];
    const bool dirty = RegShadowDirty(start_index);
    if (!dirty && slot == value &&
        !(start_index >= XE_GPU_REG_VGT_EVENT_INITIATOR &&
          start_index <= XE_GPU_REG_VGT_DRAW_INITIATOR)) {
      return;
    }
    slot = value;
    if (dirty) ClearRegShadowDirty(start_index);
    if ((SkipsDeadRecordRegisters() && IsDeadRecordRegister(start_index)) ||
        (SkipsDeadFlushRegisters() && IsDeadFlushRegister(start_index))) {
      return;
    }
    if (start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
        start_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
      RecordRegisterRun(start_index, 1);
      return;
    }
    RecordWords& words = record_batch_->words;
    uint32_t* dst = words.Alloc(3);
    dst[0] = kRecordOne;
    dst[1] = start_index;
    dst[2] = value;
    if (words.size() >= 65536) {
      PublishRecordBatch();
    }
    return;
  }
  if (start_index < 0x2000 ||
      uint64_t(start_index) + num_registers > RegisterFile::kRegisterCount ||
      (start_index <= XE_GPU_REG_VGT_DRAW_INITIATOR &&
       start_index + num_registers > XE_GPU_REG_VGT_EVENT_INITIATOR)) {
    PacketWriteRegistersFromMem(start_index, base, num_registers);
    return;
  }
  uint32_t* shadow = decode_register_file_->values + start_index;
  if (RangeShadowDirty(start_index, num_registers)) {
    // D2/D3: never elide against stale shadow registers touched by packed replay;
    // update shadow and clear exact dirty bits so subsequent draws elide normally.
    memory::copy_and_swap(shadow, base, num_registers);
    ClearRangeShadowDirty(start_index, num_registers);
    RecordRegisterRun(start_index, num_registers);
    return;
  }
#if REX_ARCH_ARM64
  // Arm64 PM4 constant/fetch payloads arrive mostly as 4-word vec4 or 6-word
  // fetch runs. Load/swap them as 64-bit pairs, test against the shadow in
  // GPRs, update the shadow in one pass, then emit only the changed sub-runs
  // (all four/six in the common case). Avoids the generic per-word byte_swap
  // loop and the FindRegisterChange + CopyChangedRun double scan for these.
  if (num_registers == 4) {
    uint64_t v0, v1, c0, c1;
    std::memcpy(&v0, base, 8);
    std::memcpy(&v1, base + 2, 8);
    v0 = ByteSwap32x2(v0);
    v1 = ByteSwap32x2(v1);
    std::memcpy(&c0, shadow, 8);
    std::memcpy(&c1, shadow + 2, 8);
    const uint64_t d0 = v0 ^ c0;
    const uint64_t d1 = v1 ^ c1;
    if ((d0 | d1) == 0) {
      return;
    }
    std::memcpy(shadow, &v0, 8);
    std::memcpy(shadow + 2, &v1, 8);
    uint32_t mask = (uint32_t(d0) != 0) | ((uint32_t(d0 >> 32) != 0) << 1) |
                    ((uint32_t(d1) != 0) << 2) | ((uint32_t(d1 >> 32) != 0) << 3);
    if (mask == 0xFu) {
      RecordRegisterRun(start_index, 4);
      return;
    }
    while (mask) {
      const uint32_t first = uint32_t(__builtin_ctz(mask));
      uint32_t run = 1;
      while (first + run < 4 && (mask & (1u << (first + run)))) {
        ++run;
      }
      mask &= ~(((1u << run) - 1u) << first);
      RecordRegisterRun(start_index + first, run);
    }
    return;
  }
  if (num_registers == 6) {
    uint64_t v0, v1, v2, c0, c1, c2;
    std::memcpy(&v0, base, 8);
    std::memcpy(&v1, base + 2, 8);
    std::memcpy(&v2, base + 4, 8);
    v0 = ByteSwap32x2(v0);
    v1 = ByteSwap32x2(v1);
    v2 = ByteSwap32x2(v2);
    std::memcpy(&c0, shadow, 8);
    std::memcpy(&c1, shadow + 2, 8);
    std::memcpy(&c2, shadow + 4, 8);
    const uint64_t d0 = v0 ^ c0;
    const uint64_t d1 = v1 ^ c1;
    const uint64_t d2 = v2 ^ c2;
    if ((d0 | d1 | d2) == 0) {
      return;
    }
    std::memcpy(shadow, &v0, 8);
    std::memcpy(shadow + 2, &v1, 8);
    std::memcpy(shadow + 4, &v2, 8);
    uint32_t mask = (uint32_t(d0) != 0) | ((uint32_t(d0 >> 32) != 0) << 1) |
                    ((uint32_t(d1) != 0) << 2) | ((uint32_t(d1 >> 32) != 0) << 3) |
                    ((uint32_t(d2) != 0) << 4) | ((uint32_t(d2 >> 32) != 0) << 5);
    if (mask == 0x3Fu) {
      RecordRegisterRun(start_index, 6);
      return;
    }
    while (mask) {
      const uint32_t first = uint32_t(__builtin_ctz(mask));
      uint32_t run = 1;
      while (first + run < 6 && (mask & (1u << (first + run)))) {
        ++run;
      }
      mask &= ~(((1u << run) - 1u) << first);
      RecordRegisterRun(start_index + first, run);
    }
    return;
  }
#endif
  if (num_registers <= 4) {
    uint32_t i = 0;
    while (i < num_registers) {
      const uint32_t v = rex::byte_swap(base[i]);
      if (shadow[i] == v) {
        ++i;
        continue;
      }
      uint32_t end = i;
      shadow[end++] = v;
      while (end < num_registers) {
        const uint32_t nv = rex::byte_swap(base[end]);
        if (shadow[end] == nv) {
          break;
        }
        shadow[end++] = nv;
      }
      RecordRegisterRun(start_index + i, end - i);
      i = end;
    }
    return;
  }
  if (num_registers > 16) {
    for (uint32_t k = 16; k < num_registers && k < 128; k += 16) {
      __builtin_prefetch(base + k);
    }
  }
#if REX_ARCH_ARM64
  const bool is_float_const =
      merge_constant_runs_ && start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      start_index + num_registers - 1 <= XE_GPU_REG_SHADER_CONSTANT_511_W;
#endif
  // Most PM4 constant/fetch packets change their first register: avoid the
  // separate FindRegisterChange vector scan in that case. If the first word is
  // unchanged, keep the vectorized scan from 0 (which handles 8-word groups).
  uint32_t i = shadow[0] != rex::byte_swap(base[0])
                   ? 0u
                   : FindRegisterChange<true, true>(shadow, base, 0, num_registers);
#if REX_ARCH_ARM64
  if (i < num_registers && !replay_probe.capturing) {
    constexpr uint32_t kConstantRunMergeGap = 16;
    RecordWords& words = record_batch_->words;
    while (i < num_registers) {
      const uint32_t run_reg = start_index + i;
      bool merged = false;
      if (is_float_const && last_constant_run_batch_ == record_batch_.get() &&
          last_constant_run_end_ == words.size()) {
        const uint32_t prev_end =
            words[last_constant_run_offset_ + 1] + words[last_constant_run_offset_ + 2];
        if (run_reg >= prev_end && run_reg - prev_end <= kConstantRunMergeGap &&
            !RangeShadowDirty(prev_end, run_reg - prev_end)) {
          const uint32_t gap = run_reg - prev_end;
          words.Reserve(words.size() + gap + (num_registers - i));
          uint32_t* dst_gap = words.buf + words.len;
          if (gap) {
            CopyU32Inline(dst_gap, decode_register_file_->values + prev_end, gap);
          }
          uint32_t* dst = dst_gap + gap;
          uint32_t end =
              CopyChangedRun4FusedArm64<true>(shadow, dst, base, i, num_registers, true);
          while (end < num_registers) {
            const uint32_t val = rex::byte_swap(base[end]);
            if (shadow[end] == val) break;
            shadow[end] = val;
            dst[end - i] = val;
            ++end;
          }
          const uint32_t run_len = end - i;
          words.len += gap + run_len;
          words[last_constant_run_offset_ + 2] += gap + run_len;
                        last_constant_run_end_ = words.len;
              if (words.len >= 65536) PublishRecordBatch();
              i = end < num_registers
                      ? FindRegisterChange<true, true>(shadow, base, end + 1, num_registers)
                      : num_registers;
              merged = true;
        }
      }
      if (!merged) {
        words.Reserve(words.size() + 3 + (num_registers - i));
        const size_t offset = words.len;
        uint32_t* hdr = words.buf + offset;
        uint32_t* dst = hdr + 3;
        uint32_t end = CopyChangedRun4FusedArm64<true>(shadow, dst, base, i, num_registers,
                                                       is_float_const);
        while (end < num_registers) {
          const uint32_t val = rex::byte_swap(base[end]);
          if (shadow[end] == val) break;
          shadow[end] = val;
          dst[end - i] = val;
          ++end;
        }
        const uint32_t run_len = end - i;
        hdr[0] = kRecordRun;
        hdr[1] = run_reg;
        hdr[2] = run_len;
        words.len = offset + 3 + run_len;
        if (is_float_const) {
          last_constant_run_batch_ = record_batch_.get();
          last_constant_run_offset_ = offset;
          last_constant_run_end_ = words.len;
        }
        if (words.len >= 65536) PublishRecordBatch();
        i = end < num_registers
                ? FindRegisterChange<true, true>(shadow, base, end + 1, num_registers)
                : num_registers;
      }
    }
    return;
  }
#endif
  while (i < num_registers) {
    uint32_t end = i;
#if REX_ARCH_ARM64
    end = CopyChangedRun4Arm64<true>(shadow, base, end, num_registers, is_float_const);
#endif
    while (end < num_registers) {
      const uint32_t val = rex::byte_swap(base[end]);
      if (shadow[end] == val) {
        break;
      }
      shadow[end] = val;
      ++end;
    }
    RecordRegisterRun(start_index + i, end - i);
    i = FindRegisterChange<true, true>(shadow, base, end, num_registers);
  }
}

void CommandProcessor::RecordRegisterRun(uint32_t start_index, uint32_t num_registers) {
  RecordWords& words = record_batch_->words;
  const bool is_float_constant =
      start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      start_index + num_registers - 1 <= XE_GPU_REG_SHADER_CONSTANT_511_W;
  // Float constants arrive in many small runs (about 12 a draw of 3 to 4
  // registers), and each run costs the recorder a dispatch and its checks:
  // one following the last recorded run within a short gap extends it, the
  // gap holding the registers' current values (rewriting a float constant
  // with its own value only stores it again).
  constexpr uint32_t kConstantRunMergeGap = 16;
  if (merge_constant_runs_ && is_float_constant &&
      last_constant_run_batch_ == record_batch_.get() &&
      last_constant_run_end_ == words.size()) {
    const uint32_t previous_start = words[last_constant_run_offset_ + 1];
    const uint32_t previous_count = words[last_constant_run_offset_ + 2];
    const uint32_t previous_end = previous_start + previous_count;
    bool gap_written = true;
    if (replay_probe.capturing && start_index >= previous_end &&
        start_index - previous_end <= kConstantRunMergeGap) {
      for (uint32_t i = previous_end; i < start_index && gap_written; ++i) {
        gap_written = ReplayProbeWritten(i);
      }
    }
    if (gap_written && start_index >= previous_end &&
        start_index - previous_end <= kConstantRunMergeGap &&
        !RangeShadowDirty(previous_end, start_index - previous_end)) {
      const uint32_t gap = start_index - previous_end;
      uint32_t* dst = words.Alloc(gap + num_registers);
      if (gap) {
        CopyU32Inline(dst, decode_register_file_->values + previous_end, gap);
      }
      const uint32_t* src = decode_register_file_->values + start_index;
      uint32_t* dst_run = dst + gap;
      if (num_registers <= 64) {
        CopyU32Inline(dst_run, src, num_registers);
      } else {
        std::memcpy(dst_run, src, sizeof(uint32_t) * num_registers);
      }
      words[last_constant_run_offset_ + 2] = previous_count + gap + num_registers;
      last_constant_run_end_ = words.size();
      if (words.size() >= 65536) {
        PublishRecordBatch();
      }
      return;
    }
  }
  const size_t offset = words.size();
  uint32_t* dst = words.Alloc(3 + num_registers);
  dst[0] = kRecordRun;
  dst[1] = start_index;
  dst[2] = num_registers;
  // In host byte order: the decoder already swapped these into the shadow,
  // so this is a plain copy instead of a second byte-swap pass over the run.
  const uint32_t* src = decode_register_file_->values + start_index;
  if (num_registers <= 64) {
    CopyU32Inline(dst + 3, src, num_registers);
  } else {
    std::memcpy(dst + 3, src, sizeof(uint32_t) * num_registers);
  }
  if (is_float_constant) {
    last_constant_run_batch_ = record_batch_.get();
    last_constant_run_offset_ = offset;
    last_constant_run_end_ = words.size();
  }
  if (words.size() >= 65536) {
    PublishRecordBatch();
  }
}

void CommandProcessor::RecordCall(std::function<void()> fn) {
  if (!record_split_) {
    fn();
    return;
  }
  // A call may read any register.
  FlushPendingScratchWrites();
  // A capture with a call can't be replayed by copying entries.
  for (uint32_t level = 0; level < replay_probe.active; ++level) {
    replay_probe.levels[level].words_ok = false;
  }
  RecordBatch& batch = *record_batch_;
  uint32_t* dst = batch.words.Alloc(2);
  dst[0] = kRecordCall;
  dst[1] = uint32_t(batch.fns.size());
  batch.fns.push_back(std::move(fn));
  // Small batches keep the recorder close behind the decoder.
  if (batch.fns.size() >= 32) {
    PublishRecordBatch();
  }
}

void CommandProcessor::PublishRecordBatch() {
  if (!record_split_) {
    return;
  }
  // The recorder's register file holds every scratch value by the end of a
  // batch, so RecordSync's readers see them.
  FlushPendingScratchWrites();
  if (record_batch_->words.empty()) {
    return;
  }
  for (uint32_t level = 0; level < replay_probe.active; ++level) {
    ReplayProbeCapture& capture = replay_probe.levels[level];
    const RecordWords& words = record_batch_->words;
    capture.words.insert(capture.words.end(), words.begin() + capture.word_offset, words.end());
    capture.word_offset = 0;
  }
  last_constant_run_batch_ = nullptr;
  // Lock-free SPSC publish (only waits on record_done_ if ring of 256 batches is completely full).
  const uint32_t head = record_ring_head_.load(std::memory_order_relaxed);
  if (head - record_ring_tail_.load(std::memory_order_acquire) >= kRecordRingSize) [[unlikely]] {
    record_sync_waiters_atomic_.fetch_add(1, std::memory_order_seq_cst);
    {
      std::unique_lock<std::mutex> lock(record_mutex_);
      record_done_.wait(lock, [this, head]() {
        return head - record_ring_tail_.load(std::memory_order_acquire) < kRecordRingSize;
      });
    }
    record_sync_waiters_atomic_.fetch_sub(1, std::memory_order_relaxed);
  }
  RecordBatch* next = nullptr;
  const uint32_t rtail = record_return_tail_.load(std::memory_order_relaxed);
  if (rtail != record_return_head_.load(std::memory_order_acquire)) {
    next = record_return_ring_[rtail & kRecordRingMask];
    record_return_ring_[rtail & kRecordRingMask] = nullptr;
    record_return_tail_.store(rtail + 1, std::memory_order_release);
  }
  record_ring_[head & kRecordRingMask] = record_batch_.release();
  ++record_published_;
  record_ring_head_.store(head + 1, std::memory_order_seq_cst);
  if (record_recorder_sleeping_.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
#if REX_PLATFORM_SWITCH
    RexSwitchWakeAddress(reinterpret_cast<volatile uint32_t*>(&record_ring_head_), 1);
#else
    {
      std::lock_guard<std::mutex> lock(record_mutex_);
    }
    record_ready_.notify_one();
#endif
  }
  record_batch_.reset(next ? next : new RecordBatch());
  record_batch_draws_ = 0;
}

void CommandProcessor::RecordLagGuard() {
  // Lock-free fast check: record_published_ is written only on this decoder thread, and
  // record_completed_ is incremented with seq_cst semantics by the recorder.
  const uint64_t completed = record_completed_.load(std::memory_order_acquire);
  const uint64_t lag = record_published_ >= completed ? record_published_ - completed : 0;
  decode_lag_max_ = std::max<uint32_t>(decode_lag_max_, uint32_t(std::min<uint64_t>(lag, UINT32_MAX)));
  if (!decode_time_max_lag_ || lag <= decode_time_max_lag_) {
    return;
  }
  ++decode_lag_waits_;
  record_sync_waiters_atomic_.fetch_add(1, std::memory_order_seq_cst);
  const auto espera_ini = std::chrono::steady_clock::now();
  {
    std::unique_lock<std::mutex> lock(record_mutex_);
    record_done_.wait(lock, [this]() {
      return record_published_ - record_completed_.load(std::memory_order_acquire) <= decode_time_max_lag_;
    });
  }
  decoder_lag_wait_ns_.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - espera_ini)
                                              .count()),
                                 std::memory_order_relaxed);
  record_sync_waiters_atomic_.fetch_sub(1, std::memory_order_relaxed);
}

void CommandProcessor::RecordSync() {
  if (!record_split_) {
    return;
  }
  PublishRecordBatch();
  ++decode_counts_.record_syncs;
  if (record_completed_.load(std::memory_order_acquire) == record_published_) {
    return;
  }
  record_sync_waiters_atomic_.fetch_add(1, std::memory_order_seq_cst);
  {
    std::unique_lock<std::mutex> lock(record_mutex_);
    record_done_.wait(lock, [this]() {
      return record_completed_.load(std::memory_order_acquire) == record_published_;
    });
  }
  record_sync_waiters_atomic_.fetch_sub(1, std::memory_order_relaxed);
}

void CommandProcessor::Pause() {
  if (paused_) {
    return;
  }
  paused_ = true;

  // The decoding thread parks itself between guest commands until Resume.
  // With a recorder thread, it first lets the recorder finish what is
  // queued; the recorder then waits for batches that do not come.
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    worker_paused_ = true;
  }
  thread::Fence fence;
  CallInWorkerThread([this, &fence]() {
    RecordSync();
    fence.Signal();
    WorkerWaitWhilePaused();
  });

  fence.Wait();
}

void CommandProcessor::WorkerWaitWhilePaused() {
  std::unique_lock<std::mutex> lock(pause_mutex_);
  for (;;) {
    pause_signal_.wait(lock, [this]() { return !worker_paused_ || reduce_memory_requested_; });
    if (!reduce_memory_requested_) {
      return;
    }
    reduce_memory_requested_ = false;
    lock.unlock();
    if (record_split_) {
      RecordCall([this]() { OnReduceMemory(); });
      RecordSync();
    } else {
      OnReduceMemory();
    }
    lock.lock();
  }
}

void CommandProcessor::ReduceMemoryWhilePaused() {
  // Does not wait: the caller is the UI thread, which must stay free to
  // deliver the return to the foreground.
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    if (!worker_paused_) {
      return;
    }
    reduce_memory_requested_ = true;
  }
  pause_signal_.notify_all();
}

void CommandProcessor::Resume() {
  if (!paused_) {
    return;
  }
  paused_ = false;
  {
    std::lock_guard<std::mutex> lock(pause_mutex_);
    worker_paused_ = false;
  }
  pause_signal_.notify_all();
}

bool CommandProcessor::Save(::rex::stream::ByteStream* stream) {
  assert_true(paused_);

  stream->Write<uint32_t>(primary_buffer_ptr_);
  stream->Write<uint32_t>(primary_buffer_size_);
  stream->Write<uint32_t>(read_ptr_index_);
  stream->Write<uint32_t>(read_ptr_update_freq_);
  stream->Write<uint32_t>(read_ptr_writeback_ptr_);
  stream->Write<uint32_t>(write_ptr_index_.load());

  return true;
}

bool CommandProcessor::Restore(::rex::stream::ByteStream* stream) {
  assert_true(paused_);

  primary_buffer_ptr_ = stream->Read<uint32_t>();
  primary_buffer_size_ = stream->Read<uint32_t>();
  read_ptr_index_ = stream->Read<uint32_t>();
  read_ptr_update_freq_ = stream->Read<uint32_t>();
  read_ptr_writeback_ptr_ = stream->Read<uint32_t>();
  write_ptr_index_.store(stream->Read<uint32_t>());

  return true;
}

bool CommandProcessor::SetupContext() {
  return true;
}

void CommandProcessor::ShutdownContext() { D3dShaderCacheReset(); }

void CommandProcessor::InitializeRingBuffer(uint32_t ptr, uint32_t size_log2) {
  // torchlight: called from a game thread. The GPU thread, the only writer of read_ptr_index_, applies the reset
  // (ring_reset_pending_): otherwise a running ExecutePrimaryBuffer overwrote it and the GPU resumed from its old
  // position (a random hang at startup: a fence never executed). The flag is set BEFORE the write pointer goes to 0:
  // a GPU thread that sees the old write pointer has nothing new; one that sees the new one also sees the flag.
  primary_buffer_ptr_ = ptr;
  primary_buffer_size_ = uint32_t(1) << (size_log2 + 3);
  ring_reset_pending_.store(true, std::memory_order_seq_cst);
  write_ptr_index_.store(0, std::memory_order_seq_cst);
  if (write_ptr_index_event_) write_ptr_index_event_->Set();
}

void CommandProcessor::EnableReadPointerWriteBack(uint32_t ptr, uint32_t block_size_log2) {
  // CP_RB_RPTR_ADDR Ring Buffer Read Pointer Address 0x70C
  // ptr = RB_RPTR_ADDR, pointer to write back the address to.
  read_ptr_writeback_ptr_ = ptr;
  // CP_RB_CNTL Ring Buffer Control 0x704
  // block_size = RB_BLKSZ, log2 of number of quadwords read between updates of
  //              the read pointer.
  read_ptr_update_freq_ = uint32_t(1) << block_size_log2 >> 2;
}

void CommandProcessor::UpdateWritePointer(uint32_t value) {
#if REX_PLATFORM_SWITCH
  write_ptr_index_.store(value, std::memory_order_seq_cst);
  if (write_ptr_waiting_.load(std::memory_order_seq_cst)) {
    write_ptr_index_event_->Set();
  }
#else
  write_ptr_index_ = value;
  write_ptr_index_event_->Set();
#endif
}

uint32_t CommandProcessor::ReadRegisterValue(uint32_t index) const {
  // Only the decoder reads registers through this (WAIT_REG_MEM, REG_TO_MEM,
  // COND_WRITE), so while split it reads the decoder's shadow.
  if (index < RegisterFile::kRegisterCount) {
    return (record_split_ ? decode_register_file_.get() : register_file_)->values[index];
  }
  const auto& extended =
      record_split_ ? decode_extended_register_values_ : extended_register_values_;
  auto it = extended.find(index);
  return it != extended.end() ? it->second : 0;
}

void CommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
  RegisterFile& regs = *register_file_;
  if (index >= RegisterFile::kRegisterCount) {
    auto [it, inserted] = extended_register_values_.insert_or_assign(index, value);
    (void)it;
    if (inserted) {
      REXGPU_WARN(
          "CommandProcessor::WriteRegister index out of bounds: {} (stored as extended register)",
          index);
    }
    return;
  }

  if (track_register_state_ && regs.values[index] != value && !IsPerDrawRegister(index) &&
      !(index >= XE_GPU_REG_SHADER_CONSTANT_000_X && index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31)) {
    ++state_epoch_;
    state_hash_ ^= StateHashTerm(index, regs.values[index]) ^ StateHashTerm(index, value);
    render_state_epoch_ += IsRenderStateRegister(index);
  }
  // Volatile for the WAIT_REG_MEM loop.
  const_cast<volatile uint32_t&>(regs.values[index]) = value;
  if (!regs.IsKnownRegister(index)) {
    REXGPU_DEBUG("GPU: Write to unknown register ({:04X} = {:08X})", index, value);
  }

  // Scratch register writeback.
  if (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) {
    uint32_t scratch_reg = index - XE_GPU_REG_SCRATCH_REG0;
    if (((1 << scratch_reg) & regs.values[XE_GPU_REG_SCRATCH_UMSK]) && !(record_split_ && decode_time_callbacks_)) {
      // Enabled - write to address. (gpu_decode_time_callbacks: the decoder stored it when it decoded the write;
      // storing it again here, later, would put an older handshake's value over a newer one.)
      uint32_t scratch_addr = regs.values[XE_GPU_REG_SCRATCH_ADDR];
      uint32_t mem_addr = scratch_addr + (scratch_reg * 4);
#if defined(REXGLUE_ENABLE_CS_PROBES)
      AwaitGuestGpuCompletionIfRequested();
#endif
      auto complete = [this, mem_addr, value]() {
        memory::store_and_swap<uint32_t>(memory_->TranslatePhysical(mem_addr), value);
        system::SignalGpuWrite();
      };
#if defined(REXGLUE_ENABLE_CS_PROBES)
      PublishGuestCompletion(std::move(complete));
#else
      complete();
#endif
    }
  } else {
    switch (index) {
      // If this is a COHER register, set the dirty flag.
      // This will block the command processor the next time it WAIT_REG_MEMs
      // and allow us to synchronize the memory.
      case XE_GPU_REG_COHER_STATUS_HOST: {
        const_cast<volatile uint32_t&>(regs.values[index]) |= UINT32_C(0x80000000);
      } break;

      case XE_GPU_REG_DC_LUT_RW_INDEX: {
        // Reset the sequential read / write component index (see the M56
        // DC_LUT_SEQ_COLOR documentation).
        gamma_ramp_rw_component_ = 0;
      } break;

      case XE_GPU_REG_DC_LUT_SEQ_COLOR: {
        // Should be in the 256-entry table writing mode.
        assert_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        // DC_LUT_SEQ_COLOR is in the red, green, blue order, but the write
        // enable mask is blue, green, red.
        bool write_gamma_ramp_component = (regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] &
                                           (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          // Bits 0:5 are hardwired to zero.
          uint32_t gamma_ramp_seq_color = regs.Get<reg::DC_LUT_SEQ_COLOR>().seq_color >> 6;
          switch (gamma_ramp_rw_component_) {
            case 0:
              gamma_ramp_entry.color_10_red = gamma_ramp_seq_color;
              break;
            case 1:
              gamma_ramp_entry.color_10_green = gamma_ramp_seq_color;
              break;
            case 2:
              gamma_ramp_entry.color_10_blue = gamma_ramp_seq_color;
              break;
          }
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          ++new_gamma_ramp_rw_index.rw_index;
          WriteRegister(XE_GPU_REG_DC_LUT_RW_INDEX,
                        rex::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;

      case XE_GPU_REG_DC_LUT_PWL_DATA: {
        // Should be in the PWL writing mode.
        assert_not_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        // Bit 7 of the index is ignored for PWL.
        uint32_t gamma_ramp_rw_index_pwl = gamma_ramp_rw_index.rw_index & 0x7F;
        // DC_LUT_PWL_DATA is likely in the red, green, blue order because
        // DC_LUT_SEQ_COLOR is, but the write enable mask is blue, green, red.
        bool write_gamma_ramp_component = (regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] &
                                           (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          reg::DC_LUT_PWL_DATA& gamma_ramp_entry =
              gamma_ramp_pwl_rgb_[gamma_ramp_rw_index_pwl][gamma_ramp_rw_component_];
          auto gamma_ramp_value = regs.Get<reg::DC_LUT_PWL_DATA>();
          // Bits 0:5 are hardwired to zero.
          gamma_ramp_entry.base = gamma_ramp_value.base & ~UINT32_C(0x3F);
          gamma_ramp_entry.delta = gamma_ramp_value.delta & ~UINT32_C(0x3F);
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          // TODO(Triang3l): Should this increase beyond 7 bits for PWL?
          // Direct3D 9 explicitly sets rw_index to 0x80 after writing the last
          // PWL entry. However, the DC_LUT_RW_INDEX documentation says that for
          // PWL, the bit 7 is ignored.
          new_gamma_ramp_rw_index.rw_index = (gamma_ramp_rw_index.rw_index & ~UINT32_C(0x7F)) |
                                             ((gamma_ramp_rw_index_pwl + 1) & 0x7F);
          WriteRegister(XE_GPU_REG_DC_LUT_RW_INDEX,
                        rex::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRampPWLValueWritten();
        }
      } break;

      case XE_GPU_REG_DC_LUT_30_COLOR: {
        // Should be in the 256-entry table writing mode.
        assert_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        uint32_t gamma_ramp_write_enable_mask = regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] & 0b111;
        if (gamma_ramp_write_enable_mask) {
          reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          auto gamma_ramp_value = regs.Get<reg::DC_LUT_30_COLOR>();
          if (gamma_ramp_write_enable_mask & 0b001) {
            gamma_ramp_entry.color_10_blue = gamma_ramp_value.color_10_blue;
          }
          if (gamma_ramp_write_enable_mask & 0b010) {
            gamma_ramp_entry.color_10_green = gamma_ramp_value.color_10_green;
          }
          if (gamma_ramp_write_enable_mask & 0b100) {
            gamma_ramp_entry.color_10_red = gamma_ramp_value.color_10_red;
          }
        }
        // TODO(Triang3l): Should this reset the component write index? If this
        // increase is assumed to behave like a full DC_LUT_RW_INDEX write, it
        // probably should. Currently this also calls WriteRegister for
        // DC_LUT_RW_INDEX, which resets gamma_ramp_rw_component_ as well.
        gamma_ramp_rw_component_ = 0;
        reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
        ++new_gamma_ramp_rw_index.rw_index;
        WriteRegister(XE_GPU_REG_DC_LUT_RW_INDEX,
                      rex::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        if (gamma_ramp_write_enable_mask) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;
    }
  }
}

namespace {
// Whether writing the registers [first, last] needs more than storing the
// values: the side effects in CommandProcessor::WriteRegister, and the shader
// constants the backends' WriteRegister overrides track.
bool RegisterRangeHasWriteSideEffects(uint32_t first, uint32_t last) {
  auto overlaps = [first, last](uint32_t range_first, uint32_t range_last) {
    return first <= range_last && last >= range_first;
  };
  return overlaps(XE_GPU_REG_SCRATCH_REG0, XE_GPU_REG_SCRATCH_REG7) ||
         overlaps(XE_GPU_REG_COHER_STATUS_HOST, XE_GPU_REG_COHER_STATUS_HOST) ||
         overlaps(XE_GPU_REG_DC_LUT_RW_INDEX, XE_GPU_REG_DC_LUT_30_COLOR) ||
         overlaps(XE_GPU_REG_SHADER_CONSTANT_000_X, XE_GPU_REG_SHADER_CONSTANT_LOOP_31);
}
}  // namespace

void CommandProcessor::WriteRegistersHost(uint32_t start_index, const uint32_t* values,
                                          uint32_t num_registers) {
  std::vector<uint32_t>& swapped = write_registers_host_scratch_;
  swapped.resize(num_registers);
  memory::copy_and_swap(swapped.data(), values, num_registers);
  WriteRegistersFromMem(start_index, swapped.data(), num_registers);
}

void CommandProcessor::WriteRegistersHostBase(uint32_t start_index, const uint32_t* values,
                                              uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  if (uint64_t(start_index) + num_registers <= RegisterFile::kRegisterCount &&
      !RegisterRangeHasWriteSideEffects(start_index, start_index + num_registers - 1)) {
    uint32_t* registers = register_file_->values + start_index;
    if (!track_register_state_) {
      std::memcpy(registers, values, size_t(num_registers) * sizeof(uint32_t));
      return;
    }
    bool changed = false, render_changed = false;
    for (uint32_t i = 0; i < num_registers; ++i) {
      const uint32_t value = values[i];
      if (registers[i] != value) {
        const uint32_t index = start_index + i;
        if (!IsPerDrawRegister(index)) {
          changed = true;
          render_changed |= IsRenderStateRegister(index);
          state_hash_ ^= StateHashTerm(index, registers[i]) ^ StateHashTerm(index, value);
        }
        registers[i] = value;
      }
    }
    if (changed) {
      ++state_epoch_;
      render_state_epoch_ += render_changed;
    }
    return;
  }
  for (uint32_t i = 0; i < num_registers; ++i) {
    WriteRegister(start_index + i, values[i]);
  }
}

void CommandProcessor::WriteRegistersFromMem(uint32_t start_index, uint32_t* base,
                                             uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  // Most type-0 runs are plain state registers: store them in one swap-copy
  // instead of a virtual WriteRegister per register.
  if (uint64_t(start_index) + num_registers <= RegisterFile::kRegisterCount &&
      !RegisterRangeHasWriteSideEffects(start_index, start_index + num_registers - 1)) {
    uint32_t* values = register_file_->values + start_index;
    if (!track_register_state_) {
      // Nothing reads the state hash or epochs: the values only.
      memory::copy_and_swap(values, base, num_registers);
      return;
    }
    bool changed = false, render_changed = false;
    for (uint32_t i = 0; i < num_registers; ++i) {
      const uint32_t value = rex::byte_swap(base[i]);
      if (values[i] != value) {
        const uint32_t index = start_index + i;
        if (!IsPerDrawRegister(index)) {
          changed = true;
          render_changed |= IsRenderStateRegister(index);
          state_hash_ ^= StateHashTerm(index, values[i]) ^ StateHashTerm(index, value);
        }
        values[i] = value;
      }
    }
    if (changed) {
      ++state_epoch_;
      render_state_epoch_ += render_changed;
    }
    return;
  }
  for (uint32_t i = 0; i < num_registers; ++i) {
    uint32_t data = memory::load_and_swap<uint32_t>(base + i);
    WriteRegister(start_index + i, data);
  }
}

void CommandProcessor::WriteRegisterRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                                  uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  memory::RingBuffer::ReadRange range = ring->BeginRead(size_t(num_registers) * sizeof(uint32_t));
  if (range.first_length != 0) {
    uint32_t first_count = uint32_t(range.first_length / sizeof(uint32_t));
    PacketWriteRegistersFromMem(base, reinterpret_cast<const uint32_t*>(range.first), first_count);
    base += first_count;
  }
  if (range.second_length != 0) {
    PacketWriteRegistersFromMem(base, reinterpret_cast<const uint32_t*>(range.second),
                                uint32_t(range.second_length / sizeof(uint32_t)));
  }
  ring->EndRead(range);
}

void CommandProcessor::WriteALURangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                             uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4000, num_registers);
}

void CommandProcessor::WriteFetchRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                               uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4800, num_registers);
}

void CommandProcessor::WriteBoolRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                              uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4900, num_registers);
}

void CommandProcessor::WriteLoopRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                              uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4908, num_registers);
}

void CommandProcessor::WriteREGISTERSRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                                   uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x2000, num_registers);
}

void CommandProcessor::WriteALURangeFromMem(uint32_t start_index, uint32_t* base,
                                            uint32_t num_registers) {
  PacketWriteRegistersFromMem(start_index + 0x4000, base, num_registers);
}

void CommandProcessor::WriteFetchRangeFromMem(uint32_t start_index, uint32_t* base,
                                              uint32_t num_registers) {
  PacketWriteRegistersFromMem(start_index + 0x4800, base, num_registers);
}

void CommandProcessor::WriteBoolRangeFromMem(uint32_t start_index, uint32_t* base,
                                             uint32_t num_registers) {
  PacketWriteRegistersFromMem(start_index + 0x4900, base, num_registers);
}

void CommandProcessor::WriteLoopRangeFromMem(uint32_t start_index, uint32_t* base,
                                             uint32_t num_registers) {
  PacketWriteRegistersFromMem(start_index + 0x4908, base, num_registers);
}

void CommandProcessor::WriteREGISTERSRangeFromMem(uint32_t start_index, uint32_t* base,
                                                  uint32_t num_registers) {
  PacketWriteRegistersFromMem(start_index + 0x2000, base, num_registers);
}

void CommandProcessor::MakeCoherent() {
  SCOPE_profile_cpu_f("gpu");

  // Status host often has 0x01000000 or 0x03000000.
  // This is likely toggling VC (vertex cache) or TC (texture cache).
  // Or, it also has a direction in here maybe - there is probably
  // some way to check for dest coherency (what all the COHER_DEST_BASE_*
  // registers are for).
  // Best docs I've found on this are here:
  // https://web.archive.org/web/20160711162346/https://amd-dev.wpengine.netdna-cdn.com/wordpress/media/2013/10/R6xx_R7xx_3D.pdf
  // https://cgit.freedesktop.org/xorg/driver/xf86-video-radeonhd/tree/src/r6xx_accel.c?id=3f8b6eccd9dba116cc4801e7f80ce21a879c67d2#n454

  // Volatile because this may be called from the WAIT_REG_MEM loop.
  volatile uint32_t* regs_volatile = decode_regs().values;
  auto status_host = rex::memory::Reinterpret<reg::COHER_STATUS_HOST>(
      uint32_t(regs_volatile[XE_GPU_REG_COHER_STATUS_HOST]));
  uint32_t base_host = regs_volatile[XE_GPU_REG_COHER_BASE_HOST];
  uint32_t size_host = regs_volatile[XE_GPU_REG_COHER_SIZE_HOST];

  if (!status_host.status) {
    return;
  }

  const char* action = "N/A";
  if (status_host.vc_action_ena && status_host.tc_action_ena) {
    action = "VC | TC";
  } else if (status_host.tc_action_ena) {
    action = "TC";
  } else if (status_host.vc_action_ena) {
    action = "VC";
  }

  // TODO(benvanik): notify resource cache of base->size and type.
  REXGPU_TRACE("Make {:08X} -> {:08X} ({}b) coherent, action = {}", base_host,
               base_host + size_host, size_host, action);

  // Mark coherent.
  regs_volatile[XE_GPU_REG_COHER_STATUS_HOST] = 0;
}

void CommandProcessor::PrepareForWait() {}

#if defined(REXGLUE_ENABLE_CS_PROBES)
void CommandProcessor::AwaitGuestGpuCompletionIfRequested() {
  if (REXCVAR_GET(gpu_true_fence_completion) && !AwaitGuestGpuCompletion()) {
    rex::FatalError("CS-0.4 could not await host GPU completion; refusing an early guest signal");
  }
}

void CommandProcessor::PublishGuestCompletion(std::function<void()> completion) {
  if (REXCVAR_GET(gpu_async_fence_completion))
    rex::FatalError("CS-0.4 async completion is only implemented for Vulkan");
  completion();
}

#endif
void CommandProcessor::ReturnFromWait() {}

uint32_t CommandProcessor::ExecutePrimaryBuffer(uint32_t read_index, uint32_t write_index) {
  SCOPE_profile_cpu_f("gpu");

  // Execute commands!
  memory::RingBuffer reader(memory_->TranslatePhysical(primary_buffer_ptr_), primary_buffer_size_);
  reader.set_read_offset(read_index * sizeof(uint32_t));
  reader.set_write_offset(write_index * sizeof(uint32_t));
  const uint32_t words_ring = primary_buffer_size_ / uint32_t(sizeof(uint32_t));
  // Publish the read pointer inside a long burst so a guest waiting on ring space
  // wakes sooner (Switch floor 0x20 words to avoid cache-line bouncing).
  const uint32_t cvar_step =
      uint32_t(std::max(REXCVAR_GET(gpu_read_pointer_publish_dwords), 0));
  const uint32_t base_step =
      read_ptr_update_freq_ ? (read_ptr_update_freq_ < 0x20u ? 0x20u : read_ptr_update_freq_)
                            : 0x100u;
  const uint32_t step = cvar_step ? std::min(base_step, std::max(cvar_step, 0x20u)) : base_step;
  uint32_t published = read_index;

  do {
    if (!ExecutePacket(&reader)) {
      // This probably should be fatal - but we're going to continue anyways.
      REXGPU_ERROR("**** PRIMARY RINGBUFFER: Failed to execute packet.");
      assert_always();
      break;
    }

    if (read_ptr_writeback_ptr_) {
      const uint32_t now = uint32_t(reader.read_offset() / sizeof(uint32_t));
      // The ring wraps around, so the subtraction is masked with the size.
      const uint32_t advanced = (now - published) & (words_ring - 1);
      if (advanced >= step && reader.read_count()) {
        memory::store_and_swap<uint32_t>(memory_->TranslatePhysical(read_ptr_writeback_ptr_),
                                         now);
        if (cvar_step) system::SignalGpuWrite();
        published = now;
      }
    }
  } while (reader.read_count());

  if (record_split_) {
    if (NeedsPrimaryBufferEndCall()) {
      RecordCall([this]() {
        FlushCpuVisibleResults();
        OnPrimaryBufferEnd();
      });
      PublishRecordBatch();
    } else if (record_batch_ && !record_batch_->words.empty()) {
      PublishRecordBatch();
    }
  } else {
    FlushCpuVisibleResults();
    OnPrimaryBufferEnd();
  }

  return write_index;
}

namespace {
// gpu_ib_identity_stats (decoder thread only).
struct IbIdentityStats {
  std::unordered_map<uint64_t, uint64_t> last_hash;
  uint64_t decoded_draws = 0;
  uint64_t frames = 0, ibs = 0, repeats = 0, dwords = 0, repeat_dwords = 0, draws = 0,
           repeat_draws = 0;
};
IbIdentityStats ib_stats;

}  // namespace

Shader* CommandProcessor::IdentifyShaderCached(CachedShaderIdentity& slot,
                                                xenos::ShaderType shader_type,
                                                uint32_t guest_addr, uint64_t key_addr,
                                                const uint32_t* ucode, uint32_t size_dwords) {
  if (!ucode || !size_dwords || !SupportsDecoderShaderIdentity()) {
    return nullptr;
  }
  const bool is_ps = shader_type == xenos::ShaderType::kPixel;
  const uint32_t q1_idx = size_dwords >> 2;
  const uint32_t mid_idx = size_dwords >> 1;
  const uint32_t q3_idx = (size_dwords * 3u) >> 2;
  const uint32_t last_idx = size_dwords - 1u;
  if (slot.shader && slot.key_addr == key_addr && slot.dword_count == size_dwords &&
      slot.shader_type == uint8_t(shader_type) && ucode[0] == slot.first_word &&
      ucode[q1_idx] == slot.q1_word && ucode[mid_idx] == slot.mid_word &&
      ucode[q3_idx] == slot.q3_word && ucode[last_idx] == slot.last_word) {
    if (is_ps) [[likely]] {
      return slot.shader;
    }
    if (slot.has_patch_probe) {
      uint32_t pdiff = 0;
      for (uint32_t k = 0; k < slot.patch_count; ++k) {
        const uint32_t off = slot.patch_offsets[k];
        pdiff |= (ucode[off + 0] ^ slot.patch_words[k * 3 + 0]) |
                 (ucode[off + 1] ^ slot.patch_words[k * 3 + 1]) |
                 (ucode[off + 2] ^ slot.patch_words[k * 3 + 2]);
      }
      if (pdiff == 0) {
        if (((++slot.audit_counter) & 63u) != 0u) [[likely]] {
          return slot.shader;
        }
        Shader* const audited =
            IdentifyShaderOnDecoder(shader_type, guest_addr, ucode, size_dwords);
        if (audited == slot.shader) {
          return slot.shader;
        }
        // Probe missed a real mutation on a 1-in-64 audit: disable patch probe for this slot.
        slot.shader = audited;
        slot.has_patch_probe = 0;
        slot.patch_count = 0;
        slot.first_word = ucode[0];
        slot.q1_word = ucode[q1_idx];
        slot.mid_word = ucode[mid_idx];
        slot.q3_word = ucode[q3_idx];
        slot.last_word = ucode[last_idx];
        return audited;
      }
    }
  }
  Shader* const fresh = IdentifyShaderOnDecoder(shader_type, guest_addr, ucode, size_dwords);
  slot.shader = fresh;
  slot.key_addr = key_addr;
  slot.dword_count = size_dwords;
  slot.shader_type = uint8_t(shader_type);
  slot.first_word = ucode[0];
  slot.q1_word = ucode[q1_idx];
  slot.mid_word = ucode[mid_idx];
  slot.q3_word = ucode[q3_idx];
  slot.last_word = ucode[last_idx];
  slot.patch_count = 0;
  slot.has_patch_probe = 0;
  slot.audit_counter = 0;
  if (!is_ps && fresh) {
    uint32_t n_off = 0;
    if (GetVertexShaderPatchOffsets(fresh, size_dwords, slot.patch_offsets,
                                    CachedShaderIdentity::kMaxVsPatchTriplets, &n_off)) {
      slot.patch_count = uint8_t(n_off);
      slot.has_patch_probe = 1;
      for (uint32_t k = 0; k < n_off; ++k) {
        const uint32_t off = slot.patch_offsets[k];
        slot.patch_words[k * 3 + 0] = ucode[off + 0];
        slot.patch_words[k * 3 + 1] = ucode[off + 1];
        slot.patch_words[k * 3 + 2] = ucode[off + 2];
      }
    }
  }
  return fresh;
}

void CommandProcessor::ResetDecoderShaderCaches() {
  for (auto& slot : decoder_inline_shader_cache_) {
    slot.shader = nullptr;
    slot.has_patch_probe = 0;
    slot.patch_count = 0;
  }
  for (auto& entry : depth1_tapes_) {
    entry.last_vs_im_shader = nullptr;
    entry.last_ps_im_shader = nullptr;
    for (auto& id : entry.shader_identities) {
      id.shader = nullptr;
      id.has_patch_probe = 0;
      id.patch_count = 0;
    }
  }
}

[[gnu::hot]] bool CommandProcessor::ReplayDepth1TileTape(Depth1TileTapeEntry& entry,
                                                         const uint32_t* ib_words, uint32_t count,
                                                         memory::RingBuffer& reader) {
  const uint64_t cur_bucket_sum = SumDepth1PageBuckets(entry.page_buckets);
  const bool bucket_changed = (cur_bucket_sum != entry.page_bucket_epoch_sum);
  uint32_t* const shadow_vals = decode_register_file_->values;
  if (entry.requires_non_copy_entry && (shadow_vals[XE_GPU_REG_RB_MODECONTROL] & 0x7u) == 6u) {
    ++depth1_tape_fail_rb_copy_;
    return false;
  }
  uint32_t diff = 0;
  for (const Depth1TapeCheck& ck : entry.sample_checks) {
    diff |= ib_words[ck.offset] ^ ck.raw;
  }
  for (const Depth1TapeOp& op : entry.ops) {
    diff |= ib_words[op.offset] ^ op.raw_header;
  }
  if (entry.last_vs_im_offset != UINT32_MAX) {
    diff |= ib_words[entry.last_vs_im_offset] ^ entry.last_vs_im_raw;
  }
  if (entry.last_ps_im_offset != UINT32_MAX) {
    diff |= ib_words[entry.last_ps_im_offset] ^ entry.last_ps_im_raw;
  }
  if (diff != 0) [[unlikely]] {
    ++depth1_tape_fail_diff_;
    return false;
  }
  // Same-swap reuse only: avoid cross-frame full-buffer CRC32C hashing on dynamic Depth-1 IBs.
  if (entry.swap_id != trace_swaps_) {
    ++depth1_tape_fail_diff_;
    return false;
  }
  if (!entry.window_guards.empty()) {
    uint64_t sim_bin_mask = bin_mask_;
    const uint64_t sel = bin_select_;
    for (const Depth1WindowGuard& g : entry.window_guards) {
      if (g.predicated && (sim_bin_mask & sel) == 0) {
        continue;
      }
      switch (g.kind) {
        case Depth1WindowGuard::kBinMaskLo:
          sim_bin_mask =
              (sim_bin_mask & 0xFFFFFFFF00000000ull) | uint64_t(rex::byte_swap(ib_words[g.offset]));
          break;
        case Depth1WindowGuard::kBinMaskHi:
          sim_bin_mask =
              (sim_bin_mask & 0xFFFFFFFFull) | (uint64_t(rex::byte_swap(ib_words[g.offset])) << 32);
          break;
        case Depth1WindowGuard::kBinMask:
          sim_bin_mask = (uint64_t(rex::byte_swap(ib_words[g.offset])) << 32) |
                         uint64_t(rex::byte_swap(ib_words[g.offset + 1]));
          break;
        case Depth1WindowGuard::kInlineWindow:
          if (((rex::byte_swap(ib_words[g.offset]) >> 16) & 0x7FFFu) == 0) {
            ++depth1_tape_fail_window_;
            return false;
          }
          break;
        case Depth1WindowGuard::kIndirectWindow: {
          const uint32_t addr = rex::byte_swap(ib_words[g.offset]) & 0x3FFFFFFFu;
          const uint32_t* xlat = memory_->TranslatePhysical<const uint32_t*>(addr);
          if (((rex::byte_swap(xlat[g.delta]) >> 16) & 0x7FFFu) == 0) {
            ++depth1_tape_fail_window_;
            return false;
          }
        } break;
      }
    }
  }
  if (bucket_changed) {
    ++depth1_tape_bucket_refreshed_;
  }
  entry.last_used_swap = trace_swaps_;

  if (entry.skipped_draws) {
    ib_stats.decoded_draws += entry.skipped_draws;
    PERF_counter_add(kGpuDecodedDraws, entry.skipped_draws);
    untile_skipped_draws_ += entry.skipped_draws;
    PERF_counter_add(kD3dCensusSkippedDraws, entry.skipped_draws);
  }
  if (entry.skipped_const_packets) {
    PERF_counter_add(kD3dCensusSkippedConstantPackets, entry.skipped_const_packets);
  }

  auto apply_im_load = [&](uint32_t header_offset, bool is_inline, int32_t* id_idx_slot) {
    const uint32_t* p = ib_words + header_offset + 1;
    if (is_inline) {
      const auto shader_type = static_cast<xenos::ShaderType>(rex::byte_swap(p[0]));
      const uint32_t size_dwords = rex::byte_swap(p[1]) & 0xFFFFu;
      const bool is_ps = shader_type == xenos::ShaderType::kPixel;
      Shader* identified = nullptr;
      if (id_idx_slot && record_split_ && SupportsDecoderShaderIdentity()) {
        if (*id_idx_slot < 0) {
          *id_idx_slot = int32_t(entry.shader_identities.size());
          entry.shader_identities.emplace_back();
        }
        CachedShaderIdentity& slot = entry.shader_identities[*id_idx_slot];
        identified = IdentifyShaderCached(slot, shader_type, 0u, uint64_t(uintptr_t(p + 2)), p + 2,
                                          size_dwords);
      }
      d3d_skipped_load_[is_ps] = {true, shader_type, 0u, p + 2, size_dwords, true, identified};
      ++d3d_skipped_load_seq_[is_ps];
      d3d_skipped_loads_pending_ = true;
      PERF_counter_inc(kD3dCensusSkippedShaderLoads);
      return;
    }
    const uint32_t addr_type = rex::byte_swap(p[0]);
    const auto shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3u);
    const uint32_t addr = addr_type & ~0x3u;
    const uint32_t size_dwords = rex::byte_swap(p[1]) & 0xFFFFu;
    const bool is_ps = shader_type == xenos::ShaderType::kPixel;
    const uint32_t* ucode = memory_->TranslatePhysical<uint32_t*>(addr);
    Shader* identified = nullptr;
    if (id_idx_slot && ucode && record_split_ && SupportsDecoderShaderIdentity()) {
      if (*id_idx_slot < 0) {
        *id_idx_slot = int32_t(entry.shader_identities.size());
        entry.shader_identities.emplace_back();
      }
      CachedShaderIdentity& slot = entry.shader_identities[*id_idx_slot];
      identified = IdentifyShaderCached(slot, shader_type, addr, uint64_t(addr), ucode, size_dwords);
    }
    d3d_skipped_load_[is_ps] = {true, shader_type, addr, const_cast<uint32_t*>(ucode), size_dwords,
                                false, identified};
    ++d3d_skipped_load_seq_[is_ps];
    d3d_skipped_loads_pending_ = true;
    PERF_counter_inc(kD3dCensusSkippedShaderLoads);
  };

  struct DeferredSkip3Shader {
    void* list = nullptr;
    const uint32_t* words = nullptr;
    uint32_t op_idx = UINT32_MAX;
    uint32_t seq = 0;
  };
  DeferredSkip3Shader def_vs{}, def_ps{};
  uint32_t def_seq = 0;
  auto flush_deferred_skip3_shaders = [&]() {
    if (def_vs.list && def_ps.list) {
      if (def_vs.seq < def_ps.seq) {
        ApplySkip3DeferredShader(def_vs.list, def_vs.words, false, def_vs.op_idx);
        ApplySkip3DeferredShader(def_ps.list, def_ps.words, true, def_ps.op_idx);
      } else {
        ApplySkip3DeferredShader(def_ps.list, def_ps.words, true, def_ps.op_idx);
        ApplySkip3DeferredShader(def_vs.list, def_vs.words, false, def_vs.op_idx);
      }
      def_vs = {};
      def_ps = {};
    } else if (def_vs.list) {
      ApplySkip3DeferredShader(def_vs.list, def_vs.words, false, def_vs.op_idx);
      def_vs = {};
    } else if (def_ps.list) {
      ApplySkip3DeferredShader(def_ps.list, def_ps.words, true, def_ps.op_idx);
      def_ps = {};
    }
  };
  const bool collapse_skip3_base =
      d3d_list_mode_ != 0 && d3d_list_mode_ != system::d3d_draw::kSliceVerify &&
      d3d_lists_ != nullptr && !trace_ib_writers_ && !decoder_capture_hook_ &&
      !record_cost_enabled_ && !d3d_draw_open_ && REXCVAR_GET(gpu_depth1_tape_collapse_skip3);

  for (Depth1TapeOp& op : entry.ops) {
    if (op.predicated && PredicatedOut(1u, op.opcode)) {
      continue;
    }
    const uint32_t* const p = ib_words + op.offset + 1;
    switch (op.kind) {
      case Depth1TapeOp::kBinMaskLo:
        flush_deferred_skip3_shaders();
        bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | uint64_t(rex::byte_swap(p[0]));
        break;
      case Depth1TapeOp::kBinMaskHi:
        flush_deferred_skip3_shaders();
        bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (uint64_t(rex::byte_swap(p[0])) << 32);
        break;
      case Depth1TapeOp::kBinMask:
        flush_deferred_skip3_shaders();
        bin_mask_ = (uint64_t(rex::byte_swap(p[0])) << 32) | uint64_t(rex::byte_swap(p[1]));
        break;
      case Depth1TapeOp::kNestedIb: {
        const uint32_t list_ptr = CpuToGpu(rex::byte_swap(p[0]));
        const uint32_t list_length = rex::byte_swap(p[1]) & 0xFFFFFu;
        const uint32_t cpu_ptr = GpuToCpu(list_ptr);
        if (collapse_skip3_base && (shadow_vals[XE_GPU_REG_RB_MODECONTROL] & 0x7u) != 6u) {
          D3dListCompiler& c = *d3d_lists_;
          D3dListCompiler::List* list = nullptr;
          if (op.cached_list && op.cached_list_epoch == c.table_epoch &&
              op.nested_ptr == cpu_ptr && op.nested_count == list_length) [[likely]] {
            list = static_cast<D3dListCompiler::List*>(op.cached_list);
          } else {
            list = &c.FindOrCreateList((uint64_t(cpu_ptr) << 32) | list_length);
            op.cached_list = list;
            op.cached_list_epoch = c.table_epoch;
            op.nested_ptr = cpu_ptr;
            op.nested_count = list_length;
          }
          if (list->compiled && list->skip3_pure_skippable && list->skip3_steps.empty() &&
              list->skip3_guards.empty() && list->last_clean_swap == c.swaps && list->dirty == 0 &&
              list->changes == 0 && list->checks.size() >= 2 &&
              int32_t(list->backoff_until - c.swaps) <= 0 &&
              SumPageBucketEpochs(list->page_bucket_range) == list->last_clean_bucket_sum) {
            const uint32_t* lwords = memory_->TranslatePhysical<const uint32_t*>(cpu_ptr);
            const auto& ck0 = list->checks.front();
            const auto& ckn = list->checks.back();
            if (lwords && lwords[ck0.offset] == ck0.raw && lwords[ckn.offset] == ckn.raw) [[likely]] {
              ++c.stats.runs;
              ++c.stats.checked;
              c.stats.check_words += 2;
              ++c.stats.replayed;
              ++c.stats.skip3_fast_runs;
              c.stats.ops += list->ops.size();
              c.stats.draws += list->draws;
              list->last_swap = c.swaps;
              ++list->runs;
              c.PrefetchNext(*list, true, memory_->TranslatePhysical<const uint32_t*>(0));
              if (list->draws) {
                const int32_t pass = TilingPassOfSelect();
                const uint32_t tile = pass < 0 ? 0 : (pass == 0 ? 1 : 2);
                c.stats.tile_draws[tile] += list->draws;
                untile_skipped_draws_ += list->draws;
                c.stats.tile_untile_skipped[tile] += list->draws;
              }
              const uint32_t vs_idx = list->skip3_last_vs_op;
              const uint32_t ps_idx = list->skip3_last_ps_op;
              if (vs_idx != UINT32_MAX && ps_idx != UINT32_MAX) {
                if (vs_idx < ps_idx) {
                  def_vs = {list, lwords, vs_idx, ++def_seq};
                  def_ps = {list, lwords, ps_idx, ++def_seq};
                } else {
                  def_ps = {list, lwords, ps_idx, ++def_seq};
                  def_vs = {list, lwords, vs_idx, ++def_seq};
                }
              } else if (vs_idx != UINT32_MAX) {
                def_vs = {list, lwords, vs_idx, ++def_seq};
              } else if (ps_idx != UINT32_MAX) {
                def_ps = {list, lwords, ps_idx, ++def_seq};
              }
              break;
            }
          }
        }
        flush_deferred_skip3_shaders();
        if (d3d_list_mode_ && !trace_ib_writers_) {
          ++trace_ib_depth_;
          const bool handled = D3dListExecute(cpu_ptr, list_length);
          --trace_ib_depth_;
          if (handled) {
            break;
          }
          d3d_list_already_tried_ = true;
        }
        ExecuteIndirectBuffer(cpu_ptr, list_length);
      } break;
      case Depth1TapeOp::kEventWrite:
        flush_deferred_skip3_shaders();
        if (!SkipsDeadFlushRegisters()) {
          PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, rex::byte_swap(p[0]) & 0x3Fu);
        }
        break;
      case Depth1TapeOp::kWaitRegMem:
        flush_deferred_skip3_shaders();
        if (!ExecuteWaitRegMemInline(p)) {
          reader.set_read_offset(uint32_t((op.offset + 1) * sizeof(uint32_t)));
          if (!ExecutePacketType3(&reader, rex::byte_swap(op.raw_header))) {
            REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute taped wait packet.");
            assert_always();
            return true;
          }
        }
        break;
      case Depth1TapeOp::kImLoad:
        flush_deferred_skip3_shaders();
        apply_im_load(op.offset, false, &op.shader_id_idx);
        break;
      case Depth1TapeOp::kImLoadImmediate:
        flush_deferred_skip3_shaders();
        apply_im_load(op.offset, true, &op.shader_id_idx);
        break;
      case Depth1TapeOp::kSliceMarker:
        flush_deferred_skip3_shaders();
        D3dSliceMarker(rex::byte_swap(p[1]), rex::byte_swap(p[2]));
        break;
      case Depth1TapeOp::kType0: {
        flush_deferred_skip3_shaders();
        const uint32_t packet = rex::byte_swap(op.raw_header);
        const uint32_t cnt = ((packet >> 16) & 0x3FFF) + 1;
        const uint32_t base_index = packet & 0x7FFF;
        const uint32_t write_one_reg = (packet >> 15) & 0x1;
        if (!write_one_reg) {
          if (cnt == 1) {
            if (base_index >= 0x2000 && base_index < RegisterFile::kRegisterCount) {
              const uint32_t val = rex::byte_swap(p[0]);
              uint32_t& slot = shadow_vals[base_index];
              const bool dirty = RegShadowDirty(base_index);
              if (dirty || slot != val ||
                  (base_index >= XE_GPU_REG_VGT_EVENT_INITIATOR &&
                   base_index <= XE_GPU_REG_VGT_DRAW_INITIATOR)) {
                slot = val;
                if (dirty) ClearRegShadowDirty(base_index);
                if (SkipsDeadFlushRegisters() && IsDeadFlushRegister(base_index)) {
                  break;
                }
                if (base_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                    base_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
                  RecordRegisterRun(base_index, 1);
                } else {
                  RecordWords& words = record_batch_->words;
                  uint32_t* dst = words.Alloc(3);
                  dst[0] = kRecordOne;
                  dst[1] = base_index;
                  dst[2] = val;
                  if (words.size() >= 65536) {
                    PublishRecordBatch();
                  }
                }
              }
              break;
            }
          } else if (base_index >= 0x2000 &&
                     uint64_t(base_index) + cnt <= RegisterFile::kRegisterCount &&
                     (base_index + cnt <= XE_GPU_REG_VGT_EVENT_INITIATOR ||
                      base_index > XE_GPU_REG_VGT_DRAW_INITIATOR)) {
            PacketWriteRegistersFromMemFast(base_index, p, cnt);
            break;
          }
        }
        // D3D's draw markers are count values into one of them; the last one stays.
        if ((write_one_reg || cnt == 1) && coalesce_scratch_ &&
            base_index >= XE_GPU_REG_SCRATCH_REG0 && base_index <= XE_GPU_REG_SCRATCH_REG7) {
          const uint32_t scratch = base_index - XE_GPU_REG_SCRATCH_REG0;
          if (!((shadow_vals[XE_GPU_REG_SCRATCH_UMSK] >> scratch) & 1)) {
            shadow_vals[base_index] = rex::byte_swap(p[cnt - 1]);
            decode_pending_scratch_ |= UINT32_C(1) << scratch;
            break;
          }
        }
        reader.set_read_offset(uint32_t((op.offset + 1) * sizeof(uint32_t)));
        if (!ExecutePacketType0(&reader, packet)) {
          REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute taped Type0 packet.");
          assert_always();
          return true;
        }
      } break;
      case Depth1TapeOp::kType3At: {
        flush_deferred_skip3_shaders();
        const uint32_t packet = rex::byte_swap(op.raw_header);
        const uint32_t opcode = op.opcode;
        const uint32_t cnt = ((packet >> 16) & 0x3FFF) + 1;
        bool handled = false;
        switch (opcode) {
          case PM4_SET_CONSTANT: {
            static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
            const uint32_t offset_type = rex::byte_swap(p[0]);
            const uint32_t type = (offset_type >> 16) & 0xFF;
            if (type < std::size(kBase)) {
              const uint32_t start = kBase[type] + (offset_type & 0x7FF);
              PacketWriteRegistersFromMemFast(start, p + 1, cnt - 1);
              handled = true;
            }
          } break;
          case PM4_LOAD_ALU_CONSTANT:
            if (cnt >= 3) {
              static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
              const uint32_t addr = rex::byte_swap(p[0]) & 0x3FFFFFFFu;
              const uint32_t offset_type = rex::byte_swap(p[1]);
              const uint32_t type = (offset_type >> 16) & 0xFF;
              const uint32_t n = rex::byte_swap(p[2]) & 0xFFFu;
              if (type < std::size(kBase)) {
                const uint32_t start = kBase[type] + (offset_type & 0x7FF);
                const uint32_t* xlat = memory_->TranslatePhysical<const uint32_t*>(addr);
                PacketWriteRegistersFromMemFast(start, xlat, n);
                handled = true;
              }
            }
            break;
          case PM4_SET_CONSTANT2:
          case PM4_SET_SHADER_CONSTANTS: {
            const uint32_t start = rex::byte_swap(p[0]) & 0xFFFFu;
            PacketWriteRegistersFromMemFast(start, p + 1, cnt - 1);
            handled = true;
          } break;
          case PM4_IM_LOAD_IMMEDIATE:
            if (cnt >= 2) {
              const auto shader_type = static_cast<xenos::ShaderType>(rex::byte_swap(p[0]));
              const uint32_t start_size = rex::byte_swap(p[1]);
              const uint32_t size_dwords = start_size & 0xFFFFu;
              if ((start_size >> 16) == 0 && cnt == size_dwords + 2 &&
                  (shader_type == xenos::ShaderType::kVertex ||
                   shader_type == xenos::ShaderType::kPixel)) {
                LoadInlineShader(shader_type, uint32_t(uintptr_t(p + 2)), p + 2, size_dwords);
                handled = true;
              }
            }
            break;
          case PM4_DRAW_INDX:
          case PM4_DRAW_INDX_2:
            if ((shadow_vals[XE_GPU_REG_RB_MODECONTROL] & 0x7u) != 6u) {
              ++ib_stats.decoded_draws;
              PERF_counter_inc(kGpuDecodedDraws);
              ++untile_skipped_draws_;
              PERF_counter_inc(kD3dCensusSkippedDraws);
              handled = true;
            }
            break;
          default:
            break;
        }
        if (!handled) {
          reader.set_read_offset(uint32_t((op.offset + 1) * sizeof(uint32_t)));
          if (!ExecutePacketType3(&reader, packet)) {
            REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute taped Type3 packet.");
            assert_always();
            return true;
          }
        }
      } break;
    }
  }

  flush_deferred_skip3_shaders();
  if (entry.last_vs_im_offset != UINT32_MAX && entry.last_ps_im_offset != UINT32_MAX) {
    if (entry.last_vs_im_offset < entry.last_ps_im_offset) {
      apply_im_load(entry.last_vs_im_offset, entry.last_vs_im_inline, &entry.last_vs_shader_id_idx);
      apply_im_load(entry.last_ps_im_offset, entry.last_ps_im_inline, &entry.last_ps_shader_id_idx);
    } else {
      apply_im_load(entry.last_ps_im_offset, entry.last_ps_im_inline, &entry.last_ps_shader_id_idx);
      apply_im_load(entry.last_vs_im_offset, entry.last_vs_im_inline, &entry.last_vs_shader_id_idx);
    }
  } else if (entry.last_vs_im_offset != UINT32_MAX) {
    apply_im_load(entry.last_vs_im_offset, entry.last_vs_im_inline, &entry.last_vs_shader_id_idx);
  } else if (entry.last_ps_im_offset != UINT32_MAX) {
    apply_im_load(entry.last_ps_im_offset, entry.last_ps_im_inline, &entry.last_ps_shader_id_idx);
  }

  const uint64_t end_bucket_sum = SumDepth1PageBuckets(entry.page_buckets);
  if (end_bucket_sum == cur_bucket_sum + entry.self_bucket_delta) {
    entry.page_bucket_epoch_sum = end_bucket_sum;
    entry.mem_epoch = mem_write_epoch_;
  }
  ++depth1_tape_replays_;
  depth1_tape_dwords_skipped_ += count;
  return true;
}

void CommandProcessor::ExecuteIndirectBuffer(uint32_t ptr, uint32_t count) {
  SCOPE_profile_cpu_f("gpu");
  const bool skip_d3d_list = d3d_list_already_tried_;
  d3d_list_already_tried_ = false;
  ++trace_ib_depth_;
  struct DepthGuard {
    uint32_t& depth;
    uint32_t& ptr;
    uint32_t saved_ptr;
    ~DepthGuard() {
      --depth;
      ptr = saved_ptr;
    }
  } depth_guard{trace_ib_depth_, trace_ib_ptr_, trace_ib_ptr_};
  trace_ib_ptr_ = ptr;
  // DL-0.1 D3D source census (one flag check while it is off).
  d3d_census_decoder::IbBegin(ptr, count, trace_ib_depth_);
  d3d_skip_visible_ =
      d3d_census_decoder::Active() ? REXCVAR_GET(gpu_d3d_census_skip_visible) : 0;
  later_tile_skip_ = DropsLaterTileDraws() ? REXCVAR_GET(gpu_skip_later_tiles) : 0;
  struct CensusGuard {
    uint32_t depth;
    ~CensusGuard() {
      if (d3d_census_decoder::Active()) d3d_census_decoder::IbEnd(depth);
    }
  } census_guard{trace_ib_depth_};
  // NA-2.4: a pilot list's draws run from the backend's program for it.
  struct ProgramGuard {
    CommandProcessor* processor = nullptr;
    ~ProgramGuard() {
      if (!processor) return;
      processor->RecordCall([p = processor]() { p->DrawProgramEnd(); });
      processor->d3d_program_depth_ = 0;
    }
  } program_guard;
  if (d3d_program_mode_ && trace_ib_depth_ >= 2 && !d3d_program_depth_ &&
      system::d3d_program::IsList(ptr)) {
    d3d_program_depth_ = trace_ib_depth_;
    program_guard.processor = this;
    const uint64_t key = uint64_t(ptr & 0x1FFFFFFFu) << 32 | count;
    RecordCall([this, key]() { DrawProgramBegin(key); });
  }

  for (uint32_t level = 0; level < replay_probe.active; ++level) {
    replay_probe.levels[level].nested.emplace_back(ptr, count);
  }
  const int32_t trace_writers = REXCVAR_GET(gpu_trace_ib_writers);
  if (trace_ib_depth_ == 1) {
    trace_ib_writers_ = trace_writers != 0;
  }
  if (trace_writers) {
    static void* const callback =
        memory_->RegisterPhysicalMemoryAccessCallback(LogIbWrite, nullptr);
    (void)callback;
    ib_writer_trace.swaps.store(trace_swaps_, std::memory_order_relaxed);
    if (ib_writer_trace.rearm_pending.load(std::memory_order_acquire)) {
      std::vector<uint32_t> pages;
      {
        std::lock_guard<std::mutex> lock(ib_writer_trace.mutex);
        pages.swap(ib_writer_trace.rearm_pages);
        ib_writer_trace.rearm_pending.store(false, std::memory_order_relaxed);
      }
      for (uint32_t page : pages) {
        memory_->EnablePhysicalMemoryAccessCallbacks(page << 12, 4096, false, false, true);
      }
    }
    const bool list = trace_ib_depth_ >= 2;
    const uint32_t physical = ptr & 0x1FFFFFFF;
    const uint32_t bytes = count * uint32_t(sizeof(uint32_t));
    const uint64_t buffer = (uint64_t(physical) << 32) | bytes | (list ? 0x80000000u : 0u);
    bool watch = false;
    {
      std::lock_guard<std::mutex> lock(ib_writer_trace.mutex);
      auto [it, inserted] = ib_writer_trace.watched.try_emplace(buffer, false);
      if (inserted) {
        uint32_t& watched = list ? ib_writer_trace.watched_lists : ib_writer_trace.watched_outer;
        if (watched < uint32_t(trace_writers)) {
          ++watched;
          it->second = true;
          for (uint32_t page = physical >> 12; page <= (physical + bytes - 1) >> 12; ++page) {
            ib_writer_trace.pages[page] = buffer;
          }
        }
      }
      watch = it->second;
    }
    if (watch && bytes) {
      memory_->EnablePhysicalMemoryAccessCallbacks(physical, bytes, false, false, true);
    }
  }
  int32_t probe_mode = REXCVAR_GET(gpu_replay_floor_probe);
  // 2 needs unsplit decoding, 3 split; otherwise they only count.
  if (probe_mode >= 2 && (probe_mode == 3) != record_split_) probe_mode = 1;
  ReplayProbeIb* probe_ib = nullptr;
  bool probe_repeat = false, probe_outer_repeat = false;
  int32_t probe_level = -1;
  if (probe_mode) {
    const int64_t hash_start_ns = ReplayProbeNowNs();
    const uint64_t key = ((uint64_t(ptr) << 32) | count) ^
                         (bin_select_ * UINT64_C(0x9E3779B97F4A7C15)) ^
                         std::rotl(bin_mask_ * UINT64_C(0xC2B2AE3D27D4EB4F), 29) ^
                         uint64_t(untile_select_all_);
    probe_ib = &replay_probe.ibs[key];
    const uint64_t hash = ReplayProbeHash(memory_, ptr, count, probe_ib->nested) | 1;
    probe_repeat = probe_ib->hash == hash;
    probe_ib->hash = hash;
    const bool capture_valid = probe_ib->capture_hash == hash &&
                               probe_ib->entry_bin_select == bin_select_ &&
                               probe_ib->entry_bin_mask == bin_mask_ &&
                               probe_ib->entry_select_all == untile_select_all_;
    PERF_counter_add(kReplayProbeHashNs, ReplayProbeNowNs() - hash_start_ns);
    PERF_counter_inc(kReplayProbeIbs);
    if (probe_repeat) {
      PERF_counter_inc(kReplayProbeRepeatIbs);
    }
    probe_outer_repeat = probe_repeat && !replay_probe.repeat_depth;
    if (probe_repeat && capture_valid && probe_ib->skippable && probe_mode == 3 &&
        probe_ib->words_ok) {
      // M2's floor: the entries a decode would append, without the decode.
      const int64_t apply_start_ns = ReplayProbeNowNs();
      FlushPendingScratchWrites();
      last_constant_run_batch_ = nullptr;
      RecordWords& words = record_batch_->words;
      const size_t offset = words.size();
      words.resize(offset + probe_ib->words.size());
      std::memcpy(words.data() + offset, probe_ib->words.data(),
                  sizeof(uint32_t) * probe_ib->words.size());
      uint32_t* shadow = decode_register_file_->values;
      for (const auto& [index, value] : probe_ib->exit_registers) {
        shadow[index] = value;
      }
      if (replay_probe.capturing) {
        for (const auto& [index, value] : probe_ib->exit_registers) {
          ReplayProbeTouch(index, 1);
        }
      }
      bin_select_ = probe_ib->exit_bin_select;
      bin_mask_ = probe_ib->exit_bin_mask;
      for (int type = 0; type < 2; ++type) {
        decode_last_shader_load_[type].valid = probe_ib->exit_shader_valid[type];
        decode_last_shader_load_[type].hash = probe_ib->exit_shader_hash[type];
        decode_last_shader_load_[type].dword_count = probe_ib->exit_shader_dwords[type];
      }
      replay_probe.replayed_draws += probe_ib->drawn_draws;
      // Batches publish as decoding would (every 32 draws or 64 Ki words).
      record_batch_draws_ += probe_ib->drawn_draws;
      if (record_batch_draws_ >= 32 || words.size() >= 65536) {
        PublishRecordBatch();
      }
      PERF_counter_add(kReplayProbeApplyNs, ReplayProbeNowNs() - apply_start_ns);
      PERF_counter_inc(kReplayProbeSkippedIbs);
      PERF_counter_add(kReplayProbeSkippedDrawnDraws, probe_ib->drawn_draws);
      PERF_counter_add(kReplayProbeExitRegisters, probe_ib->exit_registers.size());
      if (probe_outer_repeat) {
        PERF_counter_add(kReplayProbeDrawnInRepeatIbs, probe_ib->drawn_draws);
        PERF_counter_add(kReplayProbeDrawnInSkippableRepeatIbs, probe_ib->drawn_draws);
      }
      if (trace_ib_depth_ == 1) {
        PERF_counter_add(kReplayProbeDrawnInIbs, probe_ib->drawn_draws);
      }
      return;
    }
    if (probe_repeat && capture_valid && probe_ib->skippable && probe_mode == 2) {
      // The floor: what is left without decoding or recording the buffer.
      const int64_t apply_start_ns = ReplayProbeNowNs();
      for (const auto& [index, value] : probe_ib->exit_registers) {
        WriteRegister(index, value);
        if (replay_probe.capturing) {
          ReplayProbeTouch(index, 1);
        }
      }
      bin_select_ = probe_ib->exit_bin_select;
      bin_mask_ = probe_ib->exit_bin_mask;
      active_vertex_shader_ = probe_ib->exit_vertex_shader;
      active_pixel_shader_ = probe_ib->exit_pixel_shader;
      replay_probe.replayed_draws += probe_ib->drawn_draws;
      PERF_counter_add(kReplayProbeApplyNs, ReplayProbeNowNs() - apply_start_ns);
      PERF_counter_inc(kReplayProbeSkippedIbs);
      PERF_counter_add(kReplayProbeSkippedDrawnDraws, probe_ib->drawn_draws);
      PERF_counter_add(kReplayProbeExitRegisters, probe_ib->exit_registers.size());
      if (probe_outer_repeat) {
        PERF_counter_add(kReplayProbeDrawnInRepeatIbs, probe_ib->drawn_draws);
        PERF_counter_add(kReplayProbeDrawnInSkippableRepeatIbs, probe_ib->drawn_draws);
      }
      if (trace_ib_depth_ == 1) {
        PERF_counter_add(kReplayProbeDrawnInIbs, probe_ib->drawn_draws);
      }
      return;
    }
    if (probe_repeat && !capture_valid) {
      // Repeated without a capture to replay: capture this execution.
      probe_ib->entry_bin_select = bin_select_;
      probe_ib->entry_bin_mask = bin_mask_;
      probe_ib->entry_select_all = untile_select_all_;
      probe_level = int32_t(ReplayProbeBegin());
      if (record_split_) {
        // The capture starts on an entry boundary and no run merges across it.
        FlushPendingScratchWrites();
        last_constant_run_batch_ = nullptr;
        // Its loads are all recorded, so its exit load state is its own.
        decode_last_shader_load_[0].valid = false;
        decode_last_shader_load_[1].valid = false;
        replay_probe.levels[probe_level].word_offset = record_batch_->words.size();
      }
    }
    if (probe_repeat) {
      ++replay_probe.repeat_depth;
    }
  }
  const uint64_t probe_replayed_before = replay_probe.replayed_draws;
  const uint64_t probe_decoded_before = ib_stats.decoded_draws;
  const uint64_t probe_untile_before = untile_skipped_draws_;

  const bool ib_stats_enabled = REXCVAR_GET(gpu_ib_identity_stats);
  const bool template_stats = record_split_ && REXCVAR_GET(gpu_template_stats);
  bool ib_repeat = false;
  const uint64_t draws_before = ib_stats.decoded_draws;
  if (ib_stats_enabled || template_stats) {
    const uint64_t hash =
        XXH3_64bits(memory_->TranslatePhysical(ptr), size_t(count) * sizeof(uint32_t));
    const uint64_t key = (uint64_t(ptr) << 32) | count;
    uint64_t& last = ib_stats.last_hash[key];
    ib_repeat = last == hash;
    last = hash;
    if (ib_stats_enabled) {
      ++ib_stats.ibs;
      ib_stats.dwords += count;
      if (ib_repeat) {
        ++ib_stats.repeats;
        ib_stats.repeat_dwords += count;
      }
    }
    if (template_stats) {
      RecordCall([this, key, ib_repeat]() { TemplateStatsIbBegin(key, ib_repeat); });
    }
  }

  // DL-2.1: nested buffers (display lists) and repeated static non-ring Depth-1 IBs from their
  // compiled form. One-shot dynamic Depth-1 IBs are filtered by depth1_list_seen_ so they never
  // insert into D3dListCompiler::lists or pollute fast_cache.
  bool depth1_list_eligible = false;
  if (d3d_list_depth1_ && trace_ib_depth_ == 1 && !IsPrimaryRingAddress(ptr, count)) {
    const uint64_t d1_key = (uint64_t(ptr) << 32) | count;
    const size_t seen_idx =
        size_t(((d1_key ^ (d1_key >> 30)) * 0xBF58476D1CE4E5B9ull) >> 57) &
        (depth1_list_seen_.size() - 1);
    if (depth1_list_seen_[seen_idx] == d1_key) {
      depth1_list_eligible = true;
    } else {
      depth1_list_seen_[seen_idx] = d1_key;
    }
  }
  if (!skip_d3d_list && d3d_list_mode_ && (trace_ib_depth_ >= 2 || depth1_list_eligible) &&
      !d3d_draw_open_ && !decoder_capture_hook_ && !probe_mode && !ib_stats_enabled &&
      !template_stats && D3dListExecute(ptr, count)) {
    return;
  }

  // Execute commands!
  ++decode_counts_.ibs;
  decode_counts_.ib_dwords += count;
  const uint32_t* const ib_words = memory_->TranslatePhysical<const uint32_t*>(ptr);
  memory::RingBuffer reader(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ib_words)),
                            count * sizeof(uint32_t));
  reader.set_write_offset(count * sizeof(uint32_t));
  const bool linear_unified_eligible =
      record_split_ && elide_unchanged_registers_ && !d3d_draw_open_ && !probe_mode &&
      !ib_stats_enabled && !template_stats && !decoder_capture_hook_ &&
      !d3d_census_decoder::Active() && !packet_recorder_ && trace_bins_vblank_ < 0 &&
      d3d_list_verify_depth_ == ~0u &&
      !(decode_timing_.load(std::memory_order_relaxed) && gpu_decode_time_break_linear_) &&
      !record_cost_enabled_;
  const bool depth1_tape_enabled =
      linear_unified_eligible && trace_ib_depth_ == 1 && later_tile_skip_ >= 3 && count >= 16 &&
      SupportsDecoderShaderIdentity() && REXCVAR_GET(gpu_depth1_tile_tape);
  const uint64_t depth1_key = (uint64_t(ptr) << 32) | count;
  const size_t depth1_set = Depth1TapeSetIndex(depth1_key);
  if (depth1_tape_enabled && SkipModeFast() >= 3) {
    for (size_t w = 0; w < kDepth1TapeWays; ++w) {
      Depth1TileTapeEntry& entry = depth1_tapes_[depth1_set * kDepth1TapeWays + w];
      if (entry.valid && !entry.aborted && entry.swap_id == trace_swaps_ &&
          entry.key == depth1_key) {
        depth1_tape_lru_way_[depth1_set] = uint8_t(w ^ 1u);
        if (ReplayDepth1TileTape(entry, ib_words, count, reader)) {
          return;
        }
        entry.valid = false;
        entry.aborted = false;
        break;
      }
    }
  }
  // Its first lines at once (ExecutePacket then keeps a few lines ahead): the first 192 bytes into L1, up to
  // gpu_prefetch_ib_bytes into L2.
  const uint32_t ib_bytes = count * uint32_t(sizeof(uint32_t));
  for (uint32_t offset = 0; offset < std::min<uint32_t>(ib_bytes, 192); offset += 64) {
    __builtin_prefetch(reinterpret_cast<const void*>(reader.read_ptr() + offset));
  }
  if (trace_ib_depth_ == 1) {
    bin_mask_fast_ = REXCVAR_GET(gpu_type3_bin_mask_fast);
    prefetch_l2_ahead_ = uint32_t(REXCVAR_GET(gpu_prefetch_ib_bytes)) / 2;
  }
  const uint32_t prefetch_bytes = prefetch_l2_ahead_ * 2;
  for (uint32_t offset = 192; offset < std::min(ib_bytes, prefetch_bytes); offset += 64) {
    __builtin_prefetch(reinterpret_cast<const void*>(reader.read_ptr() + offset), 0, 2);
  }
  const bool linear_later_tile_eligible =
      !linear_unified_eligible && trace_ib_depth_ == 1 && later_tile_skip_ >= 3 &&
      !d3d_draw_open_ && !probe_mode && !ib_stats_enabled && !template_stats &&
      !decoder_capture_hook_ && !d3d_census_decoder::Active() && !packet_recorder_ &&
      trace_bins_vblank_ < 0 &&
      !(decode_timing_.load(std::memory_order_relaxed) && gpu_decode_time_break_linear_);
  if (linear_unified_eligible) {
    const uint32_t* p = ib_words;
    const uint32_t* const end = ib_words + count;
    const uint32_t* next_prefetch = p;
    uint32_t* const shadow_vals = decode_register_file_->values;
    const bool defer_im_load = SupportsDecoderShaderIdentity();
    const uint32_t prefetch_l2_words = prefetch_l2_ahead_ >> 2;
    int32_t skip_mode = SkipModeFast();
    Depth1TileTapeEntry* tape_rec = nullptr;
    bool tape_ok = false;
    enum class TapeAbortReason : uint8_t { kNone, kBinSelect, kMarker, kWindow, kCap, kOther };
    TapeAbortReason tape_abort_reason = TapeAbortReason::kNone;
    auto abort_tape = [&](TapeAbortReason reason) {
      if (tape_ok) {
        tape_ok = false;
        tape_abort_reason = reason;
      }
    };
    bool rec_rb_mode_touched = false;
    uint32_t rec_self_mem_writes = 0;
    uint64_t rec_self_bucket_delta = 0;
    uint64_t pre_bucket_sum = 0;
    uint32_t rec_vs_im_off = UINT32_MAX;
    uint32_t rec_vs_im_raw = 0;
    bool rec_vs_im_inline = false;
    uint32_t rec_ps_im_off = UINT32_MAX;
    uint32_t rec_ps_im_raw = 0;
    bool rec_ps_im_inline = false;
    rec_pending_bin_guards_.clear();
    if (depth1_tape_enabled && (TilingPassOfSelect() == 0 || skip_mode >= 3)) {
      bool already_known = false;
      size_t reuse_way = kDepth1TapeWays;
      size_t free_way = kDepth1TapeWays;
      for (size_t w = 0; w < kDepth1TapeWays; ++w) {
        Depth1TileTapeEntry& entry = depth1_tapes_[depth1_set * kDepth1TapeWays + w];
        if (entry.key == depth1_key && (entry.valid || entry.aborted)) {
          if (entry.swap_id == trace_swaps_) {
            already_known = true;
            entry.last_used_swap = trace_swaps_;
            depth1_tape_lru_way_[depth1_set] = uint8_t(w ^ 1u);
            break;
          }
          // Old-swap slot with matching key: overwrite in place for the new swap.
          reuse_way = w;
          break;
        }
        if (free_way == kDepth1TapeWays && !entry.valid && !entry.aborted) {
          free_way = w;
        }
      }
      if (!already_known) {
        const size_t pick_way =
            (reuse_way < kDepth1TapeWays)
                ? reuse_way
                : ((free_way < kDepth1TapeWays) ? free_way : size_t(depth1_tape_lru_way_[depth1_set]));
        depth1_tape_lru_way_[depth1_set] = uint8_t(pick_way ^ 1u);
        Depth1TileTapeEntry& slot = depth1_tapes_[depth1_set * kDepth1TapeWays + pick_way];
        slot.key = depth1_key;
        slot.swap_id = trace_swaps_;
        slot.last_used_swap = trace_swaps_;
        slot.mem_epoch = mem_write_epoch_;
        slot.self_mem_writes = 0;
        slot.page_buckets = Depth1PageBuckets{};
        slot.page_buckets.base = ComputePageBucketRange(ptr, count);
        slot.page_bucket_epoch_sum = 0;
        slot.self_bucket_delta = 0;
        slot.content_hash = 0;
        slot.has_content_hash = false;
        pre_bucket_sum = SumDepth1PageBuckets(slot.page_buckets);
        slot.skipped_draws = 0;
        slot.skipped_const_packets = 0;
        slot.last_vs_im_offset = UINT32_MAX;
        slot.last_vs_im_raw = 0;
        slot.last_ps_im_offset = UINT32_MAX;
        slot.last_ps_im_raw = 0;
        slot.last_vs_im_inline = false;
        slot.last_ps_im_inline = false;
        slot.last_vs_im_shader = nullptr;
        slot.last_ps_im_shader = nullptr;
        slot.last_vs_shader_id_idx = -1;
        slot.last_ps_shader_id_idx = -1;
        slot.valid = false;
        slot.aborted = false;
        slot.requires_non_copy_entry = false;
        slot.ops.clear();
        slot.sample_checks.clear();
        slot.window_guards.clear();
        slot.shader_identities.clear();
        if (slot.ops.capacity() > 1024) std::vector<Depth1TapeOp>().swap(slot.ops);
        if (slot.sample_checks.capacity() > 256) {
          std::vector<Depth1TapeCheck>().swap(slot.sample_checks);
        }
        if (slot.window_guards.capacity() > 128) {
          std::vector<Depth1WindowGuard>().swap(slot.window_guards);
        }
        if (slot.shader_identities.capacity() > 64) {
          std::vector<CachedShaderIdentity>().swap(slot.shader_identities);
        }
        tape_rec = &slot;
        tape_ok = true;
      }
    }
    auto tape_push_window_guard = [&](Depth1WindowGuard g) {
      if (!rec_pending_bin_guards_.empty()) {
        tape_rec->window_guards.insert(tape_rec->window_guards.end(),
                                       rec_pending_bin_guards_.begin(),
                                       rec_pending_bin_guards_.end());
        rec_pending_bin_guards_.clear();
      }
      tape_rec->window_guards.push_back(g);
    };
    auto tape_push_op = [&](Depth1TapeOp::Kind kind, uint8_t pred, uint8_t opcode, uint32_t off,
                            uint32_t raw_hdr) {
      if (tape_rec->ops.size() >= 8192) {
        abort_tape(TapeAbortReason::kCap);
        return;
      }
      tape_rec->ops.push_back(Depth1TapeOp{kind, pred, opcode, off, raw_hdr});
    };
    auto tape_flush_im = [&]() {
      auto push_one = [&](uint32_t off, uint32_t raw, bool is_inl) {
        tape_push_op(is_inl ? Depth1TapeOp::kImLoadImmediate : Depth1TapeOp::kImLoad, 0,
                     is_inl ? PM4_IM_LOAD_IMMEDIATE : PM4_IM_LOAD, off, raw);
      };
      if (rec_vs_im_off != UINT32_MAX && rec_ps_im_off != UINT32_MAX) {
        if (rec_vs_im_off < rec_ps_im_off) {
          push_one(rec_vs_im_off, rec_vs_im_raw, rec_vs_im_inline);
          push_one(rec_ps_im_off, rec_ps_im_raw, rec_ps_im_inline);
        } else {
          push_one(rec_ps_im_off, rec_ps_im_raw, rec_ps_im_inline);
          push_one(rec_vs_im_off, rec_vs_im_raw, rec_vs_im_inline);
        }
      } else if (rec_vs_im_off != UINT32_MAX) {
        push_one(rec_vs_im_off, rec_vs_im_raw, rec_vs_im_inline);
      } else if (rec_ps_im_off != UINT32_MAX) {
        push_one(rec_ps_im_off, rec_ps_im_raw, rec_ps_im_inline);
      }
      rec_vs_im_off = UINT32_MAX;
      rec_ps_im_off = UINT32_MAX;
      rec_vs_im_inline = false;
      rec_ps_im_inline = false;
    };
    auto sync_from_reader = [&]() -> bool {
      if (!reader.read_count()) {
        return false;
      }
      p = ib_words + (reader.read_offset() >> 2);
      next_prefetch = p;
      return true;
    };
    auto write_const_fast = [&](uint32_t start, const uint32_t* src, uint32_t n) {
      if (n == 1 && start >= 0x2000 && start < RegisterFile::kRegisterCount &&
          !(start >= XE_GPU_REG_VGT_EVENT_INITIATOR &&
            start <= XE_GPU_REG_VGT_DRAW_INITIATOR) &&
          !RegShadowDirty(start)) {
        const uint32_t val = rex::byte_swap(src[0]);
        uint32_t& slot = shadow_vals[start];
        if (slot != val) {
          slot = val;
          if (!((SkipsDeadRecordRegisters() && IsDeadRecordRegister(start)) ||
                (SkipsDeadFlushRegisters() && IsDeadFlushRegister(start)))) {
            if (start >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                start <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
              RecordRegisterRun(start, 1);
            } else {
              last_constant_run_batch_ = nullptr;
              RecordWords& words = record_batch_->words;
              uint32_t* dst = words.Alloc(3);
              dst[0] = kRecordOne;
              dst[1] = start;
              dst[2] = val;
              if (words.size() >= 65536) {
                PublishRecordBatch();
              }
            }
          }
        }
        return;
      }
      if (n == 4 && start >= 0x2000 &&
          uint64_t(start) + 4u <= RegisterFile::kRegisterCount &&
          (start + 4u <= XE_GPU_REG_VGT_EVENT_INITIATOR ||
           start > XE_GPU_REG_VGT_DRAW_INITIATOR) &&
          !RangeShadowDirty(start, 4u)) {
        uint64_t v0, v1, c0, c1;
        std::memcpy(&v0, src, 8);
        std::memcpy(&v1, src + 2, 8);
#if REX_ARCH_ARM64
        v0 = ByteSwap32x2(v0);
        v1 = ByteSwap32x2(v1);
#else
        v0 = uint64_t(rex::byte_swap(uint32_t(v0))) |
             (uint64_t(rex::byte_swap(uint32_t(v0 >> 32))) << 32);
        v1 = uint64_t(rex::byte_swap(uint32_t(v1))) |
             (uint64_t(rex::byte_swap(uint32_t(v1 >> 32))) << 32);
#endif
        uint32_t* const sh = shadow_vals + start;
        std::memcpy(&c0, sh, 8);
        std::memcpy(&c1, sh + 2, 8);
        const uint64_t d0 = v0 ^ c0;
        const uint64_t d1 = v1 ^ c1;
        if ((d0 | d1) == 0) {
          return;
        }
        std::memcpy(sh, &v0, 8);
        std::memcpy(sh + 2, &v1, 8);
        uint32_t mask = (uint32_t(d0) != 0) | ((uint32_t(d0 >> 32) != 0) << 1) |
                        ((uint32_t(d1) != 0) << 2) | ((uint32_t(d1 >> 32) != 0) << 3);
        if (mask == 0xFu) {
          RecordRegisterRun(start, 4);
        } else {
          while (mask) {
            const uint32_t first = uint32_t(__builtin_ctz(mask));
            uint32_t run = 1;
            while (first + run < 4 && (mask & (1u << (first + run)))) {
              ++run;
            }
            mask &= ~(((1u << run) - 1u) << first);
            RecordRegisterRun(start + first, run);
          }
        }
        return;
      }
      PacketWriteRegistersFromMemFast(start, src, n);
    };
    auto run_linear_loop = [&]<bool kRecordTape>() {
    while (p < end) {
      if (p >= next_prefetch) {
        __builtin_prefetch(p + 64);
        __builtin_prefetch(p + (prefetch_l2_words ? prefetch_l2_words : 128u), 0, 2);
        next_prefetch = p + 16;
      }
      const uint32_t hdr_offset = uint32_t(p - ib_words);
      const uint32_t raw_packet = *p++;
      if (raw_packet == 0) {
        continue;
      }
      const uint32_t packet = rex::byte_swap(raw_packet);
      const uint32_t packet_type = packet >> 30;
      ++decode_counts_.packets[packet_type];
      if (packet_type == 0x02) {
        continue;  // Type-2 NOP
      }
      if (packet_type == 0x00) {
        const uint32_t cnt = ((packet >> 16) & 0x3FFF) + 1;
        if (size_t(end - p) < cnt) [[unlikely]] {
          REXGPU_ERROR("ExecutePacketType0 overflow in linear IB path");
          assert_always();
          if constexpr (kRecordTape) {
            tape_ok = false;
          }
          break;
        }
        const uint32_t base_index = packet & 0x7FFF;
        const uint32_t write_one_reg = (packet >> 15) & 0x1;
        if constexpr (kRecordTape) if (tape_ok) {
          const uint32_t span = write_one_reg ? 1u : cnt;
          if (D3dCensusSkippableRange(base_index, span, 3)) {
            ++tape_rec->skipped_const_packets;
          } else {
            if (base_index <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                base_index + span > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
              const uint32_t val_off =
                  write_one_reg ? (hdr_offset + cnt) : (hdr_offset + 1u + (XE_GPU_REG_PA_SC_WINDOW_OFFSET - base_index));
              if (((rex::byte_swap(ib_words[val_off]) >> 16) & 0x7FFFu) == 0) {
                abort_tape(TapeAbortReason::kWindow);
              } else {
                tape_push_window_guard(
                    Depth1WindowGuard{Depth1WindowGuard::kInlineWindow, 0, val_off, 0});
                if (base_index <= XE_GPU_REG_RB_MODECONTROL &&
                    base_index + span > XE_GPU_REG_RB_MODECONTROL) {
                  rec_rb_mode_touched = true;
                }
                tape_push_op(Depth1TapeOp::kType0, 0, 0, hdr_offset, raw_packet);
              }
            } else {
              if (base_index <= XE_GPU_REG_RB_MODECONTROL &&
                  base_index + span > XE_GPU_REG_RB_MODECONTROL) {
                rec_rb_mode_touched = true;
              }
              tape_push_op(Depth1TapeOp::kType0, 0, 0, hdr_offset, raw_packet);
            }
          }
        }
        if (skip_mode && D3dCensusSkippableRange(base_index, write_one_reg ? 1 : cnt, skip_mode)) {
          PERF_counter_inc(kD3dCensusSkippedConstantPackets);
          p += cnt;
          continue;
        }
        if (!write_one_reg) {
          if (cnt == 1) {
            if (base_index >= 0x2000 && base_index < RegisterFile::kRegisterCount) {
              const uint32_t val = rex::byte_swap(*p++);
              uint32_t& slot = shadow_vals[base_index];
              const bool dirty = RegShadowDirty(base_index);
              if (dirty || slot != val ||
                  (base_index >= XE_GPU_REG_VGT_EVENT_INITIATOR &&
                   base_index <= XE_GPU_REG_VGT_DRAW_INITIATOR)) {
                slot = val;
                if (dirty) ClearRegShadowDirty(base_index);
                if (base_index == XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
                  skip_mode = SkipModeFast();
                }
                if (SkipsDeadFlushRegisters() && IsDeadFlushRegister(base_index)) {
                  continue;
                }
                if (base_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
                    base_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
                  RecordRegisterRun(base_index, 1);
                } else {
                  RecordWords& words = record_batch_->words;
                  uint32_t* dst = words.Alloc(3);
                  dst[0] = kRecordOne;
                  dst[1] = base_index;
                  dst[2] = val;
                  if (words.size() >= 65536) {
                    PublishRecordBatch();
                  }
                }
              }
              continue;
            }
          } else if (base_index >= 0x2000 &&
                     uint64_t(base_index) + cnt <= RegisterFile::kRegisterCount &&
                     (base_index + cnt <= XE_GPU_REG_VGT_EVENT_INITIATOR ||
                      base_index > XE_GPU_REG_VGT_DRAW_INITIATOR)) {
            PacketWriteRegistersFromMemFast(base_index, p, cnt);
            if (base_index <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                base_index + cnt > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
              skip_mode = SkipModeFast();
            }
            p += cnt;
            continue;
          }
        }
        // D3D's draw markers are count values into one of them; the last one stays.
        if ((write_one_reg || cnt == 1) && coalesce_scratch_ &&
            base_index >= XE_GPU_REG_SCRATCH_REG0 && base_index <= XE_GPU_REG_SCRATCH_REG7) {
          const uint32_t scratch = base_index - XE_GPU_REG_SCRATCH_REG0;
          if (!((shadow_vals[XE_GPU_REG_SCRATCH_UMSK] >> scratch) & 1)) {
            shadow_vals[base_index] = rex::byte_swap(p[cnt - 1]);
            decode_pending_scratch_ |= UINT32_C(1) << scratch;
            p += cnt;
            continue;
          }
        }
        reader.set_read_offset(uint32_t((p - ib_words) * sizeof(uint32_t)));
        if (!ExecutePacketType0(&reader, packet)) {
          REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
          assert_always();
          tape_ok = false;
          break;
        }
        skip_mode = SkipModeFast();
        if (!sync_from_reader()) break;
        continue;
      }
      if (packet_type == 0x03) {
        const uint32_t opcode = (packet >> 8) & 0x7F;
        const uint32_t cnt = ((packet >> 16) & 0x3FFF) + 1;
        ++decode_counts_.type3[opcode];
        if (size_t(end - p) < cnt) [[unlikely]] {
          REXGPU_ERROR("ExecutePacketType3 overflow in linear IB path");
          assert_always();
          tape_ok = false;
          break;
        }
        if constexpr (kRecordTape) if (tape_ok) {
          const uint8_t pred = uint8_t(packet & 1u);
          switch (opcode) {
            case PM4_NOP:
              if (cnt == 3) {
                const uint32_t magic = rex::byte_swap(p[0]);
                if (magic == system::d3d_draw::kMarkerMagic) {
                  abort_tape(TapeAbortReason::kMarker);
                } else if (magic == system::d3d_draw::kReplaceMagic) {
                  tape_flush_im();
                  tape_push_op(Depth1TapeOp::kSliceMarker, pred, uint8_t(opcode), hdr_offset,
                               raw_packet);
                }
              }
              break;
            case PM4_SET_BIN_MASK_LO:
              if (cnt == 1) {
                rec_pending_bin_guards_.push_back(
                    Depth1WindowGuard{Depth1WindowGuard::kBinMaskLo, pred, hdr_offset + 1u, 0});
                tape_push_op(Depth1TapeOp::kBinMaskLo, pred, uint8_t(opcode), hdr_offset,
                             raw_packet);
              } else {
                abort_tape(TapeAbortReason::kOther);
              }
              break;
            case PM4_SET_BIN_MASK_HI:
              if (cnt == 1) {
                rec_pending_bin_guards_.push_back(
                    Depth1WindowGuard{Depth1WindowGuard::kBinMaskHi, pred, hdr_offset + 1u, 0});
                tape_push_op(Depth1TapeOp::kBinMaskHi, pred, uint8_t(opcode), hdr_offset,
                             raw_packet);
              } else {
                abort_tape(TapeAbortReason::kOther);
              }
              break;
            case PM4_SET_BIN_MASK:
              if (cnt == 2) {
                rec_pending_bin_guards_.push_back(
                    Depth1WindowGuard{Depth1WindowGuard::kBinMask, pred, hdr_offset + 1u, 0});
                tape_push_op(Depth1TapeOp::kBinMask, pred, uint8_t(opcode), hdr_offset, raw_packet);
              } else {
                abort_tape(TapeAbortReason::kOther);
              }
              break;
            case PM4_SET_BIN_SELECT_LO:
            case PM4_SET_BIN_SELECT_HI:
            case PM4_SET_BIN_SELECT:
              abort_tape(TapeAbortReason::kBinSelect);
              break;
            case PM4_XE_SWAP:
            case PM4_ME_INIT:
              abort_tape(TapeAbortReason::kOther);
              break;
            case PM4_INTERRUPT:
              tape_flush_im();
              tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset, raw_packet);
              break;
            case PM4_MEM_WRITE:
            case PM4_COND_WRITE:
            case PM4_REG_TO_MEM:
              if (!pred) {
                tape_flush_im();
                tape_push_op(Depth1TapeOp::kType3At, 0, uint8_t(opcode), hdr_offset, raw_packet);
              } else {
                abort_tape(TapeAbortReason::kOther);
              }
              break;
            case PM4_SET_CONSTANT: {
              static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
              const uint32_t offset_type = rex::byte_swap(p[0]);
              const uint32_t type = (offset_type >> 16) & 0xFF;
              if (type >= std::size(kBase)) {
                tape_ok = false;
              } else {
                const uint32_t start = kBase[type] + (offset_type & 0x7FF);
                const uint32_t n = cnt - 1;
                if (D3dCensusSkippableRange(start, n, 3)) {
                  ++tape_rec->skipped_const_packets;
                } else if (start <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                           start + n > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
                  const uint32_t val_off =
                      hdr_offset + 2u + (XE_GPU_REG_PA_SC_WINDOW_OFFSET - start);
                  if (!pred && ((rex::byte_swap(ib_words[val_off]) >> 16) & 0x7FFFu) == 0) {
                    abort_tape(TapeAbortReason::kWindow);
                  } else {
                    tape_push_window_guard(
                        Depth1WindowGuard{Depth1WindowGuard::kInlineWindow, pred, val_off, 0});
                    if (start <= XE_GPU_REG_RB_MODECONTROL &&
                        start + n > XE_GPU_REG_RB_MODECONTROL) {
                      rec_rb_mode_touched = true;
                    }
                    tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset,
                                 raw_packet);
                  }
                } else {
                  if (start <= XE_GPU_REG_RB_MODECONTROL &&
                      start + n > XE_GPU_REG_RB_MODECONTROL) {
                    rec_rb_mode_touched = true;
                  }
                  tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset,
                               raw_packet);
                }
              }
            } break;
            case PM4_LOAD_ALU_CONSTANT:
              if (cnt < 3) {
                tape_ok = false;
              } else {
                static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
                const uint32_t offset_type = rex::byte_swap(p[1]);
                const uint32_t type = (offset_type >> 16) & 0xFF;
                const uint32_t n = rex::byte_swap(p[2]) & 0xFFFu;
                if (type >= std::size(kBase)) {
                  tape_ok = false;
                } else {
                  const uint32_t start = kBase[type] + (offset_type & 0x7FF);
                  if (D3dCensusSkippableRange(start, n, 3)) {
                    ++tape_rec->skipped_const_packets;
                  } else if (start <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                             start + n > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
                    const uint32_t waddr = rex::byte_swap(ib_words[hdr_offset + 1u]) & 0x3FFFFFFFu;
                    const uint32_t delta = XE_GPU_REG_PA_SC_WINDOW_OFFSET - start;
                    const PageBucketRange extra_range =
                        ComputePageBucketRange(waddr + delta * 4u, 1u);
                    pre_bucket_sum += AddDepth1PageBuckets(tape_rec->page_buckets, extra_range);
                    tape_push_window_guard(Depth1WindowGuard{
                        Depth1WindowGuard::kIndirectWindow, pred, hdr_offset + 1u, delta});
                    if (start <= XE_GPU_REG_RB_MODECONTROL &&
                        start + n > XE_GPU_REG_RB_MODECONTROL) {
                      rec_rb_mode_touched = true;
                    }
                    tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset,
                                 raw_packet);
                  } else {
                    if (start <= XE_GPU_REG_RB_MODECONTROL &&
                        start + n > XE_GPU_REG_RB_MODECONTROL) {
                      rec_rb_mode_touched = true;
                    }
                    tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset,
                                 raw_packet);
                  }
                }
              }
              break;
            case PM4_SET_CONSTANT2:
            case PM4_SET_SHADER_CONSTANTS: {
              const uint32_t start = rex::byte_swap(p[0]) & 0xFFFFu;
              const uint32_t n = cnt - 1;
              if (D3dCensusSkippableRange(start, n, 3)) {
                ++tape_rec->skipped_const_packets;
              } else if (start <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                         start + n > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
                const uint32_t val_off =
                    hdr_offset + 2u + (XE_GPU_REG_PA_SC_WINDOW_OFFSET - start);
                if (!pred && ((rex::byte_swap(ib_words[val_off]) >> 16) & 0x7FFFu) == 0) {
                  abort_tape(TapeAbortReason::kWindow);
                } else {
                  tape_push_window_guard(
                      Depth1WindowGuard{Depth1WindowGuard::kInlineWindow, pred, val_off, 0});
                  if (start <= XE_GPU_REG_RB_MODECONTROL &&
                      start + n > XE_GPU_REG_RB_MODECONTROL) {
                    rec_rb_mode_touched = true;
                  }
                  tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset,
                               raw_packet);
                }
              } else {
                if (start <= XE_GPU_REG_RB_MODECONTROL &&
                    start + n > XE_GPU_REG_RB_MODECONTROL) {
                  rec_rb_mode_touched = true;
                }
                tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset, raw_packet);
              }
            } break;
            case PM4_INDIRECT_BUFFER:
            case PM4_INDIRECT_BUFFER_PFD:
              if (cnt == 2) {
                tape_flush_im();
                tape_push_op(Depth1TapeOp::kNestedIb, pred, uint8_t(opcode), hdr_offset,
                             raw_packet);
              } else {
                tape_ok = false;
              }
              break;
            case PM4_EVENT_WRITE:
              if (cnt == 1) {
                tape_push_op(Depth1TapeOp::kEventWrite, pred, uint8_t(opcode), hdr_offset,
                             raw_packet);
              } else {
                tape_ok = false;
              }
              break;
            case PM4_WAIT_REG_MEM:
              if (cnt == 5) {
                tape_push_op(Depth1TapeOp::kWaitRegMem, pred, uint8_t(opcode), hdr_offset,
                             raw_packet);
              } else {
                tape_ok = false;
              }
              break;
            case PM4_IM_LOAD:
              if (cnt == 2) {
                const uint32_t addr_type = rex::byte_swap(p[0]);
                const auto st = static_cast<xenos::ShaderType>(addr_type & 0x3u);
                if (st == xenos::ShaderType::kVertex || st == xenos::ShaderType::kPixel) {
                  if (pred) {
                    tape_flush_im();
                    tape_push_op(Depth1TapeOp::kImLoad, 1, uint8_t(opcode), hdr_offset, raw_packet);
                  } else if (st == xenos::ShaderType::kPixel) {
                    rec_ps_im_off = hdr_offset;
                    rec_ps_im_raw = raw_packet;
                    rec_ps_im_inline = false;
                  } else {
                    rec_vs_im_off = hdr_offset;
                    rec_vs_im_raw = raw_packet;
                    rec_vs_im_inline = false;
                  }
                } else {
                  tape_ok = false;
                }
              } else {
                tape_ok = false;
              }
              break;
            case PM4_IM_LOAD_IMMEDIATE:
              if (cnt >= 2) {
                const auto st = static_cast<xenos::ShaderType>(rex::byte_swap(p[0]));
                const uint32_t start_size = rex::byte_swap(p[1]);
                const uint32_t size_dwords = start_size & 0xFFFFu;
                if ((start_size >> 16) == 0 && cnt == size_dwords + 2 &&
                    (st == xenos::ShaderType::kVertex || st == xenos::ShaderType::kPixel)) {
                  if (pred) {
                    tape_flush_im();
                    tape_push_op(Depth1TapeOp::kImLoadImmediate, 1, uint8_t(opcode), hdr_offset,
                                 raw_packet);
                  } else if (st == xenos::ShaderType::kPixel) {
                    rec_ps_im_off = hdr_offset;
                    rec_ps_im_raw = raw_packet;
                    rec_ps_im_inline = true;
                  } else {
                    rec_vs_im_off = hdr_offset;
                    rec_vs_im_raw = raw_packet;
                    rec_vs_im_inline = true;
                  }
                } else {
                  tape_flush_im();
                  tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset,
                               raw_packet);
                }
              } else {
                tape_ok = false;
              }
              break;
            case PM4_DRAW_INDX:
            case PM4_DRAW_INDX_2:
              if (rec_rb_mode_touched ||
                  (shadow_vals[XE_GPU_REG_RB_MODECONTROL] & 0x7u) == 6u) {
                tape_flush_im();
                tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset, raw_packet);
              } else {
                tape_rec->requires_non_copy_entry = true;
                ++tape_rec->skipped_draws;
              }
              break;
            default:
              tape_flush_im();
              tape_push_op(Depth1TapeOp::kType3At, pred, uint8_t(opcode), hdr_offset, raw_packet);
              break;
          }
        }
        if ((packet & 1) && PredicatedOut(packet, opcode)) {
          p += cnt;
          continue;
        }
        switch (opcode) {
          case PM4_NOP:
            if (cnt != 3) {
              p += cnt;
              continue;
            }
            {
              const uint32_t magic = rex::byte_swap(p[0]);
              if (magic != system::d3d_draw::kMarkerMagic &&
                  magic != system::d3d_draw::kReplaceMagic) {
                p += 3;
                continue;
              }
            }
            break;
          case PM4_SET_BIN_MASK_LO:
            if (cnt == 1) {
              bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | uint64_t(rex::byte_swap(*p++));
              continue;
            }
            break;
          case PM4_SET_BIN_MASK_HI:
            if (cnt == 1) {
              bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (uint64_t(rex::byte_swap(*p++)) << 32);
              continue;
            }
            break;
          case PM4_SET_BIN_MASK:
            if (cnt == 2) {
              const uint64_t val_hi = rex::byte_swap(p[0]);
              const uint64_t val_lo = rex::byte_swap(p[1]);
              bin_mask_ = (val_hi << 32) | val_lo;
              p += 2;
              continue;
            }
            break;
          case PM4_SET_BIN_SELECT_LO:
            if (cnt == 1) {
              bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | uint64_t(rex::byte_swap(*p++));
              skip_mode = SkipModeFast();
              continue;
            }
            break;
          case PM4_SET_BIN_SELECT_HI:
            if (cnt == 1) {
              bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (uint64_t(rex::byte_swap(*p++)) << 32);
              skip_mode = SkipModeFast();
              continue;
            }
            break;
          case PM4_SET_CONSTANT: {
            static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
            const uint32_t offset_type = rex::byte_swap(p[0]);
            const uint32_t type = (offset_type >> 16) & 0xFF;
            if (type < std::size(kBase)) {
              const uint32_t start = kBase[type] + (offset_type & 0x7FF);
              const uint32_t n = cnt - 1;
              if (skip_mode && D3dCensusSkippableRange(start, n, skip_mode)) {
                PERF_counter_inc(kD3dCensusSkippedConstantPackets);
                p += cnt;
                continue;
              }
              if constexpr (!kRecordTape) {
                write_const_fast(start, p + 1, n);
              } else {
                PacketWriteRegistersFromMemFast(start, p + 1, n);
              }
              if (start <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                  start + n > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
                skip_mode = SkipModeFast();
              }
              p += cnt;
              continue;
            }
          } break;
          case PM4_LOAD_ALU_CONSTANT:
            if (cnt >= 3) {
              static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
              const uint32_t addr = rex::byte_swap(p[0]) & 0x3FFFFFFFu;
              const uint32_t offset_type = rex::byte_swap(p[1]);
              const uint32_t type = (offset_type >> 16) & 0xFF;
              const uint32_t n = rex::byte_swap(p[2]) & 0xFFFu;
              if (type < std::size(kBase)) {
                const uint32_t start = kBase[type] + (offset_type & 0x7FF);
                if (skip_mode && D3dCensusSkippableRange(start, n, skip_mode)) {
                  PERF_counter_inc(kD3dCensusSkippedConstantPackets);
                  p += cnt;
                  continue;
                }
                const uint32_t* xlat = memory_->TranslatePhysical<const uint32_t*>(addr);
                if constexpr (!kRecordTape) {
                  write_const_fast(start, xlat, n);
                } else {
                  PacketWriteRegistersFromMemFast(start, xlat, n);
                }
                if (start <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                    start + n > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
                  skip_mode = SkipModeFast();
                }
                p += cnt;
                continue;
              }
            }
            break;
          case PM4_SET_CONSTANT2:
          case PM4_SET_SHADER_CONSTANTS: {
            const uint32_t start = rex::byte_swap(p[0]) & 0xFFFFu;
            const uint32_t n = cnt - 1;
            if (skip_mode && D3dCensusSkippableRange(start, n, skip_mode)) {
              PERF_counter_inc(kD3dCensusSkippedConstantPackets);
              p += cnt;
              continue;
            }
            if constexpr (!kRecordTape) {
              write_const_fast(start, p + 1, n);
            } else {
              PacketWriteRegistersFromMemFast(start, p + 1, n);
            }
            if (start <= XE_GPU_REG_PA_SC_WINDOW_OFFSET &&
                start + n > XE_GPU_REG_PA_SC_WINDOW_OFFSET) {
              skip_mode = SkipModeFast();
            }
            p += cnt;
            continue;
          }
          case PM4_INDIRECT_BUFFER:
          case PM4_INDIRECT_BUFFER_PFD:
            if (cnt == 2) {
              const uint32_t list_ptr = CpuToGpu(rex::byte_swap(p[0]));
              const uint32_t list_length = rex::byte_swap(p[1]) & 0xFFFFFu;
              p += 2;
              const uint32_t cpu_ptr = GpuToCpu(list_ptr);
              if (d3d_list_mode_ && !trace_ib_writers_) {
                ++trace_ib_depth_;
                const bool handled = D3dListExecute(cpu_ptr, list_length);
                --trace_ib_depth_;
                if (handled) {
                  skip_mode = SkipModeFast();
                  continue;
                }
                d3d_list_already_tried_ = true;
              }
              ExecuteIndirectBuffer(cpu_ptr, list_length);
              skip_mode = SkipModeFast();
              continue;
            }
            break;
          case PM4_EVENT_WRITE:
            if (cnt == 1) {
              if (!SkipsDeadFlushRegisters()) {
                PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, rex::byte_swap(*p) & 0x3Fu);
              }
              ++p;
              continue;
            }
            break;
          case PM4_WAIT_REG_MEM:
            if (cnt == 5 && ExecuteWaitRegMemInline(p)) {
              p += 5;
              continue;
            }
            break;
          case PM4_IM_LOAD:
            if (cnt == 2) {
              const uint32_t addr_type = rex::byte_swap(p[0]);
              const auto shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3u);
              if (shader_type == xenos::ShaderType::kVertex ||
                  shader_type == xenos::ShaderType::kPixel) {
                const uint32_t addr = addr_type & ~0x3u;
                const uint32_t size_dwords = rex::byte_swap(p[1]) & 0xFFFFu;
                if (skip_mode && defer_im_load) {
                  const bool is_ps = shader_type == xenos::ShaderType::kPixel;
                  d3d_skipped_load_[is_ps] = {true, shader_type, addr,
                                              memory_->TranslatePhysical<uint32_t*>(addr),
                                              size_dwords, false};
                  ++d3d_skipped_load_seq_[is_ps];
                  d3d_skipped_loads_pending_ = true;
                  PERF_counter_inc(kD3dCensusSkippedShaderLoads);
                } else {
                  LoadGuestShader(shader_type, addr, size_dwords);
                }
                p += 2;
                continue;
              }
            }
            break;
          case PM4_IM_LOAD_IMMEDIATE:
            if (cnt >= 2) {
              const auto shader_type = static_cast<xenos::ShaderType>(rex::byte_swap(p[0]));
              const uint32_t start_size = rex::byte_swap(p[1]);
              const uint32_t size_dwords = start_size & 0xFFFFu;
              if ((start_size >> 16) == 0 && cnt == size_dwords + 2 &&
                  (shader_type == xenos::ShaderType::kVertex ||
                   shader_type == xenos::ShaderType::kPixel)) {
                if (skip_mode && defer_im_load) {
                  const bool is_ps = shader_type == xenos::ShaderType::kPixel;
                  d3d_skipped_load_[is_ps] = {true, shader_type, 0u, p + 2, size_dwords, true};
                  ++d3d_skipped_load_seq_[is_ps];
                  d3d_skipped_loads_pending_ = true;
                  PERF_counter_inc(kD3dCensusSkippedShaderLoads);
                } else if (record_split_ && SupportsDecoderShaderIdentity() && size_dwords > 0) {
                  const uint64_t key_addr = uint64_t(uintptr_t(p + 2));
                  const size_t cache_idx =
                      size_t(((key_addr ^ (key_addr >> 12)) ^ size_dwords)) &
                      (kDecoderInlineShaderCacheSize - 1);
                  Shader* const sh =
                      IdentifyShaderCached(decoder_inline_shader_cache_[cache_idx], shader_type, 0u,
                                           key_addr, p + 2, size_dwords);
                  if (sh) {
                    const bool is_ps = shader_type == xenos::ShaderType::kPixel;
                    d3d_skipped_load_[is_ps].valid = false;
                    d3d_skipped_loads_pending_ =
                        d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
                    RecordIdentifiedShaderPointer(shader_type, sh);
                  } else {
                    LoadInlineShader(shader_type, uint32_t(uintptr_t(p + 2)), p + 2, size_dwords);
                  }
                } else {
                  LoadInlineShader(shader_type, uint32_t(uintptr_t(p + 2)), p + 2, size_dwords);
                }
                p += cnt;
                continue;
              }
            }
            break;
          case PM4_DRAW_INDX:
          case PM4_DRAW_INDX_2:
            if (skip_mode && (shadow_vals[XE_GPU_REG_RB_MODECONTROL] & 0x7u) != 6u) {
              ++ib_stats.decoded_draws;
              PERF_counter_inc(kGpuDecodedDraws);
              ++untile_skipped_draws_;
              PERF_counter_inc(kD3dCensusSkippedDraws);
              p += cnt;
              continue;
            }
            if ((shadow_vals[XE_GPU_REG_RB_MODECONTROL] & 0x7u) != 6u && fuse_draw_registers_) {
              const uint32_t hdr_words = (opcode == PM4_DRAW_INDX) ? 1u : 0u;
              if (cnt > hdr_words) {
                reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
                vgt_draw_initiator.value = rex::byte_swap(p[hdr_words]);
                const uint32_t rem = cnt - hdr_words - 1u;
                if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA && rem >= 2u) {
                  if (d3d_skipped_loads_pending_) {
                    FlushSkippedShaderLoads();
                  }
                  const uint32_t dma_base = rex::byte_swap(p[hdr_words + 1u]);
                  reg::VGT_DMA_SIZE vgt_dma_size;
                  vgt_dma_size.value = rex::byte_swap(p[hdr_words + 2u]);
                  shadow_vals[XE_GPU_REG_VGT_DRAW_INITIATOR] = vgt_draw_initiator.value;
                  shadow_vals[XE_GPU_REG_VGT_DMA_BASE] = dma_base;
                  shadow_vals[XE_GPU_REG_VGT_DMA_SIZE] = vgt_dma_size.value;
                  const uint32_t index_size_bytes =
                      vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16
                          ? uint32_t(sizeof(uint16_t))
                          : uint32_t(sizeof(uint32_t));
                  DrawRecord record{};
                  record.packet = packet;
                  record.initiator = vgt_draw_initiator.value;
                  record.dma_base = dma_base;
                  record.dma_size = vgt_dma_size.value;
                  record.index_guest_base = dma_base & ~(index_size_bytes - 1u);
                  record.index_count = vgt_draw_initiator.num_indices;
                  record.index_length = vgt_dma_size.num_words * index_size_bytes;
                  record.set_flags(true, 3u, vgt_draw_initiator.index_size, vgt_dma_size.swap_mode);
                  record.opcode_name =
                      (opcode == PM4_DRAW_INDX) ? "PM4_DRAW_INDX" : "PM4_DRAW_INDX_2";
                  record.tiling_pass = TilingPassOfSelect();
                  record.list_ptr = trace_ib_ptr_;
                  ++ib_stats.decoded_draws;
                  PERF_counter_inc(kGpuDecodedDraws);
                  RecordDraw(record);
                  p += cnt;
                  continue;
                } else if (vgt_draw_initiator.source_select == xenos::SourceSelect::kAutoIndex) {
                  if (d3d_skipped_loads_pending_) {
                    FlushSkippedShaderLoads();
                  }
                  shadow_vals[XE_GPU_REG_VGT_DRAW_INITIATOR] = vgt_draw_initiator.value;
                  DrawRecord record{};
                  record.packet = packet;
                  record.initiator = vgt_draw_initiator.value;
                  record.opcode_name =
                      (opcode == PM4_DRAW_INDX) ? "PM4_DRAW_INDX" : "PM4_DRAW_INDX_2";
                  record.tiling_pass = TilingPassOfSelect();
                  record.list_ptr = trace_ib_ptr_;
                  record.set_flags(false, 1u, xenos::IndexFormat::kInt16, xenos::Endian::kNone);
                  ++ib_stats.decoded_draws;
                  PERF_counter_inc(kGpuDecodedDraws);
                  RecordDraw(record);
                  p += cnt;
                  continue;
                }
              }
            }
            break;
          default:
            break;
        }
        reader.set_read_offset(uint32_t((p - ib_words) * sizeof(uint32_t)));
        const uint32_t mem_epoch_pre_t3 = mem_write_epoch_;
        const uint64_t bucket_sum_pre_t3 =
            (kRecordTape && tape_ok) ? SumDepth1PageBuckets(tape_rec->page_buckets) : 0;
        if (!ExecutePacketType3(&reader, packet)) {
          REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
          assert_always();
          break;
        }
        if constexpr (kRecordTape) if (tape_ok && (opcode == PM4_MEM_WRITE || opcode == PM4_COND_WRITE ||
                        opcode == PM4_REG_TO_MEM)) {
          rec_self_mem_writes += (mem_write_epoch_ - mem_epoch_pre_t3);
          rec_self_bucket_delta +=
              (SumDepth1PageBuckets(tape_rec->page_buckets) - bucket_sum_pre_t3);
        }
        if (d3d_draw_open_) [[unlikely]] {
          while (reader.read_count()) {
            if (!ExecutePacketInline(&reader)) {
              REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
              assert_always();
              break;
            }
          }
          break;
        }
        skip_mode = SkipModeFast();
        if (!sync_from_reader()) break;
        continue;
      }
      // Type-1 packet (rare)
      if constexpr (kRecordTape) {
        tape_ok = false;
      }
      if (size_t(end - p) < 2) [[unlikely]] {
        REXGPU_ERROR("ExecutePacketType1 overflow in linear IB path");
        assert_always();
        break;
      }
      reader.set_read_offset(uint32_t((p - ib_words) * sizeof(uint32_t)));
      if (!ExecutePacketType1(&reader, packet)) {
        REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
        assert_always();
        break;
      }
      skip_mode = SkipModeFast();
      if (!sync_from_reader()) break;
    }
    };
    if (tape_ok) [[unlikely]] {
      run_linear_loop.template operator()<true>();
    } else {
      run_linear_loop.template operator()<false>();
    }
    if (tape_rec) {
      const uint64_t cur_bucket_sum = SumDepth1PageBuckets(tape_rec->page_buckets);
      const bool epoch_ok = (pre_bucket_sum + rec_self_bucket_delta == cur_bucket_sum);
      if (tape_ok && p == end && !d3d_draw_open_ && epoch_ok) {
        tape_rec->mem_epoch = mem_write_epoch_;
        tape_rec->self_mem_writes = rec_self_mem_writes;
        tape_rec->page_bucket_epoch_sum = cur_bucket_sum;
        tape_rec->self_bucket_delta = rec_self_bucket_delta;
        tape_rec->last_vs_im_offset = rec_vs_im_off;
        tape_rec->last_vs_im_raw = rec_vs_im_raw;
        tape_rec->last_vs_im_inline = rec_vs_im_inline;
        tape_rec->last_ps_im_offset = rec_ps_im_off;
        tape_rec->last_ps_im_raw = rec_ps_im_raw;
        tape_rec->last_ps_im_inline = rec_ps_im_inline;
        MarkCompiledListPages(ptr, count);
        auto add_sample = [&](uint32_t off) {
          if (off < count) {
            tape_rec->sample_checks.push_back(Depth1TapeCheck{off, ib_words[off]});
          }
        };
        for (uint32_t off = 0; off < std::min<uint32_t>(4u, count); ++off) {
          add_sample(off);
        }
        for (uint32_t off = 256u; off + 4u < count; off += 256u) {
          add_sample(off);
        }
        for (uint32_t off = (count > 4u ? count - 4u : 0u); off < count; ++off) {
          if (off >= 4u) add_sample(off);
        }
        tape_rec->valid = true;
        ++depth1_tape_recorded_;
      } else {
        tape_rec->aborted = true;
        tape_rec->valid = false;
        ++depth1_tape_aborted_;
        if (!tape_ok) {
          switch (tape_abort_reason) {
            case TapeAbortReason::kBinSelect:
              ++depth1_tape_abort_bin_select_;
              break;
            case TapeAbortReason::kMarker:
              ++depth1_tape_abort_marker_;
              break;
            case TapeAbortReason::kWindow:
              ++depth1_tape_abort_window_;
              break;
            case TapeAbortReason::kCap:
              ++depth1_tape_abort_cap_;
              break;
            default:
              ++depth1_tape_abort_other_;
              break;
          }
        } else if (!epoch_ok) {
          ++depth1_tape_abort_epoch_;
        } else {
          ++depth1_tape_abort_other_;
        }
      }
    }
  } else if (linear_later_tile_eligible) {
    const uint32_t* p = ib_words;
    const uint32_t* const end = ib_words + count;
    const uint32_t* next_prefetch = p;
    const uint32_t* const decode_vals =
        (record_split_ ? decode_register_file_.get() : register_file_)->values;
    const bool defer_im_load = !record_split_ || SupportsDecoderShaderIdentity();
    const uint32_t prefetch_l2_words = prefetch_l2_ahead_ >> 2;
    auto sync_from_reader = [&]() -> bool {
      if (!reader.read_count()) {
        return false;  // RingBuffer wrapped read_offset_ to 0 at end of buffer
      }
      p = ib_words + (reader.read_offset() >> 2);
      next_prefetch = p;
      return true;
    };
    while (p < end) {
      if (SkipModeFast() != 3) {
        reader.set_read_offset(uint32_t((p - ib_words) * sizeof(uint32_t)));
        if (!ExecutePacketInline(&reader)) {
          REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
          assert_always();
          break;
        }
        if (!sync_from_reader()) break;
        continue;
      }
      if (p >= next_prefetch) {
        __builtin_prefetch(p + 48);
        if (prefetch_l2_words) {
          __builtin_prefetch(p + prefetch_l2_words, 0, 2);
        }
        next_prefetch = p + 16;
      }
      const uint32_t packet = rex::byte_swap(*p++);
      if (packet == 0) {
        continue;
      }
      const uint32_t packet_type = packet >> 30;
      ++decode_counts_.packets[packet_type];
      if (packet_type == 0x02) {
        continue;  // Type-2 NOP
      }
      if (packet_type == 0x00) {
        const uint32_t cnt = ((packet >> 16) & 0x3FFF) + 1;
        if (size_t(end - p) < cnt) [[unlikely]] {
          REXGPU_ERROR("ExecutePacketType0 overflow in linear later-tile path");
          assert_always();
          break;
        }
        const uint32_t base_index = packet & 0x7FFF;
        const uint32_t write_one_reg = (packet >> 15) & 0x1;
        if (D3dCensusSkippableRange(base_index, write_one_reg ? 1 : cnt, 3)) {
          PERF_counter_inc(kD3dCensusSkippedConstantPackets);
          p += cnt;
          continue;
        }
        if ((write_one_reg || cnt == 1) && record_split_ && coalesce_scratch_ &&
            base_index >= XE_GPU_REG_SCRATCH_REG0 && base_index <= XE_GPU_REG_SCRATCH_REG7) {
          const uint32_t scratch = base_index - XE_GPU_REG_SCRATCH_REG0;
          if (!((decode_register_file_->values[XE_GPU_REG_SCRATCH_UMSK] >> scratch) & 1)) {
            decode_register_file_->values[base_index] = rex::byte_swap(p[cnt - 1]);
            decode_pending_scratch_ |= UINT32_C(1) << scratch;
            p += cnt;
            continue;
          }
        }
        reader.set_read_offset(uint32_t((p - ib_words) * sizeof(uint32_t)));
        if (!ExecutePacketType0(&reader, packet)) {
          REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
          assert_always();
          break;
        }
        if (!sync_from_reader()) break;
        continue;
      }
      if (packet_type == 0x03) {
        const uint32_t opcode = (packet >> 8) & 0x7F;
        const uint32_t cnt = ((packet >> 16) & 0x3FFF) + 1;
        ++decode_counts_.type3[opcode];
        if (size_t(end - p) < cnt) [[unlikely]] {
          REXGPU_ERROR("ExecutePacketType3 overflow in linear later-tile path");
          assert_always();
          break;
        }
        if ((packet & 1) && PredicatedOut(packet, opcode)) {
          p += cnt;
          continue;
        }
        switch (opcode) {
          case PM4_NOP:
            if (cnt != 3) {
              p += cnt;
              continue;
            }
            break;
          case PM4_SET_BIN_MASK_LO:
            if (cnt == 1) {
              bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | uint64_t(rex::byte_swap(*p++));
              continue;
            }
            break;
          case PM4_SET_BIN_MASK_HI:
            if (cnt == 1) {
              bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (uint64_t(rex::byte_swap(*p++)) << 32);
              continue;
            }
            break;
          case PM4_INDIRECT_BUFFER:
          case PM4_INDIRECT_BUFFER_PFD:
            if (cnt == 2) {
              const uint32_t list_ptr = CpuToGpu(rex::byte_swap(p[0]));
              const uint32_t list_length = rex::byte_swap(p[1]) & 0xFFFFFu;
              p += 2;
              ExecuteIndirectBuffer(GpuToCpu(list_ptr), list_length);
              continue;
            }
            break;
          case PM4_IM_LOAD_IMMEDIATE:
            if (cnt >= 2) {
              const auto shader_type = static_cast<xenos::ShaderType>(rex::byte_swap(p[0]));
              const uint32_t start_size = rex::byte_swap(p[1]);
              const uint32_t size_dwords = start_size & 0xFFFFu;
              if ((start_size >> 16) == 0 && cnt == size_dwords + 2 &&
                  (shader_type == xenos::ShaderType::kVertex ||
                   shader_type == xenos::ShaderType::kPixel)) {
                LoadInlineShader(shader_type, uint32_t(uintptr_t(p + 2)), p + 2, size_dwords);
                p += cnt;
                continue;
              }
            }
            break;
          case PM4_DRAW_INDX:
          case PM4_DRAW_INDX_2:
            if ((decode_vals[XE_GPU_REG_RB_MODECONTROL] & 0x7u) != 6u) {
              ++ib_stats.decoded_draws;
              PERF_counter_inc(kGpuDecodedDraws);
              ++untile_skipped_draws_;
              PERF_counter_inc(kD3dCensusSkippedDraws);
              p += cnt;
              continue;
            }
            break;
          case PM4_SET_CONSTANT: {
            static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
            const uint32_t offset_type = rex::byte_swap(p[0]);
            const uint32_t type = (offset_type >> 16) & 0xFF;
            if (type < std::size(kBase) &&
                D3dCensusSkippableRange(kBase[type] + (offset_type & 0x7FF), cnt - 1, 3)) {
              PERF_counter_inc(kD3dCensusSkippedConstantPackets);
              p += cnt;
              continue;
            }
          } break;
          case PM4_LOAD_ALU_CONSTANT:
            if (cnt >= 3) {
              static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
              const uint32_t offset_type = rex::byte_swap(p[1]);
              const uint32_t type = (offset_type >> 16) & 0xFF;
              const uint32_t regs = rex::byte_swap(p[2]) & 0xFFF;
              if (type < std::size(kBase) &&
                  D3dCensusSkippableRange(kBase[type] + (offset_type & 0x7FF), regs, 3)) {
                PERF_counter_inc(kD3dCensusSkippedConstantPackets);
                p += cnt;
                continue;
              }
            }
            break;
          case PM4_SET_CONSTANT2:
          case PM4_SET_SHADER_CONSTANTS:
            if (D3dCensusSkippableRange(rex::byte_swap(p[0]) & 0xFFFF, cnt - 1, 3)) {
              PERF_counter_inc(kD3dCensusSkippedConstantPackets);
              p += cnt;
              continue;
            }
            break;
          case PM4_IM_LOAD:
            if (defer_im_load && cnt == 2) {
              const uint32_t addr_type = rex::byte_swap(p[0]);
              const auto shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3);
              if (shader_type == xenos::ShaderType::kVertex ||
                  shader_type == xenos::ShaderType::kPixel) {
                const uint32_t addr = addr_type & ~0x3u;
                const uint32_t size_dwords = rex::byte_swap(p[1]) & 0xFFFFu;
                const bool is_ps = shader_type == xenos::ShaderType::kPixel;
                d3d_skipped_load_[is_ps] = {true, shader_type, addr,
                                            memory_->TranslatePhysical<uint32_t*>(addr),
                                            size_dwords};
                ++d3d_skipped_load_seq_[is_ps];
                d3d_skipped_loads_pending_ = true;
                PERF_counter_inc(kD3dCensusSkippedShaderLoads);
                p += 2;
                continue;
              }
            }
            break;
          default:
            break;
        }
        reader.set_read_offset(uint32_t((p - ib_words) * sizeof(uint32_t)));
        if (!ExecutePacketType3(&reader, packet)) {
          REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
          assert_always();
          break;
        }
        if (!sync_from_reader()) break;
        continue;
      }
      // Type-1 packet (rare)
      if (size_t(end - p) < 2) [[unlikely]] {
        REXGPU_ERROR("ExecutePacketType1 overflow in linear later-tile path");
        assert_always();
        break;
      }
      reader.set_read_offset(uint32_t((p - ib_words) * sizeof(uint32_t)));
      if (!ExecutePacketType1(&reader, packet)) {
        REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
        assert_always();
        break;
      }
      if (!sync_from_reader()) break;
    }
  } else {
    do {
      if (!ExecutePacketInline(&reader)) {
        // Return up a level if we encounter a bad packet.
        REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
        assert_always();
        break;
      }
    } while (reader.read_count());
  }
  if (d3d_list_verify_depth_ == trace_ib_depth_) D3dListVerifyEnd();

  if (template_stats) {
    RecordCall([this]() { TemplateStatsIbEnd(); });
  }
  if (probe_ib) {
    ReplayProbeIb& ib = *probe_ib;
    const uint32_t drawn = uint32_t((ib_stats.decoded_draws - probe_decoded_before) -
                                    (untile_skipped_draws_ - probe_untile_before) +
                                    (replay_probe.replayed_draws - probe_replayed_before));
    if (probe_level >= 0) {
      ReplayProbeCapture& capture = replay_probe.levels[probe_level];
      ib.skippable = capture.skippable;
      ib.drawn_draws = drawn;
      ib.nested.swap(capture.nested);
      ib.exit_registers.clear();
      ib.exit_registers.reserve(capture.touched.size());
      const uint32_t* exit_values = decode_regs().values;
      for (uint32_t index : capture.touched) {
        ib.exit_registers.emplace_back(index, exit_values[index]);
      }
      ib.words.clear();
      ib.words_ok = false;
      if (record_split_) {
        FlushPendingScratchWrites();
        last_constant_run_batch_ = nullptr;
        const RecordWords& words = record_batch_->words;
        capture.words.insert(capture.words.end(), words.begin() + capture.word_offset,
                             words.end());
        ib.words.swap(capture.words);
        ib.words_ok = capture.words_ok;
        for (int type = 0; type < 2; ++type) {
          ib.exit_shader_valid[type] = decode_last_shader_load_[type].valid;
          ib.exit_shader_hash[type] = decode_last_shader_load_[type].hash;
          ib.exit_shader_dwords[type] = decode_last_shader_load_[type].dword_count;
        }
        uint32_t draws = 0;
        for (size_t i = 0; i < ib.words.size();) {
          switch (ib.words[i]) {
            case kRecordRun:
              i += 3 + ib.words[i + 2];
              break;
            case kRecordOne:
              i += 3;
              break;
            case kRecordCall:
              i += 2;
              break;
            case kRecordDraw:
              ++draws;
              i += 1 + kDrawRecordWords;
              break;
            case kRecordLoadShader:
              i += 1 + kLoadShaderRecordWords;
              break;
            default:
              ib.words_ok = false;
              i = ib.words.size();
              break;
          }
        }
        ib.drawn_draws = draws;
      }
      ib.exit_bin_select = bin_select_;
      ib.exit_bin_mask = bin_mask_;
      ib.exit_vertex_shader = active_vertex_shader_;
      ib.exit_pixel_shader = active_pixel_shader_;
      const int64_t hash_start_ns = ReplayProbeNowNs();
      ib.hash = ib.capture_hash = ReplayProbeHash(memory_, ptr, count, ib.nested) | 1;
      PERF_counter_add(kReplayProbeHashNs, ReplayProbeNowNs() - hash_start_ns);
      replay_probe.active = uint32_t(probe_level);
      replay_probe.capturing = replay_probe.active != 0;
    }
    if (probe_repeat) {
      --replay_probe.repeat_depth;
      if (probe_outer_repeat) {
        PERF_counter_add(kReplayProbeDrawnInRepeatIbs, drawn);
        if (ib.capture_hash == ib.hash && ib.skippable) {
          PERF_counter_add(kReplayProbeDrawnInSkippableRepeatIbs, drawn);
        }
      }
    }
    if (trace_ib_depth_ == 1) {
      PERF_counter_add(kReplayProbeDrawnInIbs, drawn);
    }
  }
  if (ib_stats_enabled) {
    // Nested buffers count in both.
    const uint64_t draws = ib_stats.decoded_draws - draws_before;
    ib_stats.draws += draws;
    if (ib_repeat) ib_stats.repeat_draws += draws;
  }
}

void CommandProcessor::TemplateStatsIbBegin(uint64_t ib_key, bool repeat) {
  // A buffer executed more than once a frame (per pass, per view) compares
  // with its previous execution in the same order.
  const uint32_t occurrence = template_stats_occurrences_[ib_key]++;
  TemplateStatsIb& ib = template_stats_stack_.emplace_back();
  ib.key = ib_key ^ (uint64_t(occurrence) * UINT64_C(0x9E3779B97F4A7C15));
  ib.repeat = repeat;
}

void CommandProcessor::TemplateStatsIbEnd() {
  if (template_stats_stack_.empty()) {
    return;
  }
  TemplateStatsIb ib = std::move(template_stats_stack_.back());
  template_stats_stack_.pop_back();
  TemplateStatsCounts& counts = template_stats_;
  const size_t draws = ib.signatures.size();
  counts.draws_in_ibs += draws;
  ++counts.ibs;
  if (ib.repeat) {
    counts.draws_in_repeated_ibs += draws;
  }
  auto& last = template_stats_last_[ib.key];
  size_t matching = 0, run = 0, in_runs = 0, replayable = 0;
  for (size_t i = 0; i < draws; ++i) {
    if (i < last.size()) {
      for (size_t part = 0; part < kTemplateParts; ++part) {
        counts.parts_matching[part] += last[i][part] == ib.signatures[i][part];
      }
    }
    if (i < last.size() && std::equal(last[i].begin(), last[i].begin() + kTemplateGuestParts,
                                      ib.signatures[i].begin())) {
      ++counts.draws_matching_with_constants;
    }
    const auto& signature = ib.signatures[i];
    counts.draws_transferring += signature[7] != 0;
    counts.draws_uploading += signature[8] != 0;
    const bool state_matches = i < last.size() && std::equal(last[i].begin(), last[i].begin() + 5,
                                                             signature.begin());
    if (state_matches && last[i][6] == signature[6] && !signature[7] && !last[i][7]) {
      ++replayable;
    }
    if (state_matches) {
      ++matching;
      ++run;
    } else {
      // Runs of 8 or more draws are what a replay would take whole.
      if (run >= 8) in_runs += run;
      run = 0;
    }
  }
  if (run >= 8) in_runs += run;
  counts.draws_matching += matching;
  counts.draws_in_matching_runs += in_runs;
  if (draws && matching == draws && last.size() == draws) {
    ++counts.matching_ibs;
    counts.draws_in_matching_ibs += draws;
  }
  counts.draws_replayable += replayable;
  if (draws && replayable == draws && last.size() == draws) {
    ++counts.replayable_ibs;
    counts.draws_in_replayable_ibs += draws;
  }
  last = std::move(ib.signatures);
}

void CommandProcessor::TemplateStatsDrawHost(uint64_t bound_views_hash, bool transferred,
                                             bool uploaded) {
  if (template_stats_stack_.empty() || template_stats_stack_.back().signatures.empty()) {
    return;
  }
  auto& signature = template_stats_stack_.back().signatures.back();
  signature[6] = bound_views_hash;
  signature[7] = transferred;
  signature[8] = uploaded;
}

void CommandProcessor::TemplateStatsDraw(const uint64_t (&parts)[kTemplateGuestParts]) {
  ++template_stats_.draws;
  if (!template_stats_stack_.empty() && template_stats_stack_.back().signatures.empty() &&
      (template_stats_stack_.back().key * UINT64_C(0x9E3779B97F4A7C15)) >> 58 == 0) {
    std::vector<uint32_t>& last = template_stats_registers_[template_stats_stack_.back().key];
    const uint32_t* now = register_file_->values;
    if (last.size() == XE_GPU_REG_SHADER_CONSTANT_000_X) {
      for (uint32_t i = 0; i < XE_GPU_REG_SHADER_CONSTANT_000_X; ++i) {
        if (last[i] != now[i] && !IsPerDrawRegister(i)) ++template_stats_register_diffs_[i];
      }
    }
    last.assign(now, now + XE_GPU_REG_SHADER_CONSTANT_000_X);
  }
  if (!template_stats_stack_.empty()) {
    auto& signature = template_stats_stack_.back().signatures.emplace_back();
    signature.fill(0);
    std::copy(std::begin(parts), std::end(parts), signature.begin());
  }
}

void CommandProcessor::TemplateStatsFrame() {
  template_stats_occurrences_.clear();
  TemplateStatsCounts& c = template_stats_;
  if (++c.frames < 600) {
    return;
  }
  const double f = double(c.frames);
  auto percent = [&](uint64_t part) { return 100.0 * double(part) / double(std::max<uint64_t>(c.draws, 1)); };
  REXGPU_INFO(
      "Draw templates per frame over 600 frames: {:.0f} draws, {:.0f} in indirect buffers "
      "({:.1f} %), {:.0f} in byte-identical buffers ({:.1f} %), {:.0f} matching their previous "
      "execution's signature ({:.1f} %), {:.0f} in matching runs of 8+ ({:.1f} %), {:.0f} in "
      "wholly matching buffers ({:.1f} %, {:.1f} of {:.1f} buffers)",
      c.draws / f, c.draws_in_ibs / f, percent(c.draws_in_ibs), c.draws_in_repeated_ibs / f,
      percent(c.draws_in_repeated_ibs), c.draws_matching / f, percent(c.draws_matching),
      c.draws_in_matching_runs / f, percent(c.draws_in_matching_runs),
      c.draws_in_matching_ibs / f, percent(c.draws_in_matching_ibs), c.matching_ibs / f,
      c.ibs / f);
  REXGPU_INFO(
      "Draw templates: parts matching at the same position: state {:.1f} %, shaders and packet "
      "{:.1f} %, index buffer {:.1f} %, texture fetch {:.1f} %, vertex fetch {:.1f} %, "
      "constants {:.1f} %; whole signature with constants {:.1f} %",
      percent(c.parts_matching[0]), percent(c.parts_matching[1]), percent(c.parts_matching[2]),
      percent(c.parts_matching[3]), percent(c.parts_matching[4]), percent(c.parts_matching[5]),
      percent(c.draws_matching_with_constants));
  REXGPU_INFO(
      "Draw templates (LS-3.3): {:.1f} % of draws needed an EDRAM transfer and {:.1f} % a shared "
      "memory upload; host image views and samplers matching at matching positions {:.1f} %; "
      "{:.0f} draws a frame ({:.1f} %) replayable as recorded commands with fresh constants, "
      "{:.0f} ({:.1f} %) in wholly replayable buffers ({:.1f} buffers)",
      percent(c.draws_transferring), percent(c.draws_uploading), percent(c.parts_matching[6]),
      c.draws_replayable / f, percent(c.draws_replayable), c.draws_in_replayable_ibs / f,
      percent(c.draws_in_replayable_ibs), c.replayable_ibs / f);
  std::vector<std::pair<uint64_t, uint32_t>> diffs;
  for (const auto& [index, count] : template_stats_register_diffs_) diffs.emplace_back(count, index);
  std::sort(diffs.rbegin(), diffs.rend());
  std::string top;
  for (size_t i = 0; i < diffs.size() && i < 16; ++i) {
    top += fmt::format(" {:04X}x{}", diffs[i].second, diffs[i].first);
  }
  REXGPU_INFO("Draw templates: registers differing at sampled buffers' first draws:{}", top);
  template_stats_register_diffs_.clear();
  c = TemplateStatsCounts();
}

void CommandProcessor::ExecutePacket(uint32_t ptr, uint32_t count) {
  // Execute commands!
  memory::RingBuffer reader(memory_->TranslatePhysical(ptr), count * sizeof(uint32_t));
  reader.set_write_offset(count * sizeof(uint32_t));
  do {
    if (!ExecutePacket(&reader)) {
      REXGPU_ERROR("**** ExecutePacket: Failed to execute packet.");
      assert_always();
      break;
    }
  } while (reader.read_count());
}

bool CommandProcessor::ExecuteHostPackets(const uint32_t* dwords, uint32_t count) {
  if (!count) return true;
  memory::RingBuffer reader(reinterpret_cast<uint8_t*>(const_cast<uint32_t*>(dwords)),
                            count * sizeof(uint32_t));
  reader.set_write_offset(count * sizeof(uint32_t));
  do {
    if (!ExecutePacket(&reader)) return false;
  } while (reader.read_count());
  return true;
}

[[gnu::noinline]] void CommandProcessor::ExecutePacketExtras(memory::RingBuffer* reader, uint32_t packet,
                                                            uint32_t packet_offset) {
  const uint32_t packet_type = packet >> 30;
  if (d3d_census_decoder::Active()) {
    d3d_census_decoder::Packet(packet_offset, packet);
  }
  if (packet_recorder_) {
    uint32_t dword_count = 1;
    switch (packet_type) {
      case 0x00:
      case 0x03:
        dword_count += ((packet >> 16) & 0x3FFF) + 1;
        break;
      case 0x01:
        dword_count += 2;
        break;
      default:
        break;
    }
    const uint32_t opcode = (packet >> 8) & 0x7F;
    // Indirect buffers are recorded as the packets they contain.
    if (packet_type != 0x03 ||
        (opcode != PM4_INDIRECT_BUFFER && opcode != PM4_INDIRECT_BUFFER_PFD)) {
      std::vector<uint32_t> dwords(dword_count);
      memory::RingBuffer copy = *reader;
      copy.set_read_offset(packet_offset);
      if (copy.Read(reinterpret_cast<uint8_t*>(dwords.data()), dword_count * sizeof(uint32_t)) ==
          dword_count * sizeof(uint32_t)) {
        packet_recorder_(dwords.data(), dword_count);
      }
    }
  }
}

bool CommandProcessor::InLaterTile() const {
  // SkipMode's test without its setting: a later tiling pass, window y offset not 0.
  if (TilingPassOfSelect() <= 0) return false;
  const uint32_t* values = (record_split_ ? decode_register_file_.get() : register_file_)->values;
  const int32_t window_y = int32_t(((values[XE_GPU_REG_PA_SC_WINDOW_OFFSET] >> 16) & 0x7FFF) << 17) >> 17;
  return window_y != 0;
}


[[gnu::always_inline]] inline bool CommandProcessor::ExecutePacketInline(memory::RingBuffer* reader) {
  // The command stream ahead of this packet, asked for now: the title's Direct3D wrote it on another core, frames
  // ago for its display lists, and the first load of each packet was the decoder's largest stall (FH1-nx console
  // profile, 2026-10-29). A prefetch never faults, past the buffer's end included.
  __builtin_prefetch(reinterpret_cast<const void*>(reader->read_ptr() + 192));
  if (prefetch_l2_ahead_) {
    __builtin_prefetch(reinterpret_cast<const void*>(reader->read_ptr() + prefetch_l2_ahead_), 0, 2);
  }
  const uint32_t packet_offset = reader->read_offset();
  if (cs_scheduler::Enabled()) [[unlikely]] {
    cs_scheduler::Call(packet_offset);
  }
  const uint32_t packet = reader->ReadAndSwap<uint32_t>();
  const uint32_t packet_type = packet >> 30;
#if defined(REXGLUE_ENABLE_CS_PROBES)
  if (session_probe::Enabled() || (cs_scheduler::Enabled() && cs_scheduler::Mode() != 3)) {
    uint32_t words = 1;
    if (packet && (packet_type == 0 || packet_type == 3)) words += ((packet >> 16) & 0x3FFF) + 1;
    else if (packet_type == 1) words += 2;
    memory::RingBuffer copy = *reader;
    copy.set_read_offset(packet_offset);
    auto range = copy.BeginRead(size_t(words) * 4);
    if (range.first_length + range.second_length != size_t(words) * 4)
      rex::FatalError("CS-0.1 cannot hash a truncated PM4 packet");
    session_pm4_hash_ = session_probe::Digest(range.first, range.first_length, session_pm4_hash_);
    session_pm4_hash_ = session_probe::Digest(range.second, range.second_length, session_pm4_hash_);
    session_pm4_words_ += words;
    if (packet_type == 3 && ((packet >> 8) & 0x7F) == PM4_XE_SWAP) {
      session_probe::Scalar(session_probe::Kind::kPm4Frame, session_pm4_frame_, session_pm4_hash_);
      session_probe::Scalar(session_probe::Kind::kPm4Words, session_pm4_frame_++, session_pm4_words_);
      session_probe::Flush();
      session_pm4_hash_ = UINT64_C(14695981039346656037);
      session_pm4_words_ = 0;
    }
  }
#endif
  if (packet == 0) {
    return true;
  }
  ++decode_counts_.packets[packet_type];
  if (packet_type == 3) {
    ++decode_counts_.type3[(packet >> 8) & 0x7F];
  }
  if (d3d_census_decoder::Active() || packet_recorder_) [[unlikely]] {
    ExecutePacketExtras(reader, packet, packet_offset);
  }

  if (packet == 0xCDCDCDCD) {
    REXGPU_WARN("GPU packet is CDCDCDCD - probably read uninitialized memory!");
  }

  bool result = false;
  const bool timed = decode_timing_.load(std::memory_order_relaxed);
  const uint64_t timing_start = timed ? DecodeTimingTick() : 0;
  switch (packet_type) {
    case 0x00:
      result = ExecutePacketType0(reader, packet);
      break;
    case 0x01:
      result = ExecutePacketType1(reader, packet);
      break;
    case 0x02:
      result = ExecutePacketType2(reader, packet);
      break;
    case 0x03:
      result = ExecutePacketType3(reader, packet);
      break;
    default:
      assert_unhandled_case(packet_type);
      break;
  }
  if (timed) [[unlikely]] {
    uint32_t cls = 6;
    if (packet_type == 0) {
      cls = 0;
    } else if (packet_type == 3) {
      const uint32_t op = (packet >> 8) & 0x7F;
      if (op == 0x3F || op == 0x3E) {
        return result;  // indirect buffer: its own packets are timed
      }
      cls = (op == 0x22 || op == 0x36)                                  ? 1
            : (op == 0x2D || op == 0x55 || op == 0x2F || op == 0x56)    ? 2
            : (op == 0x27 || op == 0x2B)                                ? 3
            : (op >= 0x60 && op <= 0x63)                                ? 4
                                                                        : 5;
    }
    decode_timing_ticks_[cls] += DecodeTimingTick() - timing_start;
    ++decode_timing_calls_[cls];
  }
  return result;
}

bool CommandProcessor::ExecutePacket(memory::RingBuffer* reader) { return ExecutePacketInline(reader); }

bool CommandProcessor::ExecutePacketType0(memory::RingBuffer* reader, uint32_t packet) {
  // Type-0 packet.
  // Write count registers in sequence to the registers starting at
  // (base_index << 2).

  uint32_t count = ((packet >> 16) & 0x3FFF) + 1;
  if (reader->read_count() < count * sizeof(uint32_t)) {
    REXGPU_ERROR("ExecutePacketType0 overflow (read count {:08X}, packet count {:08X})",
                 reader->read_count(), count * sizeof(uint32_t));
    return false;
  }

  if (d3d_draw_open_ && D3dDrawType0(reader, packet)) {
    return true;
  }
  uint32_t base_index = (packet & 0x7FFF);
  uint32_t write_one_reg = (packet >> 15) & 0x1;
  if (const int32_t skip = SkipModeFast();
      skip >= 2 && D3dCensusSkippableRange(base_index, write_one_reg ? 1 : count, skip)) {
    // DL-1.1: state of a visible buffer.
    PERF_counter_inc(kD3dCensusSkippedConstantPackets);
    reader->AdvanceRead(count * sizeof(uint32_t));
    return true;
  }
  if (!write_one_reg) {
    WriteRegisterRangeFromRing(reader, base_index, count);
    return true;
  }
  for (uint32_t m = 0; m < count; m++) {
    uint32_t reg_data = reader->ReadAndSwap<uint32_t>();
    PacketWriteRegister(base_index, reg_data);
  }

  return true;
}

bool CommandProcessor::ExecutePacketType1(memory::RingBuffer* reader, uint32_t packet) {
  // Type-1 packet.
  // Contains two registers of data. Type-0 should be more common.
  uint32_t reg_index_1 = packet & 0x7FF;
  uint32_t reg_index_2 = (packet >> 11) & 0x7FF;
  uint32_t reg_data_1 = reader->ReadAndSwap<uint32_t>();
  uint32_t reg_data_2 = reader->ReadAndSwap<uint32_t>();
  PacketWriteRegister(reg_index_1, reg_data_1);
  PacketWriteRegister(reg_index_2, reg_data_2);
  return true;
}

bool CommandProcessor::ExecutePacketType2(memory::RingBuffer* reader, uint32_t packet) {
  // Type-2 packet.
  // No-op. Do nothing.
  return true;
}

bool CommandProcessor::ExecutePacketType3(memory::RingBuffer* reader, uint32_t packet) {
  // Type-3 packet.
  uint32_t opcode = (packet >> 8) & 0x7F;
  uint32_t count = ((packet >> 16) & 0x3FFF) + 1;
  auto data_start_offset = reader->read_offset();

  if (reader->read_count() < count * sizeof(uint32_t)) {
    REXGPU_ERROR("ExecutePacketType3 overflow (read count {:08X}, packet count {:08X})",
                 reader->read_count(), count * sizeof(uint32_t));
    return false;
  }

  // SET_BIN_MASK_LO/HI are 40 % of FH1's type-3 packets (about 16,000 a frame) and only store the mask: done before
  // the prologue below, which none of its parts concerns when the packet is not predicated and no bin trace, D3D draw
  // capture or replay probe capture is running (gpu_type3_bin_mask_fast).
  // The same for the constant and shader-load packets (another 40 %): of the prologue they need only the later-tile
  // skip, and nothing after their handler applies to them (no CPU-visible write).
  if (!(packet & 1) && trace_bins_vblank_ < 0 && !d3d_draw_open_ && !replay_probe.capturing && bin_mask_fast_) {
    switch (opcode) {
      case PM4_SET_BIN_MASK_LO:
      case PM4_SET_BIN_MASK_HI:
        if (count == 1) {
          const uint64_t value = reader->ReadAndSwap<uint32_t>();
          bin_mask_ = opcode == PM4_SET_BIN_MASK_LO ? (bin_mask_ & 0xFFFFFFFF00000000ull) | value
                                                    : (bin_mask_ & 0xFFFFFFFFull) | (value << 32);
          return true;
        }
        break;
      case PM4_SET_CONSTANT:
      case PM4_SET_CONSTANT2:
      case PM4_LOAD_ALU_CONSTANT:
      case PM4_IM_LOAD: {
        if (const int32_t skip = SkipModeFast(); skip >= 2 && D3dCensusSkipConstants(reader, opcode, count, skip)) {
          return true;
        }
        switch (opcode) {
          case PM4_SET_CONSTANT:
            return ExecutePacketType3_SET_CONSTANT(reader, packet, count);
          case PM4_SET_CONSTANT2:
            return ExecutePacketType3_SET_CONSTANT2(reader, packet, count);
          case PM4_LOAD_ALU_CONSTANT:
            return ExecutePacketType3_LOAD_ALU_CONSTANT(reader, packet, count);
          default:
            return ExecutePacketType3_IM_LOAD(reader, packet, count);
        }
      }
      default:
        break;
    }
  }

  // & 1 == predicate - when set, we do bin check to see if we should execute
  // the packet. Only type 3 packets are affected.
  // We also skip predicated swaps, as they are never valid (probably?).
  if (opcode == PM4_XE_SWAP) {
    ++trace_swaps_;
    d3d_census_decoder::Swap();
    if (d3d_draw_) D3dDrawSwap();
    D3dListSwap();
    D3dShaderCacheSwap();
    d3d_program_mode_ =
        SupportsDrawPrograms() ? uint32_t(std::max(REXCVAR_GET(gpu_d3d_program), 0)) : 0;
    system::d3d_program::SetMode(d3d_program_mode_);
    system::d3d_program::Swap();
    if (trace_swaps_ % 600 == 0 && (depth1_tape_replays_ || depth1_tape_recorded_ || depth1_tape_aborted_)) {
      REXGPU_INFO(
          "Depth-1 later-tile tape (600 swaps): {} replays ({} dwords skipped), {} recorded, {} aborted "
          "(bin_sel={} marker={} window={} cap={} epoch={} other={}), fails "
          "(rb_copy={} diff={} window={} bucket_refreshed={})",
          depth1_tape_replays_, depth1_tape_dwords_skipped_, depth1_tape_recorded_,
          depth1_tape_aborted_, depth1_tape_abort_bin_select_, depth1_tape_abort_marker_,
          depth1_tape_abort_window_, depth1_tape_abort_cap_, depth1_tape_abort_epoch_,
          depth1_tape_abort_other_, depth1_tape_fail_rb_copy_, depth1_tape_fail_diff_,
          depth1_tape_fail_window_, depth1_tape_bucket_refreshed_);
      depth1_tape_replays_ = 0;
      depth1_tape_dwords_skipped_ = 0;
      depth1_tape_recorded_ = 0;
      depth1_tape_aborted_ = 0;
      depth1_tape_abort_bin_select_ = 0;
      depth1_tape_abort_marker_ = 0;
      depth1_tape_abort_window_ = 0;
      depth1_tape_abort_cap_ = 0;
      depth1_tape_abort_epoch_ = 0;
      depth1_tape_abort_other_ = 0;
      depth1_tape_fail_rb_copy_ = 0;
      depth1_tape_fail_diff_ = 0;
      depth1_tape_fail_window_ = 0;
      depth1_tape_bucket_refreshed_ = 0;
    }
  }
  if (opcode == PM4_XE_SWAP) {
    trace_bins_vblank_ = REXCVAR_GET(gpu_trace_bins_vblank);
  }
  const bool trace_bins = trace_bins_vblank_ >= 0 && trace_swaps_ == uint32_t(trace_bins_vblank_);
  if (trace_bins &&
      (opcode == PM4_SET_BIN_MASK || opcode == PM4_SET_BIN_MASK_LO ||
       opcode == PM4_SET_BIN_MASK_HI || opcode == PM4_SET_BIN_SELECT_LO ||
       opcode == PM4_SET_BIN_SELECT_HI || opcode == PM4_EVENT_WRITE_EXT ||
       opcode == PM4_DRAW_INDX || opcode == PM4_DRAW_INDX_2 || opcode == PM4_INTERRUPT ||
       opcode == PM4_INDIRECT_BUFFER || opcode == PM4_INDIRECT_BUFFER_PFD)) {
    const uint32_t* words =
        reinterpret_cast<const uint32_t*>(reader->read_ptr());
    REXGPU_INFO("BINTRACE vb {} d {} op {:02X} pred {} sel {:016X} mask {:016X} woff {:08X} w0 {:08X} w1 {:08X}",
                counter_, trace_ib_depth_, opcode, packet & 1, bin_select_, bin_mask_,
                register_file_->values[XE_GPU_REG_PA_SC_WINDOW_OFFSET],
                count > 0 ? rex::byte_swap(words[0]) : 0u, count > 1 ? rex::byte_swap(words[1]) : 0u);
  }
  if (d3d_draw_open_ && D3dDrawType3(reader, packet, opcode, count)) {
    return true;
  }
  if (d3d_list_verify_depth_ == trace_ib_depth_ &&
      (opcode == PM4_DRAW_INDX || opcode == PM4_DRAW_INDX_2)) {
    D3dListVerifyDraw();
  }
  if ((packet & 1) && PredicatedOut(packet, opcode)) {
    reader->AdvanceRead(count * sizeof(uint32_t));
    return true;
  }

  if (replay_probe.capturing) {
    // A buffer is skippable only if it sets state, constants and shaders and
    // draws: anything that writes memory, signals, waits or reads back stays.
    switch (opcode) {
      case PM4_NOP:
      case PM4_INDIRECT_BUFFER:
      case PM4_INDIRECT_BUFFER_PFD:
      case PM4_DRAW_INDX:
      case PM4_DRAW_INDX_2:
      case PM4_SET_CONSTANT:
      case PM4_SET_CONSTANT2:
      case PM4_LOAD_ALU_CONSTANT:
      case PM4_SET_SHADER_CONSTANTS:
      case PM4_IM_LOAD:
      case PM4_IM_LOAD_IMMEDIATE:
      case PM4_SET_BIN_MASK:
      case PM4_SET_BIN_MASK_LO:
      case PM4_SET_BIN_MASK_HI:
      case PM4_SET_BIN_SELECT:
      case PM4_SET_BIN_SELECT_LO:
      case PM4_SET_BIN_SELECT_HI:
        break;
      default:
        ReplayProbeMarkUnskippable();
        break;
    }
  }

  if (const int32_t skip = SkipModeFast(); skip >= 2 && D3dCensusSkipConstants(reader, opcode, count, skip)) {
    return true;
  }

  bool cpu_visible_write = false;
  switch (opcode) {
    case PM4_INTERRUPT:
    case PM4_XE_SWAP:
    case PM4_REG_TO_MEM:
    case PM4_MEM_WRITE:
    case PM4_COND_WRITE:
    case PM4_EVENT_WRITE_SHD:
    case PM4_EVENT_WRITE_EXT:
    case PM4_EVENT_WRITE_ZPD:
      if (!record_split_) {
        FlushCpuVisibleResults();
      } else if (opcode != PM4_EVENT_WRITE_EXT && opcode != PM4_XE_SWAP &&
                 opcode != PM4_EVENT_WRITE_SHD && opcode != PM4_INTERRUPT &&
                 opcode != PM4_EVENT_WRITE_ZPD) {
        // (EVENT_WRITE_ZPD: either a fixed fake count written immediately, or a recorder-ordered
        // kRecordEventWriteZpd record bracketing draws without stalling the decoder. FH1 sends 72-180/frame at night.)
        // The CPU may read what the draws before this wrote: let the
        // recorder finish them first. Screen extents are constant; the swap,
        // fence writes and interrupts are recorded in order like draws, so
        // the title sees a fence only once the recorder has consumed the
        // draws before it.
        RecordCall([this]() { FlushCpuVisibleResults(); });
        RecordSync();
        ++g_decoder_record_syncs;  // reported with the WAIT_REG_MEM line
      }
      cpu_visible_write = true;
      break;
    default:
      break;
  }

  bool result = false;
  switch (opcode) {
    case PM4_ME_INIT:
      result = ExecutePacketType3_ME_INIT(reader, packet, count);
      break;
    case PM4_NOP:
      result = ExecutePacketType3_NOP(reader, packet, count);
      break;
    case PM4_INTERRUPT:
      result = ExecutePacketType3_INTERRUPT(reader, packet, count);
      break;
    case PM4_XE_SWAP:
      result = ExecutePacketType3_XE_SWAP(reader, packet, count);
      break;
    case PM4_INDIRECT_BUFFER:
    case PM4_INDIRECT_BUFFER_PFD:
      result = ExecutePacketType3_INDIRECT_BUFFER(reader, packet, count);
      break;
    case PM4_WAIT_REG_MEM:
      result = ExecutePacketType3_WAIT_REG_MEM(reader, packet, count);
      break;
    case PM4_REG_RMW:
      result = ExecutePacketType3_REG_RMW(reader, packet, count);
      break;
    case PM4_REG_TO_MEM:
      result = ExecutePacketType3_REG_TO_MEM(reader, packet, count);
      break;
    case PM4_MEM_WRITE:
      result = ExecutePacketType3_MEM_WRITE(reader, packet, count);
      break;
    case PM4_COND_WRITE:
      result = ExecutePacketType3_COND_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE:
      result = ExecutePacketType3_EVENT_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_SHD:
      result = ExecutePacketType3_EVENT_WRITE_SHD(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_EXT:
      result = ExecutePacketType3_EVENT_WRITE_EXT(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_ZPD:
      result = ExecutePacketType3_EVENT_WRITE_ZPD(reader, packet, count);
      break;
    case PM4_DRAW_INDX:
      result = ExecutePacketType3_DRAW_INDX(reader, packet, count);
      break;
    case PM4_DRAW_INDX_2:
      result = ExecutePacketType3_DRAW_INDX_2(reader, packet, count);
      break;
    case PM4_SET_CONSTANT:
      result = ExecutePacketType3_SET_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_CONSTANT2:
      result = ExecutePacketType3_SET_CONSTANT2(reader, packet, count);
      break;
    case PM4_LOAD_ALU_CONSTANT:
      result = ExecutePacketType3_LOAD_ALU_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_SHADER_CONSTANTS:
      result = ExecutePacketType3_SET_SHADER_CONSTANTS(reader, packet, count);
      break;
    case PM4_IM_LOAD:
      result = ExecutePacketType3_IM_LOAD(reader, packet, count);
      break;
    case PM4_IM_LOAD_IMMEDIATE:
      result = ExecutePacketType3_IM_LOAD_IMMEDIATE(reader, packet, count);
      break;
    case PM4_INVALIDATE_STATE:
      result = ExecutePacketType3_INVALIDATE_STATE(reader, packet, count);
      break;
    case PM4_VIZ_QUERY:
      result = ExecutePacketType3_VIZ_QUERY(reader, packet, count);
      break;

    case PM4_SET_BIN_MASK_LO: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_MASK_HI: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_LO: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_HI: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_MASK: {
      assert_true(count == 2);
      uint64_t val_hi = reader->ReadAndSwap<uint32_t>();
      uint64_t val_lo = reader->ReadAndSwap<uint32_t>();
      bin_mask_ = (val_hi << 32) | val_lo;
      result = true;
    } break;
    case PM4_WAIT_FOR_IDLE: {
      // This opcode is used by 5454084E while going / being ingame.
      assert_true(count == 1);
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      REXGPU_INFO("GPU wait for idle = {:08X}", value);
#if defined(REXGLUE_ENABLE_CS_PROBES)
      if (REXCVAR_GET(gpu_true_fence_completion)) {
        RecordCall([this]() { AwaitGuestGpuCompletionIfRequested(); });
        PublishRecordBatch();
      }
#endif
      result = true;
      break;
    }

    default:
      REXGPU_INFO("Unimplemented GPU OPCODE: 0x{:02X}\t\tCOUNT: {}\n", opcode, count);
      assert_always();
      reader->AdvanceRead(count * sizeof(uint32_t));
      break;
  }

  assert_true(reader->read_offset() ==
              (data_start_offset + (count * sizeof(uint32_t))) % reader->capacity());
  // Wakes guest threads blocked on a fence word instead of polling it.
  if (cpu_visible_write) system::SignalGpuWrite();
  return result;
}

bool CommandProcessor::PredicatedOutSlow(uint32_t opcode) const {
  // Untiled, the first tile also runs the later tiles' objects; the packets
  // predicated on a whole later tile set that tile's window offset,
  // scissors and resolve destination, and stay with their tile.
  const bool tile_state = (bin_mask_ & 0xFFFFFFFFu) == bin_mask_ &&
                          (bin_mask_ & ~uint64_t(3)) &&
                          (bin_mask_ == (uint64_t(3) << rex::tzcnt(uint32_t(bin_mask_)))) &&
                          !(rex::tzcnt(uint32_t(bin_mask_)) & 1);
  const uint64_t select = untile_select_all_ && TilingPassOfSelect() == 0 && !tile_state
                              ? ~uint64_t(0)
                              : bin_select_;
  const bool any_pass = (select & bin_mask_) != 0;
  return !any_pass || opcode == PM4_XE_SWAP;
}

bool CommandProcessor::ExecutePacketType3_ME_INIT(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  // initialize CP's micro-engine
  me_bin_.clear();
  for (uint32_t i = 0; i < count; i++) {
    me_bin_.push_back(reader->ReadAndSwap<uint32_t>());
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_NOP(memory::RingBuffer* reader, uint32_t packet,
                                              uint32_t count) {
  if (count == 3) {
    // DL-1.2: a D3D-level draw's marker (rex/system/d3d_draw.h).
    const uint32_t magic = reader->ReadAndSwap<uint32_t>();
    const uint32_t id = reader->ReadAndSwap<uint32_t>();
    const uint32_t mode = reader->ReadAndSwap<uint32_t>();
    if (magic == system::d3d_draw::kMarkerMagic) {
      D3dDrawMarker(id, mode);
    } else if (magic == system::d3d_draw::kReplaceMagic) {
      // DL-2.1: a replaced draw call (arena offset, (id << 2) | mode).
      D3dSliceMarker(id, mode);
    }
    return true;
  }
  // skip N 32-bit words to get to the next packet
  // No-op, ignore some data.
  reader->AdvanceRead(count * sizeof(uint32_t));
  return true;
}

void CommandProcessor::ReplayInterrupt(uint32_t cpu_mask) {
  if (record_split_ && decode_time_callbacks_) {
    // gpu_decode_time_callbacks: the callback from the decoder (an XHostThread, as the one command thread is).
    RecordLagGuard();
    ++decode_time_interrupts_;
    for (int n = 0; n < 6; n++) {
      if ((cpu_mask & (1 << n)) && graphics_system_) {
        graphics_system_->DispatchInterruptCallback(1, n);
      }
    }
    return;
  }
  RecordCall([this, cpu_mask]() {
    if (session_probe::Enabled()) session_probe::Scalar(session_probe::Kind::kGpuInterrupt, 0, cpu_mask);
#if defined(REXGLUE_ENABLE_CS_PROBES)
    AwaitGuestGpuCompletionIfRequested();
#endif
    if (record_split_) {
      FlushCpuVisibleResults();
    }
    auto complete = [this, cpu_mask]() {
      for (int n = 0; n < 6; n++) {
        if (cpu_mask & (1 << n)) {
          if (graphics_system_) {
            graphics_system_->DispatchInterruptCallback(1, n);
          }
        }
      }
    };
#if defined(REXGLUE_ENABLE_CS_PROBES)
    PublishGuestCompletion(std::move(complete));
#else
    complete();
#endif
  });
  PublishRecordBatch();
}

bool CommandProcessor::ExecutePacketType3_INTERRUPT(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // generate interrupt from the command stream
  uint32_t cpu_mask = reader->ReadAndSwap<uint32_t>();
  if (decoder_capture_hook_) [[unlikely]] {
    OnDecoderInterrupt(cpu_mask);
  }
  ReplayInterrupt(cpu_mask);
  return true;
}

bool CommandProcessor::ExecutePacketType3_XE_SWAP(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  if (REXCVAR_GET(gpu_ib_identity_stats) && ++ib_stats.frames == 600) {
    const double f = double(ib_stats.frames);
    REXGPU_INFO(
        "Indirect buffers per frame over 600 frames: {:.1f} executed, {:.1f} repeated byte for "
        "byte ({:.1f} %); dwords {:.0f}, repeated {:.0f} ({:.1f} %); draws inside {:.0f}, in "
        "repeated buffers {:.0f} ({:.1f} %); {} distinct buffers seen",
        ib_stats.ibs / f, ib_stats.repeats / f, 100.0 * ib_stats.repeats / std::max<uint64_t>(ib_stats.ibs, 1),
        ib_stats.dwords / f, ib_stats.repeat_dwords / f,
        100.0 * ib_stats.repeat_dwords / std::max<uint64_t>(ib_stats.dwords, 1), ib_stats.draws / f,
        ib_stats.repeat_draws / f, 100.0 * ib_stats.repeat_draws / std::max<uint64_t>(ib_stats.draws, 1),
        ib_stats.last_hash.size());
    ib_stats.frames = ib_stats.ibs = ib_stats.repeats = ib_stats.dwords = ib_stats.repeat_dwords =
        ib_stats.draws = ib_stats.repeat_draws = 0;
  }

#ifdef REXGLUE_ENABLE_PERF_COUNTERS
  {
    static uint64_t last_frame_tick = 0;
    uint64_t now = rex::chrono::Clock::QueryHostTickCount();
    if (last_frame_tick) {
      uint64_t freq = rex::chrono::Clock::QueryHostTickFrequency();
      int64_t dt_us = static_cast<int64_t>((now - last_frame_tick) * 1000000 / freq);
      PROFILE_FRAME_TIME_US(dt_us);
      PROFILE_FPS(freq / (now - last_frame_tick));
    }
    last_frame_tick = now;
  }
#endif
  rex::perf::Profiler::Flip();
#if REX_PLATFORM_SWITCH
  RexSwitchSampleCoreIdle();  // the decoder moves over the cores the recorder leaves: each gets samples
#endif

  // Xenia-specific VdSwap hook.
  // VdSwap will post this to tell us we need to swap the screen/fire an
  // interrupt.
  // 63 words here, but only the first has any data.
  uint32_t magic = reader->ReadAndSwap<memory::fourcc_t>();
  assert_true(magic == kSwapSignature);

  // TODO(benvanik): only swap frontbuffer ptr.
  uint32_t frontbuffer_ptr = reader->ReadAndSwap<uint32_t>();
  uint32_t frontbuffer_width = reader->ReadAndSwap<uint32_t>();
  uint32_t frontbuffer_height = reader->ReadAndSwap<uint32_t>();
  reader->AdvanceRead((count - 4) * sizeof(uint32_t));

  if (!record_split_) {
    ExecuteXeSwapRecord(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
  } else {
    FlushPendingScratchWrites();
    uint32_t* dst = record_batch_->words.Alloc(1 + kXeSwapRecordWords);
    dst[0] = kRecordXeSwap;
    dst[1] = frontbuffer_ptr;
    dst[2] = frontbuffer_width;
    dst[3] = frontbuffer_height;
    PublishRecordBatch();
  }

  ++counter_;
  return true;
}

void CommandProcessor::ExecuteXeSwapRecord(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                                           uint32_t frontbuffer_height) {
  // FH1's VdSwap packet ordinal pairs with its ordered title source markers.
  rex::perf::TraceCriticalPath("consumed_swap", int64_t(observation_frame_sequence_),
                               int64_t(frontbuffer_ptr));
  IssueSwap(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);
  ++observation_frame_sequence_;
  debug_frame_draw_index_ = 0;
  if (REXCVAR_GET(gpu_template_stats)) {
    TemplateStatsFrame();
  }
}

bool CommandProcessor::ExecutePacketType3_INDIRECT_BUFFER(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  // indirect buffer dispatch
  uint32_t list_ptr = CpuToGpu(reader->ReadAndSwap<uint32_t>());
  uint32_t list_length = reader->ReadAndSwap<uint32_t>();
  assert_zero(list_length & ~0xFFFFF);
  list_length &= 0xFFFFF;
  ExecuteIndirectBuffer(GpuToCpu(list_ptr), list_length);
  return true;
}

namespace {
// gpu_trace_wait_reg_mem_writers: the guest writes to the armed pages; the
// waiting loop re-arms the page after each.
std::atomic<uint32_t> wait_writer_logs{0};
std::atomic<bool> wait_word_armed{false};
void LogWaitWordAccess(void*, uint32_t physical_address, uint32_t length, bool is_write) {
  wait_word_armed.store(false, std::memory_order_relaxed);
  // Each address once per 256 writes: frequent writers (the vblank callback)
  // would use up the log otherwise.
  static std::atomic<uint32_t> repeats[64];
  const uint32_t address = memory::CurrentAccessFaultVirtualAddress();
  if (!is_write || repeats[(address >> 2) & 63].fetch_add(1, std::memory_order_relaxed) % 256 ||
      wait_writer_logs.fetch_add(1, std::memory_order_relaxed) >= 2000) {
    return;
  }
  const auto* thread_state = runtime::ThreadState::Get();
  const PPCContext* context = thread_state ? thread_state->context() : nullptr;
  REXGPU_INFO(
      "WAIT_REG_MEM word page {:08X}+{:X} written at {:08X} by thread 0x{:X}, guest lr {:08X} "
      "r3 {:08X} r31 {:08X}",
      physical_address, length, memory::CurrentAccessFaultVirtualAddress(),
      rex::thread::current_thread_id(),
      context ? uint32_t(context->lr) : 0u, context ? context->r3.u32 : 0u,
      context ? context->r31.u32 : 0u);
}
}  // namespace

bool CommandProcessor::ExecuteWaitRegMemInline(const uint32_t* payload) {
  const uint32_t wait_info = rex::byte_swap(payload[0]);
  const uint32_t poll_reg_addr = rex::byte_swap(payload[1]);
  const uint32_t ref = rex::byte_swap(payload[2]);
  const uint32_t mask = rex::byte_swap(payload[3]);
  const bool is_memory = (wait_info & 0x10u) != 0;
  uint32_t value = 0;
  if (is_memory) {
    bool from_pending = false;
    uint32_t pending_word = 0;
    const uint32_t aligned_addr = poll_reg_addr & ~uint32_t(0x3);
    if (record_split_ && pending_fences_count_.load(std::memory_order_acquire) != 0) {
      std::lock_guard lock(pending_fences_mutex_);
      for (const PendingFence& f : pending_fences_) {
        if (f.address == aligned_addr) {
          from_pending = true;
          pending_word = f.value;
          break;
        }
      }
    }
    const uint32_t raw =
        from_pending ? pending_word
                     : *reinterpret_cast<const uint32_t*>(memory_->TranslatePhysical(aligned_addr));
    value = xenos::GpuSwap(raw, static_cast<xenos::Endian>(poll_reg_addr & 0x3));
  } else {
    if (poll_reg_addr == XE_GPU_REG_COHER_STATUS_HOST) {
      MakeCoherent();
    }
    value = ReadRegisterValue(poll_reg_addr);
  }
  switch (wait_info & 0x7u) {
    case 0x0:
      return false;
    case 0x1:
      return (value & mask) < ref;
    case 0x2:
      return (value & mask) <= ref;
    case 0x3:
      return (value & mask) == ref;
    case 0x4:
      return (value & mask) != ref;
    case 0x5:
      return (value & mask) >= ref;
    case 0x6:
      return (value & mask) > ref;
    case 0x7:
      return true;
    default:
      return false;
  }
}

bool CommandProcessor::ExecutePacketType3_WAIT_REG_MEM(memory::RingBuffer* reader, uint32_t packet,
                                                       uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // wait until a register or memory location is a specific value

  uint32_t wait_info = reader->ReadAndSwap<uint32_t>();
  uint32_t poll_reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t ref = reader->ReadAndSwap<uint32_t>();
  uint32_t mask = reader->ReadAndSwap<uint32_t>();
  uint32_t wait = reader->ReadAndSwap<uint32_t>();

  bool is_memory = (wait_info & 0x10) != 0;

  bool matched = false;
  bool slept = false;
  std::chrono::steady_clock::time_point wait_start{};
  uint32_t first_value = 0, last_value = 0;
  // A word an earlier EVENT_WRITE_SHD writes, still in the recorder's queue: the value the stream leaves there.
  bool from_pending = false;
  uint32_t pending_word = 0;
  if (is_memory && record_split_ && pending_fences_count_.load(std::memory_order_acquire) != 0) {
    const uint32_t aligned_addr = poll_reg_addr & ~uint32_t(0x3);
    std::lock_guard lock(pending_fences_mutex_);
    for (const PendingFence& f : pending_fences_) {
      if (f.address == aligned_addr) {
        from_pending = true;
        pending_word = f.value;
        break;
      }
    }
  }
  const bool had_pending = from_pending;
  do {
    uint32_t value = 0;
    if (is_memory) {
      value = from_pending ? pending_word
                           : *reinterpret_cast<uint32_t*>(
                                 memory_->TranslatePhysical(poll_reg_addr & ~uint32_t(0x3)));
      from_pending = false;  // a retry reads memory: by then the recorder may have stored it
      value = xenos::GpuSwap(value, static_cast<xenos::Endian>(poll_reg_addr & 0x3));
    } else {
      value = ReadRegisterValue(poll_reg_addr);
      if (poll_reg_addr == XE_GPU_REG_COHER_STATUS_HOST) {
        MakeCoherent();
        value = ReadRegisterValue(poll_reg_addr);
      }
    }
    switch (wait_info & 0x7) {
      case 0x0:  // Never.
        matched = false;
        break;
      case 0x1:  // Less than reference.
        matched = (value & mask) < ref;
        break;
      case 0x2:  // Less than or equal to reference.
        matched = (value & mask) <= ref;
        break;
      case 0x3:  // Equal to reference.
        matched = (value & mask) == ref;
        break;
      case 0x4:  // Not equal to reference.
        matched = (value & mask) != ref;
        break;
      case 0x5:  // Greater than or equal to reference.
        matched = (value & mask) >= ref;
        break;
      case 0x6:  // Greater than reference.
        matched = (value & mask) > ref;
        break;
      case 0x7:  // Always
        matched = true;
        break;
    }
    last_value = value;
    if (!matched) {
      if (wait_start == std::chrono::steady_clock::time_point{}) {
        wait_start = std::chrono::steady_clock::now();
        first_value = value;
        if (is_memory && REXCVAR_GET(gpu_trace_wait_reg_mem_writers)) {
          static std::atomic<uint32_t> wait_logs{0};
          if (wait_logs.fetch_add(1, std::memory_order_relaxed) < 200) {
            REXGPU_INFO("WAIT_REG_MEM waits on {:08X} (function {}, ref {:08X}, mask {:08X}): "
                        "now {:08X}",
                        poll_reg_addr, wait_info & 7, ref, mask, value);
          }
          static void* const callback =
              memory_->RegisterPhysicalMemoryAccessCallback(LogWaitWordAccess, nullptr);
          (void)callback;
          memory_->EnablePhysicalMemoryAccessCallbacks(poll_reg_addr & 0x1FFFFFFC, 4, false,
                                                       false, true);
        }
        // Let the recorder work through what was decoded while this waits.
        PublishRecordBatch();
      }
      if (is_memory && REXCVAR_GET(gpu_trace_wait_reg_mem_writers) &&
          !wait_word_armed.exchange(true, std::memory_order_relaxed)) {
        memory_->EnablePhysicalMemoryAccessCallbacks(poll_reg_addr & 0x1FFFFFFC, 4, false, false,
                                                     true);
      }
      if (cs_scheduler::InActor()) {
        cs_scheduler::Point(poll_reg_addr,cs_scheduler::PointKind::kWait,true,100000);
        continue;
      }
      // Wait.
      if (wait >= 0x100) {
        if (!record_split_) {
          PrepareForWait();
        }
        // A configured short sleep bounds polling even without VSync.
        // Android defaults to this to avoid burning a core while waiting.
        const WaitRegMemPolicy policy = CurrentWaitRegMemPolicy();
        if (!REXCVAR_GET(vsync) && policy.sleep_us == 0) {
          rex::thread::MaybeYield();
        } else if (std::chrono::steady_clock::now() - wait_start <
                   std::chrono::microseconds(policy.yield_us)) {
          rex::thread::MaybeYield();
        } else if (const int32_t sleep_us = policy.sleep_us) {
          if (sleep_us >= 1000) {
            rex::thread::Wait(vblank_event_.get(), false,
                              std::chrono::milliseconds(sleep_us / 1000));
          } else {
            // WaitUntil uses a high-resolution waitable timer on Windows, where
            // Sleep rounds anything under a millisecond down to a yield (LS-2.2).
            rex::thread::WaitUntil(std::chrono::steady_clock::now() +
                                   std::chrono::microseconds(sleep_us));
          }
          slept = true;
        } else {
          // Sleep, but wake up after a guest vblank interrupt: games wait here
          // for values their interrupt handler changes (the frame flip), and a
          // full sleep added up to a millisecond to every such wait.
          rex::thread::Wait(vblank_event_.get(), false, std::chrono::milliseconds(wait / 0x100));
          slept = true;
        }
        rex::thread::SyncMemory();
        if (!record_split_) {
          ReturnFromWait();
        }

        if (!worker_running_) {
          // Short-circuited exit.
          return false;
        }
      } else {
        rex::thread::MaybeYield();
      }
    }
  } while (!matched);
  {
    // Every 10 s on the decoder: how many waits stopped it, and for how long (the 2026-11-12 race profile had it
    // asleep here 17 % of the time).
    thread_local uint64_t memory_waits = 0, pending_seen = 0, waits_memory = 0, waits_register = 0;
    thread_local double waited_ms = 0;
    thread_local std::chrono::steady_clock::time_point report{};
    memory_waits += is_memory;
    pending_seen += had_pending;
    const auto now = std::chrono::steady_clock::now();
    if (wait_start != std::chrono::steady_clock::time_point{}) {
      ++(is_memory ? waits_memory : waits_register);
      waited_ms += std::chrono::duration<double, std::milli>(now - wait_start).count();
    }
    if (now - report >= std::chrono::seconds(10)) {
      if (report != std::chrono::steady_clock::time_point{}) {
        REXGPU_INFO("WAIT_REG_MEM, last 10 s: {} on memory ({} on a fence still queued for the recorder), stopped "
                    "the decoder {} times on memory and {} on registers, {:.1f} ms in all; {} memory writes "
                    "waited for the recorder to drain",
                    memory_waits, pending_seen, waits_memory, waits_register, waited_ms, g_decoder_record_syncs);
        g_decoder_record_syncs = 0;
      }
      report = now;
      memory_waits = pending_seen = waits_memory = waits_register = 0;
      waited_ms = 0;
    }
  }
  if (wait_start != std::chrono::steady_clock::time_point{}) {
    const auto waited = std::chrono::steady_clock::now() - wait_start;
    PERF_counter_inc(kGpuRegMemWaitCount);
    if (slept) PERF_counter_inc(kGpuRegMemSleptCount);
    PERF_counter_add(kGpuThreadRegMemWaitNs,
                     std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count());
    if (const int32_t log_ms = REXCVAR_GET(gpu_log_long_wait_reg_mem_ms);
        log_ms > 0 && waited >= std::chrono::milliseconds(log_ms)) {
      REXGPU_WARN("WAIT_REG_MEM waited {:.1f} ms on {} {:08X} (function {}, ref {:08X}, mask "
                  "{:08X}): {:08X} -> {:08X}",
                  std::chrono::duration<double, std::milli>(waited).count(),
                  is_memory ? "memory" : "register", poll_reg_addr, wait_info & 7, ref, mask,
                  first_value, last_value);
    }
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_RMW(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  // register read/modify/write
  // ? (used during shader upload and edram setup)
  uint32_t rmw_info = reader->ReadAndSwap<uint32_t>();
  uint32_t and_mask = reader->ReadAndSwap<uint32_t>();
  uint32_t or_mask = reader->ReadAndSwap<uint32_t>();
  uint32_t value = decode_regs().values[rmw_info & 0x1FFF];
  if ((rmw_info >> 31) & 0x1) {
    // & reg
    value &= decode_regs().values[and_mask & 0x1FFF];
  } else {
    // & imm
    value &= and_mask;
  }
  if ((rmw_info >> 30) & 0x1) {
    // | reg
    value |= decode_regs().values[or_mask & 0x1FFF];
  } else {
    // | imm
    value |= or_mask;
  }
  PacketWriteRegister(rmw_info & 0x1FFF, value);
  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_TO_MEM(memory::RingBuffer* reader, uint32_t packet,
                                                     uint32_t count) {
  // Copy Register to Memory (?)
  // Count is 2, assuming a Register Addr and a Memory Addr.

  uint32_t reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t mem_addr = reader->ReadAndSwap<uint32_t>();

  uint32_t reg_val = ReadRegisterValue(reg_addr);

  auto endianness = static_cast<xenos::Endian>(mem_addr & 0x3);
  mem_addr &= ~0x3;
  reg_val = GpuSwap(reg_val, endianness);
  memory::store(memory_->TranslatePhysical(mem_addr), reg_val);
  NoteGpuMemoryWrite(mem_addr, 4u);

  return true;
}

bool CommandProcessor::ExecutePacketType3_MEM_WRITE(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  uint32_t write_addr = reader->ReadAndSwap<uint32_t>();
  const uint32_t start_addr = write_addr & ~0x3u;
  for (uint32_t i = 0; i < count - 1; i++) {
    uint32_t write_data = reader->ReadAndSwap<uint32_t>();

    auto endianness = static_cast<xenos::Endian>(write_addr & 0x3);
    auto addr = write_addr & ~0x3;
    write_data = GpuSwap(write_data, endianness);
    memory::store(memory_->TranslatePhysical(addr), write_data);
    write_addr += 4;
  }
  if (count > 1) {
    NoteGpuMemoryWrite(start_addr, (count - 1u) * 4u);
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_COND_WRITE(memory::RingBuffer* reader, uint32_t packet,
                                                     uint32_t count) {
  // conditional write to memory or register
  uint32_t wait_info = reader->ReadAndSwap<uint32_t>();
  uint32_t poll_reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t ref = reader->ReadAndSwap<uint32_t>();
  uint32_t mask = reader->ReadAndSwap<uint32_t>();
  uint32_t write_reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t write_data = reader->ReadAndSwap<uint32_t>();
  uint32_t value;
  if (wait_info & 0x10) {
    // Memory.
    auto endianness = static_cast<xenos::Endian>(poll_reg_addr & 0x3);
    poll_reg_addr &= ~0x3;
    value = memory::load<uint32_t>(memory_->TranslatePhysical(poll_reg_addr));
    value = GpuSwap(value, endianness);
  } else {
    // Register.
    value = ReadRegisterValue(poll_reg_addr);
  }
  bool matched = false;
  switch (wait_info & 0x7) {
    case 0x0:  // Never.
      matched = false;
      break;
    case 0x1:  // Less than reference.
      matched = (value & mask) < ref;
      break;
    case 0x2:  // Less than or equal to reference.
      matched = (value & mask) <= ref;
      break;
    case 0x3:  // Equal to reference.
      matched = (value & mask) == ref;
      break;
    case 0x4:  // Not equal to reference.
      matched = (value & mask) != ref;
      break;
    case 0x5:  // Greater than or equal to reference.
      matched = (value & mask) >= ref;
      break;
    case 0x6:  // Greater than reference.
      matched = (value & mask) > ref;
      break;
    case 0x7:  // Always
      matched = true;
      break;
  }
  if (matched) {
    // Write.
    if (wait_info & 0x100) {
      // Memory.
      auto endianness = static_cast<xenos::Endian>(write_reg_addr & 0x3);
      write_reg_addr &= ~0x3;
      write_data = GpuSwap(write_data, endianness);
      memory::store(memory_->TranslatePhysical(write_reg_addr), write_data);
      NoteGpuMemoryWrite(write_reg_addr, 4u);
    } else {
      // Register.
      PacketWriteRegister(write_reg_addr, write_data);
    }
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE(memory::RingBuffer* reader, uint32_t packet,
                                                      uint32_t count) {
  // generate an event that creates a write to memory when completed
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  // Writeback initiator.
  if (!SkipsDeadFlushRegisters()) {
    PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
  }
  if (count == 1) {
    // Just an event flag? Where does this write?
  } else {
    // Write to an address.
    assert_always();
    reader->AdvanceRead((count - 1) * sizeof(uint32_t));
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_SHD(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  // generate a VS|PS_done event
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  uint32_t address = reader->ReadAndSwap<uint32_t>();
  uint32_t value = reader->ReadAndSwap<uint32_t>();

  // Writeback initiator.
  PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
  uint32_t data_value;
  if ((initiator >> 31) & 0x1) {
    // Write counter (GPU vblank counter?).
    data_value = counter_;
  } else {
    // Write value.
    data_value = value;
  }
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;
  data_value = GpuSwap(data_value, endianness);
  if (!record_split_) {
#if defined(REXGLUE_ENABLE_CS_PROBES)
    AwaitGuestGpuCompletionIfRequested();
#endif
    if (session_probe::Enabled()) session_probe::Scalar(session_probe::Kind::kGpuFence, address, data_value);
    auto complete = [this, address, data_value]() {
      memory::store(memory_->TranslatePhysical(address), data_value);
      system::SignalGpuWrite();
    };
#if defined(REXGLUE_ENABLE_CS_PROBES)
    PublishGuestCompletion(std::move(complete));
#else
    complete();
#endif
    return true;
  }
  static const bool pending = REXCVAR_GET(gpu_wait_sees_pending_fences);
  uint64_t number = 0;
  if (pending) {
    std::lock_guard lock(pending_fences_mutex_);
    number = ++pending_fence_number_;
    bool updated = false;
    for (PendingFence& f : pending_fences_) {
      if (f.address == address) {
        f.value = data_value;
        f.number = number;
        updated = true;
        break;
      }
    }
    if (!updated) {
      pending_fences_.push_back({address, data_value, number});
      pending_fences_count_.store(uint32_t(pending_fences_.size()), std::memory_order_release);
    }
  }
  FlushPendingScratchWrites();
  uint32_t* dst = record_batch_->words.Alloc(1 + kEventWriteShdRecordWords);
  dst[0] = kRecordEventWriteShd;
  dst[1] = address;
  dst[2] = data_value;
  dst[3] = uint32_t(number);
  dst[4] = uint32_t(number >> 32);
  PublishRecordBatch();
  return true;
}

void CommandProcessor::ExecuteEventWriteShdRecord(const uint32_t* words) {
  const uint32_t address = words[0];
  const uint32_t data_value = words[1];
  const uint64_t number = uint64_t(words[2]) | (uint64_t(words[3]) << 32);
#if defined(REXGLUE_ENABLE_CS_PROBES)
  AwaitGuestGpuCompletionIfRequested();
#endif
  if (session_probe::Enabled()) [[unlikely]] {
    session_probe::Scalar(session_probe::Kind::kGpuFence, address, data_value);
  }
  FlushCpuVisibleResults();
  auto complete = [this, address, data_value]() {
    memory::store(memory_->TranslatePhysical(address), data_value);
    system::SignalGpuWrite();
  };
#if defined(REXGLUE_ENABLE_CS_PROBES)
  PublishGuestCompletion(std::move(complete));
#else
  complete();
#endif
  if (number) {
    std::lock_guard lock(pending_fences_mutex_);
    for (size_t i = 0; i < pending_fences_.size(); ++i) {
      if (pending_fences_[i].address == address) {
        if (pending_fences_[i].number == number) {
          pending_fences_[i] = pending_fences_.back();
          pending_fences_.pop_back();
          pending_fences_count_.store(uint32_t(pending_fences_.size()), std::memory_order_release);
        }
        break;
      }
    }
  }
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_EXT(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  // generate a screen extent event
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  uint32_t address = reader->ReadAndSwap<uint32_t>();
  // Writeback initiator.
  PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;

  // Let us hope we can fake this.
  // This callback tells the driver the xy coordinates affected by a previous
  // drawcall.
  // https://www.google.com/patents/US20060055701
  uint16_t extents[] = {
      0 >> 3,                                    // min x
      xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max x
      0 >> 3,                                    // min y
      xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max y
      0,                                         // min z
      1,                                         // max z
  };
  assert_true(endianness == xenos::Endian::k8in16);
  memory::copy_and_swap_16_unaligned(memory_->TranslatePhysical(address), extents,
                                     rex::countof(extents));
  return true;
}

void CommandProcessor::ReplayEventWriteZpd(uint32_t sample_count_addr) {
  if (SupportsRecorderOcclusionQueries()) {
    const bool later_tile = IsLaterTileZpd();
    if (record_split_) {
      uint32_t* dst = record_batch_->words.Alloc(1 + kEventWriteZpdRecordWords);
      dst[0] = kRecordEventWriteZpd;
      dst[1] = sample_count_addr;
      dst[2] = later_tile ? 1u : 0u;
    } else {
      ExecuteEventWriteZpd(sample_count_addr, later_tile);
    }
    return;
  }
  // Occlusion queries without host queries: the packet is sent on query
  // begin and end; report a fixed number of passed samples at the end, which
  // the title marks by writing the pending sentinel into the report.
  const uint32_t kQueryFinished = rex::byte_swap(0xFFFFFEED);
  auto* sample_counts = memory_->TranslatePhysical<xe_gpu_depth_sample_counts*>(sample_count_addr);
  if (!sample_counts) {
    return;
  }
  bool is_end = sample_counts->ZPass_A == kQueryFinished ||
                sample_counts->ZPass_B == kQueryFinished ||
                sample_counts->ZFail_A == kQueryFinished ||
                sample_counts->ZFail_B == kQueryFinished;
  std::memset(sample_counts, 0, sizeof(xe_gpu_depth_sample_counts));
  if (is_end) {
    auto fake_sample_count = REXCVAR_GET(query_occlusion_fake_sample_count);
    sample_counts->ZPass_A = fake_sample_count;
    sample_counts->Total_A = fake_sample_count;
  }
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  assert_true(count == 1);
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  // Writeback initiator.
  PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);

  const uint32_t sample_count_addr =
      (record_split_ ? decode_register_file_.get() : register_file_)->values[XE_GPU_REG_RB_SAMPLE_COUNT_ADDR];
  if (decoder_capture_hook_) [[unlikely]] {
    OnDecoderEventWriteZpd(sample_count_addr);
  }
  ReplayEventWriteZpd(sample_count_addr);
  return true;
}

bool CommandProcessor::ExecutePacketType3Draw(memory::RingBuffer* reader, uint32_t packet,
                                              const char* opcode_name, uint32_t viz_query_condition,
                                              uint32_t count_remaining) {
  // if viz_query_condition != 0, this is a conditional draw based on viz query.
  // This ID matches the one issued in PM4_VIZ_QUERY
  // uint32_t viz_id = viz_query_condition & 0x3F;
  // when true, render conditionally based on query result
  // uint32_t viz_use = viz_query_condition & 0x100;

  assert_not_zero(count_remaining);
  if (!count_remaining) {
    REXGPU_ERROR("{}: Packet too small, can't read VGT_DRAW_INITIATOR", opcode_name);
    return false;
  }
  reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
  vgt_draw_initiator.value = reader->ReadAndSwap<uint32_t>();
  --count_remaining;
  // PD-1.1: on the recorded path the draw record carries the packet's
  // register writes (they only store on the recorder, and nothing is recorded
  // between them and the draw). The decoder's shadow takes them now; a packet
  // that ends without a draw record writes them as entries.
  const bool fuse_registers =
      record_split_ && REXCVAR_GET(gpu_record_fused_draw_registers) &&
      (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA ||
       vgt_draw_initiator.source_select == xenos::SourceSelect::kAutoIndex);
  uint32_t fused_registers = 0;
  uint32_t fused_dma_base = 0, fused_dma_size = 0;
  auto write_draw_register = [&](uint32_t index, uint32_t value) {
    if (fuse_registers) {
      decode_register_file_->values[index] = value;
      if (replay_probe.capturing) {
        ReplayProbeTouch(index, 1);
      }
      ++fused_registers;
    } else {
      PacketWriteRegister(index, value);
    }
  };
  auto unfuse_registers = [&]() {
    if (fused_registers >= 1) {
      PacketWriteRegister(XE_GPU_REG_VGT_DRAW_INITIATOR, vgt_draw_initiator.value);
    }
    if (fused_registers >= 2) {
      PacketWriteRegister(XE_GPU_REG_VGT_DMA_BASE, fused_dma_base);
    }
    if (fused_registers >= 3) {
      PacketWriteRegister(XE_GPU_REG_VGT_DMA_SIZE, fused_dma_size);
    }
  };
  write_draw_register(XE_GPU_REG_VGT_DRAW_INITIATOR, vgt_draw_initiator.value);

  bool draw_succeeded = true;
  // TODO(Triang3l): Remove IndexBufferInfo and replace handling of all this
  // with PrimitiveProcessor when the old Vulkan renderer is removed.
  bool is_indexed = false;
  IndexBufferInfo index_buffer_info;
  switch (vgt_draw_initiator.source_select) {
    case xenos::SourceSelect::kDMA: {
      // Indexed draw.
      is_indexed = true;

      // Two separate bounds checks so if there's only one missing register
      // value out of two, one uint32_t will be skipped in the command buffer,
      // not two.
      assert_not_zero(count_remaining);
      if (!count_remaining) {
        REXGPU_ERROR("{}: Packet too small, can't read VGT_DMA_BASE", opcode_name);
        unfuse_registers();
        return false;
      }
      uint32_t vgt_dma_base = reader->ReadAndSwap<uint32_t>();
      --count_remaining;
      fused_dma_base = vgt_dma_base;
      write_draw_register(XE_GPU_REG_VGT_DMA_BASE, vgt_dma_base);
      reg::VGT_DMA_SIZE vgt_dma_size;
      assert_not_zero(count_remaining);
      if (!count_remaining) {
        REXGPU_ERROR("{}: Packet too small, can't read VGT_DMA_SIZE", opcode_name);
        unfuse_registers();
        return false;
      }
      vgt_dma_size.value = reader->ReadAndSwap<uint32_t>();
      --count_remaining;
      fused_dma_size = vgt_dma_size.value;
      write_draw_register(XE_GPU_REG_VGT_DMA_SIZE, vgt_dma_size.value);

      uint32_t index_size_bytes = vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16
                                      ? sizeof(uint16_t)
                                      : sizeof(uint32_t);
      // The base address must already be word-aligned according to the R6xx
      // documentation, but for safety.
      index_buffer_info.guest_base = vgt_dma_base & ~(index_size_bytes - 1);
      index_buffer_info.endianness = vgt_dma_size.swap_mode;
      index_buffer_info.format = vgt_draw_initiator.index_size;
      index_buffer_info.length = vgt_dma_size.num_words * index_size_bytes;
      index_buffer_info.count = vgt_draw_initiator.num_indices;
    } break;
    case xenos::SourceSelect::kImmediate: {
      // TODO(Triang3l): VGT_IMMED_DATA.
      REXGPU_ERROR(
          "{}: Using immediate vertex indices, which are not supported yet. "
          "Report the game to Xenia developers!",
          opcode_name, uint32_t(vgt_draw_initiator.source_select));
      draw_succeeded = false;
      assert_always();
    } break;
    case xenos::SourceSelect::kAutoIndex: {
      // Auto draw.
      index_buffer_info.guest_base = 0;
      index_buffer_info.length = 0;
    } break;
    default: {
      // Invalid source selection.
      draw_succeeded = false;
      assert_unhandled_case(vgt_draw_initiator.source_select);
    } break;
  }

  // Skip to the next command, for example, if there are immediate indexes that
  // we don't support yet.
  reader->AdvanceRead(count_remaining * sizeof(uint32_t));

  if (!draw_succeeded) {
    unfuse_registers();
  }
  if (draw_succeeded) {
    DrawRecord record{};
    record.packet = packet;
    record.initiator = vgt_draw_initiator.value;
    record.dma_base = fused_dma_base;
    record.dma_size = fused_dma_size;
    record.index_guest_base = index_buffer_info.guest_base;
    record.index_count = index_buffer_info.count;
    record.index_length = uint32_t(index_buffer_info.length);
    record.set_flags(is_indexed, fused_registers, index_buffer_info.format, index_buffer_info.endianness);
    record.opcode_name = opcode_name;
    record.tiling_pass = TilingPassOfSelect();
    record.list_ptr = trace_ib_ptr_;
    if (!record_split_) {
      ExecuteDrawRecord(record);
    } else {
      if (decoder_capture_hook_) [[unlikely]] {
        OnDecoderDrawRecorded();
      }
      // A plain record rather than a closure: the draw's state is too large
      // for std::function's inline storage, and a heap allocation per draw
      // freed on the other thread costs more than the copy.
      RecordDraw(record);
    }
  }

  // If read the packed correctly, but merely couldn't execute it (because of,
  // for instance, features not supported by the host), don't terminate command
  // buffer processing as that would leave rendering in a way more inconsistent
  // state than just a single dropped draw command.
  return true;
}

void CommandProcessor::ExecuteDrawRecord(const DrawRecord& record) {
  draw_tiling_pass_ = record.tiling_pass;
  draw_list_ptr_ = record.list_ptr;
  const uint32_t fused_registers = record.fused_registers();
  if (fused_registers) {
    // Per-draw registers outside the state epoch and hash, with no write side
    // effect: stored as WriteRegister would.
    uint32_t* values = register_file_->values;
    values[XE_GPU_REG_VGT_DRAW_INITIATOR] = record.initiator;
    if (fused_registers >= 3) {
      values[XE_GPU_REG_VGT_DMA_BASE] = record.dma_base;
      values[XE_GPU_REG_VGT_DMA_SIZE] = record.dma_size;
    }
  }
  const uint32_t packet = record.packet;
  const char* opcode_name = record.opcode_name;
  reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
  vgt_draw_initiator.value = record.initiator;
  const bool is_indexed = record.is_indexed();
  IndexBufferInfo index_buffer_info;
  if (is_indexed) {
    index_buffer_info.format = record.index_format();
    index_buffer_info.endianness = record.index_endianness();
    index_buffer_info.count = record.index_count;
    index_buffer_info.guest_base = record.index_guest_base;
    index_buffer_info.length = record.index_length;
  }
  bool draw_succeeded = true;
    auto viz_query = register_file_->Get<reg::PA_SC_VIZ_QUERY>();
    if (!viz_query.kill_pix_post_hi_z) {
      // TODO(Triang3l): Don't drop the draw call completely if the vertex
      // shader has memexport.
      // TODO(Triang3l || JoelLinn): Handle this properly in the render
      // backends.

      bool major_mode_explicit =
          xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, vgt_draw_initiator.prim_type);
      // Collapse all per-draw diagnostic/debug hooks behind a single relaxed atomic load so
      // steady-state draws execute zero REXCVAR_GET calls, zero atomic RMWs, and zero scans.
      struct ConstantFixup {
        uint64_t shader_hash;
        uint32_t register_index;
        uint32_t from;
        uint32_t to;
      };
      const uint32_t draw_index = debug_frame_draw_index_++;
      if (__builtin_expect(!debug_draw_hooks_active_.load(std::memory_order_relaxed), 1)) {
        draw_succeeded = IssueDraw(vgt_draw_initiator.prim_type, vgt_draw_initiator.num_indices,
                                   is_indexed ? &index_buffer_info : nullptr, major_mode_explicit);
      } else {
        static const bool debug_draw_hooks_cbs_registered = [] {
          auto mark_dirty = [](std::string_view, std::string_view) {
            debug_draw_hooks_dirty_.store(true, std::memory_order_release);
            debug_draw_hooks_active_.store(true, std::memory_order_release);
          };
          rex::cvar::RegisterChangeCallback("fh1_debug_log_draws", mark_dirty);
          rex::cvar::RegisterChangeCallback("gpu_skip_pixel_shaders", mark_dirty);
          rex::cvar::RegisterChangeCallback("gpu_pixel_constant_fixups", mark_dirty);
          rex::cvar::RegisterChangeCallback("fh1_debug_skip_draws", mark_dirty);
          rex::cvar::RegisterChangeCallback("fh1_debug_null_fetch", mark_dirty);
          return true;
        }();
        (void)debug_draw_hooks_cbs_registered;
        static bool log_draws = false;
        static std::vector<std::pair<uint32_t, uint32_t>> skip_ranges;
        static std::pair<uint32_t, uint32_t> null_fetch{UINT32_MAX, 0};
        static std::vector<uint64_t> skip_shaders;
        static std::vector<ConstantFixup> constant_fixups;
        if (debug_draw_hooks_dirty_.exchange(false, std::memory_order_acq_rel)) {
          log_draws = REXCVAR_GET(fh1_debug_log_draws);
          skip_ranges.clear();
          {
            const std::string list = REXCVAR_GET(fh1_debug_skip_draws);
            for (size_t start = 0; start < list.size();) {
              const size_t end = std::min(list.find(',', start), list.size());
              uint32_t first, last;
              if (std::sscanf(list.substr(start, end - start).c_str(), "%u-%u", &first, &last) == 2) {
                skip_ranges.emplace_back(first, last);
              }
              start = end + 1;
            }
          }
          {
            uint32_t draw = UINT32_MAX, fetch = 0;
            const std::string value = REXCVAR_GET(fh1_debug_null_fetch);
            if (!value.empty() && (std::sscanf(value.c_str(), "%u:%u", &draw, &fetch) != 2 ||
                                   fetch >= xenos::kTextureFetchConstantCount)) {
              draw = UINT32_MAX;
            }
            null_fetch = {draw, fetch};
          }
          skip_shaders.clear();
          {
            const std::string list = REXCVAR_GET(gpu_skip_pixel_shaders);
            for (size_t start = 0; start < list.size();) {
              const size_t end = std::min(list.find(',', start), list.size());
              const std::string item = list.substr(start, end - start);
              if (!item.empty()) skip_shaders.push_back(std::strtoull(item.c_str(), nullptr, 16));
              start = end + 1;
            }
          }
          constant_fixups.clear();
          {
            const std::string list = REXCVAR_GET(gpu_pixel_constant_fixups);
            for (size_t start = 0; start < list.size();) {
              const size_t end = std::min(list.find(',', start), list.size());
              const std::string entry = list.substr(start, end - start);
              start = end + 1;
              unsigned long long hash = 0;
              uint32_t constant = 0, from = 0, to = 0;
              char component = 0;
              const char* components = "xyzw";
              if (std::sscanf(entry.c_str(), "%llx:%u.%c:%x=%x", &hash, &constant, &component,
                              &from, &to) != 5 ||
                  constant >= 256 || !component || !std::strchr(components, component)) {
                REXGPU_ERROR("gpu_pixel_constant_fixups: ignoring \"{}\"", entry);
                continue;
              }
              constant_fixups.push_back({hash,
                                         XE_GPU_REG_SHADER_CONSTANT_256_X + constant * 4 +
                                             uint32_t(std::strchr(components, component) - components),
                                         from, to});
            }
          }
          const bool any_active = log_draws || !skip_ranges.empty() ||
                                  null_fetch.first != UINT32_MAX || !skip_shaders.empty() ||
                                  !constant_fixups.empty();
          debug_draw_hooks_active_.store(any_active, std::memory_order_release);
          if (debug_draw_hooks_dirty_.load(std::memory_order_acquire)) {
            debug_draw_hooks_active_.store(true, std::memory_order_release);
          }
        }
        if (log_draws) {
          const RegisterFile& regs = *register_file_;
          std::string textures;
          if (active_pixel_shader_ && active_pixel_shader_->is_ucode_analyzed()) {
            for (const auto& binding : active_pixel_shader_->texture_bindings()) {
              const auto fetch = regs.GetTextureFetch(binding.fetch_constant);
              const uint32_t* words =
                  &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + binding.fetch_constant * 6];
              textures += fmt::format(
                  " t{}={:08X}:{}x{}:f{}:e{}:type{}:[{:08X} {:08X} {:08X} {:08X} {:08X} {:08X}]",
                  binding.fetch_constant, fetch.base_address << 12, fetch.size_2d.width + 1,
                  fetch.size_2d.height + 1, uint32_t(fetch.format), uint32_t(fetch.exp_adjust),
                  uint32_t(fetch.type), words[0], words[1], words[2], words[3], words[4], words[5]);
            }
          }
          REXGPU_INFO(
              "FH1 debug draw {} mode={} prim={} indices={} vs={:016X} ps={:016X} color0={:08X} "
              "surface={:08X} mask={:08X} blend0={:08X} depth={:08X} vte={:08X} "
              "window_scissor={:08X}/{:08X} copy_dest={:08X} copy_info={:08X} copy_ctrl={:08X} "
              "stencil={:08X}/{:08X} colorcontrol={:08X} depth_info={:08X}{}",
              draw_index, regs[XE_GPU_REG_RB_MODECONTROL] & 7, uint32_t(vgt_draw_initiator.prim_type),
              uint32_t(vgt_draw_initiator.num_indices),
              active_vertex_shader_ ? active_vertex_shader_->ucode_data_hash() : 0,
              active_pixel_shader_ ? active_pixel_shader_->ucode_data_hash() : 0,
              regs[XE_GPU_REG_RB_COLOR_INFO], regs[XE_GPU_REG_RB_SURFACE_INFO],
              regs[XE_GPU_REG_RB_COLOR_MASK], regs[XE_GPU_REG_RB_BLENDCONTROL0],
              regs[XE_GPU_REG_RB_DEPTHCONTROL], regs[XE_GPU_REG_PA_CL_VTE_CNTL],
              regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL], regs[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR],
              regs[XE_GPU_REG_RB_COPY_DEST_BASE], regs[XE_GPU_REG_RB_COPY_DEST_INFO],
              regs[XE_GPU_REG_RB_COPY_CONTROL], regs[XE_GPU_REG_RB_STENCILREFMASK],
              regs[XE_GPU_REG_RB_STENCILREFMASK_BF], regs[XE_GPU_REG_RB_COLORCONTROL],
              regs[XE_GPU_REG_RB_DEPTH_INFO], textures);
        }
        const bool skip_shader =
            !skip_shaders.empty() && active_pixel_shader_ &&
            std::find(skip_shaders.begin(), skip_shaders.end(),
                      active_pixel_shader_->ucode_data_hash()) != skip_shaders.end();
        if (skip_shader ||
            std::any_of(skip_ranges.begin(), skip_ranges.end(), [draw_index](const auto& range) {
              return draw_index >= range.first && draw_index <= range.second;
            })) {
          draw_succeeded = true;
        } else {
          // Through WriteRegister, so the backend sees the fetch constant change.
          const uint32_t null_fetch_register =
              XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + null_fetch.second * 6;
          const uint32_t saved_fetch_word =
              draw_index == null_fetch.first ? register_file_->values[null_fetch_register] : 0;
          if (draw_index == null_fetch.first) {
            // A vertex type in a texture slot is invalid even with
            // gpu_allow_invalid_fetch_constants, which binds the invalid type.
            WriteRegister(null_fetch_register,
                          (saved_fetch_word & ~uint32_t(3)) |
                              uint32_t(xenos::FetchConstantType::kVertex));
          }
          const ConstantFixup* constant_fixup = nullptr;
          if (!constant_fixups.empty() && active_pixel_shader_) {
            const uint64_t hash = active_pixel_shader_->ucode_data_hash();
            for (const ConstantFixup& fixup : constant_fixups) {
              if (fixup.shader_hash == hash &&
                  register_file_->values[fixup.register_index] == fixup.from) {
                constant_fixup = &fixup;
                static std::atomic_flag logged = ATOMIC_FLAG_INIT;
                if (!logged.test_and_set(std::memory_order_relaxed)) {
                  REXGPU_INFO("gpu_pixel_constant_fixups: pixel shader {:016X} sees {:08X} for "
                              "{:08X}",
                              hash, fixup.to, fixup.from);
                }
                WriteRegister(fixup.register_index, fixup.to);
                break;
              }
            }
          }
          draw_succeeded = IssueDraw(vgt_draw_initiator.prim_type, vgt_draw_initiator.num_indices,
                                     is_indexed ? &index_buffer_info : nullptr, major_mode_explicit);
          if (constant_fixup) {
            WriteRegister(constant_fixup->register_index, constant_fixup->from);
          }
          if (draw_index == null_fetch.first) {
            WriteRegister(null_fetch_register, saved_fetch_word);
          }
        }
      }
      if (!draw_succeeded) {
        auto vgt_output_path_cntl = register_file_->Get<reg::VGT_OUTPUT_PATH_CNTL>();
        auto vgt_hos_cntl = register_file_->Get<reg::VGT_HOS_CNTL>();
        auto rb_modecontrol = register_file_->Get<reg::RB_MODECONTROL>();
        static std::atomic_flag first_failed_draw_logged = ATOMIC_FLAG_INIT;
        if (!first_failed_draw_logged.test_and_set(std::memory_order_relaxed)) {
          REXGPU_ERROR(
              "M3_TRACE draw.failure.first opcode={} packet=0x{:08X} "
              "initiator=0x{:08X} num_indices={} prim_type={} source_select={} index_size={} "
              "major_mode={} explicit_major={} output_path=0x{:08X} path_select={} "
              "hos_control=0x{:08X} tess_mode={} rb_modecontrol=0x{:08X} edram_mode={}",
              opcode_name, packet, vgt_draw_initiator.value,
              uint32_t(vgt_draw_initiator.num_indices), uint32_t(vgt_draw_initiator.prim_type),
              uint32_t(vgt_draw_initiator.source_select), uint32_t(vgt_draw_initiator.index_size),
              uint32_t(vgt_draw_initiator.major_mode), uint32_t(major_mode_explicit),
              vgt_output_path_cntl.value, uint32_t(vgt_output_path_cntl.path_select),
              vgt_hos_cntl.value, uint32_t(vgt_hos_cntl.tess_mode), rb_modecontrol.value,
              uint32_t(rb_modecontrol.edram_mode));
        }
        // Bounded: a draw that fails once usually fails every frame.
        static std::atomic<uint64_t> failed_draws{0};
        const uint64_t failed = failed_draws.fetch_add(1, std::memory_order_relaxed) + 1;
        if (failed <= 16 || !(failed & (failed - 1))) REXGPU_ERROR(
            "{}({}, {}, {}): Failed in backend ({} so far) "
            "(major_mode={}, explicit_major={}, path_select={}, tess_mode={}, edram_mode={})",
            opcode_name, static_cast<uint32_t>(vgt_draw_initiator.num_indices),
            uint32_t(vgt_draw_initiator.prim_type), uint32_t(vgt_draw_initiator.source_select),
            failed, uint32_t(vgt_draw_initiator.major_mode), uint32_t(major_mode_explicit),
            uint32_t(vgt_output_path_cntl.path_select), uint32_t(vgt_hos_cntl.tess_mode),
            uint32_t(rb_modecontrol.edram_mode));
      }
    }
}

int32_t CommandProcessor::SkipMode() const {
  if (d3d_skip_visible_ && d3d_census_decoder::Active() && d3d_census_decoder::Visible()) return d3d_skip_visible_;
  if (later_tile_skip_ && TilingPassOfSelect() > 0) {
    // The backend's own test for a later tile's draw (fh1_dk_graphics.cpp IssueDraw): window y offset not 0. With
    // gpu_record_thread this runs on the decoder, whose registers are its own shadow (the recorder's are behind).
    const uint32_t* values = (record_split_ ? decode_register_file_.get() : register_file_)->values;
    const int32_t window_y = int32_t(((values[XE_GPU_REG_PA_SC_WINDOW_OFFSET] >> 16) & 0x7FFF) << 17) >> 17;
    if (window_y) return later_tile_skip_;
  }
  return 0;
}

bool CommandProcessor::D3dCensusDraw(memory::RingBuffer* reader, uint32_t count) {
  const int32_t skip = SkipModeFast();
  if (d3d_census_decoder::Active() || skip) {
    const bool copy =
        decode_regs().Get<reg::RB_MODECONTROL>().edram_mode == xenos::EdramMode::kCopy;
    if (d3d_census_decoder::Active()) {
      // Drawn for the census: a draw, not an EDRAM copy, of the first tile (or
      // of no tiling pass), the draws the untiled Android path keeps.
      d3d_census_decoder::Draw(TilingPassOfSelect() <= 0 && !copy,
                               TilingPassOfSelect() <= 0 && copy);
      if (copy && d3d_skip_visible_ >= 3 && d3d_census_decoder::Visible()) {
        static uint64_t visible_copies = 0;
        const uint64_t copies = ++visible_copies;
        if (!(copies & (copies - 1)) || !(copies % 10000)) {
          REXGPU_INFO("DL-1.1: {} EDRAM copies met in visible buffers with skip mode 3", copies);
        }
      }
    }
    if (skip && !copy) {
      // DL-1.1 or a later tile: no draw state derivation, no recording, no submission.
      if (!(d3d_skip_visible_ && d3d_census_decoder::Active() && d3d_census_decoder::Visible())) {
        ++untile_skipped_draws_;
      }
      PERF_counter_inc(kD3dCensusSkippedDraws);
      reader->AdvanceRead(count * sizeof(uint32_t));
      return true;
    }
  }
  if (d3d_skipped_loads_pending_) {
    FlushSkippedShaderLoads();
  }
  return false;
}

void CommandProcessor::FlushSkippedShaderLoads() {
  d3d_skipped_loads_pending_ = false;
  for (SkippedShaderLoad& load : d3d_skipped_load_) {
    if (!load.valid) continue;
    load.valid = false;
    if (load.pre_identified && record_split_) {
      RecordIdentifiedShaderPointer(load.type, load.pre_identified);
      continue;
    }
    if (load.is_inline) {
      LoadInlineShader(load.type, 0u, load.ucode, load.dword_count);
      continue;
    }
    if (record_split_) {
      LoadGuestShader(load.type, load.address, load.dword_count);  // recorded, in order with the draw that follows
      continue;
    }
    auto shader = LoadShader(load.type, load.address, load.ucode, load.dword_count);
    if (load.type == xenos::ShaderType::kVertex) {
      active_vertex_shader_ = shader;
    } else {
      active_pixel_shader_ = shader;
    }
  }
}

bool CommandProcessor::D3dCensusSkipConstants(memory::RingBuffer* reader, uint32_t opcode,
                                              uint32_t count, int32_t mode) {
  uint32_t first = 0, registers = 0;
  if (!ConstantPacketRange(*reader, opcode, count, &first, &registers)) return false;
  if (!D3dCensusSkippableRange(first, registers, mode)) return false;
  PERF_counter_inc(kD3dCensusSkippedConstantPackets);
  reader->AdvanceRead(count * sizeof(uint32_t));
  return true;
}

bool CommandProcessor::ConstantPacketRange(const memory::RingBuffer& reader, uint32_t opcode,
                                           uint32_t count, uint32_t* first_out,
                                           uint32_t* registers_out) {
  memory::RingBuffer peek = reader;
  uint32_t first = 0, registers = 0;
  switch (opcode) {
    case PM4_SET_CONSTANT: {
      static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
      const uint32_t offset_type = peek.ReadAndSwap<uint32_t>();
      const uint32_t type = (offset_type >> 16) & 0xFF;
      if (type >= std::size(kBase)) return false;
      first = kBase[type] + (offset_type & 0x7FF);
      registers = count - 1;
    } break;
    case PM4_LOAD_ALU_CONSTANT: {
      static constexpr uint32_t kBase[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
      if (count < 3) return false;
      peek.ReadAndSwap<uint32_t>();
      const uint32_t offset_type = peek.ReadAndSwap<uint32_t>();
      const uint32_t type = (offset_type >> 16) & 0xFF;
      if (type >= std::size(kBase)) return false;
      first = kBase[type] + (offset_type & 0x7FF);
      registers = peek.ReadAndSwap<uint32_t>() & 0xFFF;
    } break;
    case PM4_SET_CONSTANT2:
    case PM4_SET_SHADER_CONSTANTS:
      first = peek.ReadAndSwap<uint32_t>() & 0xFFFF;
      registers = count - 1;
      break;
    default:
      return false;
  }
  *first_out = first;
  *registers_out = registers;
  return true;
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  ++ib_stats.decoded_draws;
  PERF_counter_inc(kGpuDecodedDraws);
  if (D3dCensusDraw(reader, count)) {
    return true;
  }
  if (replay_probe.capturing &&
      decode_regs().Get<reg::RB_MODECONTROL>().edram_mode == xenos::EdramMode::kCopy) {
    ReplayProbeMarkUnskippable();
  }
  // "initiate fetch of index buffer and draw"
  // Generally used by Xbox 360 Direct3D 9 for kDMA and kAutoIndex sources.
  // With a viz query token as the first one.
  uint32_t count_remaining = count;
  assert_not_zero(count_remaining);
  if (!count_remaining) {
    REXGPU_ERROR("PM4_DRAW_INDX: Packet too small, can't read the viz query token");
    return false;
  }
  uint32_t viz_query_condition = reader->ReadAndSwap<uint32_t>();
  --count_remaining;
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX", viz_query_condition,
                                count_remaining);
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX_2(memory::RingBuffer* reader, uint32_t packet,
                                                      uint32_t count) {
  ++ib_stats.decoded_draws;
  PERF_counter_inc(kGpuDecodedDraws);
  if (D3dCensusDraw(reader, count)) {
    return true;
  }
  if (replay_probe.capturing &&
      decode_regs().Get<reg::RB_MODECONTROL>().edram_mode == xenos::EdramMode::kCopy) {
    ReplayProbeMarkUnskippable();
  }
  // "draw using supplied indices in packet"
  // Generally used by Xbox 360 Direct3D 9 for kAutoIndex source.
  // No viz query token.
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX_2", 0, count);
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT(memory::RingBuffer* reader, uint32_t packet,
                                                       uint32_t count) {
  // load constant into chip and to memory
  // PM4_REG(reg) ((0x4 << 16) | (GSL_HAL_SUBBLOCK_OFFSET(reg)))
  //                                     reg - 0x2000
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0x7FF;
  uint32_t type = (offset_type >> 16) & 0xFF;
  uint32_t count_registers = count - 1;
  switch (type) {
    case 0:  // ALU
      WriteALURangeFromRing(reader, index, count_registers);
      break;
    case 1:  // FETCH
      WriteFetchRangeFromRing(reader, index, count_registers);
      break;
    case 2:  // BOOL
      WriteBoolRangeFromRing(reader, index, count_registers);
      break;
    case 3:  // LOOP
      WriteLoopRangeFromRing(reader, index, count_registers);
      break;
    case 4:  // REGISTERS
      WriteREGISTERSRangeFromRing(reader, index, count_registers);
      break;
    default:
      assert_always();
      reader->AdvanceRead((count - 1) * sizeof(uint32_t));
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT2(memory::RingBuffer* reader, uint32_t packet,
                                                        uint32_t count) {
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_LOAD_ALU_CONSTANT(memory::RingBuffer* reader,
                                                            uint32_t packet, uint32_t count) {
  // load constants from memory
  uint32_t address = reader->ReadAndSwap<uint32_t>();
  address &= 0x3FFFFFFF;
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0x7FF;
  uint32_t size_dwords = reader->ReadAndSwap<uint32_t>();
  size_dwords &= 0xFFF;
  uint32_t type = (offset_type >> 16) & 0xFF;
  uint32_t* xlat_address = memory_->TranslatePhysical<uint32_t*>(address);
  if (REXCVAR_GET(gpu_replay_floor_probe)) {
    PERF_counter_inc(kLoadAluConstantPackets);
    PERF_counter_add(kLoadAluConstantDwords, size_dwords);
    auto& source =
        replay_probe.constant_sources[(uint64_t(address) << 20) | (uint64_t(type) << 12) |
                                      size_dwords];
    const uint64_t hash = XXH3_64bits(xlat_address, size_t(size_dwords) * sizeof(uint32_t));
    if (source.swap != trace_swaps_) {
      source.swap = trace_swaps_;
      PERF_counter_inc(kLoadAluConstantSources);
    }
    if (source.hash && source.hash != (hash | 1)) {
      PERF_counter_inc(kLoadAluConstantChanged);
    }
    source.hash = hash | 1;
  }
  switch (type) {
    case 0:  // ALU
      WriteALURangeFromMem(index, xlat_address, size_dwords);
      break;
    case 1:  // FETCH
      WriteFetchRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 2:  // BOOL
      WriteBoolRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 3:  // LOOP
      WriteLoopRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 4:  // REGISTERS
      WriteREGISTERSRangeFromMem(index, xlat_address, size_dwords);
      break;
    default:
      assert_always();
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_SHADER_CONSTANTS(memory::RingBuffer* reader,
                                                               uint32_t packet, uint32_t count) {
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // load sequencer instruction memory (pointer-based)
  uint32_t addr_type = reader->ReadAndSwap<uint32_t>();
  auto shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3);
  uint32_t addr = addr_type & ~0x3;
  uint32_t start_size = reader->ReadAndSwap<uint32_t>();
  uint32_t start = start_size >> 16;
  uint32_t size_dwords = start_size & 0xFFFF;  // dwords
  assert_true(start == 0);

  if (shader_type != xenos::ShaderType::kVertex && shader_type != xenos::ShaderType::kPixel) {
    assert_unhandled_case(shader_type);
    return false;
  }
  if ((!record_split_ || SupportsDecoderShaderIdentity()) && SkipModeFast()) {
    // DL-1.1: done only if a draw that runs comes before the next load. (With gpu_record_thread only when the
    // backend identifies loads on the decoder: otherwise every load is hashed here, skipped or not.)
    const bool is_ps = shader_type == xenos::ShaderType::kPixel;
    d3d_skipped_load_[is_ps] = {
        true, shader_type, addr, memory_->TranslatePhysical<uint32_t*>(addr), size_dwords};
    ++d3d_skipped_load_seq_[is_ps];
    d3d_skipped_loads_pending_ = true;
    PERF_counter_inc(kD3dCensusSkippedShaderLoads);
    return true;
  }
  LoadGuestShader(shader_type, addr, size_dwords);
  return true;
}

void CommandProcessor::LoadGuestShader(xenos::ShaderType shader_type, uint32_t addr,
                                       uint32_t size_dwords) {
  const uint32_t* ucode = memory_->TranslatePhysical<uint32_t*>(addr);
  d3d_skipped_load_[shader_type == xenos::ShaderType::kPixel].valid = false;
  if (REXCVAR_GET(gpu_log_shader_sources)) {
    // Decoder thread only.
    static std::unordered_set<uint64_t> logged;
    const uint64_t hash = XXH3_64bits(ucode, size_t(size_dwords) * sizeof(uint32_t));
    if (logged.insert(hash).second) {
      constexpr uint32_t kBefore = 1024, kAfter = 256;
      const uint32_t start = addr >= kBefore ? addr - kBefore : 0;
      const auto* context = memory_->TranslatePhysical<const uint8_t*>(start);
      const size_t length = (addr - start) + size_t(size_dwords) * 4 + kAfter;
      REXGPU_INFO("Shader source: {} {:016X} at {:08X}, {} dwords, from {:08X} {:02X}",
                  shader_type == xenos::ShaderType::kPixel ? "pixel" : "vertex", hash, addr,
                  size_dwords, start, fmt::join(context, context + length, ""));
    }
  }
  if (d3d_list_verify_depth_ == trace_ib_depth_) {
    D3dListVerifyLoad(uint32_t(shader_type), addr, size_dwords);
  }
  uint64_t cached_hash = 0;
  if (d3d_shader_cache_mode_ &&
      D3dShaderCacheLoad(shader_type, addr, size_dwords, ucode, cached_hash)) {
    // The same microcode as when hashed; the shader is set.
    decode_last_shader_load_[shader_type == xenos::ShaderType::kPixel].valid = false;
    return;
  }
  if (record_split_ && RecordIdentifiedShaderLoad(shader_type, addr, ucode, size_dwords)) {
    return;
  }
  // Hashing the microcode is most of a shader load; the decoder has time.
  // The shader cache may have hashed it already.
  const uint64_t ucode_hash =
      cached_hash ? cached_hash : (record_split_ ? HashShaderMicrocode(ucode, size_dwords) : 0);
  if (record_split_ && REXCVAR_GET(gpu_record_shader_load_entries)) {
    decode_shader_loads_.store(decode_shader_loads_.load(std::memory_order_relaxed) + 1,
                               std::memory_order_relaxed);
    LastShaderLoad& last = decode_last_shader_load_[shader_type == xenos::ShaderType::kPixel];
    if (last.valid && last.hash == ucode_hash && last.dword_count == size_dwords) {
      // The recorder would look up the same shader and set it again.
      decode_shader_loads_skipped_.store(
          decode_shader_loads_skipped_.load(std::memory_order_relaxed) + 1,
          std::memory_order_relaxed);
      return;
    }
    last.valid = true;
    last.hash = ucode_hash;
    last.dword_count = size_dwords;
    FlushPendingScratchWrites();
    RecordWords& words = record_batch_->words;
    uint32_t* entry = words.Alloc(1 + kLoadShaderRecordWords);
    entry[0] = kRecordLoadShader;
    entry[1] = uint32_t(shader_type);
    entry[2] = addr;
    entry[3] = size_dwords;
    const uint64_t ucode_pointer = uint64_t(reinterpret_cast<uintptr_t>(ucode));
    std::memcpy(entry + 4, &ucode_pointer, sizeof(ucode_pointer));
    std::memcpy(entry + 6, &ucode_hash, sizeof(ucode_hash));
    return;
  }
  decode_last_shader_load_[shader_type == xenos::ShaderType::kPixel].valid = false;
  auto load = [this, shader_type, addr, ucode, size_dwords, ucode_hash]() {
    auto shader = ucode_hash ? LoadShaderHashed(shader_type, addr, ucode, size_dwords, ucode_hash)
                             : LoadShader(shader_type, addr, ucode, size_dwords);
    if (shader_type == xenos::ShaderType::kVertex) {
      active_vertex_shader_ = shader;
    } else {
      active_pixel_shader_ = shader;
    }
  };
  if (!record_split_) {
    // Recorded inline (RecordCall would run it at once): called directly, without the std::function, whose
    // captures do not fit its inline storage, so every load allocated and freed (FH1-nx: ~3,900 loads a frame,
    // 4.6 % of the ring thread in malloc and free).
    load();
    return;
  }
  RecordCall(std::move(load));
}

void CommandProcessor::RecordIdentifiedShaderPointer(xenos::ShaderType shader_type, Shader* shader) {
  if (!record_split_ || !shader) {
    return;
  }
  decode_shader_loads_.store(decode_shader_loads_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
  LastShaderLoad& last = decode_last_shader_load_[shader_type == xenos::ShaderType::kPixel];
  const uint64_t pointer = uint64_t(reinterpret_cast<uintptr_t>(shader));
  // An identified Shader* is uniquely keyed by its full microcode bytes (including any D3D fetch patches),
  // so repeating the exact same Shader* pointer leaves both the shader and its patched microcode unchanged.
  if (last.valid && last.hash == pointer && last.dword_count == kIdentifiedLoad) {
    decode_shader_loads_skipped_.store(decode_shader_loads_skipped_.load(std::memory_order_relaxed) + 1,
                                       std::memory_order_relaxed);
    return;
  }
  last.valid = true;
  last.hash = pointer;
  last.dword_count = kIdentifiedLoad;
  if (!SkipsDeadRecordRegisters()) {
    FlushPendingScratchWrites();
  }
  RecordWords& words = record_batch_->words;
  uint32_t* entry = words.Alloc(1 + kLoadShaderRecordWords);
  entry[0] = kRecordLoadShader;
  entry[1] = uint32_t(shader_type);
  entry[2] = 0;
  entry[3] = kIdentifiedLoad;
  std::memcpy(entry + 4, &pointer, sizeof(pointer));
  const uint64_t zero = 0;
  std::memcpy(entry + 6, &zero, sizeof(zero));
}

bool CommandProcessor::RecordIdentifiedShaderLoad(xenos::ShaderType shader_type, uint32_t addr,
                                                  const uint32_t* ucode, uint32_t size_dwords) {
  // The backend names the shader from the microcode as it is now, on this thread (the title may patch it before the
  // recorder gets there); the record carries the shader, marked by a dword count of kIdentifiedLoad.
  Shader* shader = IdentifyShaderOnDecoder(shader_type, addr, ucode, size_dwords);
  if (!shader) {
    return false;
  }
  RecordIdentifiedShaderPointer(shader_type, shader);
  return true;
}

void CommandProcessor::ExecuteRecordDrawWords(const uint32_t* draw_words,
                                              int32_t tiling_override) {
  DrawRecord record;
  std::memcpy(&record, draw_words, sizeof(record));
  if (tiling_override != kTilingPassNoOverride) {
    record.tiling_pass = tiling_override;
  }
  ExecuteDrawRecord(record);
}

void CommandProcessor::ExecuteLoadShaderRecord(const uint32_t* words) {
  const auto shader_type = xenos::ShaderType(words[0]);
  uint64_t ucode_pointer, ucode_hash;
  std::memcpy(&ucode_pointer, words + 3, sizeof(ucode_pointer));
  std::memcpy(&ucode_hash, words + 5, sizeof(ucode_hash));
  if (words[2] == kIdentifiedLoad) {
    Shader* shader = reinterpret_cast<Shader*>(uintptr_t(ucode_pointer));
    OnIdentifiedShaderLoaded(shader_type, shader);
    if (shader_type == xenos::ShaderType::kVertex) {
      active_vertex_shader_ = shader;
    } else {
      active_pixel_shader_ = shader;
    }
    return;
  }
  const uint32_t* ucode = reinterpret_cast<const uint32_t*>(uintptr_t(ucode_pointer));
  Shader* shader = LoadShaderHashed(shader_type, words[1], ucode, words[2], ucode_hash);
  if (shader_type == xenos::ShaderType::kVertex) {
    active_vertex_shader_ = shader;
  } else {
    active_pixel_shader_ = shader;
  }
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD_IMMEDIATE(memory::RingBuffer* reader,
                                                            uint32_t packet, uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // load sequencer instruction memory (code embedded in packet)
  uint32_t dword0 = reader->ReadAndSwap<uint32_t>();
  uint32_t dword1 = reader->ReadAndSwap<uint32_t>();
  auto shader_type = static_cast<xenos::ShaderType>(dword0);
  uint32_t start_size = dword1;
  uint32_t start = start_size >> 16;
  uint32_t size_dwords = start_size & 0xFFFF;  // dwords
  assert_true(start == 0);
  assert_true(reader->read_count() >= size_dwords * 4);
  assert_true(count - 2 >= size_dwords);
  if (shader_type != xenos::ShaderType::kVertex && shader_type != xenos::ShaderType::kPixel) {
    assert_unhandled_case(shader_type);
    return false;
  }
  LoadInlineShader(shader_type, uint32_t(reader->read_ptr()),
                   reinterpret_cast<const uint32_t*>(reader->read_ptr()), size_dwords);
  reader->AdvanceRead(size_dwords * sizeof(uint32_t));
  return true;
}

void CommandProcessor::LoadInlineShader(xenos::ShaderType shader_type, uint32_t guest_address,
                                        const uint32_t* ucode_words, uint32_t size_dwords) {
  d3d_skipped_load_[shader_type == xenos::ShaderType::kPixel].valid = false;
  if (d3d_list_verify_depth_ == trace_ib_depth_) {
    D3dListVerifyLoad(uint32_t(shader_type), 0, size_dwords);
  }
  if (!record_split_) {
    auto shader =
        LoadShader(shader_type, guest_address, const_cast<uint32_t*>(ucode_words), size_dwords);
    if (shader_type == xenos::ShaderType::kVertex) {
      active_vertex_shader_ = shader;
    } else {
      active_pixel_shader_ = shader;
    }
  } else {
    // Pass guest_address = 0 (inline sentinel) so decoder-side shader caches skip guest-address map lookups.
    if (RecordIdentifiedShaderLoad(shader_type, 0u, ucode_words, size_dwords)) {
      return;
    }
    // The microcode is in the ring, which the title may reuse once this
    // thread moves on: the recorder gets a copy.
    decode_last_shader_load_[shader_type == xenos::ShaderType::kPixel].valid = false;
    std::vector<uint32_t> ucode(size_dwords);
    std::memcpy(ucode.data(), ucode_words, size_dwords * sizeof(uint32_t));
    RecordCall([this, shader_type, guest_address, ucode = std::move(ucode)]() mutable {
      auto shader = LoadShader(shader_type, guest_address, ucode.data(), uint32_t(ucode.size()));
      if (shader_type == xenos::ShaderType::kVertex) {
        active_vertex_shader_ = shader;
      } else {
        active_pixel_shader_ = shader;
      }
    });
  }
}

bool CommandProcessor::ExecutePacketType3_INVALIDATE_STATE(memory::RingBuffer* reader,
                                                           uint32_t packet, uint32_t count) {
  // selective invalidation of state pointers
  /*uint32_t mask =*/reader->ReadAndSwap<uint32_t>();
  // driver_->InvalidateState(mask);
  return true;
}

bool CommandProcessor::ExecutePacketType3_VIZ_QUERY(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  // begin/end initiator for viz query extent processing
  // https://www.google.com/patents/US20050195186
  assert_true(count == 1);

  uint32_t dword0 = reader->ReadAndSwap<uint32_t>();

  uint32_t id = dword0 & 0x3F;
  uint32_t end = dword0 & 0x100;
  if (!end) {
    // begin a new viz query @ id
    // On hardware this clears the internal state of the scan converter (which
    // is different to the register)
    PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, VIZQUERY_START);
  } else {
    // end the viz query
    PacketWriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, VIZQUERY_END);
    // The scan converter writes the internal result back to the register here.
    // We just fake it and say it was visible in case it is read back.
    const uint32_t status_register =
        id < 32 ? XE_GPU_REG_PA_SC_VIZ_QUERY_STATUS_0 : XE_GPU_REG_PA_SC_VIZ_QUERY_STATUS_1;
    PacketWriteRegister(status_register,
                        decode_regs().values[status_register] | (uint32_t(1) << (id & 31)));
  }

  return true;
}


void CommandProcessor::D3dDrawCountDraw() {
  ++ib_stats.decoded_draws;
  PERF_counter_inc(kGpuDecodedDraws);
}

}  // namespace rex::graphics
