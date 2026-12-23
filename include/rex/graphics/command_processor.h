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

#pragma once

#include <array>
#include <chrono>
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
#include <intrin.h>
#elif defined(__x86_64__)
#include <x86intrin.h>  // __rdtsc
#endif
#include <atomic>
#include <cstring>
#include <functional>
#include <deque>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <rex/graphics/register_file.h>
#include <rex/graphics/fh1_frame_inspector.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/xenos.h>
#include <rex/memory.h>
#include <rex/memory/ring_buffer.h>
#include <rex/system/xthread.h>
#include <rex/thread.h>
#include <rex/ui/presenter.h>

namespace rex::stream {
class ByteStream;
}  // namespace rex::stream

namespace rex::system::d3d_draw {
struct Description;
}  // namespace rex::system::d3d_draw

namespace rex::graphics {

class GraphicsSystem;
class Shader;
struct D3dPageWatch;

enum class ReadbackResolveMode {
  kDisabled,
  kFast,
  kSome,
  kFull,
};

struct SwapState {
  // Lock must be held when changing data in this structure.
  std::mutex mutex;
  // Dimensions of the framebuffer textures. Should match window size.
  uint32_t width = 0;
  uint32_t height = 0;
  // Current front buffer, being drawn to the screen.
  uintptr_t front_buffer_texture = 0;
  // Current back buffer, being updated by the CP.
  uintptr_t back_buffer_texture = 0;
  // Backend data
  void* backend_data = nullptr;
  // Whether the back buffer is dirty and a swap is pending.
  bool pending = false;
};

enum class SwapMode {
  kNormal,
  kIgnored,
};

enum class GammaRampType {
  kUnknown = 0,
  kTable,
  kPWL,
};

class CommandProcessor {
 public:
  enum class SwapPostEffect {
    kNone,
    kFxaa,
    kFxaaExtreme,
  };

  CommandProcessor(GraphicsSystem* graphics_system, system::KernelState* kernel_state);
  virtual ~CommandProcessor();

  uint32_t counter() const { return counter_; }
  void increment_counter() { counter_++; }
  // Called after the guest's vblank interrupt handler has run.
  void OnVblankDispatched() {
    if (vblank_event_) vblank_event_->Set();
  }

  Shader* active_vertex_shader() const { return active_vertex_shader_; }
  Shader* active_pixel_shader() const { return active_pixel_shader_; }
  // The draw resolution scale in use (any thread): the backend sets it at
  // setup and when it switches scale at run time.
  uint32_t draw_resolution_scale() const {
    return draw_resolution_scale_.load(std::memory_order_relaxed);
  }
  uint64_t bin_mask() const { return bin_mask_; }
  uint64_t bin_select() const { return bin_select_; }
  // FH1: the last resolve of the screen's shadow mask (any thread).
  // fh1_shadow_mask_resolves counts them, so a title hook that keeps the mask
  // lit sees when the game wrote it again.
  void set_fh1_shadow_mask(uint32_t base, uint32_t length) {
    fh1_shadow_mask_.store(uint64_t(base) << 32 | length, std::memory_order_relaxed);
    fh1_shadow_mask_resolves_.fetch_add(1, std::memory_order_release);
  }
  // FH1 (#1070): the title's scene runs at a smaller size with its three
  // 720p bands scaled (pinyon_shift_fh1_scene_size). The static world's
  // command lists keep the 720p bands' window offset and window scissor;
  // while a size is set, writes of exactly those values into a surface of
  // the scene's pitch are rewritten to the scaled bands. 0x0 turns it off.
  void set_fh1_scene_size(uint32_t width, uint32_t height) {
    fh1_scene_size_.store(width && height ? (height << 16) | width : 0,
                          std::memory_order_relaxed);
  }
  uint32_t fh1_scene_width() const {
    return fh1_scene_size_.load(std::memory_order_relaxed) & 0xFFFF;
  }
  uint32_t fh1_scene_height() const {
    return fh1_scene_size_.load(std::memory_order_relaxed) >> 16;
  }
  bool fh1_shadow_mask(uint32_t* base, uint32_t* length, uint32_t* resolves) const {
    if (resolves) *resolves = fh1_shadow_mask_resolves_.load(std::memory_order_acquire);
    const uint64_t mask = fh1_shadow_mask_.load(std::memory_order_relaxed);
    *base = uint32_t(mask >> 32);
    *length = uint32_t(mask);
    return mask != 0;
  }

  virtual bool Initialize();
  virtual void Shutdown();

  void CallInThread(std::function<void()> fn);

  virtual void ClearCaches();
  virtual void InvalidateGpuMemory();

  // "Desired" is for the external thread managing the post-processing effect.
  SwapPostEffect GetDesiredSwapPostEffect() const { return swap_post_effect_desired_; }
  void SetDesiredSwapPostEffect(SwapPostEffect swap_post_effect);
  // Implementations must not make assumptions that the front buffer will
  // necessarily be a resolve destination - it may be a texture generated by any
  // means like written to by the CPU or loaded from a file (the disclaimer
  // screen right in the beginning of 4D530AA4 is not a resolved render target,
  // for instance).
  virtual void IssueSwap(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width,
                         uint32_t frontbuffer_height) = 0;

  // May be called not only from the command processor thread when the command
  // processor is paused, and the termination of this function may be explicitly
  // awaited.
  virtual void InitializeShaderStorage(const std::filesystem::path& cache_root, uint32_t title_id,
                                       bool blocking);

  void InitializeRingBuffer(uint32_t ptr, uint32_t size_log2);
  void EnableReadPointerWriteBack(uint32_t ptr, uint32_t block_size_log2);

  void UpdateWritePointer(uint32_t value);

  void ExecutePacket(uint32_t ptr, uint32_t count);

  // Frame dumps: while set, the recorder sees the raw (big-endian) dwords of
  // every packet executed, indirect buffers flattened into their packets.
  using PacketRecorder = std::function<void(const uint32_t* dwords, uint32_t count)>;
  void SetPacketRecorder(PacketRecorder recorder) { packet_recorder_ = std::move(recorder); }
  // Executes big-endian packets from host memory as if read from the ring.
  bool ExecuteHostPackets(const uint32_t* dwords, uint32_t count);
  // Replays a frame dump requested at startup (fh1_frame_replay); called on
  // the command processor thread once shader storage is initialized.
  virtual void RunRequestedFrameReplay() {}
  // Restore a full dump register file without triggering MMIO write effects.
  virtual void RestoreFrameDumpRegisters(std::span<const uint32_t> registers);
  virtual std::shared_ptr<Fh1FrameInspector> frame_inspector() const { return {}; }
  virtual bool OpenInspectionDump(const std::filesystem::path&, Fh1InspectionView) { return false; }

  bool is_paused() const { return paused_; }
  void Pause();
  void Resume();
  // While paused, wakes the commands thread once to release the caches it
  // can rebuild (OnReduceMemory), then pauses it again.
  void ReduceMemoryWhilePaused();

  bool Save(::rex::stream::ByteStream* stream);
  bool Restore(::rex::stream::ByteStream* stream);

 protected:
  struct IndexBufferInfo {
    xenos::IndexFormat format = xenos::IndexFormat::kInt16;
    xenos::Endian endianness = xenos::Endian::kNone;
    uint32_t count = 0;
    uint32_t guest_base = 0;
    size_t length = 0;
  };

  void WorkerThreadMain();
  virtual bool SetupContext() = 0;
  virtual void ShutdownContext() = 0;

  virtual void WriteRegister(uint32_t index, uint32_t value);
  uint32_t ReadRegisterValue(uint32_t index) const;
  virtual void WriteRegistersFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  // As WriteRegistersFromMem with host byte order values: the recorder's runs,
  // which the decoder swapped when recording them. The default swaps them back
  // for backends that only override WriteRegistersFromMem.
  virtual void WriteRegistersHost(uint32_t start_index, const uint32_t* values,
                                  uint32_t num_registers);
  // Recorder time spent executing record batches since startup (the
  // recorder thread only; RR-0.1's coverage check).
  uint64_t record_batch_ns_ = 0;
  // RR-0.1's clock: the time-stamp counter on x86 (a few cycles a read),
  // steady-clock nanoseconds elsewhere; converted to nanoseconds when logged.
  static uint64_t CostTicks() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
#endif
  }
  // With record_cost_enabled_ (gpu_draw_cost_model), the batch time by entry:
  // draw records (IssueDraw and its record handling), single register writes
  // and calls.
  bool record_cost_enabled_ = false;
  // In CostTicks units despite the names' unit, like record_batch_ticks_.
  uint64_t record_draws_ns_ = 0, record_ones_ns_ = 0, record_calls_ns_ = 0;
  uint64_t record_batch_ticks_ = 0, record_entries_ = 0;
  // PD-0.2 entry census, with record_cost_enabled_: single registers by
  // register, runs by class (render state, float, fetch, bool and loop,
  // other) with their registers, calls and batches; and on the decoder,
  // source runs and the sub-runs elision split them into.
  struct RecordCensus {
    uint64_t ones[RegisterFile::kRegisterCount] = {};
    uint64_t ones_other = 0;
    uint64_t runs[5] = {}, run_registers[5] = {};
    uint64_t calls = 0, batches = 0, draws = 0;
    // Scratch register writes: repeating the value, and written back.
    uint64_t scratch_same = 0, scratch_writeback = 0;
  };
  std::unique_ptr<RecordCensus> record_census_;
  static uint32_t RecordRunClass(uint32_t start_index);
  std::atomic<uint64_t> decode_source_runs_{0}, decode_sub_runs_{0};
  std::atomic<uint64_t> decode_shader_loads_{0}, decode_shader_loads_skipped_{0};
  std::atomic<uint64_t> decode_scratch_writes_{0}, decode_scratch_recorded_{0};
  // gpu_template_stats (DR-4.2's first stage, recorder thread): each draw's
  // signature (register state, shaders, the fetch constants it uses, the draw
  // packet) in the indirect buffer execution it belongs to, compared at the
  // buffer's end with the same buffer's previous execution, to size what a
  // compiled replay of repeated buffers could skip.
  void TemplateStatsIbBegin(uint64_t ib_key, bool repeat);
  void TemplateStatsIbEnd();
  // Parts 0-5 are the guest-side signature (TemplateStatsDraw); 6-8 are
  // filled after binding (TemplateStatsDrawHost, LS-3.3): the host image
  // views and samplers bound, and whether the draw needed an EDRAM ownership
  // transfer or a shared memory upload. A replayed command segment is invalid
  // when its bound views differ or it would need a transfer the recording did
  // not have; uploads only need revalidation.
  static constexpr size_t kTemplateParts = 9;
  static constexpr size_t kTemplateGuestParts = 6;
  void TemplateStatsDraw(const uint64_t (&parts)[kTemplateGuestParts]);
  void TemplateStatsDrawHost(uint64_t bound_views_hash, bool transferred, bool uploaded);
  void TemplateStatsFrame();
  struct TemplateStatsIb {
    uint64_t key = 0;
    bool repeat = false;
    std::vector<std::array<uint64_t, kTemplateParts>> signatures;
  };
  std::vector<TemplateStatsIb> template_stats_stack_;
  std::unordered_map<uint64_t, std::vector<std::array<uint64_t, kTemplateParts>>>
      template_stats_last_;
  std::unordered_map<uint64_t, uint32_t> template_stats_occurrences_;
  struct TemplateStatsCounts {
    uint64_t frames = 0, draws = 0, draws_in_ibs = 0, draws_in_repeated_ibs = 0,
             draws_matching = 0, draws_in_matching_runs = 0, draws_in_matching_ibs = 0,
             ibs = 0, matching_ibs = 0;
    // Draws at a matching position whose part n matches.
    uint64_t parts_matching[kTemplateParts] = {};
    uint64_t draws_matching_with_constants = 0;
    // LS-3.3: draws with a transfer or an upload; draws whose state matches
    // and whose bound views match too without a transfer (replayable as
    // recorded commands, with fresh constants); and buffers wholly so.
    uint64_t draws_transferring = 0, draws_uploading = 0, draws_replayable = 0,
             replayable_ibs = 0, draws_in_replayable_ibs = 0;
  } template_stats_;
  // A sample of buffers: the register file at their first draw, to count
  // which registers differ from the previous execution's.
  std::unordered_map<uint64_t, std::vector<uint32_t>> template_stats_registers_;
  std::unordered_map<uint32_t, uint64_t> template_stats_register_diffs_;
  // CommandProcessor::WriteRegistersFromMem's own work for host order values.
  void WriteRegistersHostBase(uint32_t start_index, const uint32_t* values,
                              uint32_t num_registers);
  std::vector<uint32_t> write_registers_host_scratch_;
  virtual void WriteRegisterRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                          uint32_t num_registers);
  void WriteALURangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteFetchRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteBoolRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteLoopRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteREGISTERSRangeFromRing(memory::RingBuffer* ring, uint32_t base, uint32_t num_registers);
  void WriteALURangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteFetchRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteBoolRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteLoopRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);
  void WriteREGISTERSRangeFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers);

  PacketRecorder packet_recorder_;

  const reg::DC_LUT_30_COLOR* gamma_ramp_256_entry_table() const {
    return gamma_ramp_256_entry_table_;
  }
  const reg::DC_LUT_PWL_DATA* gamma_ramp_pwl_rgb() const { return gamma_ramp_pwl_rgb_[0]; }
  virtual void OnGammaRamp256EntryTableValueWritten() {}
  virtual void OnGammaRampPWLValueWritten() {}

  virtual void MakeCoherent();
  virtual void PrepareForWait();
  virtual void ReturnFromWait();

  uint32_t ExecutePrimaryBuffer(uint32_t start_index, uint32_t end_index);
  virtual void OnPrimaryBufferEnd() {}
  // Before the command processor does something the guest CPU can observe
  // (writes guest memory, raises an interrupt, swaps, advances the ring read
  // pointer): results the CPU may read from then on must be in guest memory.
  virtual void FlushCpuVisibleResults() {}
#if defined(REXGLUE_ENABLE_CS_PROBES)
  // CS-0.4: run on the recorder, before publishing a guest completion.
  virtual bool AwaitGuestGpuCompletion() { return false; }
  void AwaitGuestGpuCompletionIfRequested();
  // The default backend publishes immediately. Vulkan can retire on a worker.
  virtual void PublishGuestCompletion(std::function<void()> completion);
#endif
  virtual void ExecuteIndirectBuffer(uint32_t ptr, uint32_t length);
  bool ExecutePacket(memory::RingBuffer* reader);
  // ExecutePacket's body, inlined into the indirect buffer loop (one call less per packet); the census and the packet
  // recorder, off while playing, are in ExecutePacketExtras.
  inline bool ExecutePacketInline(memory::RingBuffer* reader);
  void ExecutePacketExtras(memory::RingBuffer* reader, uint32_t packet, uint32_t packet_offset);
  bool InLaterTile() const;
  bool ExecutePacketType0(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType1(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType2(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType3(memory::RingBuffer* reader, uint32_t packet);
  bool ExecutePacketType3_ME_INIT(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_NOP(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_INTERRUPT(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_XE_SWAP(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_INDIRECT_BUFFER(memory::RingBuffer* reader, uint32_t packet,
                                          uint32_t count);
  bool ExecutePacketType3_WAIT_REG_MEM(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_REG_RMW(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_REG_TO_MEM(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_MEM_WRITE(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_COND_WRITE(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_EVENT_WRITE(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_EVENT_WRITE_SHD(memory::RingBuffer* reader, uint32_t packet,
                                          uint32_t count);
  bool ExecutePacketType3_EVENT_WRITE_EXT(memory::RingBuffer* reader, uint32_t packet,
                                          uint32_t count);
  virtual bool ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count);
  bool ExecutePacketType3Draw(memory::RingBuffer* reader, uint32_t packet, const char* opcode_name,
                              uint32_t viz_query_condition, uint32_t count_remaining);
  bool ExecutePacketType3_DRAW_INDX(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_DRAW_INDX_2(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_SET_CONSTANT(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_SET_CONSTANT2(memory::RingBuffer* reader, uint32_t packet,
                                        uint32_t count);
  bool ExecutePacketType3_LOAD_ALU_CONSTANT(memory::RingBuffer* reader, uint32_t packet,
                                            uint32_t count);
  bool ExecutePacketType3_SET_SHADER_CONSTANTS(memory::RingBuffer* reader, uint32_t packet,
                                               uint32_t count);
  bool ExecutePacketType3_IM_LOAD(memory::RingBuffer* reader, uint32_t packet, uint32_t count);
  bool ExecutePacketType3_IM_LOAD_IMMEDIATE(memory::RingBuffer* reader,

                                            uint32_t packet, uint32_t count);
  bool ExecutePacketType3_INVALIDATE_STATE(memory::RingBuffer* reader, uint32_t packet,
                                           uint32_t count);
  bool ExecutePacketType3_VIZ_QUERY(memory::RingBuffer* reader, uint32_t packet, uint32_t count);

  virtual Shader* LoadShader(xenos::ShaderType shader_type, uint32_t guest_address,
                             const uint32_t* host_address, uint32_t dword_count) = 0;
  // With the microcode hash computed by the caller (the decoder while split);
  // backends that hash the same way take it, others hash again.
  virtual uint64_t HashShaderMicrocode(const uint32_t* host_address, uint32_t dword_count) const {
    (void)host_address;
    (void)dword_count;
    return 0;
  }
  virtual Shader* LoadShaderHashed(xenos::ShaderType shader_type, uint32_t guest_address,
                                   const uint32_t* host_address, uint32_t dword_count,
                                   uint64_t hash) {
    (void)hash;
    return LoadShader(shader_type, guest_address, host_address, dword_count);
  }

  virtual bool IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                         IndexBufferInfo* index_buffer_info, bool major_mode_explicit) = 0;
  virtual bool IssueCopy() = 0;

  // Decode/record split (gpu_record_thread, PB-2.11): this thread keeps
  // decoding PM4 against a shadow register file while a recorder thread
  // applies the register writes and runs the backend work (draws, copies,
  // shader loads, swaps) in the same order. Packets whose effects the CPU
  // sees wait for the recorder first. Backends opt in.
  virtual bool SupportsRecordThread() const { return false; }
  // With gpu_record_thread: the backend names a shader load's Shader on the decoding thread, from the microcode as
  // it is when the packet is decoded (no hash of every load, and exact when the title patches it afterwards). It may
  // touch only state no recorder-side function uses. nullptr: not identified. The recorder then gets the Shader:
  // OnIdentifiedShaderLoaded runs there, in order with the draws, before it becomes the active shader.
  virtual bool SupportsDecoderShaderIdentity() const { return false; }
  virtual bool GetVertexShaderPatchOffsets(Shader* shader, uint32_t dword_count,
                                           uint16_t* out_offsets, uint32_t max_offsets,
                                           uint32_t* out_count) const {
    (void)shader;
    (void)dword_count;
    (void)out_offsets;
    (void)max_offsets;
    (void)out_count;
    return false;
  }
  virtual Shader* IdentifyShaderOnDecoder(xenos::ShaderType shader_type, uint32_t guest_address,
                                          const uint32_t* host_address, uint32_t dword_count) {
    (void)shader_type; (void)guest_address; (void)host_address; (void)dword_count;
    return nullptr;
  }
  virtual void OnIdentifiedShaderLoaded(xenos::ShaderType shader_type, Shader* shader) {
    (void)shader_type; (void)shader;
  }
  // When true (split record thread + decode-time callbacks on deko3d), the decoder drops
  // registers the recorder never reads (0x21F9 VGT_EVENT_INITIATOR, 0x5000..0x5002 fetch flushes,
  // and non-DC_LUT < 0x2000 registers whose side effects already ran on the decoder).
  virtual bool SkipsDeadRecordRegisters() const { return false; }
  // Decoupled flush-register stripping (0x21F9 VGT_EVENT_INITIATOR, 0x5000..0x5002): safe whenever
  // record_split() is true on backends that never read them, even without decode_time_callbacks().
  virtual bool SkipsDeadFlushRegisters() const { return SkipsDeadRecordRegisters(); }
  // Whether ExecutePrimaryBuffer must enqueue a RecordCall(FlushCpuVisibleResults + OnPrimaryBufferEnd)
  // at the end of every primary buffer burst. Backends with empty overrides return false to avoid
  // allocating/dispatching no-op closures.
  virtual bool NeedsPrimaryBufferEndCall() const { return true; }
  // Recorder-ordered occlusion queries (PM4_EVENT_WRITE_ZPD): when true, ReplayEventWriteZpd
  // enqueues a plain-data kRecordEventWriteZpd record (with record_split_) or invokes
  // ExecuteEventWriteZpd directly so the backend brackets draws with host GPU counters on the
  // recorder thread without stalling the decoder.
  virtual bool SupportsRecorderOcclusionQueries() const { return false; }
  virtual bool IsLaterTileZpd() const { return false; }
  virtual void ExecuteEventWriteZpd(uint32_t sample_count_addr, bool later_tile) {
    (void)sample_count_addr;
    (void)later_tile;
  }
  // Decoder-side capture hooks (veinte44/veinte45): called on the decoder thread only while SetDecoderCaptureHook(true).
  virtual void OnDecoderRegisterWrite(uint32_t start_index, uint32_t num_registers) {
    (void)start_index; (void)num_registers;
  }
  virtual void OnDecoderDrawRecorded() {}
  virtual void OnDecoderInterrupt(uint32_t cpu_mask) { (void)cpu_mask; }
  virtual void OnDecoderEventWriteZpd(uint32_t sample_count_addr) { (void)sample_count_addr; }
  void SetDecoderCaptureHook(bool enabled) { decoder_capture_hook_ = enabled; }
  void ReplayInterrupt(uint32_t cpu_mask);
  void ReplayEventWriteZpd(uint32_t sample_count_addr);
  struct SkippedShaderLoad {
    bool valid = false;
    xenos::ShaderType type = xenos::ShaderType::kVertex;
    uint32_t address = 0;
    const uint32_t* ucode = nullptr;
    uint32_t dword_count = 0;
    bool is_inline = false;
    Shader* pre_identified = nullptr;
  };
  const SkippedShaderLoad& skipped_shader_load(bool is_ps) const { return d3d_skipped_load_[is_ps]; }
  uint64_t skipped_shader_load_seq(bool is_ps) const { return d3d_skipped_load_seq_[is_ps]; }
  void SetSkippedShaderLoad(bool is_ps, const SkippedShaderLoad& load) {
    d3d_skipped_load_[is_ps] = load;
    ++d3d_skipped_load_seq_[is_ps];
    d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
  }
  void ClearSkippedShaderLoad(bool is_ps) {
    d3d_skipped_load_[is_ps].valid = false;
    d3d_skipped_loads_pending_ = d3d_skipped_load_[0].valid || d3d_skipped_load_[1].valid;
  }
  void RecordIdentifiedShaderPointer(xenos::ShaderType shader_type, Shader* shader);
  // The tiling pass of the draw being issued (IssueDraw, IssueCopy): the decoder's at the draw's packet.
  int32_t DrawTilingPass() const { return draw_tiling_pass_; }
  bool record_split() const { return record_split_; }
  bool decode_time_callbacks() const { return decode_time_callbacks_; }
  uint32_t trace_ib_depth() const { return trace_ib_depth_; }
  // Inline fast-path for SkipMode(): avoids an out-of-line call on every packet (~90k/frame) when not skipping.
  int32_t SkipModeFast() const {
    if (__builtin_expect(!d3d_skip_visible_, 1)) {
      if (!later_tile_skip_ || TilingPassOfSelect() <= 0) return 0;
      const uint32_t* values = (record_split_ ? decode_register_file_.get() : register_file_)->values;
      return ((values[XE_GPU_REG_PA_SC_WINDOW_OFFSET] >> 16) & 0x7FFF) ? later_tile_skip_ : 0;
    }
    return SkipMode();
  }
  // What the decoder ran since the backend last read and cleared it (FH1-nx's 10 s report): packets by type,
  // type-3 packets by opcode, indirect buffers and their dwords, and the waits for the recorder (RecordSync).
  struct DecodeCounts {
    uint64_t packets[4] = {};
    uint64_t type3[128] = {};
    uint64_t ibs = 0, ib_dwords = 0;
    uint64_t record_syncs = 0;
  };
  DecodeCounts decode_counts_;
  // FH1-nx (2026-11-18): the decoder's time by packet class, measured only while decode_timing_ is on (a second every
  // so often: two counter reads a packet cost ~7 % of the decoder). Written by the decoder thread, read by the one that
  // switched it on, once it is off again. Classes: 0 type-0 register runs, 1 draws, 2 constants, 3 shader loads,
  // 4 bin mask / select, 5 other type-3 (events, waits, reg writes), 6 type-1/2. Indirect buffer packets are not
  // timed themselves (their packets are).
  static constexpr uint32_t kDecodeTimingClasses = 8;
  std::atomic<bool> decode_timing_{false};
  uint64_t decode_timing_ticks_[kDecodeTimingClasses] = {};
  uint64_t decode_timing_calls_[kDecodeTimingClasses] = {};
  static uint64_t DecodeTimingTick() {
#if defined(__aarch64__)
    uint64_t v;
    // cntpct_el0, as libnx's armGetSystemTick: Horizon traps EL0 reads of cntvct_el0 (the 2026-11-18 console crash).
    asm volatile("mrs %0, cntpct_el0" : "=r"(v));
    return v;
#else
    return uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
  }
  // The register file the decoder reads: the shadow while split.
  RegisterFile& decode_regs() { return record_split_ ? *decode_register_file_ : *register_file_; }
  const RegisterFile& decode_regs() const { return record_split_ ? *decode_register_file_ : *register_file_; }
  // Register writes from packets: applied directly, or recorded while split.
  void PacketWriteRegister(uint32_t index, uint32_t value);
  // `base` is guest (big-endian) data; recorded by copy while split.
  void PacketWriteRegistersFromMem(uint32_t start_index, const uint32_t* base,
                                   uint32_t num_registers);
  // `base` is already in host (little-endian) byte order; avoids double byte-swap on cached replays.
  void PacketWriteRegistersHost(uint32_t start_index, const uint32_t* base,
                                uint32_t num_registers);
  // Fast path for float constant chunks (0x4000..0x47FF, host byte order, record_split_ + elision only).
  [[gnu::hot]] void PacketWriteFloatConstantsHost(uint32_t start_index, const uint32_t* base,
                                                  uint32_t num_registers);
  // Fast path when record_split_ && elide_unchanged_registers_ && !hooks && !record_cost_enabled_.
  void PacketWriteRegistersFromMemFast(uint32_t start_index, const uint32_t* base,
                                       uint32_t num_registers);
  // Runs `fn` on the recorder in order (directly when not split).
  void RecordCall(std::function<void()> fn);
  // Hands the recorded work so far to the recorder.
  void PublishRecordBatch();
  // Bumped whenever a register other than the shader constants and the
  // per-draw ones (index buffer, draw initiator, event initiator, scratch,
  // coherency, constant flushes) changes value: derivations from register
  // state can be reused while it holds.
  uint64_t state_epoch_ = 1;
  // The same register set's content as a Zobrist-style hash, updated per
  // changed register: equal hashes mean equal state, so derivations can be
  // reused across draws and frames, not only while nothing changes.
  uint64_t state_hash_ = 0;
  // Bumped when a register of the render state block (0x2000-0x23FF: render
  // backend, VGT, clipper and setup unit) other than a per-draw one changes:
  // derivations that read only that block, such as the system constants, can
  // be reused while it holds, across shader and fetch constant writes.
  uint64_t render_state_epoch_ = 1;
  // Whether the backend reads state_epoch_, state_hash_ or render_state_epoch_ (the Vulkan backend's memos). A
  // backend that tracks register changes its own way clears it: register writes then only store the values
  // (FH1-nx's deko3d backend: about 13 % of its command thread updated these per changed register).
  bool track_register_state_ = true;
  // gpu_trace_bins_vblank, read once a swap instead of once a type-3 packet.
  int32_t trace_bins_vblank_ = -1;
  static bool IsRenderStateRegister(uint32_t index) { return index - 0x2000u < 0x400u; }
  static uint64_t StateHashTerm(uint32_t index, uint32_t value) {
    uint64_t x = (uint64_t(index) << 32 | value) * UINT64_C(0x9E3779B97F4A7C15);
    x ^= x >> 29;
    x *= UINT64_C(0xBF58476D1CE4E5B9);
    return x ^ (x >> 32);
  }
  // Registers left out of the state epoch and hash: per-draw ones, and ones
  // no draw derivation reads that change on their own every frame - the
  // command processor's (CP_RB_WPTR moves with every kick), the display
  // controller's (D1GRPH_PRIMARY_SURFACE_ADDRESS alternates with the front
  // buffer) and the host coherency range. With them in, the hash of the same
  // draw differed between frames 98 % of the time (gpu_template_stats), so
  // the hash-keyed memos missed across frames.
  static bool IsPerDrawRegister(uint32_t index) {
    return (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) ||
           (index >= XE_GPU_REG_VGT_EVENT_INITIATOR && index <= XE_GPU_REG_VGT_DRAW_INITIATOR) ||
           (index >= XE_GPU_REG_COHER_SIZE_HOST && index <= XE_GPU_REG_COHER_STATUS_HOST) ||
           (index >= 0x01C0 && index <= 0x01FF) || (index >= 0x1800 && index <= 0x19FF) ||
           index >= 0x5000;
  }
  // Returns once the recorder has run everything recorded so far; the
  // recorder is then idle until the next publish, so this thread may touch
  // backend state until it records again.
  void RecordSync();
  // gpu_decode_time_max_lag: before a decode-time write-back or interrupt, waits while the recorder is more than that
  // many published batches behind, so the game is never told "reached here" while the recorder is far behind it.
  void RecordLagGuard();

  // "Actual" is for the command processor thread, to be read by the
  // implementations.
  SwapPostEffect GetActualSwapPostEffect() const { return swap_post_effect_actual_; }

  // Shared readback resolve mode with backend legacy-flag alias support.
  ReadbackResolveMode GetReadbackResolveMode(bool legacy_readback_resolve_enabled) const;
#if REX_HAS_VULKAN
  // Shared memexport readback enable state with backend legacy-flag override support.
  bool IsReadbackMemexportEnabled(bool legacy_backend_flag) const;
#endif  // REX_HAS_VULKAN

  memory::Memory* memory_ = nullptr;
  system::KernelState* kernel_state_ = nullptr;
  GraphicsSystem* graphics_system_ = nullptr;
  RegisterFile* register_file_ = nullptr;

  std::atomic<bool> worker_running_;
  system::object_ref<system::XHostThread> worker_thread_;

  struct PendingCall {
    std::function<void()> fn;
    // Runs on the decoding thread even when a recorder thread is split off.
    bool on_worker = false;
  };
  void CallInWorkerThread(std::function<void()> fn);
  // On the worker thread, between guest commands: parks it until Resume,
  // doing any memory reduction requested meanwhile.
  void WorkerWaitWhilePaused();
  // Called on the thread that records host GPU work, with the GPU idle.
  virtual void OnReduceMemory() {}

  // Pushed from other threads (the UI's lifecycle events), popped by the
  // worker.
  std::mutex pending_mutex_;
  std::queue<PendingCall> pending_fns_;
  std::atomic<bool> pending_any_{false};

  std::mutex pause_mutex_;
  std::condition_variable pause_signal_;
  bool worker_paused_ = false;            // Protected by pause_mutex_.
  bool reduce_memory_requested_ = false;  // Protected by pause_mutex_.

  // MicroEngine binary from PM4_ME_INIT
  std::vector<uint32_t> me_bin_;

  uint32_t counter_ = 0;

  uint32_t primary_buffer_ptr_ = 0;
  uint32_t primary_buffer_size_ = 0;

  uint32_t read_ptr_index_ = 0;
  uint32_t read_ptr_update_freq_ = 0;
  uint32_t read_ptr_writeback_ptr_ = 0;

  std::unique_ptr<rex::thread::Event> write_ptr_index_event_;
  // Set after each guest vblank interrupt: WAIT_REG_MEM sleeps on it, so a value
  // the interrupt handler changes (swap/flip waits) ends the wait at once.
  std::unique_ptr<rex::thread::Event> vblank_event_;
  std::atomic<uint32_t> write_ptr_index_;
  std::atomic<bool> write_ptr_waiting_{false};
  // Torchlight : réinitialisation de l'anneau demandée par le thread du jeu (InitializeRingBuffer), appliquée par le
  // thread du GPU (seul à écrire read_ptr_index_). Sans cela, une réinitialisation pendant ExecutePrimaryBuffer était
  // écrasée par l'ancienne position de lecture : interblocage au démarrage, au hasard (fence jamais exécutée).
  std::atomic<bool> ring_reset_pending_{false};

  // Some titles submit writes beyond the emulated register file range in PM4
  // packets. Preserve these values so dependent packet logic can still observe
  // them instead of dropping the write entirely.
  std::unordered_map<uint32_t, uint32_t> extended_register_values_;

  uint64_t bin_select_ = 0xFFFFFFFFull;
  std::atomic<uint64_t> fh1_shadow_mask_{0};
  std::atomic<uint32_t> fh1_shadow_mask_resolves_{0};
  std::atomic<uint32_t> fh1_scene_size_{0};
  uint32_t Fh1SceneWindowRegister(uint32_t index, uint32_t value, uint32_t surface_info) const;
  uint64_t bin_mask_ = 0xFFFFFFFFull;
 public:
  // gpu_trace_bins_vblank: swaps decoded, to trace one whole frame.
  uint32_t trace_swaps_ = 0;
  // Untiled predicated tiling (the Vulkan FH1 executor): the first tile's
  // predicated packets run as if every tile's bins were selected.
  bool untile_tiling_ = false;
  bool untile_select_all_ = false;
  // The backend drops every draw of a later untile pass (gpu_skip_later_tiles acts only then).
  virtual bool DropsLaterTileDraws() const { return false; }
  // Draws the backend skipped for a later untile pass (gpu_replay_floor_probe
  // counts drawn draws as the decoded ones minus these).
  uint64_t untile_skipped_draws_ = 0;
  // A bin select of a predicated tiling pass: 0 the first tile (bins 0-1),
  // 1 and up the later ones, -1 not a tiling pass.
  int32_t TilingPassOfSelect() const {
    const uint32_t select = uint32_t(bin_select_);
    if (select == 0xFFFFFFFFu || !(select & 0x7FFFFFFFu)) return -1;
    return int32_t(rex::tzcnt(select & 0x7FFFFFFFu) / 2);
  }
  // gpu_trace_bins_vblank: the indirect buffer nesting depth.
  uint32_t trace_ib_depth_ = 0;
  // Decoder: the innermost indirect buffer being executed. Recorder: the one
  // the draw being issued came from (DrawRecord::list_ptr).
  uint32_t trace_ib_ptr_ = 0;
  uint32_t draw_list_ptr_ = 0;
 protected:
  // Forgets the shader cache's shaders (before the backend destroys them).
  void D3dShaderCacheReset();

  Shader* active_vertex_shader_ = nullptr;
  Shader* active_pixel_shader_ = nullptr;
  std::atomic<uint32_t> draw_resolution_scale_{1};
  // The next draw's index in its frame (fh1_debug_skip_draws, fh1_debug_log_draws).
  uint32_t debug_frame_draw_index_ = 0;
  uint64_t observation_frame_sequence_ = 1;
  bool paused_ = false;

  // By default (such as for tools), post-processing is disabled.
  // "Desired" is for the external thread managing the post-processing effect.
  SwapPostEffect swap_post_effect_desired_ = SwapPostEffect::kNone;
  SwapPostEffect swap_post_effect_actual_ = SwapPostEffect::kNone;

#if REX_HAS_VULKAN
  // Set by backend command processors to their legacy memexport readback cvar
  // name (for explicit-override compatibility).
  const char* legacy_readback_memexport_cvar_name_ = nullptr;
#endif  // REX_HAS_VULKAN

 protected:
  static constexpr uint32_t kRecordRun = 0;
  static constexpr uint32_t kRecordOne = 1;
  static constexpr uint32_t kRecordDraw = 3;
  static constexpr uint32_t kRecordLoadShader = 4;
  static constexpr size_t kDrawRecordWords = 12;
  static constexpr size_t kLoadShaderRecordWords = 7;
  static constexpr uint32_t kIdentifiedLoad = 0xFFFFFFFFu;
  static constexpr int32_t kTilingPassNoOverride = INT32_MIN;
  void ExecuteRecordLoadShaderWords(const uint32_t* load_words) {
    ExecuteLoadShaderRecord(load_words);
  }
  void ExecuteRecordDrawWords(const uint32_t* draw_words, int32_t tiling_override);
  // Optional fast path for backends to process consecutive kRecordRun / kRecordOne /
  // kRecordLoadShader(kIdentifiedLoad) ops inline without per-op virtual dispatch.
  // Returns number of words consumed, or 0 to fall back.
  virtual size_t ExecuteRecordRegisterRun(const uint32_t* words, size_t count) {
    (void)words;
    (void)count;
    return 0;
  }
  // Optional fast path for backends to process consecutive kRecordRun / kRecordOne /
  // kRecordLoadShader(kIdentifiedLoad) / kRecordDraw ops inline without per-op virtual dispatch.
  // Returns number of words consumed, or 0 to fall back.
  virtual size_t ExecuteRecordWordSliceFast(const uint32_t* words, size_t count,
                                            int32_t tiling_override) {
    (void)words;
    (void)count;
    (void)tiling_override;
    return 0;
  }
  virtual bool WantsRecordRefFast() const { return false; }
  void SetWantsRecordRefFast(bool enabled) { wants_record_ref_fast_ = enabled; }
  // Optional fast path for backends to compile/replay immutable kRecordRef slices directly
  // without per-op software dispatch. Returns true if the slice was completely executed
  // (including updating register_file_ and active shader pointers).
  virtual bool TryExecuteRecordRefFast(const uint32_t* slice, uint32_t word_count,
                                       int32_t tiling_override) {
    (void)slice;
    (void)word_count;
    (void)tiling_override;
    return false;
  }
  // Called immediately before a retired packed_words buffer is freed/reclaimed so backends
  // can invalidate any cached entries keyed on addresses inside [base, base + word_count).
  virtual void OnPackedWordsRetired(const uint32_t* base, size_t word_count) {
    (void)base;
    (void)word_count;
  }
  bool HasDebugDrawHooksActive() const {
    return debug_draw_hooks_active_.load(std::memory_order_relaxed);
  }
  static inline std::atomic<bool> debug_draw_hooks_active_{true};
  static inline std::atomic<bool> debug_draw_hooks_dirty_{true};

 private:
  // Pre-reserved flat append buffer for record batches: avoids std::vector's resize growth checks
  // and repeated reallocations on the decoder thread while keeping initial footprint compact (64 KB).
  struct RecordWords {
    static constexpr size_t kInitialCapacity = 16384;
    uint32_t* buf = nullptr;
    size_t len = 0;
    size_t cap = 0;

    RecordWords() = default;
    ~RecordWords() { delete[] buf; }
    RecordWords(const RecordWords&) = delete;
    RecordWords& operator=(const RecordWords&) = delete;

    void Reserve(size_t n) {
      if (n <= cap) return;
      Grow(n);
    }
    [[gnu::always_inline]] uint32_t* Alloc(size_t n) {
      if (len + n > cap) [[unlikely]] {
        Grow(len + n);
      }
      uint32_t* p = buf + len;
      len += n;
      return p;
    }
    [[gnu::always_inline]] void push_back(uint32_t v) { *Alloc(1) = v; }
    void clear() noexcept { len = 0; }
    void resize(size_t n) {
      if (n > cap) {
        Grow(n);
      }
      len = n;
    }
    bool empty() const noexcept { return len == 0; }
    size_t size() const noexcept { return len; }
    uint32_t* data() noexcept { return buf; }
    const uint32_t* data() const noexcept { return buf; }
    uint32_t* begin() noexcept { return buf; }
    uint32_t* end() noexcept { return buf + len; }
    const uint32_t* begin() const noexcept { return buf; }
    const uint32_t* end() const noexcept { return buf + len; }
    uint32_t& operator[](size_t i) noexcept { return buf[i]; }
    const uint32_t& operator[](size_t i) const noexcept { return buf[i]; }

   private:
    [[gnu::noinline]] void Grow(size_t needed) {
      size_t next = cap ? cap * 2 : kInitialCapacity;
      while (next < needed) {
        next *= 2;
      }
      auto* fresh = new uint32_t[next];
      if (len) {
        std::memcpy(fresh, buf, len * sizeof(uint32_t));
      }
      delete[] buf;
      buf = fresh;
      cap = next;
    }
  };
  struct RecordBatch {
    RecordBatch() { words.Reserve(RecordWords::kInitialCapacity); }
    // Records: kRecordRun start count dwords (host order)..., kRecordOne index value,
    // kRecordCall function-index.
    RecordWords words;
    std::vector<std::function<void()>> fns;
  };
  static constexpr uint32_t kRecordCall = 2;
  // Compact 48-byte (12-word) draw record, down from 64 bytes (16 words): the
  // index buffer fields are stored inline instead of as a 24-byte IndexBufferInfo
  // (whose size_t length padded the struct), and the small flags share one word.
  // ExecuteDrawRecord reconstructs IndexBufferInfo for the backend only when the
  // draw is indexed. This cuts the per-draw record copy and the batch buffer by 25%.
  struct DrawRecord {
    uint32_t packet;
    uint32_t initiator;
    uint32_t dma_base;
    uint32_t dma_size;
    uint32_t index_guest_base;
    uint32_t index_count;
    uint32_t index_length;
    // bit 0: indexed; bits 1-2: fused_registers (0, 1 or 3); bit 3: index format
    // (0 = Int16, 1 = Int32); bits 4-5: index endianness (xenos::Endian).
    uint32_t flags;
    const char* opcode_name;
    // The tiling pass of the bin select when the packet was decoded (TilingPassOfSelect): with gpu_record_thread
    // the recorder cannot read bin_select_, which the decoder has moved on.
    int32_t tiling_pass;
    // The innermost indirect buffer the draw packet was in (decoder side),
    // for censuses that group draws by command buffer.
    uint32_t list_ptr;

    [[gnu::always_inline]] bool is_indexed() const { return (flags & 1u) != 0; }
    [[gnu::always_inline]] uint32_t fused_registers() const { return (flags >> 1) & 3u; }
    [[gnu::always_inline]] xenos::IndexFormat index_format() const {
      return xenos::IndexFormat((flags >> 3) & 1u);
    }
    [[gnu::always_inline]] xenos::Endian index_endianness() const {
      return xenos::Endian((flags >> 4) & 3u);
    }
    [[gnu::always_inline]] void set_flags(bool indexed, uint32_t fused, xenos::IndexFormat format,
                                          xenos::Endian endianness) {
      flags = (indexed ? 1u : 0u) | ((fused & 3u) << 1) | ((uint32_t(format) & 1u) << 3) |
              ((uint32_t(endianness) & 3u) << 4);
    }
  };
  static_assert(sizeof(DrawRecord) == 48, "DrawRecord must stay 12 words");
  // Draws per record batch. 32 keeps the recorder close behind the decoder (half
  // the latency of 64 to the recorder and to the fence/swap that publishes it)
  // while keeping batch dispatch amortized; the probe and call paths use 32 too.
  static constexpr uint32_t kRecordBatchDraws = 32;
  // Single hot emission path for all draw record producers (decoder, D3D draw
  // path, display-list replay): one allocation, one 48-byte copy, one threshold test.
  [[gnu::always_inline]] void RecordDraw(const DrawRecord& record) {
    RecordWords& words = record_batch_->words;
    uint32_t* dst = words.Alloc(1 + kDrawRecordWords);
    dst[0] = kRecordDraw;
    std::memcpy(dst + 1, &record, sizeof(record));
    if (++record_batch_draws_ >= kRecordBatchDraws || words.size() >= 65536) {
      PublishRecordBatch();
    }
  }
  // PD-1.2: an IM_LOAD as data (type, guest address, dword count, microcode
  // pointer and hash, 64 bits each) instead of a closure.
  void ExecuteLoadShaderRecord(const uint32_t* words);
  // Plain-data records for EVENT_WRITE_SHD and XE_SWAP so fences and swaps never heap-allocate a std::function.
  static constexpr uint32_t kRecordEventWriteShd = 5;
  static constexpr size_t kEventWriteShdRecordWords = 4;  // address, data_value, number lo, number hi
  static constexpr uint32_t kRecordXeSwap = 6;
  static constexpr size_t kXeSwapRecordWords = 3;         // frontbuffer_ptr, width, height
  static constexpr uint32_t kRecordEventWriteZpd = 7;
  static constexpr size_t kEventWriteZpdRecordWords = 2;  // sample_count_addr, later_tile (0/1)
  // Zero-copy reference to an immutable compiled packed_words slice (ptr_lo, ptr_hi, word_count|has_draws, tiling_override).
  static constexpr uint32_t kRecordRef = 8;
  static constexpr size_t kRecordRefWords = 4;
  static constexpr uint32_t kRecordRefHasDraws = 0x80000000u;
  void RetirePackedWords(std::vector<uint32_t>&& words);
  void ReclaimRetiredPackedWords();
  void ExecuteEventWriteShdRecord(const uint32_t* words);
  void ExecuteXeSwapRecord(uint32_t frontbuffer_ptr, uint32_t frontbuffer_width, uint32_t frontbuffer_height);
  // A load the backend identified on the decoder (IdentifyShaderOnDecoder): its record's dword count is this mark and
  // its pointer is the Shader. false: not identified, the load takes the hashed path.
  bool RecordIdentifiedShaderLoad(xenos::ShaderType shader_type, uint32_t addr, const uint32_t* ucode,
                                  uint32_t size_dwords);
  // The decoder's last recorded hashed load by shader type (vertex, pixel):
  // a load repeating it would set the same active shader, so it is not
  // recorded. Reset by an immediate load of the type.
  struct LastShaderLoad {
    bool valid = false;
    uint64_t hash = 0;
    uint32_t dword_count = 0;
  } decode_last_shader_load_[2];
  // DL-1.1 wrong-image ceiling (gpu_d3d_census_skip_visible, read at each
  // indirect buffer): the decoder skips the draws, shader loads and (at 2)
  // ALU constant packets of the buffers the D3D census counts as visible.
  // A skipped shader load is kept by type and done before the next draw
  // that runs, so the fallback draws still see their shaders.
  int32_t d3d_skip_visible_ = 0;
  // gpu_skip_later_tiles (read at each indirect buffer, when the backend drops a later tile's draws): the same
  // skips in a later tile of a predicated tiling pass (window y offset set). Its stream is the first tile's again,
  // so the constants and shaders it would leave are those the first tile left.
  int32_t later_tile_skip_ = 0;
  // The skip mode for the packet being decoded: DL-1.1's in a census-visible buffer, else a later tile's, else 0.
  int32_t SkipMode() const;
  SkippedShaderLoad d3d_skipped_load_[2];
  uint64_t d3d_skipped_load_seq_[2] = {};
  bool d3d_skipped_loads_pending_ = false;
  bool decoder_capture_hook_ = false;
  // The census half of a draw packet; true if the packet was skipped.
  bool D3dCensusDraw(memory::RingBuffer* reader, uint32_t count);
  // Skips an ALU constant packet of a visible buffer; true if skipped.
  bool D3dCensusSkipConstants(memory::RingBuffer* reader, uint32_t opcode, uint32_t count, int32_t mode);
  // Registers [first, first + count) may be skipped in a visible buffer.
  [[gnu::always_inline]] bool D3dCensusSkippableRange(uint32_t first, uint32_t count,
                                                      int32_t mode) const {
    if (!count || mode < 2) return false;
    const uint32_t last = first + count - 1;
    if (last < first) return false;
    // ALU constants: from mode 2.
    if (first >= 0x4000 && last < 0x4800) return true;
    if (mode < 3) return false;
    if (last >= 0x10000) return false;
    // Fast paths: above highest kept range (0x4806) or strictly between 0x2330 and 0x4800.
    if (first >= 0x4806) return true;
    if (first >= 0x2330 && last < 0x4800) return true;
    // Mode 3 kept ranges: fences, events, render targets, windows, PA_SU_VTX_CNTL (0x2302,
    // read by RB_COPY resolve-rect half-pixel offset), copies, resolves, fetch 0.
    if (first < 0x2010) return false;
    if (first < 0x2090 && last >= 0x2080) return false;
    if (first < 0x21FA && last >= 0x21F9) return false;
    if (first < 0x2210 && last >= 0x2200) return false;
    if (first <= 0x2302 && last >= 0x2302) return false;
    if (first < 0x2330 && last >= 0x2310) return false;
    if (first < 0x4806 && last >= 0x4800) return false;
    return true;
  }
  void FlushSkippedShaderLoads();
  // An IM_LOAD's work (also a D3D-level draw's pointer load).
  void LoadGuestShader(xenos::ShaderType shader_type, uint32_t addr, uint32_t size_dwords);
  // An IM_LOAD_IMMEDIATE's work; ucode is copied when recorded.
  void LoadInlineShader(xenos::ShaderType shader_type, uint32_t guest_address,
                        const uint32_t* ucode, uint32_t size_dwords);
  // Registers [*first, *first + *count) a constant packet writes; false for
  // other packets.
  static bool ConstantPacketRange(const memory::RingBuffer& reader, uint32_t opcode,
                                  uint32_t count, uint32_t* first, uint32_t* registers);
  // A predicated type-3 packet that the bin mask and select drop.
  [[gnu::always_inline]] bool PredicatedOut(uint32_t packet, uint32_t opcode) const {
    if (!(packet & 1)) return false;
    // Fast path: select is always a superset of bin_select_, so if (bin_select_ & bin_mask_) != 0
    // and opcode != PM4_XE_SWAP (0x64), any_pass is guaranteed true without computing tile_state.
    if ((bin_select_ & bin_mask_) != 0 && opcode != 0x64u) [[likely]] {
      return false;
    }
    return PredicatedOutSlow(opcode);
  }
  bool PredicatedOutSlow(uint32_t opcode) const;

  // DL-1.2 D3D-level draws (rex/system/d3d_draw.h): a marker opens a window
  // over the packets of one guest draw call, which ends at its draw packet.
  // In verify mode the packets run and are compared with the description;
  // in draw mode the packets the description covers are skipped and the
  // description is applied and drawn at the draw packet.
  struct D3dDrawWindow;
  std::unique_ptr<D3dDrawWindow> d3d_draw_;
  bool d3d_draw_open_ = false;
  void D3dDrawMarker(uint32_t id, uint32_t mode);
  // A packet inside an open window: true if it was consumed.
  bool D3dDrawType0(memory::RingBuffer* reader, uint32_t packet);
  bool D3dDrawType3(memory::RingBuffer* reader, uint32_t packet, uint32_t opcode,
                    uint32_t count);
  // Closes the window; in draw mode applies the skipped state first.
  void D3dDrawAbort(uint32_t reason);
  void D3dDrawApplyState(const system::d3d_draw::Description& description, int32_t skip_mode = 0);
  void D3dDrawVerify(const memory::RingBuffer& reader, uint32_t packet, uint32_t opcode,
                     uint32_t count);
  // Draws the description's draw packet (indexed, or auto-index with
  // kFlagAutoIndex) as the packet `packet` would.
  void D3dDrawIssue(const system::d3d_draw::Description& description, uint32_t packet);
  void D3dDrawSwap();
  // Counts a drawn description as a decoded draw (the scene measure).
  void D3dDrawCountDraw();
  // DL-2.1 slice: a replacement marker (kReplaceMagic, arena offset,
  // (id << 2) | mode). Draw mode applies the description and draws it; verify
  // mode opens a DL-1.2 window over the call's packets that follow.
  void D3dSliceMarker(uint32_t offset, uint32_t id_mode);
  // DL-2.1 list compiler (d3d_list_compiler.cpp): nested buffers (display
  // lists) run from a compiled form, checked against their packet headers
  // and control words at each run; register values, draw words and inline
  // microcode are read from the buffer as it is at the run, so fixups are
  // bindings. Mode (gpu_d3d_list_compile, read at each swap): 0 off, 1
  // verify (compiled and modelled, then decoded and compared), 2 on.
  struct D3dListCompiler;
  std::unique_ptr<D3dListCompiler> d3d_lists_;
  uint32_t d3d_list_mode_ = 0;
  // Attempt 2 parts, read at each swap with the mode: the page watch
  // validates compiled lists (gpu_d3d_list_watch) and watched lists replay
  // their register writes from a host plan (gpu_d3d_list_host_regs).
  bool d3d_list_watch_ = false;
  bool d3d_list_crc_watch_ = false;
  bool d3d_list_host_regs_ = false;
  bool d3d_list_pack_ = false;
  bool d3d_list_same_swap_fast_ = true;
  bool d3d_list_pack_floats_ = true;
  bool d3d_list_lazy_shadow_ = true;
  bool d3d_list_pack_guest_shaders_ = true;
  bool d3d_list_pack_predicated_ = true;
  bool d3d_list_vs_patch_probe_ = true;
  bool d3d_list_depth1_ = true;
  int32_t d3d_list_trust_interval_ = 4;
  bool d3d_list_fused_draw_ = false;
  bool fuse_draw_registers_ = false;
  bool trace_ib_writers_ = false;
  bool d3d_list_already_tried_ = false;
  // Exact 1-bit-per-register shadow-dirty bitmap over 0x2000..0x4FFF (12,288 regs = 192 u64 words)
  // for D2/D3 lazy decoder shadow updates during packed DL-2.1 replay.
  // Packed kWords chunks set bits for registers emitted without updating decode_register_file_->values;
  // uncompiled writers clear the exact written register bit(s) when updating decode_register_file_->values
  // so elision and constant-run gap merging recover immediately on the next draw.
  static constexpr uint32_t kShadowDirtyBase = 0x2000u;
  static constexpr uint32_t kShadowDirtyEnd = 0x5000u;
  static constexpr uint32_t kShadowDirtyWords = (kShadowDirtyEnd - kShadowDirtyBase) >> 6;
  std::array<uint64_t, kShadowDirtyWords> shadow_dirty_bits_{};
  bool shadow_dirty_any_ = false;
  [[gnu::always_inline]] void ClearAllShadowDirty() noexcept {
    shadow_dirty_bits_.fill(0);
    shadow_dirty_any_ = false;
  }
  [[gnu::always_inline]] bool RegShadowDirty(uint32_t reg) const noexcept {
    if (!shadow_dirty_any_ || reg < kShadowDirtyBase || reg >= kShadowDirtyEnd) [[likely]] {
      return false;
    }
    const uint32_t rel = reg - kShadowDirtyBase;
    return (shadow_dirty_bits_[rel >> 6] & (uint64_t(1) << (rel & 63u))) != 0;
  }
  [[gnu::always_inline]] void ClearRegShadowDirty(uint32_t reg) noexcept {
    if (!shadow_dirty_any_ || reg < kShadowDirtyBase || reg >= kShadowDirtyEnd) [[likely]] {
      return;
    }
    const uint32_t rel = reg - kShadowDirtyBase;
    shadow_dirty_bits_[rel >> 6] &= ~(uint64_t(1) << (rel & 63u));
  }
  [[gnu::always_inline]] bool RangeShadowDirty(uint32_t start, uint32_t count) const noexcept {
    if (!count || !shadow_dirty_any_ || start >= kShadowDirtyEnd) [[likely]] return false;
    const uint32_t last = start + count - 1u;
    if (last < kShadowDirtyBase) return false;
    const uint32_t s = (start < kShadowDirtyBase ? kShadowDirtyBase : start) - kShadowDirtyBase;
    const uint32_t l = (last >= kShadowDirtyEnd ? (kShadowDirtyEnd - 1u) : last) - kShadowDirtyBase;
    const uint32_t w0 = s >> 6;
    const uint32_t w1 = l >> 6;
    const uint64_t m0 = ~uint64_t(0) << (s & 63u);
    const uint64_t m1 = ~uint64_t(0) >> (63u - (l & 63u));
    if (w0 == w1) return (shadow_dirty_bits_[w0] & (m0 & m1)) != 0;
    if (shadow_dirty_bits_[w0] & m0) return true;
    for (uint32_t w = w0 + 1u; w < w1; ++w) {
      if (shadow_dirty_bits_[w]) return true;
    }
    return (shadow_dirty_bits_[w1] & m1) != 0;
  }
  [[gnu::always_inline]] void ClearRangeShadowDirty(uint32_t start, uint32_t count) noexcept {
    if (!count || !shadow_dirty_any_ || start >= kShadowDirtyEnd) [[likely]] return;
    const uint32_t last = start + count - 1u;
    if (last < kShadowDirtyBase) return;
    const uint32_t s = (start < kShadowDirtyBase ? kShadowDirtyBase : start) - kShadowDirtyBase;
    const uint32_t l = (last >= kShadowDirtyEnd ? (kShadowDirtyEnd - 1u) : last) - kShadowDirtyBase;
    const uint32_t w0 = s >> 6;
    const uint32_t w1 = l >> 6;
    const uint64_t m0 = ~uint64_t(0) << (s & 63u);
    const uint64_t m1 = ~uint64_t(0) >> (63u - (l & 63u));
    if (w0 == w1) {
      shadow_dirty_bits_[w0] &= ~(m0 & m1);
      return;
    }
    shadow_dirty_bits_[w0] &= ~m0;
    for (uint32_t w = w0 + 1u; w < w1; ++w) {
      shadow_dirty_bits_[w] = 0;
    }
    shadow_dirty_bits_[w1] &= ~m1;
  }
  // Bumped on PM4_MEM_WRITE / PM4_COND_WRITE / PM4_REG_TO_MEM only when writing a guest physical
  // page touched by a compiled DL-2.1 list or Depth-1 tile tape (16 KB bitset over 512 MB RAM).
  // mem_write_page_epochs_[256] (1 KB = 16 cache lines) tracks fine-grained 4 KB page buckets
  // ((phys >> 12) & 255) so unrelated GPU writes rarely alias. PageBucketRange encodes any
  // contiguous physical range in 4 bytes with O(1) 1-load / 2-load fast paths (zero bitscans).
  struct PageBucketRange {
    uint16_t first_bucket = 0;
    uint16_t bucket_count = 0;
  };
  struct Depth1PageBuckets {
    PageBucketRange base{};
    uint8_t extra[8] = {};
    uint8_t extra_count = 0;
    bool overflow = false;
  };
  uint32_t mem_write_epoch_ = 0;
  std::array<uint32_t, 256> mem_write_page_epochs_{};
  std::array<uint64_t, 2048> compiled_list_pages_{};
  static uint64_t HashDwordsCrc32c(const uint32_t* words, uint32_t count);
  [[gnu::always_inline]] static PageBucketRange ComputePageBucketRange(
      uint32_t phys_addr, uint32_t dword_count) noexcept {
    if (!dword_count) return {};
    const uint32_t base = phys_addr & 0x1FFFFFFFu;
    const uint32_t first_page = base >> 12;
    const uint32_t last_page = std::min<uint32_t>((base + dword_count * 4u - 1u) >> 12, 131071u);
    const uint32_t span = last_page - first_page + 1u;
    if (span >= 256u) {
      return PageBucketRange{0u, 256u};
    }
    return PageBucketRange{uint16_t(first_page & 255u), uint16_t(span)};
  }
  [[gnu::always_inline]] uint64_t SumPageBucketEpochs(PageBucketRange r) const noexcept {
    if (r.bucket_count == 1u) [[likely]] {
      return mem_write_page_epochs_[r.first_bucket];
    }
    if (r.bucket_count == 2u) [[likely]] {
      return uint64_t(mem_write_page_epochs_[r.first_bucket]) +
             uint64_t(mem_write_page_epochs_[(r.first_bucket + 1u) & 255u]);
    }
    uint64_t sum = 0;
    for (uint32_t i = 0; i < r.bucket_count; ++i) {
      sum += mem_write_page_epochs_[(r.first_bucket + i) & 255u];
    }
    return sum;
  }
  [[gnu::always_inline]] bool Depth1PageBucketsContains(const Depth1PageBuckets& db,
                                                        uint8_t b) const noexcept {
    if (db.overflow || db.base.bucket_count >= 256u) return true;
    const uint32_t dist = (uint32_t(b) - uint32_t(db.base.first_bucket)) & 255u;
    if (dist < db.base.bucket_count) return true;
    for (uint32_t i = 0; i < db.extra_count; ++i) {
      if (db.extra[i] == b) return true;
    }
    return false;
  }
  [[gnu::always_inline]] uint64_t AddDepth1PageBuckets(Depth1PageBuckets& db,
                                                       PageBucketRange add) const noexcept {
    if (db.overflow) return 0;
    uint64_t added_sum = 0;
    for (uint32_t i = 0; i < add.bucket_count; ++i) {
      const uint8_t b = uint8_t((add.first_bucket + i) & 255u);
      if (Depth1PageBucketsContains(db, b)) continue;
      if (db.extra_count < 8u) {
        db.extra[db.extra_count++] = b;
        added_sum += mem_write_page_epochs_[b];
      } else {
        const uint64_t prev = SumDepth1PageBuckets(db);
        db.overflow = true;
        return SumDepth1PageBuckets(db) - prev;
      }
    }
    return added_sum;
  }
  [[gnu::always_inline]] uint64_t SumDepth1PageBuckets(const Depth1PageBuckets& db) const noexcept {
    if (db.overflow) [[unlikely]] {
      return SumPageBucketEpochs(PageBucketRange{0u, 256u});
    }
    uint64_t sum = SumPageBucketEpochs(db.base);
    for (uint32_t i = 0; i < db.extra_count; ++i) {
      sum += mem_write_page_epochs_[db.extra[i]];
    }
    return sum;
  }
  [[gnu::always_inline]] bool IsPrimaryRingAddress(uint32_t phys_addr,
                                                   uint32_t dword_count) const noexcept {
    if (!primary_buffer_size_ || !dword_count) return false;
    const uint64_t a_start = phys_addr & 0x1FFFFFFFu;
    const uint64_t a_end = a_start + uint64_t(dword_count) * 4u;
    const uint64_t r_start = primary_buffer_ptr_ & 0x1FFFFFFFu;
    const uint64_t r_end = r_start + uint64_t(primary_buffer_size_);
    return a_start < r_end && r_start < a_end;
  }
  [[gnu::always_inline]] void MarkCompiledListPages(uint32_t phys_addr, uint32_t dword_count) noexcept {
    if (!dword_count) return;
    const uint32_t base = phys_addr & 0x1FFFFFFFu;
    const uint32_t first_page = base >> 12;
    const uint32_t last_page = std::min<uint32_t>((base + dword_count * 4u - 1u) >> 12, 131071u);
    for (uint32_t p = first_page; p <= last_page; ++p) {
      compiled_list_pages_[p >> 6] |= (uint64_t(1) << (p & 63u));
    }
  }
  [[gnu::always_inline]] void NoteGpuMemoryWrite(uint32_t phys_addr, uint32_t bytes) noexcept {
    if (!bytes) return;
    const uint32_t base = phys_addr & 0x1FFFFFFFu;
    const uint32_t first_page = base >> 12;
    const uint32_t last_page = std::min<uint32_t>((base + bytes - 1u) >> 12, 131071u);
    if (last_page - first_page >= 255u) [[unlikely]] {
      for (uint32_t b = 0; b < 256u; ++b) ++mem_write_page_epochs_[b];
    } else {
      for (uint32_t p = first_page; p <= last_page; ++p) {
        ++mem_write_page_epochs_[p & 255u];
      }
    }
    for (uint32_t p = first_page; p <= last_page; ++p) {
      if (compiled_list_pages_[p >> 6] & (uint64_t(1) << (p & 63u))) [[unlikely]] {
        ++mem_write_epoch_;
        return;
      }
    }
  }

  // Cached decoder-side Shader* identity (W6-B3): PS uses 3-word probe + size + addr;
  // VS uses exact vfetch patch offsets (GetVertexShaderPatchOffsets) + 3-word probe + 1-in-64 audit.
  struct CachedShaderIdentity {
    static constexpr uint32_t kMaxVsPatchTriplets = 12;
    Shader* shader = nullptr;
    uint64_t key_addr = 0;
    uint32_t dword_count = 0;
    uint32_t first_word = 0;
    uint32_t q1_word = 0;
    uint32_t mid_word = 0;
    uint32_t q3_word = 0;
    uint32_t last_word = 0;
    uint8_t shader_type = 0;
    uint8_t patch_count = 0;
    uint8_t has_patch_probe = 0;
    uint8_t audit_counter = 0;
    uint16_t patch_offsets[kMaxVsPatchTriplets] = {};
    uint32_t patch_words[kMaxVsPatchTriplets * 3] = {};
  };
  static constexpr size_t kDecoderInlineShaderCacheSize = 32;
  std::array<CachedShaderIdentity, kDecoderInlineShaderCacheSize> decoder_inline_shader_cache_{};
  // 128-entry direct-mapped filter preventing one-shot dynamic Depth-1 IBs from polluting
  // D3dListCompiler::lists / fast_cache until a (ptr, count) key is seen at least twice.
  std::array<uint64_t, 128> depth1_list_seen_{};
  Shader* IdentifyShaderCached(CachedShaderIdentity& slot, xenos::ShaderType shader_type,
                               uint32_t guest_addr, uint64_t key_addr, const uint32_t* ucode,
                               uint32_t size_dwords);
  void ResetDecoderShaderCaches();

  // Cross-frame Depth-1 later-tile fast-skip tape: records the compact non-skippable ops
  // of a Depth-1 tiling IB during Tile 0 (or Tile 1) so Tile 1 & Tile 2 replay only kept
  // state/nested-IB ops without re-walking hundreds of thousands of skippable dwords.
  struct Depth1TapeOp {
    enum Kind : uint8_t {
      kType0 = 0,
      kBinMaskLo = 1,
      kBinMaskHi = 2,
      kBinMask = 3,
      kNestedIb = 4,
      kEventWrite = 5,
      kWaitRegMem = 6,
      kImLoad = 7,
      kType3At = 8,
      kImLoadImmediate = 9,
      kSliceMarker = 10,
    };
    Kind kind = kType0;
    uint8_t predicated = 0;
    uint8_t opcode = 0;
    uint32_t offset = 0;
    uint32_t raw_header = 0;
    void* cached_list = nullptr;
    uint32_t cached_list_epoch = 0;
    uint32_t nested_ptr = 0;
    uint32_t nested_count = 0;
    int32_t shader_id_idx = -1;
  };
  struct Depth1TapeCheck {
    uint32_t offset = 0;
    uint32_t raw = 0;
  };
  // Pre-replay guard verifying every active PA_SC_WINDOW_OFFSET (0x2080) write in the taped IB
  // keeps window_y != 0 on the replayed tile (ported from D3dListCompiler::Skip3Guard).
  struct Depth1WindowGuard {
    enum Kind : uint8_t {
      kBinMaskLo = 0,
      kBinMaskHi = 1,
      kBinMask = 2,
      kInlineWindow = 3,
      kIndirectWindow = 4,
    };
    Kind kind = kBinMaskLo;
    uint8_t predicated = 0;
    uint32_t offset = 0;
    uint32_t delta = 0;
  };
  struct Depth1TileTapeEntry {
    uint64_t key = 0;
    uint32_t swap_id = UINT32_MAX;
    uint32_t last_used_swap = UINT32_MAX;
    uint32_t mem_epoch = 0;
    uint32_t self_mem_writes = 0;
    Depth1PageBuckets page_buckets{};
    uint64_t page_bucket_epoch_sum = 0;
    uint64_t self_bucket_delta = 0;
    uint64_t content_hash = 0;
    bool has_content_hash = false;
    uint32_t skipped_draws = 0;
    uint32_t skipped_const_packets = 0;
    uint32_t last_vs_im_offset = UINT32_MAX;
    uint32_t last_vs_im_raw = 0;
    uint32_t last_ps_im_offset = UINT32_MAX;
    uint32_t last_ps_im_raw = 0;
    bool last_vs_im_inline = false;
    bool last_ps_im_inline = false;
    Shader* last_vs_im_shader = nullptr;
    Shader* last_ps_im_shader = nullptr;
    int32_t last_vs_shader_id_idx = -1;
    int32_t last_ps_shader_id_idx = -1;
    bool valid = false;
    bool aborted = false;
    bool requires_non_copy_entry = false;
    std::vector<Depth1TapeOp> ops;
    std::vector<Depth1TapeCheck> sample_checks;
    std::vector<Depth1WindowGuard> window_guards;
    std::vector<CachedShaderIdentity> shader_identities;
  };
  static constexpr size_t kDepth1TapeSets = 16;
  static constexpr size_t kDepth1TapeWays = 2;
  static constexpr size_t kMaxDepth1Tapes = kDepth1TapeSets * kDepth1TapeWays;
  [[gnu::always_inline]] static size_t Depth1TapeSetIndex(uint64_t key) noexcept {
    return size_t(((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ull) >> 60) & (kDepth1TapeSets - 1);
  }
  std::array<Depth1TileTapeEntry, kMaxDepth1Tapes> depth1_tapes_{};
  std::array<uint8_t, kDepth1TapeSets> depth1_tape_lru_way_{};
  std::vector<Depth1WindowGuard> rec_pending_bin_guards_;
  uint64_t depth1_tape_replays_ = 0;
  uint64_t depth1_tape_recorded_ = 0;
  uint64_t depth1_tape_aborted_ = 0;
  uint64_t depth1_tape_abort_bin_select_ = 0;
  uint64_t depth1_tape_abort_marker_ = 0;
  uint64_t depth1_tape_abort_window_ = 0;
  uint64_t depth1_tape_abort_cap_ = 0;
  uint64_t depth1_tape_abort_epoch_ = 0;
  uint64_t depth1_tape_abort_other_ = 0;
  uint64_t depth1_tape_fail_rb_copy_ = 0;
  uint64_t depth1_tape_fail_diff_ = 0;
  uint64_t depth1_tape_fail_window_ = 0;
  uint64_t depth1_tape_bucket_refreshed_ = 0;
  uint64_t depth1_tape_dwords_skipped_ = 0;
  bool ReplayDepth1TileTape(Depth1TileTapeEntry& entry, const uint32_t* ib_words,
                            uint32_t count, memory::RingBuffer& reader);
  // Fast inline PM4_WAIT_REG_MEM for unpredicated 5-word packets; returns false when polling/waiting is needed.
  bool ExecuteWaitRegMemInline(const uint32_t* payload);
  // Write watch on guest physical pages (d3d_shader_cache.cpp), shared by the
  // list compiler and the shader cache; made by the first user.
  std::unique_ptr<D3dPageWatch> d3d_page_watch_;
  D3dPageWatch& D3dPageWatchGet();
  // Shader-load cache (d3d_shader_cache.cpp): IM_LOADs reuse their hash and,
  // decoding inline, their shader while their microcode is unwritten
  // (gpu_d3d_shader_cache, read at each swap: 0 off, 1 verify, 2 on).
  struct D3dShaderCache;
  std::unique_ptr<D3dShaderCache> d3d_shader_cache_;
  uint32_t d3d_shader_cache_mode_ = 0;
  // An IM_LOAD through the shader cache: true if it set the active shader;
  // otherwise `hash` is the microcode's hash when the cache knows it (0 not).
  bool D3dShaderCacheLoad(xenos::ShaderType shader_type, uint32_t addr, uint32_t size_dwords,
                          const uint32_t* ucode, uint64_t& hash);
  void D3dShaderCacheSwap();
  // NA-2.4 owned draw programs (gpu_d3d_program, read at each swap: 0 off,
  // 1-4 the cvar's modes): the decoder brackets each run of a list the
  // game marked (system/d3d_program.h) with these calls, in order with the
  // list's draws, so the backend knows which draws a program covers. The key
  // is the buffer's (physical address << 32 | dwords).
  virtual bool SupportsDrawPrograms() const { return false; }
  virtual void DrawProgramBegin(uint64_t key) { (void)key; }
  virtual void DrawProgramEnd() {}
  uint32_t d3d_program_mode_ = 0;
  // The depth of the pilot buffer being decoded (0: none); lists it calls
  // are part of its program.
  uint32_t d3d_program_depth_ = 0;
  // Runs a nested buffer from its compiled form; false to decode it.
  bool D3dListExecute(uint32_t ptr, uint32_t count);
  // Verify: the buffer at this depth was modelled; it is decoded now and
  // compared at its draws, shader loads and end (~0u: none).
  uint32_t d3d_list_verify_depth_ = ~0u;
  void D3dListVerifyDraw();
  void D3dListVerifyLoad(uint32_t type, uint32_t address, uint32_t dwords);
  void D3dListVerifyEnd();
  void D3dListSwap();
  void D3dListResetPacked();
  void ApplySkip3DeferredShader(void* list_ptr, const uint32_t* words, bool is_ps, uint32_t op_idx);
  // Runs packets of [base, base + count words) from word `offset` on.
  void ExecutePacketsFrom(const uint32_t* base, uint32_t count, uint32_t offset);
  // PD-1.6: scratch registers whose writes do not write back (their
  // SCRATCH_UMSK bit is clear) are recorded once, with their latest value,
  // before anything that could observe them.
  uint32_t decode_pending_scratch_ = 0;
  void FlushPendingScratchWrites();
  static_assert(kDrawRecordWords == (sizeof(DrawRecord) + 3) / 4, "kDrawRecordWords mismatch");
  // The draw half of a draw packet (registers already written): the backend
  // draw and its failure reporting.
  void ExecuteDrawRecord(const DrawRecord& record);
  uint32_t record_batch_draws_ = 0;
  void StartRecordThread();
  void StopRecordThread();
  void RecordThreadMain();
  void ExecuteRecordBatch(RecordBatch& batch);
  void ExecuteRecordWordSlice(RecordBatch& batch, const uint32_t* words, size_t count,
                              int32_t tiling_override);
  void ExecuteRecordBatchTimed(RecordBatch& batch);
  bool record_split_ = false;
  int32_t draw_tiling_pass_ = -1;
  // gpu_prefetch_ib_bytes / 2, read at each indirect buffer: ExecutePacket's L2 prefetch distance (0: off).
  uint32_t prefetch_l2_ahead_ = 0;
  bool bin_mask_fast_ = false;  // gpu_type3_bin_mask_fast, read at each indirect buffer
  // gpu_record_elide_unchanged_registers and related hot flags, read when the split starts.
  bool elide_unchanged_registers_ = false;
  bool compare_runs_wide_ = true;
  bool merge_constant_runs_ = true;
  bool coalesce_scratch_ = true;
  bool wants_record_ref_fast_ = false;
  // Appends a register run to the record batch. The values are already in host
  // byte order in decode_register_file_ at start_index (the decoder swapped
  // them when comparing with the shadow), so no second swap is needed here.
  void RecordRegisterRun(uint32_t start_index, uint32_t num_registers);
  std::unique_ptr<RegisterFile> decode_register_file_;
  std::unordered_map<uint32_t, uint32_t> decode_extended_register_values_;
  // gpu_wait_sees_pending_fences: EVENT_WRITE_SHD words decoded but not yet stored by the recorder (address -> the
  // raw word it will store, and the write's number), so a WAIT_REG_MEM later in the stream sees them without
  // waiting for the recorder to drain.
  struct PendingFence {
    uint32_t address;
    uint32_t value;
    uint64_t number;
  };
  std::mutex pending_fences_mutex_;
  std::vector<PendingFence> pending_fences_;
  std::atomic<uint32_t> pending_fences_count_{0};
  uint64_t pending_fence_number_ = 0;
  // gpu_decode_time_callbacks, read when the record thread starts; and what the decoder did with it (for a report).
  bool decode_time_callbacks_ = false;
  uint32_t decode_time_max_lag_ = 0;
  // gpu_decode_time_break_linear: read at StartRecordThread (diagnostics only).
  bool gpu_decode_time_break_linear_ = false;
 public:
  uint64_t decode_time_writebacks_ = 0, decode_time_interrupts_ = 0;
  // The recorder's lag (published batches not yet recorded) seen at the write-backs, its largest since the report
  // took it, and how many times the guard made the decoder wait (monotonic).
  uint32_t decode_lag_max_ = 0;
  uint64_t decode_lag_waits_ = 0;
  // Wall time (ns, monotonic, read by the 10 s report) each thread spent waiting, to say which stage of the chain
  // (title -> decoder -> recorder) starves the next: the decoder with the ring empty (the title has not written yet), the
  // decoder held by the lag guard (the recorder is more than gpu_decode_time_max_lag batches behind), the recorder with
  // nothing queued (the decoder has not published).
  std::atomic<uint64_t> decoder_idle_ns_{0}, decoder_lag_wait_ns_{0}, recorder_idle_ns_{0};
  uint32_t decode_time_max_lag() const { return decode_time_max_lag_; }
  // DL-1.2 / DL-2.1, monotonic (the window's own stats reset every 600 swaps): draws the decoder issued from a
  // description, PM4 packets it skipped for them, and slice draws. Read by the 10 s report (fh1_dk_graphics.cpp).
  uint64_t d3d_draw_drawn_ = 0, d3d_draw_skipped_ = 0, d3d_draw_slice_drawn_ = 0;
 private:
  std::unique_ptr<RecordBatch> record_batch_;
  // The last float constant run recorded, while it is still the batch's last
  // record: a following run a short gap after it extends it instead.
  const RecordBatch* last_constant_run_batch_ = nullptr;
  size_t last_constant_run_offset_ = 0;
  size_t last_constant_run_end_ = 0;
  // Lock-free SPSC rings for RecordBatch handoff (GPU Commands <-> GPU Recorder) + return ring.
  static constexpr uint32_t kRecordRingSize = 256;
  static constexpr uint32_t kRecordRingMask = kRecordRingSize - 1;
  RecordBatch* record_ring_[kRecordRingSize] = {};
  alignas(64) std::atomic<uint32_t> record_ring_head_{0};
  alignas(64) std::atomic<uint32_t> record_ring_tail_{0};
  alignas(64) std::atomic<uint32_t> record_recorder_sleeping_{0};
  RecordBatch* record_return_ring_[kRecordRingSize] = {};
  alignas(64) std::atomic<uint32_t> record_return_head_{0};
  alignas(64) std::atomic<uint32_t> record_return_tail_{0};
  std::mutex record_mutex_;
  std::condition_variable record_ready_;
  std::condition_variable record_done_;
  alignas(64) uint64_t record_published_ = 0;
  alignas(64) std::atomic<uint64_t> record_completed_{0};
  alignas(64) std::atomic<uint32_t> record_sync_waiters_atomic_{0};
  alignas(64) std::atomic<bool> record_stop_atomic_{false};
  // Decoder-owned retired packed_words buffers kept alive until record_completed_ passes their sequence.
  std::deque<std::pair<uint64_t, std::vector<uint32_t>>> retired_packed_words_;
  system::object_ref<system::XHostThread> record_thread_;

  reg::DC_LUT_30_COLOR gamma_ramp_256_entry_table_[256] = {};
  reg::DC_LUT_PWL_DATA gamma_ramp_pwl_rgb_[128][3] = {};
  uint32_t gamma_ramp_rw_component_ = 0;
  // CS-0.1, decoder-owned: headers (including IB links), payloads and nested
  // packets in decode order; reset on each XE_SWAP.
#if defined(REXGLUE_ENABLE_CS_PROBES)
  uint64_t session_pm4_hash_ = UINT64_C(14695981039346656037);
  uint64_t session_pm4_words_ = 0;
  uint64_t session_pm4_frame_ = 0;
#endif
};

}  // namespace rex::graphics
