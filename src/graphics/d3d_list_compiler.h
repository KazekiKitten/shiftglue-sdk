#pragma once

// DL-2.1 list compiler state (see d3d_list_compiler.cpp). Private to
// command_processor.cpp and d3d_list_compiler.cpp.

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/graphics/command_processor.h>
#include <rex/graphics/register_file.h>

#include "d3d_shader_cache.h"

namespace rex::graphics {

struct CommandProcessor::D3dListCompiler {
  enum OpKind : uint32_t {
    kOpRegs,          // PacketWriteRegistersFromMem(first, words + payload, count)
    kOpRegsOne,       // count values into register first
    kOpShaderGuest,   // LoadGuestShader(first = type, payload = address, count = dwords)
    kOpShaderInline,  // LoadInlineShader(first = type, words + payload, count = dwords)
    kOpDraw,          // the draw packet at offset (predicate checked at the run)
    kOpPacket,        // ExecutePacket over the packet at offset
    kOpRegsMem,       // PacketWriteRegistersFromMem(first, physical payload, count)
    kOpBin,           // a bin mask or select packet (first = opcode)
    // Host plan only: WriteRegistersHost(first, plan_values + payload, count);
    // one register class, values in host order, redundant writes dropped.
    kOpHost,
  };
  // A type-3 packet with its predicate bit (type-0 headers use bit 0 for the
  // register index).
  static bool Predicated(uint32_t packet) { return (packet >> 30) == 3 && (packet & 1); }
  struct Op {
    uint32_t kind;
    uint32_t offset;   // the packet header's word offset
    uint32_t first;
    uint32_t count;
    uint32_t payload;  // word offset (or the shader address)
    uint32_t packet;   // the header
    uint32_t aux = UINT32_MAX;  // plan-only index into plan_draws or plan_inline_shaders
  };
  struct Check {
    uint32_t offset;
    uint32_t raw;  // the word as stored (big-endian)
  };
  // About 1,600 runs a frame over 1,000-1,600 lists: every line a run reads here is a miss, so what each run reads
  // comes first (7 lines), and PrefetchNext asks for the next list's while this one runs.
  struct alignas(64) List {
    // Pre-packed zero-copy RecordBatch stream for validated Tile-0 / untiled lists.
    // Non-float-constant state registers and unpredicated draws are packed into kWords chunks;
    // pure float constants (0x4000..0x47FF) emit kFloatConst chunks handled by
    // PacketWriteFloatConstantsHost, while other host-chunk registers (side-effect / extended)
    // emit kHostRegs chunks handled by PacketWriteRegistersHost. Both preserve
    // elide_unchanged_registers_ for GPU Recorder.
    struct alignas(64) PackedChunk {
      enum Kind : uint8_t {
        kWords = 0,
        kShaderInline = 1,
        kShaderGuest = 2,
        kFallbackOp = 3,
        kFloatConst = 4,
        kTileState = 5,  // plan_op_index: into packed_tile_states
        kPredDraw = 6,
        kPredRegs = 7,
        kRegsMem = 8,
        kRegsOne = 9,
        kWaitRegMem = 10,
        kHostRegs = 11,
      };
      // First line: all a kWords chunk (nearly every one) reads.
      Kind kind = kWords;
      uint8_t shader_type = 0;
      uint8_t shader_load_mask = 0;  // bit 0 = VS loaded inline in kWords, bit 1 = PS loaded inline in kWords
      bool has_predicated = false;
      uint8_t scratch_mask = 0;  // scratch registers in the end registers, left pending
      uint32_t word_offset = 0;
      uint32_t word_count = 0;
      uint32_t draw_count = 0;
      uint32_t end_reg_begin = 0;
      uint32_t end_reg_end = 0;
      // D2/D3: compact range into List::packed_dirty_words (exact 1-bit-per-reg masks over 0x2000..0x4FFF).
      uint32_t dirty_word_begin = 0;
      uint32_t dirty_word_end = 0;
      uint32_t guest_shader_begin = 0;
      uint32_t guest_shader_end = 0;
      uint32_t guest_addr = 0;
      uint32_t dword_count = 0;
      uint32_t plan_op_index = 0;
      Shader* shader_ptr = nullptr;
      // Second line.
      Shader* last_ps_shader = nullptr;  // for kWords with shader_load_mask bit 1 (shader_ptr holds last VS)
      uint32_t tiling_offset_begin = 0;
      uint32_t tiling_offset_end = 0;
      uint32_t plan_op_begin = 0;
      uint32_t plan_op_end = 0;
      // D4: cached guest shader validation for Chunk::kShaderGuest (IM_LOAD).
      // PS uses page-bucket epoch + 3-word probe; VS uses full HW-CRC32C to catch in-place CPU vfetch patches.
      uint64_t guest_shader_crc = 0;
      PageBucketRange guest_page_bucket_range{};
      uint64_t guest_bucket_epoch_sum = 0;
      uint32_t guest_first_word = 0;
      uint32_t guest_mid_word = 0;
      uint32_t guest_last_word = 0;
    };
    // D3D surrounds every object with the tiles' window offset and scissors, each predicated on
    // its tile (mask 3, three registers, mask C, three registers, ...). A run of bin masks and
    // such writes: what it leaves behind depends only on the bin select, so it is worked out once
    // per select, and a run that repeats the one before it is dropped (TileStateBuilder).
    struct TileState {
      static constexpr uint32_t kFirstReg = 0x2080;  // PA_SC_WINDOW_OFFSET, _SCISSOR_TL, _SCISSOR_BR
      static constexpr uint32_t kRegs = 3;
      struct Write {
        uint64_t bin_mask;
        uint32_t reg;  // from kFirstReg
        uint32_t value;
        bool operator==(const Write&) const = default;
      };
      struct Eval {
        uint64_t select = 0;
        uint8_t key = 0;      // 0: not worked out
        uint8_t written = 0;  // registers, from kFirstReg
        bool mixed = false;   // writes different values to one register
        bool window_y_zero = false;
        uint32_t values[kRegs] = {};
      };
      Eval evals[2];
      uint64_t bin_mask = 0;  // left behind
      bool known = false;     // false: a mask half comes from before the list; replay the ops
      uint32_t op_begin = 0;
      uint32_t op_end = 0;
      std::vector<Write> writes;
    };
    struct DirtyMaskWord {
      uint16_t word;
      uint64_t mask;
    };
    struct EndReg {
      uint32_t index;
      uint32_t value;
    };
    struct PackedGuestShader {
      static constexpr uint32_t kMaxVsPatchTriplets = 12;
      uint32_t guest_addr = 0;
      uint32_t dword_count = 0;
      uint8_t shader_type = 0;
      uint8_t patch_count = 0;
      uint8_t has_patch_probe = 0;
      uint8_t audit_counter = 0;
      Shader* shader_ptr = nullptr;
      uint32_t first_word = 0;
      uint32_t mid_word = 0;
      uint32_t last_word = 0;
      uint64_t ucode_hash = 0;
      PageBucketRange page_bucket_range{};
      uint64_t bucket_epoch_sum = 0;
      uint16_t patch_offsets[kMaxVsPatchTriplets] = {};
      uint32_t patch_words[kMaxVsPatchTriplets * 3] = {};
    };
    // Precomputed at CompileList time: compact list of only the non-skippable steps under
    // skip_mode >= 3 (kept register writes, bin mask updates, rare non-skippable
    // LOAD_ALU_CONSTANT, and PM4_WAIT_REG_MEM/PM4_EVENT_WRITE packets) plus final VS/PS loads.
    // Enables O(1) later-tile replay validated via `checks` + `skip3_guards` (zero full-buffer
    // CRC32C hash, zero skippable op loop), reading live guest values from `words`.
    struct Skip3Step {
      enum Kind : uint8_t {
        kRegLive = 0,
        kBinMask = 1,
        kRegsMem = 2,
        kPacket = 3,
        kEventWrite = 4,
        kWaitRegMem = 5,
      };
      Kind kind = kRegLive;
      uint8_t predicated = 0;
      uint8_t opcode = 0;
      uint32_t reg_or_first = 0;   // reg (kRegLive), bin opcode (kBinMask), first reg (kRegsMem)
      uint32_t word_or_addr = 0;   // word offset (kRegLive/kBinMask/kPacket/kEventWrite/kWaitRegMem) or physical addr
      uint32_t count_or_pkt = 0;   // count (kRegsMem) or raw packet header (kPacket/kWaitRegMem/predicated)
    };
    struct Skip3Guard {
      enum Kind : uint8_t {
        kWinYNonZero = 0,
        kRbNotCopy = 1,
        kMemWinYNonZero = 2,
        kMemRbNotCopy = 3,
        kBinMaskLo = 4,
        kBinMaskHi = 5,
        kBinMaskFull = 6,
      };
      Kind kind = kWinYNonZero;
      uint8_t predicated = 0;
      uint32_t offset_or_addr = 0;
    };
    // skip3_steps for contents that validated as unchanged: values in host order, writes that a
    // later one replaces dropped. Later tiles draw nothing, so only the values left behind count.
    struct Skip3Fast {
      static constexpr uint32_t kTileState = 0x10000;  // count: into skip3_tile_states
      static constexpr uint32_t kStep = 0x10001;       // count: into skip3_steps
      uint32_t reg;    // the first of a run
      uint32_t count;  // the next values in skip3_fast_values
    };
    // Line 0: every run.
    uint64_t key = 0;          // of `lists`
    List* next = nullptr;      // the list that ran after this one the last time; alive while next_epoch == table_epoch
    uint32_t next_epoch = 0;
    uint32_t last_swap = 0;
    uint32_t runs = 0;
    uint32_t backoff_until = 0;    // swap; decoded until then
    uint32_t draws = 0;
    uint32_t changes = 0;          // structure changes since the last sweep
    uint32_t dirty = 0;            // watched runs found written, this sweep
    bool compiled = false;
    bool uncompilable = false;
    bool depth1_rejected = false;
    bool skip3_pure_skippable = false;
    bool hash_clean = false;
    // CRC32C content-hash validation (gpu_d3d_list_watch = 2): memory-safe
    // full-buffer validation with zero page faults, compatible with gpu_record_thread.
    bool has_content_hash = false;
    bool last_clean_was_crc = false;
    bool has_phase_hashes = false;
    bool watched = false;
    bool plan_valid = false;
    bool plan_aux_built = false;
    bool packed_attempted = false;
    bool packed_valid = false;
    bool packed_writes_window_offset = false;
    // Line 1: validation.
    uint32_t last_clean_swap = UINT32_MAX;
    uint32_t watch_off_until = 0;   // swap; checked every run until then
    uint64_t last_clean_bucket_sum = 0;
    PageBucketRange page_bucket_range{};
    uint32_t stable_runs = 0;
    uint32_t mid_payload_word = 0;
    uint32_t last_clean_mem_epoch = 0;
    uint32_t plan_written = 0;  // registers the plan writes
    uint32_t plan_elided = 0;   // register writes it drops
    std::vector<Check> checks;
    // Lines 2 to 4: the packed replay (first tile and untiled passes).
    uint64_t content_hash = 0;
    int32_t packed_tiling_pass = 0;
    uint32_t packed_draws = 0;
    uint32_t packed_scratch_mask = 0;  // of all chunks
    std::vector<PackedChunk> packed_chunks;
    // Host plan (gpu_d3d_list_host_regs), valid while watched: the ops with
    // register runs precomputed in host order, split by register class, and
    // the writes that repeat a value the list itself wrote earlier dropped.
    std::vector<Op> plan;
    std::vector<DirtyMaskWord> packed_dirty_words;
    std::vector<EndReg> packed_end_regs;
    std::vector<uint32_t> packed_words;
    std::vector<uint32_t> plan_values;               // the plan's register values, in host order
    std::vector<PackedGuestShader> packed_guest_shaders;
    uint64_t skip3_shader_bucket_sum = 0;
    // Lines 5 and 6: the skip3 replay (later tiles).
    std::vector<Skip3Step> skip3_steps;
    std::vector<Skip3Guard> skip3_guards;
    std::vector<Skip3Fast> skip3_fast;
    std::vector<uint32_t> skip3_fast_values;
    std::vector<TileState> skip3_tile_states;
    uint64_t skip3_fast_hash = 0;  // the content_hash skip3_fast was made from
    uint32_t skip3_fast_scratch_mask = 0;
    bool skip3_fast_valid = false;
    uint32_t skip3_last_vs_op = UINT32_MAX;
    uint32_t skip3_last_ps_op = UINT32_MAX;
    uint32_t skip3_shader_swap = UINT32_MAX;
    std::vector<Op> ops;
    Shader* skip3_last_vs_shader = nullptr;
    Shader* skip3_last_ps_shader = nullptr;
    uint64_t skip3_shader_mem_epoch = 0;
    // The rest.
    std::vector<TileState> packed_tile_states;
    std::vector<uint32_t> packed_draw_word_offsets;  // word offset of DrawRecord start in packed_words
    std::vector<DrawRecord> plan_draws;
    std::vector<Shader*> plan_inline_shaders;
    uint64_t phase_hashes[8] = {};
    // Attempt 2, page watch: the list's pages and their generations when it
    // was last validated (compiled or checked). While they hold, no guest
    // write reached the list, so neither its structure nor its values moved.
    uint32_t page_first = 0;
    uint32_t page_count = 0;
    std::vector<uint32_t> page_gens;
  };

  // Collects the bin masks and predicated window register writes of a list into TileStates.
  class TileStateBuilder {
   public:
    using TileState = List::TileState;
    using Write = TileState::Write;
    static bool Window(uint32_t first, uint32_t count) {
      return first < TileState::kFirstReg + TileState::kRegs &&
             uint64_t(first) + count > TileState::kFirstReg;
    }
    bool open() const { return open_; }
    // SET_BIN_MASK (value: high word first), _LO or _HI.
    void Mask(uint32_t opcode, uint32_t value, uint32_t value2, uint32_t index) {
      Begin(index);
      if (opcode != xenos::PM4_SET_BIN_MASK_HI) {
        const uint32_t low = opcode == xenos::PM4_SET_BIN_MASK ? value2 : value;
        mask_ = (mask_ & 0xFFFFFFFF00000000ull) | low;
        known_ |= 1;
      }
      if (opcode != xenos::PM4_SET_BIN_MASK_LO) {
        mask_ = (mask_ & 0xFFFFFFFFull) | (uint64_t(value) << 32);
        known_ |= 2;
      }
    }
    void Predicated(uint32_t reg, uint32_t value, uint32_t index) {
      Begin(index);
      if (known_ != 3) resolved_ = false;
      // Of equal writes only the last matters: none of a later one's values survive it.
      const Write write{mask_, reg - TileState::kFirstReg, value};
      std::erase(cur_.writes, write);
      cur_.writes.push_back(write);
    }
    // Another packet: false if the run changes nothing after the ones before it.
    bool Close(TileState& out) {
      open_ = false;
      cur_.known = resolved_ && known_ == 3;
      cur_.bin_mask = mask_;
      const bool same_writes = cur_.writes.empty() || (last_valid_ && cur_.writes == last_writes_);
      if (cur_.known && same_writes && last_mask_known_ && last_mask_ == mask_) return false;
      if (!cur_.writes.empty()) {
        last_writes_ = cur_.writes;
        last_valid_ = cur_.known;
      }
      last_mask_ = mask_;
      last_mask_known_ = known_ == 3;
      out = std::move(cur_);
      return true;
    }
    // The window registers were written some other way.
    void Forget() { last_valid_ = false; }

   private:
    void Begin(uint32_t index) {
      if (!open_) {
        open_ = true;
        resolved_ = true;
        cur_ = TileState{};
        cur_.op_begin = index;
      }
      cur_.op_end = index + 1;
    }
    TileState cur_;
    std::vector<Write> last_writes_;
    uint64_t mask_ = 0, last_mask_ = 0;
    uint32_t known_ = 0;  // bit 0 the low word of mask_, bit 1 the high one
    bool open_ = false, resolved_ = true, last_valid_ = false, last_mask_known_ = false;
  };

  struct FastSet {
    uint64_t key0 = 0;
    List* list0 = nullptr;
    uint64_t key1 = 0;
    List* list1 = nullptr;
  };
  // Lists run in nearly the same order every frame. Links the previous run's list to `list` and prefetches what the
  // next runs will read: the fields and data of the list after this one, and the fields of the one after that.
  // `physical`: the host address of physical address 0.
  // Eviction bumps table_epoch, which drops every link before it can dangle.
  void PrefetchNext(List& list, bool later_tile, const uint32_t* physical) {
    if (last_run && last_run_epoch == table_epoch) {
      last_run->next = &list;
      last_run->next_epoch = table_epoch;
    }
    last_run = &list;
    last_run_epoch = table_epoch;
    if (!list.next || list.next_epoch != table_epoch) return;
    const List& n = *list.next;
    const uint32_t n_count = uint32_t(n.key);
    const uint32_t* const words = physical + ((uint32_t(n.key >> 32) & 0x1FFFFFFFu) >> 2);
    __builtin_prefetch(words);
    __builtin_prefetch(words + (n_count >> 1));  // mid_payload_word
    __builtin_prefetch(words + n_count - 1);     // about the last check
    if (const size_t n_ck = n.checks.size()) {
      __builtin_prefetch(n.checks.data());
      __builtin_prefetch(n.checks.data() + (n_ck >> 1));
      __builtin_prefetch(n.checks.data() + n_ck - 1);
    }
    if (later_tile) {
      if (n.skip3_fast_valid) {
        __builtin_prefetch(n.skip3_fast.data());
        __builtin_prefetch(n.skip3_fast_values.data());
        __builtin_prefetch(n.skip3_tile_states.data());
      } else {
        __builtin_prefetch(n.skip3_steps.data());
        __builtin_prefetch(n.skip3_guards.data());
      }
    } else {
      __builtin_prefetch(n.packed_chunks.data());
      __builtin_prefetch(n.packed_dirty_words.data());
      __builtin_prefetch(n.packed_dirty_words.data() + 4);
      __builtin_prefetch(n.packed_end_regs.data());
      __builtin_prefetch(n.packed_guest_shaders.data());
    }
    if (n.next && n.next_epoch == table_epoch) {
      const char* const nn = reinterpret_cast<const char*>(n.next);
      __builtin_prefetch(nn, 1);
      __builtin_prefetch(nn + 64, 1);
      if (later_tile) {
        __builtin_prefetch(nn + 320);
        __builtin_prefetch(nn + 384);
      } else {
        __builtin_prefetch(nn + 128);
        __builtin_prefetch(nn + 192);
        __builtin_prefetch(nn + 256);
      }
    }
  }
  List* last_run = nullptr;
  uint32_t last_run_epoch = 0;
  static constexpr uint32_t kFastSets = 2048;
  FastSet fast_cache[kFastSets] = {};
  uint32_t table_epoch = 1;
  void ClearFastCache() {
    for (auto& s : fast_cache) {
      s.key0 = 0;
      s.list0 = nullptr;
      s.key1 = 0;
      s.list1 = nullptr;
    }
  }
  static constexpr size_t kMaxLists = 2048;
  static void FreeListVectors(List& list) {
    std::vector<Op>().swap(list.ops);
    std::vector<Check>().swap(list.checks);
    std::vector<uint32_t>().swap(list.page_gens);
    std::vector<Op>().swap(list.plan);
    std::vector<uint32_t>().swap(list.plan_values);
    std::vector<DrawRecord>().swap(list.plan_draws);
    std::vector<Shader*>().swap(list.plan_inline_shaders);
    std::vector<List::PackedChunk>().swap(list.packed_chunks);
    std::vector<List::PackedGuestShader>().swap(list.packed_guest_shaders);
    std::vector<uint32_t>().swap(list.packed_draw_word_offsets);
    std::vector<List::EndReg>().swap(list.packed_end_regs);
    std::vector<List::DirtyMaskWord>().swap(list.packed_dirty_words);
    std::vector<List::Skip3Step>().swap(list.skip3_steps);
    std::vector<List::Skip3Guard>().swap(list.skip3_guards);
    std::vector<List::Skip3Fast>().swap(list.skip3_fast);
    std::vector<uint32_t>().swap(list.skip3_fast_values);
    std::vector<List::TileState>().swap(list.skip3_tile_states);
    std::vector<List::TileState>().swap(list.packed_tile_states);
    list.skip3_fast_valid = false;
    list.skip3_fast_hash = 0;
  }
  List* FindList(uint64_t key) {
    if (last_run && last_run_epoch == table_epoch && last_run->next &&
        last_run->next_epoch == table_epoch && last_run->next->key == key) [[likely]] {
      return last_run->next;
    }
    const uint32_t idx =
        uint32_t(((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ull) >> 53);
    FastSet& set = fast_cache[idx];
    if (set.list0 && set.key0 == key) {
      return set.list0;
    }
    if (set.list1 && set.key1 == key) {
      std::swap(set.key0, set.key1);
      std::swap(set.list0, set.list1);
      return set.list0;
    }
    auto it = lists.find(key);
    if (it == lists.end()) return nullptr;
    List& entry = it->second;
    set.key1 = set.key0;
    set.list1 = set.list0;
    set.key0 = key;
    set.list0 = &entry;
    return &entry;
  }
  List& FindOrCreateList(uint64_t key) {
    const uint32_t idx =
        uint32_t(((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9ull) >> 53);
    FastSet& set = fast_cache[idx];
    if (set.list0 && set.key0 == key) {
      return *set.list0;
    }
    if (set.list1 && set.key1 == key) {
      std::swap(set.key0, set.key1);
      std::swap(set.list0, set.list1);
      return *set.list0;
    }
    List& entry = lists[key];
    entry.key = key;
    set.key1 = set.key0;
    set.list1 = set.list0;
    set.key0 = key;
    set.list0 = &entry;
    return entry;
  }

  enum Fallback : uint32_t {
    kFirstRun,
    kChanged,
    kBackoff,
    kUncompilable,
    kTooLarge,
    kFallbackCount,
  };
  static constexpr const char* kFallbackName[] = {"first run", "structure changed",
                                                  "volatile backoff", "uncompilable",
                                                  "too large"};
  static constexpr uint32_t kMaxWords = 1u << 16;
  static constexpr uint32_t kSweepSwaps = 600;
  static constexpr uint32_t kVolatileChanges = 4;
  static constexpr uint32_t kBackoffSwaps = 600;
  // A watched list written this often in a sweep is checked instead.
  static constexpr uint32_t kVolatileDirty = 3;
  static constexpr uint32_t kWatchOffSwaps = 600;

  std::unordered_map<uint64_t, List> lists;
  uint32_t swaps = 0;
  uint32_t sweep_swaps = 0;

  struct Stats {
    uint64_t runs = 0;
    uint64_t replayed = 0;
    uint64_t compiles = 0;
    uint64_t fallback[kFallbackCount] = {};
    uint64_t fallback_draws[kFallbackCount] = {};
    uint64_t ops = 0;
    uint64_t generic_ops = 0;
    uint64_t draws = 0;
    uint64_t bailed = 0;
    uint64_t evicted = 0;
    // Validation (attempt 2).
    uint64_t clean = 0;         // runs validated by the page watch
    uint64_t checked = 0;       // runs validated by comparing every check word
    uint64_t check_words = 0;
    uint64_t dirty = 0;         // watched runs whose pages were written
    uint64_t watch_off = 0;     // lists put on checks for being written often
    uint64_t watch_misses = 0;  // verify: the watch said clean, the words differ
    // Host plan.
    uint64_t plan_runs = 0;
    uint64_t plan_builds = 0;
    uint64_t plan_registers = 0;  // written by the plan
    uint64_t plan_elided = 0;     // dropped by the plan
    uint64_t plan_fast_draws = 0;
    uint64_t plan_cached_inline_shaders = 0;
    // Pre-packed zero-copy RecordBatch replay.
    uint64_t packed_runs = 0;
    uint64_t packed_builds = 0;
    uint64_t packed_words_copied = 0;
    uint64_t packed_draws = 0;
    uint64_t packed_fallback_ops = 0;
    uint64_t packed_aborts[6] = {};  // 0:win/draw_reg, 1:shader_aux, 2:draw_aux, 3:bin_sel, 4:pkt, 5:other
    uint64_t skip3_fast_runs = 0;
    uint64_t skip3_guard_fallbacks = 0;
    uint64_t skip3_guard_hits[4] = {};  // 0:win_y_zero, 1:rb_copy, 2:mem_win_y_zero, 3:mem_rb_copy
    uint64_t skip3_aborts[6] = {};   // 0:reg_unsafe, 1:rb_copy, 2:steps_max, 3:bin_sel, 4:pkt, 5:other
    // DL-2.2: replayed draws by tiling pass (untiled, first tile, later
    // tiles), those culled by their bin predicate, and those the backend
    // dropped for the untile pass (fh1_untile_predicated_tiling).
    uint64_t tile_draws[3] = {};
    uint64_t tile_culled[3] = {};
    uint64_t tile_untile_skipped[3] = {};
    // Verify.
    uint64_t verified = 0;
    uint64_t verified_draws = 0;
    uint64_t verified_registers = 0;
    uint64_t opaque = 0;
    uint64_t mismatch_lists = 0;
    uint64_t register_mismatches = 0;
    uint64_t draw_count_mismatches = 0;
    uint64_t load_mismatches = 0;
  } stats;
  uint32_t logs = 0;
  uint32_t pack_abort_logs = 0;
  uint32_t skip3_abort_logs = 0;
  // Generic packets met (replay) or that ended the model (verify), by
  // 0x200 (type 1), 0x100 | opcode (predicated type 3) or opcode.
  uint64_t generic[0x201] = {};
  static uint32_t GenericKey(uint32_t packet) {
    if ((packet >> 30) == 1) return 0x200;
    return ((packet & 1) ? 0x100 : 0) | ((packet >> 8) & 0x7F);
  }

  // Plan building: the value the list itself last wrote to a register, while
  // known (stamp == plan_epoch).
  uint32_t plan_epoch = 0;
  std::unique_ptr<uint32_t[]> plan_stamp, plan_known;

  // Verify model.
  struct Load {
    uint32_t type, address, dwords;
  };
  struct Model {
    uint32_t epoch = 0;
    std::unique_ptr<uint32_t[]> values, stamp;
    std::vector<uint32_t> touched;
    // Checkpoints at each modelled draw: touched.size() and the values.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> draws;
    uint32_t modelled_draws = 0;  // draws before the model went opaque
    bool opaque = false;
    std::vector<Load> loads, seen_loads;
    uint32_t seen_draws = 0;
    uint32_t mismatches = 0;
    uint64_t key = 0;
  } model;

  void ModelWrite(uint32_t index, uint32_t value) {
    if (index >= RegisterFile::kRegisterCount) return;
    if (model.stamp[index] != model.epoch) {
      model.stamp[index] = model.epoch;
      model.touched.push_back(index);
    }
    model.values[index] = value;
  }
};

}  // namespace rex::graphics
