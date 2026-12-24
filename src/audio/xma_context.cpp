/**
******************************************************************************
* Xenia : Xbox 360 Emulator Research Project                                 *
******************************************************************************
* Copyright 2021 Ben Vanik. All rights reserved.                             *
* Released under the BSD license - see LICENSE in the root for more details. *
******************************************************************************
*
* @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
*/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include <rex/audio/xma/codec_pool.h>
#include <rex/audio/xma/context.h>
#include <rex/audio/xma/decoder.h>
#include <rex/audio/xma/helpers.h>
#include <rex/cvar.h>
#include <rex/dbg.h>
#include <rex/logging.h>
#include <rex/memory/ring_buffer.h>
#include <rex/perf/counter.h>
#include <rex/platform.h>
#include <rex/stream.h>

#if REX_ARCH_ARM64
#include <arm_neon.h>
#endif

extern "C" {
#if REX_COMPILER_MSVC
#pragma warning(push)
#pragma warning(disable : 4101 4244 5033)
#endif
#include "libavcodec/avcodec.h"
#include "libavutil/error.h"
#if REX_COMPILER_MSVC
#pragma warning(pop)
#endif
}  // extern "C"

REXCVAR_DEFINE_BOOL(
    xma_relaxed_padding_admission, false, "Audio",
    "Treat XMA output padding as best-effort headroom instead of a hard decode requirement");

REXCVAR_DEFINE_BOOL(xma_lazy_decoder_state, true, "Audio",
                    "Allocate a context's FFmpeg decoder state at its first decode instead of "
                    "for all 320 contexts at startup (NN-4.1); each state is about 460 KB, "
                    "zero-filled")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(xma_direct_decode, true, "Audio",
                    "Call the XMA frame decoder directly instead of through FFmpeg's "
                    "send-packet/receive-frame queue, which copies and queues each packet "
                    "(NN-4.1)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(xma_reuse_decoder_on_reset, true, "Audio",
                    "Flush the open FFmpeg xmaframes decoder instead of freeing and reopening "
                    "it when an XMA context resets")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_BOOL(xma_loop_count_guest_kept, true, "Audio",
                    "Port 613 (renut-ultimate): preserve concurrent guest loop_count updates during XMA decode")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_BOOL(banjo_xma_frame_cache, true, "Banjo/Audio",
                    "XMA: a frame met before right after the same previous frame (or as the first after the codec "
                    "opened), in the same format, takes the samples decoded then instead of FFmpeg's decode (exact: "
                    "a frame's samples depend on those alone)");
REXCVAR_DEFINE_BOOL(banjo_xma_frame_cache_verify, false, "Banjo/Debug",
                    "XMA frame cache: decode every frame anyway and compare the cached samples with FFmpeg's; the log "
                    "counts the answers and the differences every 10 s");
REXCVAR_DEFINE_BOOL(banjo_xma_codec_lazy_open, true, "Banjo/Audio",
                    "XMA, with the frame cache on: a new sound's codec is opened before its first decode, not at its "
                    "first frame (a sound the cache answers whole never opens one; exact: the codec is opened fresh "
                    "before it decodes anything of the sound)");
REXCVAR_DEFINE_BOOL(banjo_xma_frame_cache_chain_verify, false, "Banjo/Debug",
                    "Diagnostic (M-01): a second FFmpeg codec per context decodes every frame, the ones the frame cache "
                    "answered too, and every frame the context's own codec decodes after its one-frame catch-up, and "
                    "every frame the cache answers, is compared with it, byte for byte");
REXCVAR_DEFINE_BOOL(banjo_xma_frame_cache_hash_only, false, "Banjo/Audio",
                    "XMA frame cache: match nodes on the 64-bit key, format and sizes without comparing the packets' "
                    "bytes (near-exact #12; a key collision would answer another frame's samples)");
// 32: the open world's ambience plays as pairs of 25 to 49 s stereo loops (6 to 12 MB each). At 12 MB a frame left the
// cache after 8 to 15 s of a race, so those loops never found one of theirs.
REXCVAR_DEFINE_INT32(banjo_xma_frame_cache_mb, 32, "Banjo/Audio",
                     "XMA frame cache: memory for the decoded frames (about 2 KB each); full, the frames least "
                     "answered make room (a clock).")
    .range(1, 512);

// Credits for most of this code goes to:
// https://github.com/koolkdev/libertyv/blob/master/libav_wrapper/xma2dec.c

namespace rex::audio {

using stream::BitStream;

const uint32_t XmaContext::kBitsPerPacketHeader;
const uint32_t XmaContext::kOutputMaxSizeBytes;

bool XmaStallTracker::ShouldLogSummary(uint64_t total_count) {
  return total_count == 1 || total_count == 8 || total_count == 64 ||
         (total_count >= 256 && total_count % 256 == 0);
}

bool XmaNoSpaceObservation::Matches(const XmaNoSpaceObservation& other) const {
  return input_offset == other.input_offset && remaining_blocks == other.remaining_blocks &&
         required_blocks == other.required_blocks && current_buffer == other.current_buffer &&
         output_read_offset == other.output_read_offset &&
         output_write_offset == other.output_write_offset &&
         input_buffer_0_valid == other.input_buffer_0_valid &&
         input_buffer_1_valid == other.input_buffer_1_valid;
}

XmaNoSpaceObservationResult XmaStallTracker::ObserveNoSpace(
    const XmaNoSpaceObservation& observation) {
  if (has_no_space_observation_ && no_space_observation_.Matches(observation)) {
    ++no_space_observation_count_;
    return {
        .repeated = no_space_observation_count_ >= kNoSpaceConfirmationObservations,
        .log_recovery = false,
    };
  }

  const bool log_recovery = NoteProgress(observation.input_offset, observation.output_read_offset,
                                         observation.output_write_offset);
  no_space_observation_ = observation;
  no_space_observation_count_ = 1;
  has_no_space_observation_ = true;
  return {.repeated = false, .log_recovery = log_recovery};
}

bool XmaStallTracker::NoteNoSpaceStall() {
  ++metrics_.consecutive_no_space_stalls;
  ++metrics_.total_no_space_stalls;
  const bool should_log = ShouldLogSummary(metrics_.total_no_space_stalls);
  recovery_log_pending_ |= should_log;
  return should_log;
}

bool XmaStallTracker::NoteNoProgressStall() {
  ++metrics_.consecutive_no_progress_stalls;
  ++metrics_.total_no_progress_stalls;
  const bool should_log = ShouldLogSummary(metrics_.total_no_progress_stalls);
  recovery_log_pending_ |= should_log;
  return should_log;
}

bool XmaStallTracker::NoteProgress(uint32_t input_offset, uint8_t output_read_offset,
                                   uint8_t output_write_offset) {
  const bool recovered =
      metrics_.consecutive_no_space_stalls != 0 || metrics_.consecutive_no_progress_stalls != 0;
  if (recovered) {
    ++metrics_.total_recoveries;
  }
  const bool should_log_recovery = recovered && recovery_log_pending_;
  metrics_.consecutive_no_space_stalls = 0;
  metrics_.consecutive_no_progress_stalls = 0;
  no_space_observation_count_ = 0;
  has_no_space_observation_ = false;
  recovery_log_pending_ = false;
  metrics_.last_progress_input_offset = input_offset;
  metrics_.last_progress_output_read_offset = output_read_offset;
  metrics_.last_progress_output_write_offset = output_write_offset;
  return should_log_recovery;
}

void XmaStallTracker::Reset(uint32_t initial_input_offset) {
  metrics_ = {};
  no_space_observation_count_ = 0;
  has_no_space_observation_ = false;
  recovery_log_pending_ = false;
  metrics_.last_progress_input_offset = initial_input_offset;
}

XmaPacketHandle ResolvePacket(const XMA_CONTEXT_DATA& data, uint32_t starting_buffer_index,
                              uint32_t logical_packet_index, uint32_t current_buffer_packet_count) {
  XmaPacketHandle result;
  if (starting_buffer_index > 1 ||
      current_buffer_packet_count !=
          data.GetInputBufferPacketCount(static_cast<uint8_t>(starting_buffer_index))) {
    return result;
  }

  result.buffer_index = starting_buffer_index;
  result.packet_index = logical_packet_index;
  if (logical_packet_index >= current_buffer_packet_count) {
    result.buffer_index ^= 1;
    result.packet_index -= current_buffer_packet_count;
  }

  const auto buffer_index = static_cast<uint8_t>(result.buffer_index);
  if (!data.IsInputBufferValid(buffer_index)) {
    result.status = XmaPacketStatus::kBufferInvalid;
    return result;
  }
  const uint32_t address = data.GetInputBufferAddress(buffer_index);
  if (!address) {
    result.status = XmaPacketStatus::kNullAddress;
    return result;
  }
  if (result.packet_index >= data.GetInputBufferPacketCount(buffer_index)) {
    result.status = XmaPacketStatus::kPacketOutOfRange;
    return result;
  }
  // Guard physical memory bounds before AssemblePacketPayloads reads 2048 bytes.
  const uint64_t physical_end =
      uint64_t(address & 0x1FFFFFFFu) + uint64_t(result.packet_index + 1) * XmaContext::kBytesPerPacket;
  if (physical_end > 0x20000000ull) {
    result.status = XmaPacketStatus::kPacketOutOfRange;
    return result;
  }

  result.status = XmaPacketStatus::kValid;
  return result;
}

bool XmaContext::IsValidFrameSize(uint32_t frame_size) {
  // The size counts the 15-bit frame header, so anything shorter cannot be a
  // frame; sizes of 1..14 reached BitStream::Copy and crashed it (#827).
  return frame_size >= kBitsPerFrameHeader && frame_size != xma::kMaxFrameLength;
}

XmaContext::XmaContext() : work_completion_event_(rex::thread::Event::CreateAutoResetEvent(false)) {
  ResetStallMetrics();
}

XmaContext::~XmaContext() {
  if (av_frame_) {
    av_frame_free(&av_frame_);
  }
  if (av_context_) {
    avcodec_free_context(&av_context_);
  }
  if (chain_context_) {
    avcodec_free_context(&chain_context_);
  }
  if (chain_frame_) {
    av_frame_free(&chain_frame_);
  }
}

namespace {

struct FrameNode {
  uint64_t key = 0;
  uint64_t format = 0;
  uint32_t prev_size = 0;
  uint32_t packet_size = 0;
  uint32_t pcm_bytes = 0;
  uint32_t cost = 0;
  uint8_t referenced = 0;
  std::unique_ptr<uint8_t[]> data;
  const uint8_t* prev() const { return data.get(); }
  const uint8_t* packet() const { return data.get() + prev_size; }
  const uint8_t* pcm() const { return data.get() + prev_size + packet_size; }
};

struct FrameCache {
  std::mutex mutex;
  std::deque<FrameNode> nodes;
  std::vector<uint32_t> free_nodes;
  size_t hand = 0;
  struct KeySlot {
    uint64_t key = 0;
    uint32_t index_plus1 = 0;
  };
  std::vector<KeySlot> table = std::vector<KeySlot>(size_t(1) << 16);
  size_t table_used = 0;
  size_t bytes = 0;
  size_t live = 0;
  uint64_t answered = 0, decoded = 0, caught_up = 0, unkeyed = 0, verified = 0, differ = 0, evicted = 0;
  uint64_t fresh = 0;
  std::atomic<uint64_t> opens{0};
  uint64_t chain_verified = 0, chain_differ = 0;
  uint64_t collisions = 0;
};

FrameCache& Cache() {
  static FrameCache c;
  return c;
}

uint64_t FormatKey(int sample_rate, bool stereo) {
  return (uint64_t(uint32_t(sample_rate)) << 1) | uint64_t(stereo);
}

uint64_t PacketKey(uint64_t seed, const uint8_t* data, size_t size) {
#if defined(__ARM_FEATURE_CRC32)
  uint32_t a = uint32_t(seed) ^ uint32_t(size), b = uint32_t(seed >> 32);
  size_t i = 0;
  for (; i + 16 <= size; i += 16) {
    uint64_t v0, v1;
    std::memcpy(&v0, data + i, 8);
    std::memcpy(&v1, data + i + 8, 8);
    a = __builtin_aarch64_crc32cx(a, v0);
    b = __builtin_aarch64_crc32cx(b, v1);
  }
  for (; i < size; ++i) a = __builtin_aarch64_crc32cb(a, data[i]);
  return (uint64_t(b) << 32 | a) ^ seed * 0x9E3779B97F4A7C15ull;
#else
  uint64_t h = seed * 0x9E3779B97F4A7C15ull ^ size;
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    uint64_t v;
    std::memcpy(&v, data + i, 8);
    h = (h ^ v) * 0xFF51AFD7ED558CCDull;
    h ^= h >> 29;
  }
  for (; i < size; ++i) h = (h ^ data[i]) * 0x100000001B3ull;
  return h ^ (h >> 32);
#endif
}

uint64_t PairKey(uint64_t prev_hash, uint64_t hash) {
  return hash ^ (prev_hash * 0xC2B2AE3D27D4EB4Full + 0x165667B19E3779F9ull);
}

size_t SlotOf(const FrameCache& c, uint64_t key) {
  return size_t(key ^ (key >> 32)) & (c.table.size() - 1);
}

void InsertKey(FrameCache& c, uint64_t key, uint32_t index) {
  if ((c.table_used + 1) * 2 > c.table.size()) {
    std::vector<FrameCache::KeySlot> old(c.table.size() * 2);
    old.swap(c.table);
    for (const FrameCache::KeySlot& s : old) {
      if (!s.index_plus1) continue;
      size_t i = SlotOf(c, s.key);
      while (c.table[i].index_plus1) i = (i + 1) & (c.table.size() - 1);
      c.table[i] = s;
    }
  }
  size_t i = SlotOf(c, key);
  while (c.table[i].index_plus1) i = (i + 1) & (c.table.size() - 1);
  c.table[i].key = key;
  c.table[i].index_plus1 = index + 1;
  ++c.table_used;
}

void EraseKey(FrameCache& c, uint64_t key, uint32_t index) {
  const size_t mask = c.table.size() - 1;
  size_t i = SlotOf(c, key);
  for (;; i = (i + 1) & mask) {
    if (!c.table[i].index_plus1) return;
    if (c.table[i].index_plus1 == index + 1) break;
  }
  for (size_t j = i;;) {
    j = (j + 1) & mask;
    if (!c.table[j].index_plus1) break;
    const size_t home = SlotOf(c, c.table[j].key);
    const bool stays = i <= j ? (i < home && home <= j) : (i < home || home <= j);
    if (stays) continue;
    c.table[i] = c.table[j];
    i = j;
  }
  c.table[i] = FrameCache::KeySlot{};
  --c.table_used;
}

FrameNode* FindNode(FrameCache& c, uint64_t key, uint64_t format, const uint8_t* prev, uint32_t prev_size,
                    const uint8_t* data, uint32_t size, uint32_t pcm_bytes) {
  for (size_t i = SlotOf(c, key); c.table[i].index_plus1; i = (i + 1) & (c.table.size() - 1)) {
    if (c.table[i].key != key) continue;
    FrameNode& n = c.nodes[c.table[i].index_plus1 - 1];
    if (n.format != format || n.prev_size != prev_size || n.packet_size != size || n.pcm_bytes != pcm_bytes) continue;
    if (REXCVAR_GET(banjo_xma_frame_cache_hash_only)) return &n;
    if (std::memcmp(n.packet(), data, size) == 0 && std::memcmp(n.prev(), prev, prev_size) == 0) return &n;
    ++c.collisions;
  }
  return nullptr;
}

bool EvictOne(FrameCache& c) {
  if (!c.live) return false;
  for (;;) {
    if (c.hand >= c.nodes.size()) c.hand = 0;
    const uint32_t index = uint32_t(c.hand++);
    FrameNode& n = c.nodes[index];
    if (!n.cost) continue;
    if (n.referenced) {
      n.referenced = 0;
      continue;
    }
    EraseKey(c, n.key, index);
    c.bytes -= n.cost;
    n.cost = 0;
    n.data.reset();
    c.free_nodes.push_back(index);
    --c.live;
    ++c.evicted;
    return true;
  }
}

void AddNode(FrameCache& c, uint64_t key, uint64_t format, const uint8_t* prev, uint32_t prev_size,
             const uint8_t* data, uint32_t size, const uint8_t* pcm, uint32_t pcm_bytes) {
  const size_t need = size_t(prev_size) + size + pcm_bytes;
  const size_t cost = sizeof(FrameNode) + need;
  const size_t limit = size_t(REXCVAR_GET(banjo_xma_frame_cache_mb)) << 20;
  if (cost > limit) return;
  while (c.bytes + cost > limit && EvictOne(c)) {
  }
  uint32_t index;
  if (!c.free_nodes.empty()) {
    index = c.free_nodes.back();
    c.free_nodes.pop_back();
  } else {
    index = uint32_t(c.nodes.size());
    c.nodes.emplace_back();
  }
  FrameNode& n = c.nodes[index];
  n.key = key;
  n.format = format;
  n.prev_size = prev_size;
  n.packet_size = size;
  n.pcm_bytes = pcm_bytes;
  n.cost = uint32_t(cost);
  n.referenced = 0;
  n.data.reset(new uint8_t[need]);
  std::memcpy(n.data.get(), prev, prev_size);
  std::memcpy(n.data.get() + prev_size, data, size);
  std::memcpy(n.data.get() + prev_size + size, pcm, pcm_bytes);
  InsertKey(c, key, index);
  c.bytes += cost;
  ++c.live;
}

std::string XmaFrameCacheReport() {
  FrameCache& c = Cache();
  std::lock_guard<std::mutex> lock(c.mutex);
  if (!c.answered && !c.decoded) return {};
  std::string out = fmt::format(
      "XMA frame cache (banjo_xma_frame_cache): {} frames answered, {} decoded ({:.1f} % answered), {} decoded again "
      "to catch the codec up (one a run), {} decoded unkeyed (after an error); verify {} checked, {} differ; chain "
      "verify {} checked, {} differ; {} nodes, {:.1f} MB, {} evicted; {} new sounds, {} codecs opened; key collisions "
      "{} (cumulative{})",
      c.answered, c.decoded, 100.0 * double(c.answered) / double(c.answered + c.decoded), c.caught_up, c.unkeyed,
      c.verified, c.differ, c.chain_verified, c.chain_differ, c.live, double(c.bytes) / 1048576.0, c.evicted,
      c.fresh, c.opens.exchange(0, std::memory_order_relaxed), c.collisions,
      REXCVAR_GET(banjo_xma_frame_cache_hash_only) ? "; hash only: not compared" : "");
  c.answered = c.decoded = c.caught_up = c.unkeyed = c.verified = c.differ = c.chain_verified = c.chain_differ = 0;
  c.evicted = c.fresh = 0;
  return out;
}

}  // namespace

void XmaContext::CacheKeepPrev(const uint8_t* data, uint32_t size, uint64_t hash) {
  static_assert(sizeof(cache_prev_packet_) >= sizeof(xma_frame_) + AV_INPUT_BUFFER_PADDING_SIZE);
  if (size > sizeof(xma_frame_)) {
    cache_prev_ = CachePrev::kUnknown;
    return;
  }
  std::memcpy(cache_prev_packet_.data(), data, size);
  std::memset(cache_prev_packet_.data() + size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
  cache_prev_size_ = size;
  cache_prev_hash_ = hash;
  cache_prev_ = CachePrev::kKnown;
}

bool XmaContext::DecodeFrame(int prepared, int sample_rate, bool stereo) {
  static const bool on = REXCVAR_GET(banjo_xma_frame_cache);
  static const bool verify = REXCVAR_GET(banjo_xma_frame_cache_verify);
  static const bool chain_verify = on && REXCVAR_GET(banjo_xma_frame_cache_chain_verify);
  if (prepared == 1) {
    cache_prev_ = CachePrev::kFresh;
    cache_behind_ = false;
  }
  auto decode = [&]() {
    if (!OpenCodec()) {
      codec_open_failed_ = true;
      return false;
    }
    if (!DecodePacket(av_context_, av_packet_, av_frame_)) return false;
    ConvertFrame(reinterpret_cast<const uint8_t**>(&av_frame_->data), stereo, decoded_frame_.data());
    return true;
  };
  if (!on) return decode();

  bool chain_ok = false;
  if (chain_verify) {
    if (prepared == 1 || !chain_context_) {
      if (chain_context_) avcodec_free_context(&chain_context_);
      if (!chain_frame_) chain_frame_ = av_frame_alloc();
      chain_context_ = avcodec_alloc_context3(av_codec_);
      if (chain_context_) {
        chain_context_->sample_rate = codec_rate_;
        chain_context_->channels = codec_channels_;
        chain_context_->flags2 |= AV_CODEC_FLAG2_SKIP_MANUAL;
        if (avcodec_open2(chain_context_, av_codec_, NULL) < 0) avcodec_free_context(&chain_context_);
      }
    }
    if (chain_context_ && chain_frame_ && DecodePacket(chain_context_, av_packet_, chain_frame_)) {
      ConvertFrame(reinterpret_cast<const uint8_t**>(&chain_frame_->data), stereo, chain_raw_.data());
      chain_ok = true;
    }
  }

  if (static thread_local uint32_t frames = 0; (++frames & 63) == 0) {
    static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last >= std::chrono::seconds(10)) {
      last = now;
      if (const std::string r = XmaFrameCacheReport(); !r.empty()) REXAPU_INFO("{}", r);
    }
  }

  const uint32_t pcm_bytes = kBytesPerFrameChannel << uint32_t(stereo);
  const uint64_t format = FormatKey(sample_rate, stereo);
  uint8_t* const data = av_packet_->data;
  const int size = av_packet_->size;
  const bool keyed = size >= 0 && size <= int(sizeof(xma_frame_)) && cache_prev_ != CachePrev::kUnknown;
  const uint32_t prev_size = cache_prev_ == CachePrev::kKnown ? cache_prev_size_ : 0;
  const uint64_t hash = keyed ? PacketKey(format, data, size_t(size)) : 0;
  const uint64_t key = PairKey(prev_size ? cache_prev_hash_ : 0, hash);
  FrameCache& c = Cache();
  bool verify_hit = false;
  std::array<uint8_t, kBytesPerFrameChannel * 2> verify_pcm;
  if (keyed) {
    std::lock_guard<std::mutex> lock(c.mutex);
    if (FrameNode* hit = FindNode(c, key, format, cache_prev_packet_.data(), prev_size, data, uint32_t(size),
                                  pcm_bytes)) {
      if (verify) {
        std::memcpy(verify_pcm.data(), hit->pcm(), pcm_bytes);
        verify_hit = true;
      } else {
        std::memcpy(decoded_frame_.data(), hit->pcm(), pcm_bytes);
        hit->referenced = 1;
        ++c.answered;
        if (prepared == 1) ++c.fresh;
        if (chain_ok) {
          ++c.chain_verified;
          if (std::memcmp(decoded_frame_.data(), chain_raw_.data(), pcm_bytes) != 0) {
            ++c.chain_differ;
            static uint32_t logged = 0;
            if (logged++ < 16)
              REXAPU_ERROR("banjo_xma_frame_cache_chain_verify: context {}: a frame the cache answered differs from "
                           "the full chain's", id_);
          }
        }
        CacheKeepPrev(data, uint32_t(size), hash);
        cache_behind_ = true;
        return true;
      }
    }
  }

  bool caught_up = false;
  if (cache_behind_) {
    av_packet_->data = cache_prev_packet_.data();
    av_packet_->size = int(cache_prev_size_);
    const bool ok = OpenCodec() && DecodePacket(av_context_, av_packet_, av_frame_);
    av_packet_->data = data;
    av_packet_->size = size;
    cache_behind_ = false;
    caught_up = true;
    if (!ok) cache_prev_ = CachePrev::kUnknown;
  }

  const bool ok = decode();
  if (!ok) cache_prev_ = CachePrev::kUnknown;
  const bool add = ok && keyed && cache_prev_ != CachePrev::kUnknown && !verify_hit;
  {
    std::lock_guard<std::mutex> lock(c.mutex);
    if (caught_up) ++c.caught_up;
    if (prepared == 1) ++c.fresh;
    if (!ok) return false;
    ++c.decoded;
    if (!keyed) ++c.unkeyed;
    if (chain_ok) {
      ++c.chain_verified;
      if (std::memcmp(decoded_frame_.data(), chain_raw_.data(), pcm_bytes) != 0) {
        ++c.chain_differ;
        static uint32_t logged = 0;
        if (logged++ < 16)
          REXAPU_ERROR("banjo_xma_frame_cache_chain_verify: context {}: a frame after the one-frame catch-up differs "
                       "from the full chain's", id_);
      }
    }
    if (verify_hit) {
      ++c.verified;
      if (std::memcmp(decoded_frame_.data(), verify_pcm.data(), pcm_bytes) != 0) {
        ++c.differ;
        static uint32_t logged = 0;
        if (logged++ < 16)
          REXAPU_ERROR("banjo_xma_frame_cache_verify: context {}: a cached frame differs from FFmpeg's decode", id_);
      }
    }
    if (add) AddNode(c, key, format, cache_prev_packet_.data(), prev_size, data, uint32_t(size),
                     decoded_frame_.data(), pcm_bytes);
  }
  if (cache_prev_ != CachePrev::kUnknown && size >= 0) CacheKeepPrev(data, uint32_t(size), hash);
  return true;
}

int XmaContext::Setup(uint32_t id, memory::Memory* memory, uint32_t guest_ptr) {
  id_ = id;
  memory_ = memory;
  guest_ptr_ = guest_ptr;

  // Allocate ffmpeg stuff:
  av_packet_ = av_packet_alloc();
  assert_not_null(av_packet_);
  av_packet_->buf = av_buffer_alloc(128 * 1024);

  // find the XMA2 audio decoder
  av_codec_ = avcodec_find_decoder(AV_CODEC_ID_XMAFRAMES);
  if (!av_codec_) {
    REXAPU_ERROR("XmaContext {}: Codec not found", id);
    return 1;
  }

  // PrepareDecoder opens the decoder state at the first decode, so a context
  // the title never uses holds none.
  if (!REXCVAR_GET(xma_lazy_decoder_state)) {
    av_context_ = avcodec_alloc_context3(av_codec_);
    if (!av_context_) {
      REXAPU_ERROR("XmaContext {}: Couldn't allocate context", id);
      return 1;
    }

    // Initialize these to 0. They'll actually be set later.
    av_context_->channels = 0;
    av_context_->sample_rate = 0;
  }

  av_frame_ = av_frame_alloc();
  if (!av_frame_) {
    REXAPU_ERROR("XmaContext {}: Couldn't allocate frame", id);
    return 1;
  }

  // FYI: We're purposely not opening the codec here. That is done later.
  return 0;
}

bool XmaContext::Work() {
  if (!is_allocated() || !is_enabled()) {
    return false;
  }

  std::lock_guard<std::mutex> lock(lock_);
  // Re-check allocation under lock so a racing Release() cannot let Work() decode cleared state.
  if (!is_allocated()) {
    return false;
  }
  // The flag taken with one exchange (blur-nx batch 4, ported from renut_nx_ultimate_base 2026-11-18): a kick made without
  // the lock (audio_xma_kick_without_lock) before this synchronises with it, so the game's writes to the context are seen
  // below; a kick after it stays set for the next pass, which decodes again as it would have after waiting for this one.
  if (!is_enabled_.exchange(false, std::memory_order_seq_cst)) {
    return false;
  }

  auto context_ptr = memory()->TranslateVirtual(guest_ptr());
  XMA_CONTEXT_DATA data(context_ptr);
  const XMA_CONTEXT_DATA initial_data = data;

  if (!data.output_buffer_valid) {
    return true;
  }

  memory::RingBuffer output_rb = PrepareOutputRingBuffer(&data);

  // Consume-only context: no input, just drain remaining subframes.
  if (data.IsConsumeOnlyContext()) {
    if (current_frame_remaining_subframes_ == 0) {
      return true;
    }
    Consume(&output_rb, &data);
    data.output_buffer_write_offset = output_rb.write_offset() / kOutputBytesPerBlock;
    StoreContextMerged(data, initial_data, context_ptr);
    return true;
  }

  // Minimum free blocks needed before attempting a decode.
  // Use subframe_decode_count (clamped to 1) instead of full frame size.
  const uint32_t effective_sdc = std::max(static_cast<uint32_t>(1), data.subframe_decode_count);
  const bool relaxed_padding = REXCVAR_GET(xma_relaxed_padding_admission);
  const int32_t minimum_subframe_decode_count =
      static_cast<int32_t>(effective_sdc) + (relaxed_padding ? 0 : data.output_buffer_padding);

  if (minimum_subframe_decode_count > remaining_subframe_blocks_in_output_buffer_) {
    NoteNoSpaceStall(data, minimum_subframe_decode_count);
    StoreContextMerged(data, initial_data, context_ptr);
    return true;
  }

  while (remaining_subframe_blocks_in_output_buffer_ >= minimum_subframe_decode_count) {
    const uint32_t previous_input_offset = data.input_buffer_read_offset;
    const uint8_t previous_output_write_offset =
        static_cast<uint8_t>(output_rb.write_offset() / kOutputBytesPerBlock);
    const uint8_t previous_current_buffer = data.current_buffer;
    const bool previous_buffer_0_valid = data.input_buffer_0_valid != 0;
    const bool previous_buffer_1_valid = data.input_buffer_1_valid != 0;
    const uint8_t previous_remaining_subframes = current_frame_remaining_subframes_;

    Decode(&data);
    Consume(&output_rb, &data);

    const uint8_t current_output_write_offset =
        static_cast<uint8_t>(output_rb.write_offset() / kOutputBytesPerBlock);
    const bool made_progress = data.input_buffer_read_offset != previous_input_offset ||
                               current_output_write_offset != previous_output_write_offset ||
                               current_frame_remaining_subframes_ != previous_remaining_subframes ||
                               data.current_buffer != previous_current_buffer ||
                               (data.input_buffer_0_valid != 0) != previous_buffer_0_valid ||
                               (data.input_buffer_1_valid != 0) != previous_buffer_1_valid;
    if (made_progress) {
      NoteProgress(data, output_rb, previous_input_offset);
    } else {
      NoteNoProgressStall(data);
      break;
    }

    // Don't abandon a partially consumed frame. Consume() hands over at most
    // subframe_decode_count blocks per pass, so the pass that exhausts the
    // input typically leaves the rest of the frame undelivered. is_enabled_ is
    // already clear and only XMAEnableContext sets it again, so a title polling
    // for the remainder never kicks: keep draining until the frame is out
    // (xenia-canary 6bef1fbed1).
    if ((!data.IsAnyInputBufferValid() || data.error_status == 4) &&
        current_frame_remaining_subframes_ == 0) {
      break;
    }
  }

  data.output_buffer_write_offset = output_rb.write_offset() / kOutputBytesPerBlock;

  if (output_rb.empty()) {
    data.output_buffer_valid = 0;
  }

  StoreContextMerged(data, initial_data, context_ptr);
  return true;
}

// audio_xma_kick_without_lock (port 120 of renut_nx_ultimate_base, blur-nx: +5.9 % FPS in a CPU-bound game): Work holds the
// context's lock for a whole decode, so a kick (XMAEnableContext, from the game's audio server) for a context being decoded
// waited for the decode, and the decoder's unlock then had a waiter (a kernel call each time). Disable, Clear and Release
// keep the lock. Off by default (the base ships it off too: measured with one NRO both ways).
REXCVAR_DEFINE_BOOL(audio_xma_kick_without_lock, false, "Audio",
                    "XMA: a kick (XMAEnableContext) sets the context's flag without its lock, so the game's audio thread "
                    "does not wait for a decode in progress (blur-nx batch 4). Read at the first kick");

void XmaContext::Enable() {
  static const bool without_lock = REXCVAR_GET(audio_xma_kick_without_lock);
  if (without_lock) {
    set_is_enabled(true);
    return;
  }
  std::lock_guard<std::mutex> lock(lock_);
  set_is_enabled(true);
}

bool XmaContext::Block(bool poll) {
  if (!lock_.try_lock()) {
    if (poll) {
      return false;
    }
    lock_.lock();
  }
  lock_.unlock();
  return true;
}

void XmaContext::Clear() {
  std::lock_guard<std::mutex> lock(lock_);
  REXAPU_NOISY_DEBUG("XmaContext: reset context {}", id());

  auto context_ptr = memory()->TranslateVirtual(guest_ptr());
  XMA_CONTEXT_DATA data(context_ptr);
  ClearLocked(&data);
  data.Store(context_ptr);
}

void XmaContext::ClearLocked(XMA_CONTEXT_DATA* data) {
  data->input_buffer_0_valid = 0;
  data->input_buffer_1_valid = 0;
  data->output_buffer_valid = 0;

  data->input_buffer_read_offset = kBitsPerPacketHeader;
  data->output_buffer_read_offset = 0;
  data->output_buffer_write_offset = 0;

  ResetDecoderState();
}

void XmaContext::ResetDecoderState() {
  // A freed or re-initialized context is a new logical stream, so the previous
  // wave's MDCT overlap-add tail must not survive into frame 0 of the next one.
  codec_rate_ = 0;
  codec_channels_ = 0;
  codec_stale_ = false;
  codec_open_failed_ = false;
  cache_prev_ = CachePrev::kUnknown;
  cache_behind_ = false;
  static const bool lazy = REXCVAR_GET(banjo_xma_frame_cache) && REXCVAR_GET(banjo_xma_codec_lazy_open);
  if (!lazy && av_context_) {
    if (REXCVAR_GET(xma_reuse_decoder_on_reset) && avcodec_is_open(av_context_)) {
      avcodec_flush_buffers(av_context_);
    } else {
      av_context_->sample_rate = 0;
      av_context_->channels = 0;
    }
  }
  // M-03: no redundant zero-fill of raw_frame_/decoded_frame_/carry_frame_;
  // DecodeFrame overwrites decoded_frame_ completely and carry_valid_/current_frame_remaining_subframes_
  // guard reads from carry_frame_/raw_frame_.
  carry_valid_ = false;
  pending_output_limit_ = 0;
  pending_start_skip_ = 0;
  current_frame_remaining_subframes_ = 0;
  loop_frame_output_limit_ = 0;
  loop_start_skip_pending_ = false;
  packet_warning_mask_ = 0;
  payload_warning_mask_ = 0;
  ResetStallMetrics();
}

void XmaContext::Disable() {
  std::lock_guard<std::mutex> lock(lock_);
  set_is_enabled(false);
  ResetStallMetrics();
}

void XmaContext::Release() {
  std::lock_guard<std::mutex> lock(lock_);
  assert_true(is_allocated());

  set_is_enabled(false);
  set_is_allocated(false);
  ResetDecoderState();
  auto context_ptr = memory()->TranslateVirtual(guest_ptr());
  std::memset(context_ptr, 0, sizeof(XMA_CONTEXT_DATA));
}

void XmaContext::NoteNoSpaceStall(const XMA_CONTEXT_DATA& data,
                                  int32_t minimum_subframe_decode_count) {
  const auto previous = stall_tracker_.metrics();
  const XmaNoSpaceObservation observation = {
      .input_offset = data.input_buffer_read_offset,
      .remaining_blocks = remaining_subframe_blocks_in_output_buffer_,
      .required_blocks = minimum_subframe_decode_count,
      // Bit-fields of 1 and 5 bits: Apple clang predates CWG2627 and calls
      // the implicit conversion narrowing.
      .current_buffer = static_cast<uint8_t>(data.current_buffer),
      .output_read_offset = static_cast<uint8_t>(data.output_buffer_read_offset),
      .output_write_offset = static_cast<uint8_t>(data.output_buffer_write_offset),
      .input_buffer_0_valid = data.input_buffer_0_valid != 0,
      .input_buffer_1_valid = data.input_buffer_1_valid != 0,
  };
  const auto observation_result = stall_tracker_.ObserveNoSpace(observation);
  if (observation_result.log_recovery) {
    PROFILE_XMA_STALL_RECOVERY();
    REXAPU_WARN(
        "XmaContext {}: recovered after stalls (no-space {}, no-progress "
        "{}): buffer {}, input {}, output {}/{}",
        id(), previous.consecutive_no_space_stalls, previous.consecutive_no_progress_stalls,
        data.current_buffer, data.input_buffer_read_offset, data.output_buffer_read_offset,
        data.output_buffer_write_offset);
  }
  if (!observation_result.repeated) {
    return;
  }

  PROFILE_XMA_NO_SPACE_STALL();
  if (!stall_tracker_.NoteNoSpaceStall()) {
    return;
  }
  const auto& metrics = stall_tracker_.metrics();
  REXAPU_WARN(
      "XmaContext {}: output-space stall x{} (total {}): need {} blocks, "
      "have {}, buffer {}, input {}, output {}/{}, sdc {}, padding {}, "
      "relaxed {}, last progress input {} output {}/{}",
      id(), metrics.consecutive_no_space_stalls, metrics.total_no_space_stalls,
      minimum_subframe_decode_count, remaining_subframe_blocks_in_output_buffer_,
      data.current_buffer, data.input_buffer_read_offset, data.output_buffer_read_offset,
      data.output_buffer_write_offset, data.subframe_decode_count, data.output_buffer_padding,
      REXCVAR_GET(xma_relaxed_padding_admission) ? 1 : 0, metrics.last_progress_input_offset,
      metrics.last_progress_output_read_offset, metrics.last_progress_output_write_offset);
}

void XmaContext::NoteNoProgressStall(const XMA_CONTEXT_DATA& data) {
  PROFILE_XMA_NO_PROGRESS_STALL();
  if (!stall_tracker_.NoteNoProgressStall()) {
    return;
  }
  const auto& metrics = stall_tracker_.metrics();
  REXAPU_WARN(
      "XmaContext {}: no-progress stall x{} (total {}): buffer {}, input {}, "
      "output {}/{}, error {}, last progress input {} output {}/{}",
      id(), metrics.consecutive_no_progress_stalls, metrics.total_no_progress_stalls,
      data.current_buffer, data.input_buffer_read_offset, data.output_buffer_read_offset,
      data.output_buffer_write_offset, data.error_status, metrics.last_progress_input_offset,
      metrics.last_progress_output_read_offset, metrics.last_progress_output_write_offset);
}

void XmaContext::NoteProgress(const XMA_CONTEXT_DATA& data, const memory::RingBuffer& output_rb,
                              uint32_t previous_input_offset) {
  const auto previous = stall_tracker_.metrics();
  const uint8_t output_write_offset =
      static_cast<uint8_t>(output_rb.write_offset() / kOutputBytesPerBlock);
  if (!stall_tracker_.NoteProgress(data.input_buffer_read_offset, data.output_buffer_read_offset,
                                   output_write_offset)) {
    return;
  }
  PROFILE_XMA_STALL_RECOVERY();
  REXAPU_WARN(
      "XmaContext {}: recovered after stalls (no-space {}, no-progress {}): "
      "buffer {}, input {} -> {}, output {}/{}",
      id(), previous.consecutive_no_space_stalls, previous.consecutive_no_progress_stalls,
      data.current_buffer, previous_input_offset, data.input_buffer_read_offset,
      data.output_buffer_read_offset, output_write_offset);
}

void XmaContext::ResetStallMetrics() {
  stall_tracker_.Reset(kBitsPerPacketHeader);
}

uint8_t XmaContext::GetOutputPaddingHeadroom(uint8_t requested_padding,
                                             int32_t remaining_after_write) {
  if (!REXCVAR_GET(xma_relaxed_padding_admission)) {
    return requested_padding;
  }
  if (remaining_after_write <= 0) {
    return 0;
  }
  return static_cast<uint8_t>(std::min<int32_t>(requested_padding, remaining_after_write));
}

void XmaContext::SwapInputBuffer(XMA_CONTEXT_DATA* data) {
  if (data->current_buffer == 0) {
    data->input_buffer_0_valid = 0;
  } else {
    data->input_buffer_1_valid = 0;
  }
  data->current_buffer ^= 1;
  data->input_buffer_read_offset = kBitsPerPacketHeader;
}

void XmaContext::UpdateLoopStatus(XMA_CONTEXT_DATA* data) {
  if (data->loop_count == 0) {
    return;
  }

  const uint32_t loop_start = std::max(kBitsPerPacketHeader, data->loop_start);
  const uint32_t loop_end = std::max(kBitsPerPacketHeader, data->loop_end);

  if (data->input_buffer_read_offset != loop_end) {
    return;
  }

  data->input_buffer_read_offset = loop_start;
  loop_start_skip_pending_ = true;

  if (data->loop_count < 255) {
    data->loop_count--;
  }
}

int XmaContext::GetSampleRate(int id) {
  return kIdToSampleRate[std::min(id, 3)];
}

int16_t XmaContext::GetPacketNumber(size_t size, size_t bit_offset) {
  if (bit_offset < kBitsPerPacketHeader) {
    assert_always();
    return -1;
  }
  if (bit_offset >= (size << 3)) {
    assert_always();
    return -1;
  }
  size_t byte_offset = bit_offset >> 3;
  size_t packet_number = byte_offset / kBytesPerPacket;
  return static_cast<int16_t>(packet_number);
}

uint32_t XmaContext::GetCurrentInputBufferSize(XMA_CONTEXT_DATA* data) {
  return data->GetCurrentInputBufferPacketCount() * kBytesPerPacket;
}

const uint8_t* XmaContext::GetPacket(XMA_CONTEXT_DATA* data, const XmaPacketHandle& packet_handle) {
  if (!packet_handle.valid()) {
    return nullptr;
  }
  const uint32_t buffer_address =
      data->GetInputBufferAddress(static_cast<uint8_t>(packet_handle.buffer_index));
  return memory()->TranslatePhysical(buffer_address) + packet_handle.packet_index * kBytesPerPacket;
}

void XmaContext::WarnPacketResolution(const XmaPacketHandle& packet_handle,
                                      uint32_t logical_packet_index) {
  if (packet_handle.status == XmaPacketStatus::kValid ||
      packet_handle.status == XmaPacketStatus::kBufferInvalid ||
      packet_handle.status == XmaPacketStatus::kBuffersExhausted) {
    return;
  }
  const uint32_t warning_bit = 1u << static_cast<uint32_t>(packet_handle.status);
  if (packet_warning_mask_ & warning_bit) {
    return;
  }
  packet_warning_mask_ |= warning_bit;
  static std::atomic<uint32_t> s_total_packet_warnings{0};
  const uint32_t seen = s_total_packet_warnings.fetch_add(1, std::memory_order_relaxed);
  if (seen < 8) {
    REXAPU_WARN("XmaContext {}: cannot resolve logical packet {} (buffer {}, packet {}, status {})",
                id(), logical_packet_index, packet_handle.buffer_index, packet_handle.packet_index,
                static_cast<uint32_t>(packet_handle.status));
  } else {
    REXAPU_TRACE("XmaContext {}: cannot resolve logical packet {} (buffer {}, packet {}, status {})",
                 id(), logical_packet_index, packet_handle.buffer_index, packet_handle.packet_index,
                 static_cast<uint32_t>(packet_handle.status));
  }
}

AssembledXmaPayload XmaContext::AssemblePacketPayloads(
    XMA_CONTEXT_DATA* data, uint32_t first_logical_packet, uint32_t current_input_packet_count,
    uint32_t frame_offset_in_packet, uint32_t bits_required, std::span<uint8_t> destination) {
  std::fill(destination.begin(), destination.end(), 0);

  AssembledXmaPayload result;
  if (frame_offset_in_packet < kBitsPerPacketHeader || frame_offset_in_packet >= kBitsPerPacket) {
    result.status = XmaPayloadStatus::kInvalidFrameOffset;
    return result;
  }
  if (bits_required == 0) {
    result.status = XmaPayloadStatus::kZeroLength;
    return result;
  }

  const uint64_t first_payload_bit =
      static_cast<uint64_t>(frame_offset_in_packet - kBitsPerPacketHeader);
  const uint64_t payload_bits_needed = first_payload_bit + bits_required;
  const uint64_t packet_count = (payload_bits_needed + kBitsPerPacketData - 1) / kBitsPerPacketData;
  const size_t destination_packet_capacity = destination.size() / kBytesPerPacketData;
  if (packet_count == 0 || packet_count > destination_packet_capacity ||
      packet_count > kMaxAssembledPackets) {
    result.status = XmaPayloadStatus::kCapacityExceeded;
    result.packet_count = static_cast<uint32_t>(packet_count);
    return result;
  }

  result.packet_count = static_cast<uint32_t>(packet_count);
  for (uint32_t i = 0; i < result.packet_count; ++i) {
    const uint32_t logical_packet = first_logical_packet + i;
    const XmaPacketHandle packet =
        ResolvePacket(*data, data->current_buffer, logical_packet, current_input_packet_count);
    if (!packet.valid()) {
      std::fill(destination.begin(), destination.end(), 0);
      result.status = XmaPayloadStatus::kPacketUnavailable;
      result.failed_packet = packet;
      WarnPacketResolution(packet, logical_packet);
      return result;
    }

    const uint8_t* packet_data = GetPacket(data, packet);
    if (!packet_data) {
      std::fill(destination.begin(), destination.end(), 0);
      result.status = XmaPayloadStatus::kPacketUnavailable;
      result.failed_packet = packet;
      return result;
    }
    std::memcpy(destination.data() + i * kBytesPerPacketData, packet_data + kBytesPerPacketHeader,
                kBytesPerPacketData);
  }

  result.valid_bits = result.packet_count * kBitsPerPacketData;
  result.status = XmaPayloadStatus::kValid;
  return result;
}

void XmaContext::WarnPayloadAssembly(const AssembledXmaPayload& payload,
                                     uint32_t first_logical_packet, uint32_t frame_offset_in_packet,
                                     uint32_t bits_required) {
  if (payload.valid()) {
    return;
  }
  const uint32_t warning_bit = 1u << static_cast<uint32_t>(payload.status);
  if (payload_warning_mask_ & warning_bit) {
    return;
  }
  payload_warning_mask_ |= warning_bit;
  REXAPU_WARN(
      "XmaContext {}: cannot assemble payload at packet {}, offset {}, bits {} "
      "(packets {}, status {})",
      id(), first_logical_packet, frame_offset_in_packet, bits_required, payload.packet_count,
      static_cast<uint32_t>(payload.status));
}

const uint8_t* XmaContext::GetNextPacket(XMA_CONTEXT_DATA* data, uint32_t next_packet_index,
                                         uint32_t current_input_packet_count,
                                         XmaPacketHandle* packet_handle) {
  XmaPacketHandle resolved =
      ResolvePacket(*data, data->current_buffer, next_packet_index, current_input_packet_count);
  if (packet_handle) {
    *packet_handle = resolved;
  }
  WarnPacketResolution(resolved, next_packet_index);
  return GetPacket(data, resolved);
}

uint32_t XmaContext::GetNextPacketReadOffset(uint8_t* buffer, uint32_t next_packet_index,
                                             uint32_t current_input_packet_count,
                                             uint32_t* resolved_packet_index, bool* packet_found) {
  *packet_found = false;
  while (next_packet_index < current_input_packet_count) {
    uint8_t* next_packet = buffer + (next_packet_index * kBytesPerPacket);
    const uint32_t packet_frame_offset = xma::GetPacketFrameOffset(next_packet);

    if (packet_frame_offset <= kMaxFrameSizeinBits) {
      if (resolved_packet_index) {
        *resolved_packet_index = next_packet_index;
      }
      *packet_found = true;
      return (next_packet_index * kBitsPerPacket) + packet_frame_offset;
    }
    next_packet_index++;
  }

  return kBitsPerPacketHeader;
}

uint32_t XmaContext::GetNextPacketReadOffset(XMA_CONTEXT_DATA* data, uint32_t next_packet_index,
                                             uint32_t current_input_packet_count,
                                             XmaPacketHandle* packet_handle) {
  XmaPacketHandle resolved =
      ResolvePacket(*data, data->current_buffer, next_packet_index, current_input_packet_count);
  if (!resolved.valid()) {
    if (resolved.status == XmaPacketStatus::kPacketOutOfRange &&
        next_packet_index >= current_input_packet_count && resolved.packet_index == 0 &&
        data->GetInputBufferPacketCount(static_cast<uint8_t>(resolved.buffer_index)) == 0) {
      resolved.status = XmaPacketStatus::kBuffersExhausted;
    } else {
      WarnPacketResolution(resolved, next_packet_index);
    }
    *packet_handle = resolved;
    return kBitsPerPacketHeader;
  }

  uint32_t resolved_packet_index = resolved.packet_index;
  bool packet_found = false;
  uint8_t* buffer = memory()->TranslatePhysical(
      data->GetInputBufferAddress(static_cast<uint8_t>(resolved.buffer_index)));
  uint32_t read_offset = GetNextPacketReadOffset(
      buffer, resolved.packet_index,
      data->GetInputBufferPacketCount(static_cast<uint8_t>(resolved.buffer_index)),
      &resolved_packet_index, &packet_found);
  if (packet_found) {
    resolved.packet_index = resolved_packet_index;
    *packet_handle = resolved;
    return read_offset;
  }

  // A scan that started in the active buffer may continue in the alternate
  // buffer. Resolve it explicitly so the returned offset and buffer identity
  // always describe the same packet.
  if (resolved.buffer_index == data->current_buffer) {
    resolved = ResolvePacket(*data, data->current_buffer, current_input_packet_count,
                             current_input_packet_count);
    if (!resolved.valid()) {
      if (resolved.status == XmaPacketStatus::kPacketOutOfRange &&
          data->GetInputBufferPacketCount(static_cast<uint8_t>(resolved.buffer_index)) == 0) {
        resolved.status = XmaPacketStatus::kBuffersExhausted;
      } else {
        WarnPacketResolution(resolved, current_input_packet_count);
      }
      *packet_handle = resolved;
      return kBitsPerPacketHeader;
    }
    buffer = memory()->TranslatePhysical(
        data->GetInputBufferAddress(static_cast<uint8_t>(resolved.buffer_index)));
    resolved_packet_index = resolved.packet_index;
    read_offset = GetNextPacketReadOffset(
        buffer, resolved.packet_index,
        data->GetInputBufferPacketCount(static_cast<uint8_t>(resolved.buffer_index)),
        &resolved_packet_index, &packet_found);
    resolved.packet_index = resolved_packet_index;
  }

  if (!packet_found) {
    // Remaining packets across both buffers were continuation/tail packets with no new frame start:
    // both input buffers are exhausted and should be retired cleanly without error_status = 4.
    resolved.status = XmaPacketStatus::kBuffersExhausted;
  }

  *packet_handle = resolved;
  return read_offset;
}

memory::RingBuffer XmaContext::PrepareOutputRingBuffer(XMA_CONTEXT_DATA* data) {
  const uint32_t output_capacity = data->output_buffer_block_count * kOutputBytesPerBlock;
  const uint32_t output_read_offset = data->output_buffer_read_offset * kOutputBytesPerBlock;
  const uint32_t output_write_offset = data->output_buffer_write_offset * kOutputBytesPerBlock;

  if (output_capacity > kOutputMaxSizeBytes) {
    REXAPU_WARN(
        "XmaContext {}: Output buffer exceeds expected size! "
        "(Actual: {} Max: {})",
        id(), output_capacity, kOutputMaxSizeBytes);
  }

  uint8_t* output_buffer = memory()->TranslatePhysical(data->output_buffer_ptr);

  memory::RingBuffer output_rb(output_buffer, output_capacity);
  output_rb.set_read_offset(output_read_offset);
  output_rb.set_write_offset(output_write_offset);
  remaining_subframe_blocks_in_output_buffer_ =
      static_cast<int32_t>(output_rb.write_count()) / kOutputBytesPerBlock;

  return output_rb;
}

kPacketInfo XmaContext::GetPacketInfo(uint8_t* packet, uint32_t frame_offset) {
  kPacketInfo packet_info = {};
  packet_info.current_frame_offset_ = frame_offset;

  const uint32_t first_frame_offset = xma::GetPacketFrameOffset(packet);
  BitStream stream(packet, kBitsPerPacket);
  stream.SetOffset(first_frame_offset);

  // Report the first frame starting at or after frame_offset, so a loop_start
  // that a title wrote one bit short of a frame boundary can be resolved
  // (xenia-edge 5dd1cdbbf5).
  bool resolved = false;
  auto consider_frame = [&](uint32_t offset, uint32_t size) {
    if (!resolved && offset >= frame_offset) {
      resolved = true;
      packet_info.current_frame_offset_ = offset;
    }
    if (offset != frame_offset) {
      return;
    }
    packet_info.current_frame_ = packet_info.frame_count_;
    packet_info.current_frame_size_ = size;
  };

  if (frame_offset < first_frame_offset) {
    packet_info.current_frame_ = 0;
    packet_info.current_frame_size_ = first_frame_offset - frame_offset;
    resolved = true;
  }

  while (true) {
    if (stream.BitsRemaining() < kBitsPerFrameHeader) {
      // This frame's 15-bit header runs into the next packet, so its size
      // isn't readable yet. Count it anyway, or the caller takes the previous
      // frame for the packet's last and skips straight past this one. Size 0
      // sends it to the split-header path (xenia-edge adf56b76c4).
      if (stream.BitsRemaining() > 0) {
        consider_frame(static_cast<uint32_t>(stream.offset_bits()), 0);
        packet_info.frame_count_++;
      }
      break;
    }

    const uint64_t frame_size = stream.Peek(kBitsPerFrameHeader);
    if (frame_size == 0 || frame_size == xma::kMaxFrameLength) {
      break;
    }

    consider_frame(static_cast<uint32_t>(stream.offset_bits()), static_cast<uint32_t>(frame_size));

    packet_info.frame_count_++;

    if (frame_size > stream.BitsRemaining()) {
      break;
    }

    stream.Advance(frame_size - 1);

    if (stream.Read(1) == 0) {
      break;
    }
  }

  if (xma::IsPacketXma2Type(packet)) {
    const uint8_t xma2_frame_count = xma::GetPacketFrameCount(packet);
    if (xma2_frame_count > packet_info.frame_count_) {
      if (packet_info.current_frame_size_ == 0) {
        packet_info.current_frame_ = packet_info.frame_count_;
      }
      packet_info.frame_count_ = xma2_frame_count;
    }
  }
  return packet_info;
}

void XmaContext::StoreContextMerged(const XMA_CONTEXT_DATA& data,
                                    const XMA_CONTEXT_DATA& initial_data, uint8_t* context_ptr) {
  // Only the fields this step changed; the output read offset is the game's alone. The write offset (word 0) goes last.
  uint32_t mask = 0;
  if (data.input_buffer_read_offset != initial_data.input_buffer_read_offset) {
    mask |= 0x03FFFFFFu;
  }
  if (data.error_status != initial_data.error_status) {
    mask |= 0x1Fu << 26;
  }
  UpdateContextWord(context_ptr, 2, mask,
                    data.input_buffer_read_offset | uint32_t(data.error_status) << 26);
  if (data.current_buffer != initial_data.current_buffer) {
    UpdateContextWord(context_ptr, 4, 1u << 31, uint32_t(data.current_buffer) << 31);
  }
  if (initial_data.output_buffer_valid && !data.output_buffer_valid) {
    UpdateContextWord(context_ptr, 1, 1u << 31, 0);
  }

  static const bool loop_count_guest_kept = REXCVAR_GET(xma_loop_count_guest_kept);
  mask = 0;
  if (!loop_count_guest_kept || data.loop_count != initial_data.loop_count) {
    mask |= 0xFFu << 12;
  }
  if (initial_data.input_buffer_0_valid && !data.input_buffer_0_valid) {
    mask |= 1u << 20;
  }
  if (initial_data.input_buffer_1_valid && !data.input_buffer_1_valid) {
    mask |= 1u << 21;
  }
  if (data.output_buffer_write_offset != initial_data.output_buffer_write_offset) {
    mask |= 0x1Fu << 27;
  }
  UpdateContextWord(
      context_ptr, 0, mask,
      uint32_t(data.loop_count) << 12 | uint32_t(data.output_buffer_write_offset) << 27);
}

void XmaContext::Consume(memory::RingBuffer* output_rb, const XMA_CONTEXT_DATA* data) {
  if (!current_frame_remaining_subframes_) {
    return;
  }

  if (loop_frame_output_limit_ > 0) {
    const uint8_t total_subframes = (kBytesPerFrameChannel / kOutputBytesPerBlock)
                                    << data->is_stereo;
    const uint8_t consumed = total_subframes - current_frame_remaining_subframes_;
    if (consumed >= loop_frame_output_limit_) {
      remaining_subframe_blocks_in_output_buffer_ -=
          GetOutputPaddingHeadroom(static_cast<uint8_t>(data->output_buffer_padding),
                                   remaining_subframe_blocks_in_output_buffer_);
      current_frame_remaining_subframes_ = 0;
      loop_frame_output_limit_ = 0;
      return;
    }
  }

  const uint8_t effective_sdc = std::max(static_cast<uint32_t>(1), data->subframe_decode_count);
  int8_t subframes_to_write = std::min(static_cast<int8_t>(current_frame_remaining_subframes_),
                                       static_cast<int8_t>(effective_sdc));

  if (loop_frame_output_limit_ > 0) {
    const uint8_t total_subframes = (kBytesPerFrameChannel / kOutputBytesPerBlock)
                                    << data->is_stereo;
    const uint8_t consumed = total_subframes - current_frame_remaining_subframes_;
    const int8_t remaining_until_limit = static_cast<int8_t>(loop_frame_output_limit_ - consumed);
    if (subframes_to_write > remaining_until_limit) {
      subframes_to_write = remaining_until_limit;
    }
  }

  const int8_t raw_frame_read_offset =
      ((kBytesPerFrameChannel / kOutputBytesPerBlock) << data->is_stereo) -
      current_frame_remaining_subframes_;

  output_rb->Write(raw_frame_.data() + (kOutputBytesPerBlock * raw_frame_read_offset),
                   subframes_to_write * kOutputBytesPerBlock);

  const int8_t headroom =
      (current_frame_remaining_subframes_ - subframes_to_write == 0)
          ? static_cast<int8_t>(GetOutputPaddingHeadroom(
                static_cast<uint8_t>(data->output_buffer_padding),
                remaining_subframe_blocks_in_output_buffer_ - subframes_to_write))
          : 0;

  remaining_subframe_blocks_in_output_buffer_ -= subframes_to_write + headroom;
  current_frame_remaining_subframes_ -= subframes_to_write;
}

int XmaContext::PrepareDecoder(int sample_rate, bool is_two_channel) {
  sample_rate = GetSampleRate(sample_rate);

  const int channels = is_two_channel ? 2 : 1;
  if (codec_rate_ != sample_rate || codec_channels_ != channels) {
    const bool is_stream_reinitialization = (codec_rate_ != 0 || codec_channels_ != 0);
    if (is_stream_reinitialization) {
      ResetStallMetrics();
    }
    REXAPU_NOISY_DEBUG("XmaContext {}: Codec reinit: rate {} -> {}, channels {} -> {}", id(),
                       codec_rate_, sample_rate, codec_channels_, channels);
    codec_rate_ = sample_rate;
    codec_channels_ = channels;
    codec_stale_ = true;
    static const bool lazy = REXCVAR_GET(banjo_xma_frame_cache) && REXCVAR_GET(banjo_xma_codec_lazy_open);
    if (!lazy && !OpenCodec()) {
      return -1;
    }
    return 1;
  }
  return 0;
}

bool XmaContext::OpenCodec() {
  if (!codec_stale_) return true;
  if (av_context_ && REXCVAR_GET(xma_reuse_decoder_on_reset) && avcodec_is_open(av_context_) &&
      av_context_->sample_rate == codec_rate_ && av_context_->channels == codec_channels_) {
    avcodec_flush_buffers(av_context_);
    codec_stale_ = false;
    return true;
  }
  if (av_frame_) {
    av_frame_unref(av_frame_);
  }
  if (REXCVAR_GET(xma_reuse_decoder_on_reset)) {
    static XmaCodecPool& pool = *new XmaCodecPool;  // never destroyed: contexts may outlive a static
    if (pool.Swap(av_context_, codec_rate_, codec_channels_)) {
      codec_stale_ = false;
      return true;
    }
  }
  PERF_counter_inc(kXmaDecoderOpens);
  avcodec_free_context(&av_context_);
  av_context_ = avcodec_alloc_context3(av_codec_);
  if (!av_context_) {
    REXAPU_ERROR("XmaContext {}: Couldn't allocate context", id());
    codec_rate_ = codec_channels_ = 0;
    return false;
  }
  av_context_->sample_rate = codec_rate_;
  av_context_->channels = codec_channels_;
  av_context_->flags2 |= AV_CODEC_FLAG2_SKIP_MANUAL;
  if (avcodec_open2(av_context_, av_codec_, NULL) < 0) {
    REXAPU_ERROR("XmaContext: Failed to reopen FFmpeg context");
    codec_rate_ = codec_channels_ = 0;
    return false;
  }
  codec_stale_ = false;
  Cache().opens.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void XmaContext::PreparePacket(uint32_t frame_size, uint32_t frame_padding) {
  av_packet_->data = xma_frame_.data();
  av_packet_->size = static_cast<int>(1 + ((frame_padding + frame_size) / 8) +
                                      (((frame_padding + frame_size) % 8) ? 1 : 0));

  auto padding_end = av_packet_->size * 8 - (8 + frame_padding + frame_size);
  assert_true(padding_end < 8);
  xma_frame_[0] = ((frame_padding & 7) << 5) | ((padding_end & 7) << 2);
}

bool XmaContext::DecodePacket(AVCodecContext* av_context, const AVPacket* av_packet,
                              AVFrame* av_frame) {
  static const bool direct_decode = REXCVAR_GET(xma_direct_decode);
  if (direct_decode) {
    // The xmaframes decoder turns one packet into at most one frame and reuses
    // a writable matching AVFrame buffer in-place, avoiding per-frame heap alloc/free.
    int got_frame = 0;
    const int ret =
        av_codec_->decode(av_context, av_frame, &got_frame, const_cast<AVPacket*>(av_packet));
    if (ret < 0) {
      char errbuf[AV_ERROR_MAX_STRING_SIZE];
      av_strerror(ret, errbuf, sizeof(errbuf));
      REXAPU_ERROR("XmaContext {}: Error during decoding: {} ({})", id(), errbuf, ret);
      return false;
    }
    return got_frame != 0;
  }
  auto ret = avcodec_send_packet(av_context, av_packet);
  if (ret < 0) {
    char errbuf[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(ret, errbuf, sizeof(errbuf));
    REXAPU_ERROR("XmaContext {}: Error sending packet for decoding: {} ({})", id(), errbuf, ret);
    return false;
  }
  ret = avcodec_receive_frame(av_context, av_frame);

  if (ret == AVERROR(EAGAIN)) {
    return false;
  }
  if (ret < 0) {
    char errbuf[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(ret, errbuf, sizeof(errbuf));
    REXAPU_ERROR("XmaContext {}: Error during decoding: {} ({})", id(), errbuf, ret);
    return false;
  }
  return true;
}

void XmaContext::Decode(XMA_CONTEXT_DATA* data) {
  SCOPE_profile_cpu_f("apu");

  if (!data->IsAnyInputBufferValid()) {
    return;
  }

  if (current_frame_remaining_subframes_ > 0) {
    return;
  }

  if (!data->IsCurrentInputBufferValid()) {
    SwapInputBuffer(data);
    if (!data->IsCurrentInputBufferValid()) {
      return;
    }
  }

  // (input_buffer_ is zeroed by AssemblePacketPayloads before every use; a second 8 KB fill here was 3 % of the thread.)

  // Loop-end frame: decode it here (output limited to loop_subframe_end),
  // jump to loop_start afterwards in the next-offset step.
  bool is_loop_end_frame = false;
  if (data->loop_count > 0) {
    const uint32_t loop_end = std::max(kBitsPerPacketHeader, data->loop_end);
    is_loop_end_frame = (data->input_buffer_read_offset == loop_end);
  }

  if (!data->output_buffer_block_count) {
    REXAPU_ERROR("XmaContext {}: Error - Received 0 for output_buffer_block_count!", id());
    return;
  }

  if (data->input_buffer_read_offset < kBitsPerPacketHeader) {
    data->input_buffer_read_offset = kBitsPerPacketHeader;
  }

  const uint32_t current_input_size = GetCurrentInputBufferSize(data);
  const uint32_t current_input_packet_count = current_input_size / kBytesPerPacket;

  const int16_t packet_index = GetPacketNumber(current_input_size, data->input_buffer_read_offset);

  if (packet_index == -1) {
    const uint32_t logical_packet_index = data->input_buffer_read_offset / kBitsPerPacket;
    XmaPacketHandle resolved = ResolvePacket(*data, data->current_buffer, logical_packet_index,
                                             current_input_packet_count);
    WarnPacketResolution(resolved, logical_packet_index);
    if (resolved.valid() && resolved.buffer_index != data->current_buffer) {
      const uint32_t relative_offset = data->input_buffer_read_offset % kBitsPerPacket;
      SwapInputBuffer(data);
      data->input_buffer_read_offset =
          resolved.packet_index * kBitsPerPacket + std::max(kBitsPerPacketHeader, relative_offset);
    } else if (resolved.status == XmaPacketStatus::kBufferInvalid) {
      // The active buffer is logically exhausted and no continuation is ready.
      // Retiring it leaves Work() cleanly idle instead of re-entering forever.
      SwapInputBuffer(data);
    } else {
      data->error_status = 4;
    }
    return;
  }

  XmaPacketHandle current_packet =
      ResolvePacket(*data, data->current_buffer, packet_index, current_input_packet_count);
  WarnPacketResolution(current_packet, packet_index);
  uint8_t* packet = const_cast<uint8_t*>(GetPacket(data, current_packet));
  if (!packet) {
    data->error_status = 4;
    return;
  }
  const uint32_t packet_first_frame_offset = xma::GetPacketFrameOffset(packet);
  uint32_t relative_offset = data->input_buffer_read_offset % kBitsPerPacket;

  if (relative_offset < packet_first_frame_offset) {
    data->input_buffer_read_offset = (packet_index * kBitsPerPacket) + packet_first_frame_offset;
    relative_offset = packet_first_frame_offset;
  }

  const uint8_t skip_count = xma::GetPacketSkipCount(packet);

  // Full packet skip (0xFF) -- no new frames begin in this packet.
  if (skip_count == 0xFF) {
    XmaPacketHandle next_packet;
    uint32_t next_input_offset =
        GetNextPacketReadOffset(data, packet_index + 1, current_input_packet_count, &next_packet);
    if (next_packet.valid() && next_packet.buffer_index != data->current_buffer) {
      SwapInputBuffer(data);
    } else if (!next_packet.valid()) {
      if (next_packet.status == XmaPacketStatus::kBufferInvalid) {
        SwapInputBuffer(data);
      } else if (next_packet.status == XmaPacketStatus::kBuffersExhausted) {
        SwapInputBuffer(data);
        if (data->IsCurrentInputBufferValid()) {
          SwapInputBuffer(data);
        }
      } else {
        data->error_status = 4;
      }
    }
    data->input_buffer_read_offset = next_input_offset;
    return;
  }

  kPacketInfo packet_info = GetPacketInfo(packet, relative_offset);

  // Titles can write loop_start one bit short of the frame boundary; resolve
  // it to the frame that starts there (xenia-edge 5dd1cdbbf5).
  if (loop_start_skip_pending_ && packet_info.current_frame_offset_ != relative_offset) {
    REXAPU_DEBUG("XmaContext {}: loop_start {} is not a frame boundary in packet {}, resolving to {}",
                 id(), relative_offset, packet_index, packet_info.current_frame_offset_);
    relative_offset = packet_info.current_frame_offset_;
    data->input_buffer_read_offset = (packet_index * kBitsPerPacket) + relative_offset;
    packet_info = GetPacketInfo(packet, relative_offset);
  }

  const uint32_t packet_to_skip = skip_count + 1;
  const uint32_t next_packet_index = packet_index + packet_to_skip;

  // Frame header split across packet boundary.
  if (packet_info.current_frame_size_ == 0) {
    const AssembledXmaPayload header_payload =
        AssemblePacketPayloads(data, packet_index, current_input_packet_count, relative_offset,
                               kBitsPerFrameHeader, input_buffer_);
    if (!header_payload.valid()) {
      WarnPayloadAssembly(header_payload, packet_index, relative_offset, kBitsPerFrameHeader);
      data->error_status = 4;
      return;
    }

    BitStream combined(input_buffer_.data(), header_payload.valid_bits);
    combined.SetOffset(relative_offset - kBitsPerPacketHeader);
    packet_info.current_frame_size_ = static_cast<uint32_t>(combined.Peek(kBitsPerFrameHeader));
  }

  if (!IsValidFrameSize(packet_info.current_frame_size_)) {
    AssembledXmaPayload invalid_frame;
    invalid_frame.status = packet_info.current_frame_size_ == 0
                               ? XmaPayloadStatus::kZeroLength
                               : XmaPayloadStatus::kInvalidFrameSize;
    WarnPayloadAssembly(invalid_frame, packet_index, relative_offset,
                        packet_info.current_frame_size_);
    data->error_status = 4;
    return;
  }

  const AssembledXmaPayload frame_payload =
      AssemblePacketPayloads(data, packet_index, current_input_packet_count, relative_offset,
                             packet_info.current_frame_size_, input_buffer_);
  if (!frame_payload.valid()) {
    WarnPayloadAssembly(frame_payload, packet_index, relative_offset,
                        packet_info.current_frame_size_);
    data->error_status = 4;
    return;
  }

  BitStream stream(input_buffer_.data(), frame_payload.valid_bits);
  stream.SetOffset(relative_offset - kBitsPerPacketHeader);

  // The frame's bytes, its padding bit and FFmpeg's 64 bytes of input padding: the rest of the 4 KB is never read
  // (av_packet_->size ends the frame). FH1-nx, 2026-11-19: a whole-buffer fill was 3 % of the XMA Decoder thread.
  // This relies on BitStream::Copy writing at most one byte past ceil(bits / 8) (its partial last byte); the +1 below is
  // that byte; a frame near the buffer's size is zeroed whole by the min() below.
  std::memset(xma_frame_.data(), 0,
              std::min<size_t>(xma_frame_.size(), 1 + ((size_t(packet_info.current_frame_size_) + 7) >> 3) + 1 + 80));

  const uint32_t padding_start =
      static_cast<uint8_t>(stream.Copy(xma_frame_.data() + 1, packet_info.current_frame_size_));

  const int prepared = PrepareDecoder(data->sample_rate, bool(data->is_stereo));
  if (prepared < 0) {
    data->error_status = 4;
    return;
  }
  if (prepared == 1) {
    // Reopening the codec restarts its output; the carried tail belongs to the
    // old stream.
    carry_valid_ = false;
  }
  PreparePacket(packet_info.current_frame_size_, padding_start);
  const bool decoded = DecodeFrame(prepared, GetSampleRate(data->sample_rate), bool(data->is_stereo));
  if (codec_open_failed_) {
    codec_open_failed_ = false;
    data->error_status = 4;
    return;
  }
  if (decoded) {
    // Realign the decoder's output onto the bitstream's sample numbering: the
    // samples of the frame just decoded run from kDecoderStartPadding into this
    // block and finish in the head of the next one.
    const size_t pad_bytes = kDecoderStartPadding * kBytesPerSample << data->is_stereo;
    const size_t carry_bytes = (kBytesPerFrameChannel << data->is_stereo) - pad_bytes;

    // Loop end: limit output to subframes 0..loop_subframe_end.
    const uint8_t decoded_output_limit =
        is_loop_end_frame ? static_cast<uint8_t>((data->loop_subframe_end + 1) << data->is_stereo)
                          : 0;
    // Loop start: skip leading subframes per loop_subframe_skip. skip == 4
    // means the whole frame is a warm-up frame (frame-aligned loop start):
    // decode seeds the codec state, output is fully discarded.
    const uint8_t decoded_start_skip =
        loop_start_skip_pending_ ? static_cast<uint8_t>(data->loop_subframe_skip << data->is_stereo)
                                 : 0;
    loop_start_skip_pending_ = false;

    if (carry_valid_) {
      std::memcpy(raw_frame_.data(), carry_frame_.data(), carry_bytes);
      std::memcpy(raw_frame_.data() + carry_bytes, decoded_frame_.data(), pad_bytes);

      current_frame_remaining_subframes_ = 4 << data->is_stereo;
      loop_frame_output_limit_ = pending_output_limit_;
      current_frame_remaining_subframes_ -=
          std::min(pending_start_skip_, current_frame_remaining_subframes_);
    }

    std::memcpy(carry_frame_.data(), decoded_frame_.data() + pad_bytes, carry_bytes);
    carry_valid_ = true;
    pending_output_limit_ = decoded_output_limit;
    pending_start_skip_ = decoded_start_skip;
  } else {
    // A dropped frame breaks the carry's adjacency; re-prime rather than splice
    // two blocks that are not neighbors.
    carry_valid_ = false;
  }

  // Compute where to go next.
  if (is_loop_end_frame) {
    UpdateLoopStatus(data);
    return;
  }

  if (!packet_info.isLastFrameInPacket()) {
    const uint32_t next_frame_offset =
        (data->input_buffer_read_offset + packet_info.current_frame_size_) % kBitsPerPacket;
    data->input_buffer_read_offset = (packet_index * kBitsPerPacket) + next_frame_offset;
    return;
  }

  XmaPacketHandle next_packet;
  uint32_t next_input_offset =
      GetNextPacketReadOffset(data, next_packet_index, current_input_packet_count, &next_packet);

  if (next_packet.valid() && next_packet.buffer_index != data->current_buffer) {
    SwapInputBuffer(data);
  } else if (!next_packet.valid()) {
    if (next_packet.status == XmaPacketStatus::kBufferInvalid) {
      SwapInputBuffer(data);
    } else if (next_packet.status == XmaPacketStatus::kBuffersExhausted) {
      SwapInputBuffer(data);
      if (data->IsCurrentInputBufferValid()) {
        SwapInputBuffer(data);
      }
    } else {
      data->error_status = 4;
    }
  }
  data->input_buffer_read_offset = next_input_offset;
}

#if REX_ARCH_ARM64
// FCVTNS saturates (NaN -> 0, positive overflow -> INT32_MAX); x86's CVTPS2DQ
// yields the integer indefinite value instead, which PACKSSDW turns into
// -32768. Substitute it so both produce identical samples (xenia-edge
// 32177527fa).
static inline int32x4_t ConvertToInt32LikeSse(float32x4_t v) {
  // |v| < 2^31 is false for NaN and the infinities. v == -2^31 also reports
  // false, but its in-range conversion is INT32_MIN too, so this stays exact.
  const uint32x4_t representable = vcaltq_f32(v, vdupq_n_f32(2147483648.0f));
  return vbslq_s32(representable, vcvtnq_s32_f32(v), vdupq_n_s32(INT32_MIN));
}
#endif  // REX_ARCH_ARM64

void XmaContext::ConvertFrame(const uint8_t** samples, bool is_two_channel,
                              uint8_t* output_buffer) {
  // Loop through every sample, convert and drop it into the output array.
  // If more than one channel, we need to interleave the samples from each
  // channel next to each other. Always saturate because FFmpeg output is
  // not limited to [-1, 1] (for example 1.095 as seen in 5454082B).
  constexpr float scale = (1 << 15) - 1;
  auto out = reinterpret_cast<int16_t*>(output_buffer);

  // For testing of vectorized versions, stereo audio is common in 4D5307E6,
  // since the first menu frame; the intro cutscene also has more than 2
  // channels.
#if REX_ARCH_AMD64
  static_assert(kSamplesPerFrame % 8 == 0);
  const auto in_channel_0 = reinterpret_cast<const float*>(samples[0]);
  const __m128 scale_mm = _mm_set1_ps(scale);
  if (is_two_channel) {
    const auto in_channel_1 = reinterpret_cast<const float*>(samples[1]);
    const __m128i shufmask = _mm_set_epi8(14, 15, 6, 7, 12, 13, 4, 5, 10, 11, 2, 3, 8, 9, 0, 1);
    for (uint32_t i = 0; i < kSamplesPerFrame; i += 4) {
      // Load 8 samples, 4 for each channel.
      __m128 in_mm0 = _mm_loadu_ps(&in_channel_0[i]);
      __m128 in_mm1 = _mm_loadu_ps(&in_channel_1[i]);
      // Rescale.
      in_mm0 = _mm_mul_ps(in_mm0, scale_mm);
      in_mm1 = _mm_mul_ps(in_mm1, scale_mm);
      // Cast to int32.
      __m128i out_mm0 = _mm_cvtps_epi32(in_mm0);
      __m128i out_mm1 = _mm_cvtps_epi32(in_mm1);
      // Saturated cast and pack to int16.
      __m128i out_mm = _mm_packs_epi32(out_mm0, out_mm1);
      // Interleave channels and byte swap.
      out_mm = _mm_shuffle_epi8(out_mm, shufmask);
      // Store, as [out + i * 4] movdqu.
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&out[i * 2]), out_mm);
    }
  } else {
    const __m128i shufmask = _mm_set_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    for (uint32_t i = 0; i < kSamplesPerFrame; i += 8) {
      // Load 8 samples, as [in_channel_0 + i * 4] and
      // [in_channel_0 + i * 4 + 16] movups.
      __m128 in_mm0 = _mm_loadu_ps(&in_channel_0[i]);
      __m128 in_mm1 = _mm_loadu_ps(&in_channel_0[i + 4]);
      // Rescale.
      in_mm0 = _mm_mul_ps(in_mm0, scale_mm);
      in_mm1 = _mm_mul_ps(in_mm1, scale_mm);
      // Cast to int32.
      __m128i out_mm0 = _mm_cvtps_epi32(in_mm0);
      __m128i out_mm1 = _mm_cvtps_epi32(in_mm1);
      // Saturated cast and pack to int16.
      __m128i out_mm = _mm_packs_epi32(out_mm0, out_mm1);
      // Byte swap.
      out_mm = _mm_shuffle_epi8(out_mm, shufmask);
      // Store, as [out + i * 2] movdqu.
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&out[i]), out_mm);
    }
  }
#elif REX_ARCH_ARM64
  // NEON mirror of the SSE path above (xenia-edge b899a97a7e, 32177527fa):
  // scale, convert with cvtps_epi32 semantics (round to nearest even; NaN and
  // out-of-range values give the integer indefinite value INT32_MIN, which
  // the saturating pack turns into -32768), pack to int16, byte-swap to big
  // endian. The scalar loop this replaces truncated, so Android and macOS
  // produced different samples from x64 builds.
  static_assert(kSamplesPerFrame % 8 == 0);
  const auto in_channel_0 = reinterpret_cast<const float*>(samples[0]);
  const float32x4_t scale_v = vdupq_n_f32(scale);
  if (is_two_channel && samples[1] != nullptr) {
    const auto in_channel_1 = reinterpret_cast<const float*>(samples[1]);
    for (uint32_t i = 0; i < kSamplesPerFrame; i += 4) {
      const float32x4_t in_l = vld1q_f32(&in_channel_0[i]);
      const float32x4_t in_r = vld1q_f32(&in_channel_1[i]);
      const int32x4_t l32 = ConvertToInt32LikeSse(vmulq_f32(in_l, scale_v));
      const int32x4_t r32 = ConvertToInt32LikeSse(vmulq_f32(in_r, scale_v));
      const int16x4_t l16 = vqmovn_s32(l32);
      const int16x4_t r16 = vqmovn_s32(r32);
      // Interleave channels, then byte swap each 16-bit sample.
      const int16x4x2_t zipped = vzip_s16(l16, r16);
      const int16x8_t interleaved = vcombine_s16(zipped.val[0], zipped.val[1]);
      const uint8x16_t swapped = vrev16q_u8(vreinterpretq_u8_s16(interleaved));
      vst1q_u8(reinterpret_cast<uint8_t*>(&out[i * 2]), swapped);
    }
  } else {
    for (uint32_t i = 0; i < kSamplesPerFrame; i += 8) {
      const float32x4_t in0 = vld1q_f32(&in_channel_0[i]);
      const float32x4_t in1 = vld1q_f32(&in_channel_0[i + 4]);
      const int32x4_t s0 = ConvertToInt32LikeSse(vmulq_f32(in0, scale_v));
      const int32x4_t s1 = ConvertToInt32LikeSse(vmulq_f32(in1, scale_v));
      const int16x8_t packed = vcombine_s16(vqmovn_s32(s0), vqmovn_s32(s1));
      const uint8x16_t swapped = vrev16q_u8(vreinterpretq_u8_s16(packed));
      vst1q_u8(reinterpret_cast<uint8_t*>(&out[i]), swapped);
    }
  }
#else
  // Scalar form of the SSE path: round to nearest even, saturate to int16, and
  // give NaN and out-of-int32-range values -32768 as cvtps_epi32 plus
  // packs_epi32 do.
  uint32_t o = 0;
  for (uint32_t i = 0; i < kSamplesPerFrame; i++) {
    for (uint32_t j = 0; j <= uint32_t(is_two_channel); j++) {
      auto in = reinterpret_cast<const float*>(samples[j]);
      const float scaled_sample = in[i] * scale;
      int32_t converted = INT32_MIN;
      if (std::fabs(scaled_sample) < 2147483648.0f) {
        converted = static_cast<int32_t>(std::lrintf(scaled_sample));
      }
      const auto sample = static_cast<int16_t>(std::clamp<int32_t>(converted, INT16_MIN, INT16_MAX));
      out[o++] = rex::byte_swap(sample);
    }
  }
#endif
}

}  // namespace rex::audio
