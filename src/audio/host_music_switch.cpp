/**
 * @file        host_music_switch.cpp
 *
 * @brief       FH1-nx: the host music player (host_music.h) on the Switch. The files are decoded on the player's own
 *              thread (WAV and FFmpeg's float MP3 decoder), resampled to 48 kHz stereo and left in a single-producer /
 *              single-consumer ring. SwitchAudioSystem's output thread mixes the ring into its stereo buffer without
 *              locks or allocations, so the title's own audio and the player's music share audout's one stream.
 */

#include <rex/audio/host_music.h>
#include <rex/audio/switch/switch_audio_system.h>
#include <rex/filesystem.h>
#include <rex/logging.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

extern "C" {
#include "libavcodec/avcodec.h"
}  // extern "C"

namespace rex::audio {

namespace {

std::atomic<bool> g_has_the_music{false};

std::vector<uint8_t> ReadFile(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(file), {});
}

std::string Lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return text;
}

// A decoder yields interleaved stereo float at its file's rate.
class Decoder {
 public:
  virtual ~Decoder() = default;
  // Appends up to about `frames` stereo frames; false at the end.
  virtual bool Read(std::vector<float>& out, size_t frames) = 0;
  int rate = 0;
};

uint16_t U16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
uint32_t U32(const uint8_t* p) { return uint32_t(p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24); }

// PCM 16-bit and 32-bit float WAV, mono or stereo (more channels: the first two).
class WavDecoder final : public Decoder {
 public:
  bool Open(std::vector<uint8_t> data) {
    data_ = std::move(data);
    if (data_.size() < 12 || std::memcmp(data_.data(), "RIFF", 4) ||
        std::memcmp(data_.data() + 8, "WAVE", 4)) {
      return false;
    }
    size_t at = 12;
    bool have_format = false;
    while (at + 8 <= data_.size()) {
      const uint32_t size = U32(&data_[at + 4]);
      const uint8_t* body = &data_[at + 8];
      if (!std::memcmp(&data_[at], "fmt ", 4) && size >= 16 && at + 8 + 16 <= data_.size()) {
        format_ = U16(body);
        channels_ = U16(body + 2);
        rate = int(U32(body + 4));
        bits_ = U16(body + 14);
        if (format_ == 0xFFFE && size >= 26) format_ = U16(body + 24);  // extensible
        have_format = true;
      } else if (!std::memcmp(&data_[at], "data", 4)) {
        begin_ = at + 8;
        end_ = std::min<size_t>(data_.size(), begin_ + size);
        break;
      }
      at += 8 + size + (size & 1);
    }
    position_ = begin_;
    return have_format && begin_ && channels_ && rate > 0 &&
           ((format_ == 1 && bits_ == 16) || (format_ == 3 && bits_ == 32));
  }

  bool Read(std::vector<float>& out, size_t frames) override {
    const size_t stride = size_t(channels_) * bits_ / 8;
    for (size_t i = 0; i < frames && position_ + stride <= end_; ++i, position_ += stride) {
      float sample[2];
      for (int c = 0; c < 2; ++c) {
        const uint8_t* p = &data_[position_ + size_t(std::min(c, channels_ - 1)) * bits_ / 8];
        if (format_ == 1) {
          sample[c] = float(int16_t(U16(p))) / 32768.0f;
        } else {
          uint32_t bits = U32(p);
          std::memcpy(&sample[c], &bits, 4);
        }
      }
      out.push_back(sample[0]);
      out.push_back(sample[1]);
    }
    return position_ + stride <= end_;
  }

 private:
  std::vector<uint8_t> data_;
  size_t begin_ = 0, end_ = 0, position_ = 0;
  int format_ = 0, channels_ = 0, bits_ = 0;
};

// MPEG audio through the build's FFmpeg (the float decoder and parser enabled in config_switch_aarch64.h).
class Mp3Decoder final : public Decoder {
 public:
  ~Mp3Decoder() override {
    av_frame_free(&frame_);
    av_packet_free(&packet_);
    if (parser_) av_parser_close(parser_);
    avcodec_free_context(&context_);
  }

  bool Open(std::vector<uint8_t> data) {
    data_ = std::move(data);
    // An ID3v2 tag in front: its size is four 7-bit bytes.
    if (data_.size() > 10 && !std::memcmp(data_.data(), "ID3", 3)) {
      position_ = 10 + (size_t(data_[6] & 0x7F) << 21 | size_t(data_[7] & 0x7F) << 14 |
                        size_t(data_[8] & 0x7F) << 7 | size_t(data_[9] & 0x7F));
      if (data_[5] & 0x10) position_ += 10;  // footer
    }
    const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_MP3);
    if (!codec) return false;
    context_ = avcodec_alloc_context3(codec);
    parser_ = av_parser_init(AV_CODEC_ID_MP3);
    packet_ = av_packet_alloc();
    frame_ = av_frame_alloc();
    if (!context_ || !parser_ || !packet_ || !frame_ || avcodec_open2(context_, codec, nullptr) < 0) {
      return false;
    }
    // The rate comes with the first decoded frame.
    std::vector<float> first;
    while (!rate && Read(first, 1)) {
    }
    pending_ = std::move(first);
    return rate > 0;
  }

  bool Read(std::vector<float>& out, size_t frames) override {
    const size_t wanted = out.size() + frames * 2;
    if (!pending_.empty()) {
      out.insert(out.end(), pending_.begin(), pending_.end());
      pending_.clear();
    }
    while (out.size() < wanted) {
      if (Receive(out)) continue;
      if (flushed_) return false;
      if (position_ >= data_.size()) {
        // Drain the parser, then the decoder.
        uint8_t* packet_data = nullptr;
        int packet_size = 0;
        av_parser_parse2(parser_, context_, &packet_data, &packet_size, nullptr, 0,
                         AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0);
        if (packet_size) Send(packet_data, packet_size);
        avcodec_send_packet(context_, nullptr);
        flushed_ = true;
        continue;
      }
      uint8_t* packet_data = nullptr;
      int packet_size = 0;
      const int used = av_parser_parse2(
          parser_, context_, &packet_data, &packet_size, data_.data() + position_,
          int(std::min<size_t>(data_.size() - position_, 4096)), AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0);
      if (used < 0) return false;
      position_ += size_t(used);
      if (packet_size) Send(packet_data, packet_size);
    }
    return true;
  }

 private:
  void Send(uint8_t* data, int size) {
    packet_->data = data;
    packet_->size = size;
    // A damaged frame is skipped, as players do.
    avcodec_send_packet(context_, packet_);
  }

  bool Receive(std::vector<float>& out) {
    if (avcodec_receive_frame(context_, frame_) < 0) return false;
    rate = frame_->sample_rate;
    const int channels = std::max(1, frame_->channels);
    const auto format = AVSampleFormat(frame_->format);
    for (int i = 0; i < frame_->nb_samples; ++i) {
      for (int c = 0; c < 2; ++c) {
        const int channel = std::min(c, channels - 1);
        float sample = 0;
        switch (format) {
          case AV_SAMPLE_FMT_FLTP:
            sample = reinterpret_cast<const float*>(frame_->extended_data[channel])[i];
            break;
          case AV_SAMPLE_FMT_FLT:
            sample = reinterpret_cast<const float*>(frame_->extended_data[0])[i * channels + channel];
            break;
          case AV_SAMPLE_FMT_S16P:
            sample = reinterpret_cast<const int16_t*>(frame_->extended_data[channel])[i] / 32768.0f;
            break;
          case AV_SAMPLE_FMT_S16:
            sample = reinterpret_cast<const int16_t*>(frame_->extended_data[0])[i * channels + channel] /
                     32768.0f;
            break;
          default:
            break;
        }
        out.push_back(sample);
      }
    }
    av_frame_unref(frame_);
    return true;
  }

  std::vector<uint8_t> data_;
  size_t position_ = 0;
  bool flushed_ = false;
  std::vector<float> pending_;
  AVCodecContext* context_ = nullptr;
  AVCodecParserContext* parser_ = nullptr;
  AVPacket* packet_ = nullptr;
  AVFrame* frame_ = nullptr;
};

std::unique_ptr<Decoder> OpenDecoder(const std::filesystem::path& path) {
  const std::string extension = Lower(rex::path_to_utf8(path.extension()));
  auto data = ReadFile(path);
  if (extension == ".wav") {
    auto decoder = std::make_unique<WavDecoder>();
    if (decoder->Open(std::move(data))) return decoder;
  } else if (extension == ".mp3") {
    auto decoder = std::make_unique<Mp3Decoder>();
    if (decoder->Open(std::move(data))) return decoder;
  }
  return nullptr;
}

// Linear resampler from the file's rate to the 48 kHz audout rate, on the player's thread.
class Resampler {
 public:
  static constexpr int kOutputRate = 48000;

  void Reset(int rate) {
    step_ = rate > 0 ? double(rate) / double(kOutputRate) : 1.0;
    in_.clear();
    cursor_ = 0.0;
  }

  void Feed(const std::vector<float>& stereo) {
    in_.insert(in_.end(), stereo.begin(), stereo.end());
  }

  // Appends up to `frames` stereo frames to `out`; returns how many.
  size_t Produce(float* out, size_t frames) {
    const size_t in_frames = in_.size() / 2;
    size_t produced = 0;
    while (produced < frames) {
      const size_t i = size_t(cursor_);
      if (i + 1 >= in_frames) break;
      const float frac = float(cursor_ - double(i));
      const float* a = &in_[i * 2];
      const float* b = &in_[(i + 1) * 2];
      out[produced * 2] = a[0] + (b[0] - a[0]) * frac;
      out[produced * 2 + 1] = a[1] + (b[1] - a[1]) * frac;
      ++produced;
      cursor_ += step_;
    }
    const size_t drop = std::min(size_t(cursor_), in_frames);
    if (drop > 0) {
      const size_t keep = in_frames - drop;
      if (keep) std::memmove(in_.data(), in_.data() + drop * 2, keep * 2 * sizeof(float));
      in_.resize(keep * 2);
      cursor_ -= double(drop);
    }
    return produced;
  }

  // At the end of a track: interpolate up to the last input frame, then hold the last sample for one
  // output frame and finish.
  size_t Drain(float* out, size_t frames) {
    const size_t in_frames = in_.size() / 2;
    size_t produced = 0;
    while (produced < frames && in_frames) {
      if (cursor_ >= double(in_frames - 1)) {
        const float* last = &in_[(in_frames - 1) * 2];
        out[produced * 2] = last[0];
        out[produced * 2 + 1] = last[1];
        ++produced;
        in_.clear();
        cursor_ = 0.0;
        return produced;
      }
      const size_t i = size_t(cursor_);
      const float frac = float(cursor_ - double(i));
      const float* a = &in_[i * 2];
      const float* b = &in_[(i + 1) * 2];
      out[produced * 2] = a[0] + (b[0] - a[0]) * frac;
      out[produced * 2 + 1] = a[1] + (b[1] - a[1]) * frac;
      ++produced;
      cursor_ += step_;
    }
    if (!in_frames) cursor_ = 0.0;
    return produced;
  }

 private:
  double step_ = 1.0;
  double cursor_ = 0.0;
  std::vector<float> in_;
};

constexpr size_t kRingFrames = 16384;          // ~341 ms at 48 kHz stereo
constexpr size_t kTargetQueuedFrames = 12288;  // ~256 ms kept queued ahead of the output thread
constexpr size_t kMixChunkFrames = 1024;

// The state the audio output thread reads. Everything it touches is atomic or fixed storage filled by the
// player thread before write_pos makes it visible: no locks, no allocation, no calls that can block.
struct PlayerState {
  mutable std::mutex mutex;
  std::condition_variable wake;
  std::thread thread;
  bool quit = false;

  std::vector<std::filesystem::path> tracks;
  std::vector<size_t> order;  // play order into tracks
  size_t position = 0;        // into order
  bool active = false;        // a folder is playing (or paused)
  bool paused = false;
  bool shuffle = false;
  float volume = 1.0f;
  int skip = 0;               // tracks to move by, from Next/Previous
  bool restart = false;       // start order[position] again
  std::function<void(bool)> on_active;

  std::vector<float> ring = std::vector<float>(kRingFrames * 2, 0.0f);
  // Monotonic frame positions. The player thread writes write_pos (after filling the ring slots); the
  // output thread writes read_pos. flush_seq/flush_target let a skip or stop drop what is queued without
  // touching the output thread's state: when the output thread sees a new flush_seq it moves read_pos up to
  // flush_target, which is write_pos as it stood at the flush. Anything produced afterwards is kept.
  std::atomic<uint64_t> write_pos{0};
  std::atomic<uint64_t> read_pos{0};
  std::atomic<uint64_t> flush_seq{0};
  std::atomic<uint64_t> flush_target{0};
  uint64_t mix_seen_seq = std::numeric_limits<uint64_t>::max();  // output thread only
  std::atomic<bool> audio_active{false};
  std::atomic<bool> audio_paused{false};
  std::atomic<float> audio_volume{1.0f};

  // Player thread only (called with mutex held).
  void RequestFlush() {
    flush_target.store(write_pos.load(std::memory_order_relaxed), std::memory_order_relaxed);
    flush_seq.fetch_add(1, std::memory_order_release);
  }

  size_t QueuedFrames() const {
    const uint64_t wp = write_pos.load(std::memory_order_acquire);
    const uint64_t rp = read_pos.load(std::memory_order_acquire);
    return wp > rp ? size_t(wp - rp) : 0;
  }

  // Output thread.
  void Mix(float* stereo_out, size_t stereo_frames, float master_gain) {
    if (!audio_active.load(std::memory_order_acquire) ||
        audio_paused.load(std::memory_order_acquire)) {
      return;
    }
    const float gain = audio_volume.load(std::memory_order_relaxed) * master_gain;
    uint64_t rp = read_pos.load(std::memory_order_relaxed);
    const uint64_t seq = flush_seq.load(std::memory_order_acquire);
    if (seq != mix_seen_seq) {
      mix_seen_seq = seq;
      const uint64_t target = flush_target.load(std::memory_order_relaxed);
      if (target > rp) rp = target;
    }
    const uint64_t wp = write_pos.load(std::memory_order_acquire);
    const size_t use = wp > rp ? size_t(std::min<uint64_t>(wp - rp, stereo_frames)) : 0;
    if (use) {
      if (gain != 0.0f && std::isfinite(gain)) {
        for (size_t i = 0; i < use; ++i) {
          const size_t slot = size_t((rp + i) % kRingFrames);
          stereo_out[i * 2] += ring[slot * 2] * gain;
          stereo_out[i * 2 + 1] += ring[slot * 2 + 1] * gain;
        }
      }
      rp += use;
    }
    read_pos.store(rp, std::memory_order_release);
  }

  void Reorder() {
    order.resize(tracks.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    if (shuffle) {
      std::shuffle(order.begin(), order.end(), std::mt19937(std::random_device{}()));
    }
  }

  // Called with `lock` held. Waits for ring space while the track is still wanted; false if the track
  // was stopped, skipped or restarted while waiting, in which case the caller drops its buffer.
  bool Enqueue(const float* data, size_t frames, std::unique_lock<std::mutex>& lock) {
    while (!quit && active && !restart && !skip && kRingFrames - QueuedFrames() < frames) {
      if (paused) {
        wake.wait(lock);
      } else {
        wake.wait_for(lock, std::chrono::milliseconds(5));
      }
    }
    if (quit || !active || restart || skip) return false;
    uint64_t wp = write_pos.load(std::memory_order_relaxed);
    for (size_t i = 0; i < frames; ++i) {
      const size_t slot = size_t((wp + i) % kRingFrames);
      ring[slot * 2] = data[i * 2];
      ring[slot * 2 + 1] = data[i * 2 + 1];
    }
    write_pos.store(wp + frames, std::memory_order_release);
    return true;
  }

  void Run() {
    std::unique_ptr<Decoder> decoder;
    std::vector<float> buffer;
    Resampler resampler;
    resampler.Reset(Resampler::kOutputRate);
    bool told_active = false;
    bool output_ready = false;
    size_t failures = 0;
    float out_chunk[kMixChunkFrames * 2];
    std::unique_lock lock(mutex);
    while (!quit) {
      if (told_active != active) {
        told_active = active;
        g_has_the_music.store(told_active, std::memory_order_relaxed);
        audio_active.store(told_active, std::memory_order_release);
        if (!told_active) RequestFlush();
        if (auto callback = on_active) {
          lock.unlock();
          callback(told_active);
          lock.lock();
        }
        continue;
      }
      if (!active || tracks.empty()) {
        decoder.reset();
        resampler.Reset(Resampler::kOutputRate);
        wake.wait(lock);
        continue;
      }
      if (skip || restart) {
        const auto count = int64_t(order.size());
        position = size_t(((int64_t(position) + skip) % count + count) % count);
        if (restart) failures = 0;
        skip = 0;
        restart = false;
        decoder.reset();
        resampler.Reset(Resampler::kOutputRate);
        RequestFlush();
      }
      if (!output_ready) {
        lock.unlock();
        const bool ok = nx::EnsureOutputForHostMusic();
        lock.lock();
        if (quit) break;
        output_ready = ok;
        if (!ok) {
          REXAPU_ERROR("Host music: the Switch audio output is unavailable");
          active = false;
          paused = false;
          audio_paused.store(false, std::memory_order_release);
          RequestFlush();
          continue;
        }
      }
      if (paused) {
        wake.wait(lock);
        continue;
      }
      if (!decoder) {
        const auto path = tracks[order[position]];
        lock.unlock();
        decoder = OpenDecoder(path);
        lock.lock();
        if (quit) break;
        if (!decoder) {
          REXAPU_WARN("Host music: cannot play {}", rex::path_to_utf8(path));
          // Nothing in the folder plays: stop instead of trying forever.
          if (++failures >= tracks.size()) {
            active = false;
            paused = false;
            audio_paused.store(false, std::memory_order_release);
            RequestFlush();
          }
          skip = 1;
          continue;
        }
        failures = 0;
        resampler.Reset(decoder->rate);
        REXAPU_INFO("Host music: playing {}", rex::path_to_utf8(path.filename()));
      }
      // Keep about a quarter second queued ahead of the output thread.
      if (QueuedFrames() >= kTargetQueuedFrames) {
        wake.wait_for(lock, std::chrono::milliseconds(10));
        continue;
      }
      const uint64_t generation = flush_seq.load(std::memory_order_acquire);
      buffer.clear();
      lock.unlock();
      const bool more = decoder->Read(buffer, size_t(decoder->rate) / 20 + 1);
      lock.lock();
      if (quit) break;
      if (flush_seq.load(std::memory_order_acquire) != generation) {
        // Stopped, replayed or skipped while decoding: drop this chunk.
        continue;
      }
      if (paused || !active) continue;
      bool keep_playing = true;
      if (!buffer.empty()) {
        resampler.Feed(buffer);
        while (true) {
          const size_t produced = resampler.Produce(out_chunk, kMixChunkFrames);
          if (!produced) break;
          if (!Enqueue(out_chunk, produced, lock)) {
            keep_playing = false;
            break;
          }
        }
      }
      if (!keep_playing) continue;
      if (!more) {
        while (true) {
          const size_t produced = resampler.Drain(out_chunk, kMixChunkFrames);
          if (!produced) break;
          if (!Enqueue(out_chunk, produced, lock)) {
            keep_playing = false;
            break;
          }
        }
        if (!keep_playing) continue;
        // The track ended: the next one once this one has played out.
        decoder.reset();
        while (!quit && active && !restart && !skip && QueuedFrames() > 0) {
          wake.wait_for(lock, std::chrono::milliseconds(20));
        }
        if (!quit && active && !restart && !skip) skip = 1;
      }
    }
  }
};

std::atomic<PlayerState*> g_player_state{nullptr};

}  // namespace

struct HostMusicPlayer::Impl : PlayerState {};

bool HostMusicHasTheMusic() {
  return g_has_the_music.load(std::memory_order_relaxed);
}

HostMusicPlayer& HostMusicPlayer::Get() {
  static HostMusicPlayer player;
  return player;
}

HostMusicPlayer::HostMusicPlayer() : impl_(std::make_unique<Impl>()) {
  impl_->thread = std::thread([state = static_cast<PlayerState*>(impl_.get())] { state->Run(); });
  // After the thread is created, so a failed thread construction leaves no pointer behind. The worker cannot
  // mark audio_active until after this store, so the output thread never mixes through a dangling pointer.
  g_player_state.store(impl_.get(), std::memory_order_release);
}

HostMusicPlayer::~HostMusicPlayer() {
  Close();
}

void HostMusicPlayer::Close() {
  {
    std::lock_guard lock(impl_->mutex);
    impl_->quit = true;
    impl_->active = false;
    impl_->paused = false;
    impl_->audio_paused.store(false, std::memory_order_release);
    impl_->audio_active.store(false, std::memory_order_release);
    impl_->RequestFlush();
  }
  impl_->wake.notify_all();
  if (impl_->thread.joinable()) impl_->thread.join();
  g_has_the_music.store(false, std::memory_order_relaxed);
  g_player_state.store(nullptr, std::memory_order_release);
}

bool HostMusicPlayer::CanDecodeMp3() {
  return avcodec_find_decoder(AV_CODEC_ID_MP3) != nullptr;
}

std::vector<std::filesystem::path> HostMusicPlayer::FindTracks(
    const std::filesystem::path& folder) {
  std::vector<std::filesystem::path> tracks;
  const bool mp3 = CanDecodeMp3();
  std::error_code error;
  for (auto it = std::filesystem::recursive_directory_iterator(
           folder, std::filesystem::directory_options::skip_permission_denied, error);
       !error && it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
    if (!it->is_regular_file(error)) continue;
    const std::string extension = Lower(rex::path_to_utf8(it->path().extension()));
    if (extension == ".wav" || (mp3 && extension == ".mp3")) tracks.push_back(it->path());
  }
  std::sort(tracks.begin(), tracks.end());
  return tracks;
}

bool HostMusicPlayer::Play(const std::filesystem::path& folder) {
  auto tracks = FindTracks(folder);
  {
    std::lock_guard lock(impl_->mutex);
    impl_->tracks = std::move(tracks);
    impl_->Reorder();
    impl_->position = 0;
    impl_->restart = true;
    impl_->skip = 0;
    impl_->paused = false;
    impl_->audio_paused.store(false, std::memory_order_release);
    impl_->active = !impl_->tracks.empty();
    impl_->RequestFlush();
  }
  impl_->wake.notify_all();
  return GetStatus().count > 0;
}

void HostMusicPlayer::Stop() {
  {
    std::lock_guard lock(impl_->mutex);
    impl_->active = false;
    impl_->paused = false;
    impl_->audio_paused.store(false, std::memory_order_release);
    impl_->audio_active.store(false, std::memory_order_release);
    impl_->RequestFlush();
  }
  impl_->wake.notify_all();
}

void HostMusicPlayer::SetPaused(bool paused) {
  {
    std::lock_guard lock(impl_->mutex);
    impl_->paused = paused && impl_->active;
    impl_->audio_paused.store(impl_->paused, std::memory_order_release);
  }
  impl_->wake.notify_all();
}

void HostMusicPlayer::Next() {
  {
    std::lock_guard lock(impl_->mutex);
    ++impl_->skip;
    impl_->RequestFlush();
  }
  impl_->wake.notify_all();
}

void HostMusicPlayer::Previous() {
  {
    std::lock_guard lock(impl_->mutex);
    --impl_->skip;
    impl_->RequestFlush();
  }
  impl_->wake.notify_all();
}

void HostMusicPlayer::SetVolume(float volume) {
  {
    std::lock_guard lock(impl_->mutex);
    impl_->volume = std::clamp(volume, 0.0f, 1.0f);
    impl_->audio_volume.store(impl_->volume, std::memory_order_release);
  }
  impl_->wake.notify_all();
}

void HostMusicPlayer::SetShuffle(bool shuffle) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->shuffle == shuffle) return;
  const size_t current = impl_->order.empty() ? 0 : impl_->order[impl_->position];
  impl_->shuffle = shuffle;
  impl_->Reorder();
  // Keep the current track playing; the new order continues from it.
  const auto it = std::find(impl_->order.begin(), impl_->order.end(), current);
  impl_->position = it == impl_->order.end() ? 0 : size_t(it - impl_->order.begin());
}

HostMusicPlayer::Status HostMusicPlayer::GetStatus() const {
  std::lock_guard lock(impl_->mutex);
  Status status;
  status.playing = impl_->active && !impl_->paused;
  status.paused = impl_->active && impl_->paused;
  status.count = impl_->tracks.size();
  if (!impl_->order.empty()) {
    status.index = impl_->order[impl_->position];
    status.title = rex::path_to_utf8(impl_->tracks[status.index].stem());
  }
  return status;
}

void HostMusicPlayer::SetActiveCallback(std::function<void(bool active)> callback) {
  std::lock_guard lock(impl_->mutex);
  impl_->on_active = std::move(callback);
}

std::vector<float> HostMusicPlayer::DecodeForTest(const std::filesystem::path& file,
                                                  int& sample_rate) {
  std::vector<float> samples;
  auto decoder = OpenDecoder(file);
  sample_rate = decoder ? decoder->rate : 0;
  while (decoder && decoder->Read(samples, 4096)) {
  }
  return samples;
}

namespace nx {

// Output thread: adds the player's ring into the stereo mix. Lock-free; silent when nothing plays.
void MixHostMusicInto(float* stereo_out, size_t stereo_frames, float master_gain) {
  if (PlayerState* state = g_player_state.load(std::memory_order_acquire)) {
    state->Mix(stereo_out, stereo_frames, master_gain);
  }
}

}  // namespace nx

}  // namespace rex::audio
