/**
 * @file        rex/audio/xma/codec_pool.h
 * @brief       Open XMA codecs that no context uses, kept for the next sound of their format
 */

#pragma once

#include <array>
#include <cstddef>
#include <mutex>
#include <utility>

extern "C" {
#include "libavcodec/avcodec.h"
}

namespace rex::audio {

// Opening FFmpeg's xmaframes codec costs about 13 decoded frames; flushing an open one of the same rate and channels
// gives the same decoder (xmaframes_flush, tests/xma_codec_pool_test.cpp) for next to nothing.
class XmaCodecPool {
 public:
  // Takes a parked codec of this format, flushed, and leaves `codec` (null or of another format) in its place. False:
  // none is parked, and `codec` is parked and null.
  bool Swap(AVCodecContext*& codec, int sample_rate, int channels) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (AVCodecContext*& parked : parked_) {
      if (parked && parked->sample_rate == sample_rate && parked->channels == channels) {
        std::swap(parked, codec);
        if (parked && !avcodec_is_open(parked)) avcodec_free_context(&parked);
        avcodec_flush_buffers(codec);
        return true;
      }
    }
    if (codec && avcodec_is_open(codec)) {
      std::swap(parked_[next_], codec);  // the one parked longest ago goes
      next_ = (next_ + 1) % parked_.size();
    }
    avcodec_free_context(&codec);
    return false;
  }

 private:
  std::mutex mutex_;
  std::array<AVCodecContext*, 8> parked_{};  // about 460 KB each
  size_t next_ = 0;
};

}  // namespace rex::audio
