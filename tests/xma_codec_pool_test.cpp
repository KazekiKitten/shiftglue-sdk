// A codec from XmaCodecPool against a freshly opened one: the same samples, bit for bit, over every frame of the given
// FSB4 banks (the game's own files, never in the repository). "pcm" is a hash of all samples: compare it between two
// versions of libavcodec's wmaprodec.c. Exit code 0 = all equal.
//   g++ -std=c++20 -O2 -Iinclude -Ithirdparty/FFmpeg tests/xma_codec_pool_test.cpp <host build>/liblibavcodec.a
//       <host build>/liblibavutil.a -lm -lpthread -o xma_codec_pool_test && ./xma_codec_pool_test game/media/audio/*.fsb
#include <rex/audio/xma/codec_pool.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

using B = std::vector<uint8_t>;
struct Snd { int hz, ch; std::vector<B> fr; };
static uint32_t bits(const B& v, size_t p, int n) { uint32_t r = 0; while (n--) { r = r << 1 | (v[p >> 3] >> (7 - (p & 7)) & 1); ++p; } return r; }
static Snd cut(const uint8_t* d, size_t n, int hz, int ch) {
  Snd s{hz, ch, {}}; B b; size_t p = SIZE_MAX;
  for (size_t o = 0; o + 2048 <= n; o += 2048) {
    if (d[o + 3]) break;  // more than one stream: not here
    const uint32_t h = d[o] << 24 | d[o + 1] << 16 | d[o + 2] << 8 | d[o + 3], first = h >> 11 & 0x7FFF;
    if (p == SIZE_MAX) p = first;
    b.insert(b.end(), d + o + 4, d + o + 2048);
  }
  while (p + 15 < b.size() * 8) {
    const uint32_t z = bits(b, p, 15);
    if (z < 16 || z == 0x7FFF || p + z > b.size() * 8) break;
    B f(1 + (z + 7) / 8 + AV_INPUT_BUFFER_PADDING_SIZE);
    for (uint32_t i = 0; i < z; ++i) f[1 + i / 8] |= (b[(p + i) >> 3] >> (7 - ((p + i) & 7)) & 1) << (7 - i % 8);
    const int sz = 1 + (z + 7) / 8; f[0] = ((sz * 8 - 8 - z) & 7) << 2;
    s.fr.push_back(f); p += z;
  }
  return s;
}
static AVCodecContext* open(const AVCodec* c, int hz, int ch) {
  auto* a = avcodec_alloc_context3(c); a->sample_rate = hz; a->channels = ch; a->flags2 |= AV_CODEC_FLAG2_SKIP_MANUAL;
  return avcodec_open2(a, c, nullptr) < 0 ? nullptr : a;
}
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool dec(AVCodecContext* a, AVFrame* f, const B& b) {
  AVPacket k{}; k.data = const_cast<uint8_t*>(b.data()); k.size = int(b.size() - AV_INPUT_BUFFER_PADDING_SIZE);
  int got = 0;
  return a->codec->decode(a, f, &got, &k) >= 0 && got;
}
int main(int n, char** v) {
  av_log_set_level(AV_LOG_QUIET);
  auto* c = avcodec_find_decoder(AV_CODEC_ID_XMAFRAMES);
  AVFrame *fa = av_frame_alloc(), *fb = av_frame_alloc();
  rex::audio::XmaCodecPool pool;
  std::array<AVCodecContext*, 20> contexts{};  // more contexts than the pool has places, as the game's
  double to = 0, tf = 0, td = 0; size_t no = 0, nf = 0, nd = 0, bad = 0, fail = 0, okdiff = 0;
  uint64_t sum = 1469598103934665603ull;
  for (int i = 1; i < n; ++i) {
    std::ifstream in(v[i], std::ios::binary); B f((std::istreambuf_iterator<char>(in)), {});
    if (f.size() < 48 || memcmp(f.data(), "FSB4", 4)) continue;
    auto r = [&](size_t o) { uint32_t x; memcpy(&x, &f[o], 4); return x; };
    size_t h = 48, d = 48 + r(8);
    for (uint32_t k = 0; k < r(4); ++k) {
      const uint32_t cs = r(h + 36), hz0 = r(h + 52); const int ch = f[h + 62];
      const int hz = hz0 <= 24000 ? 24000 : hz0 <= 32000 ? 32000 : hz0 <= 44100 ? 44100 : 48000;  // GetSampleRate
      if (ch >= 1 && ch <= 2) {
        Snd s = cut(&f[d], std::min<size_t>(cs, f.size() - d), hz, ch);
        double t = now(); auto* a = open(c, hz, ch); to += now() - t; ++no;
        auto*& b = contexts[no * 7 % contexts.size()]; av_frame_unref(fa); av_frame_unref(fb);
        t = now();
        if (pool.Swap(b, hz, ch)) { tf += now() - t; ++nf; } else b = open(c, hz, ch);
        size_t z = 0;
        for (auto& p : s.fr) {
          if (++z > 400) break;
          t = now(); const bool ga = dec(a, fa, p); td += now() - t; ++nd;
          const bool gb = dec(b, fb, p); okdiff += ga != gb; fail += !ga;
          if (ga && gb) for (int q = 0; q < ch; ++q) {
            const size_t y = fa->nb_samples * 4; bad += fa->nb_samples != fb->nb_samples || memcmp(fa->extended_data[q], fb->extended_data[q], y);
            for (size_t w = 0; w < y; w += 4) { uint32_t u; memcpy(&u, fa->extended_data[q] + w, 4); sum = (sum ^ u) * 1099511628211ull; }
          }
        }
        avcodec_free_context(&a);
      }
      d += cs; h += f[h] | f[h + 1] << 8;
    }
  }
  printf("sounds %zu frames %zu failed %zu; pooled differs %zu/%zu; open %.1f us, from the pool %.1f us (%zu), decode %.2f us; pcm %016llx\n",
         no, nd, fail, bad, okdiff, to / no, tf / nf, nf, td / nd, (unsigned long long)sum);
  return bad || okdiff || !nd || !nf;
}
