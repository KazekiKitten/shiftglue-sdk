// renut-ultimate (2026-12-13, game-code ideas 181 to 185): the 360 compiler's inlined strcmp, strlen, memcmp, memcpy and
// strcpy go through memory a byte a turn. tools/byte_loops.py puts one of the macros at the end of this file in front of such
// a loop: it goes over the bytes the loop would pass without leaving, eight at a time, and stops in front of the last turn
// (the differing byte, the terminator, the last byte of the count), which the loop itself then makes. So every register,
// the condition fields and where the loop leaves to are its own work, the same as without the macro.
//
// Nothing is read that the loop might not read on a page it does not reach: a group of eight that would cross a 4 KB page
// ends the skipping, and the loop goes on byte by byte.
//
// Ported to sdk-fh1nx (Wave 7-2): removed renut-only RexQuietSkip* externs and census hooks so Switch links cleanly;
// added REX_SKIP_COPY_FLAT / REX_SKIP_STRCPY_FLAT for FH1-nx's REX_LOAD_U*(x) / REX_STORE_U*(x, v) macro forms.
#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

namespace rex::ppc {

// Where guest address ea lies (REX_PHYS_HOST_OFFSET of the generated pch: Windows' physical view from 0xE0000000).
[[gnu::always_inline]] inline const uint8_t* ByteHost(const uint8_t* base, uint32_t ea) {
#if defined(_WIN32)
  return base + ea + (ea >= 0xE0000000u ? 0x1000u : 0u);
#elif defined(__SWITCH2__)
  // FH1-nx: one copy of physical memory (rex::memory::detail::PhysicalHostOffset).
  return base + ea +
         (ea >= 0xE0000000u ? 0ull - 0x40000000ull + 0x1000ull : ea >= 0xC0000000u ? 0ull - 0x20000000ull : 0ull);
#else
  return base + ea;
#endif
}
[[gnu::always_inline]] inline uint64_t EightBytes(const uint8_t* base, uint32_t ea) {  // the first guest byte lowest
  uint64_t v;
  std::memcpy(&v, ByteHost(base, ea), 8);
  return v;
}
[[gnu::always_inline]] inline bool EightOnPage(uint32_t ea) { return (ea & 0xFFFu) <= 0xFF8u; }
// Bit 7 of the first zero byte (and nothing below it; bytes above a zero byte may be marked too).
[[gnu::always_inline]] inline uint64_t ZeroBytes(uint64_t v) {
  return (v - 0x0101010101010101ull) & ~v & 0x8080808080808080ull;
}

// strcmp: the turns the loop makes before the one that meets a zero byte at a or a byte that differs.
[[gnu::noinline]] inline uint32_t SkipEqualTextOn(const uint8_t* base, uint32_t a, uint32_t b) {
  uint32_t n = 0;
  while (EightOnPage(a + n) && EightOnPage(b + n)) {
    const uint64_t x = EightBytes(base, a + n);
    const uint64_t stop = (x ^ EightBytes(base, b + n)) | ZeroBytes(x);
    if (stop) return n + (uint32_t(std::countr_zero(stop)) >> 3);
    n += 8;
  }
  return n;
}
[[gnu::always_inline]] inline uint32_t SkipEqualText(const uint8_t* base, uint32_t a, uint32_t b) {
  if (__builtin_expect(EightOnPage(a) & EightOnPage(b), 1)) {
    const uint64_t x = EightBytes(base, a);
    const uint64_t stop = (x ^ EightBytes(base, b)) | ZeroBytes(x);
    if (__builtin_expect(stop != 0, 1)) return uint32_t(std::countr_zero(stop)) >> 3;
    return 8 + SkipEqualTextOn(base, a + 8, b + 8);
  }
  return 0;
}
// strlen: the turns before the one that meets the zero byte.
[[gnu::noinline]] inline uint32_t SkipText(const uint8_t* base, uint32_t a) {
  uint32_t n = 0;
  while (EightOnPage(a + n)) {
    const uint64_t stop = ZeroBytes(EightBytes(base, a + n));
    if (stop) return n + (uint32_t(std::countr_zero(stop)) >> 3);
    n += 8;
  }
  return n;
}
// memcmp: the turns before the one that meets a byte that differs, or the last of `left` (0: 2^32 turns, left alone).
[[gnu::noinline]] inline uint32_t SkipEqualBytes(const uint8_t* base, uint32_t a, uint32_t b, uint32_t left) {
  if (left == 0) return 0;
  const uint32_t most = left - 1;
  uint32_t n = 0;
  while (n < most && EightOnPage(a + n) && EightOnPage(b + n)) {
    const uint64_t stop = EightBytes(base, a + n) ^ EightBytes(base, b + n);
    n += stop ? uint32_t(std::countr_zero(stop)) >> 3 : 8u;
    if (stop) break;
  }
  return n < most ? n : most;
}
// Copies: how many of the next `most` bytes one store of 8, 4, 2 or 1 may take now; 0: the loop goes on alone (the
// destination less than eight bytes after the source, where the loop repeats what it just wrote; or a page's end).
[[gnu::always_inline]] inline uint32_t CopyStep(uint32_t d, uint32_t s, uint32_t most) {
  if (most == 0 || d - s < 8u || !EightOnPage(d) || !EightOnPage(s)) return 0;
  return most >= 8 ? 8 : most >= 4 ? 4 : most >= 2 ? 2 : 1;
}
// strcpy: the bytes before the zero byte among the eight at s (8: none there).
[[gnu::always_inline]] inline uint32_t TextStep(const uint8_t* base, uint32_t d, uint32_t s) {
  if (d - s < 8u || !EightOnPage(d) || !EightOnPage(s)) return 0;
  const uint64_t stop = ZeroBytes(EightBytes(base, s));
  return stop ? uint32_t(std::countr_zero(stop)) >> 3 : 8u;
}

}  // namespace rex::ppc

// The macros: registers by name, as the loop has them. CR: the condition field the loop's end sets and its way out in the
// middle does not (so it would hold the last whole turn's answer: equal, or not at the end yet).
#define REX_SKIP_STRCMP(A, B, CR)                                            \
  do {                                                                       \
    const uint32_t rex_n_ = rex::ppc::SkipEqualText(base, (A).u32, (B).u32); \
    if (rex_n_) {                                                            \
      (A).s64 += rex_n_;                                                     \
      (B).s64 += rex_n_;                                                     \
      (CR).compare<int32_t>(0, 0, xer);                                      \
    }                                                                        \
  } while (0)
#define REX_SKIP_STRLEN(A)                                     \
  do {                                                         \
    const uint32_t rex_n_ = rex::ppc::SkipText(base, (A).u32); \
    (A).s64 += rex_n_;                                         \
  } while (0)
#define REX_SKIP_MEMCMP(A, B, P, END, CR, T)                                                       \
  do {                                                                                             \
    const uint32_t rex_n_ = rex::ppc::SkipEqualBytes(base, (A).u32, (B).u32, (END).u32 - (P).u32); \
    if (rex_n_) {                                                                                  \
      (A).s64 += rex_n_;                                                                           \
      (B).s64 += rex_n_;                                                                           \
      (CR).compare<T>(T((P).u32), T((END).u32), xer);                                              \
    }                                                                                              \
  } while (0)
#define REX_SKIP_NAME_0(STORE, W) STORE##W
#define REX_SKIP_NAME_1(STORE, W) STORE##W##_C
#define REX_SKIP_STORE_(D, S, N, STORE, CARD, STOP)                                               \
  {                                                                                               \
    if ((N) == 8) REX_SKIP_NAME_##CARD(STORE, U64)((D).u32, 0, REX_LOAD_D_U64((S).u32, 0));       \
    else if ((N) == 4) REX_SKIP_NAME_##CARD(STORE, U32)((D).u32, 0, REX_LOAD_D_U32((S).u32, 0));  \
    else if ((N) == 2) REX_SKIP_NAME_##CARD(STORE, U16)((D).u32, 0, REX_LOAD_D_U16((S).u32, 0));  \
    else REX_SKIP_NAME_##CARD(STORE, U8)((D).u32, 0, REX_LOAD_D_U8((S).u32, 0));                  \
    STOP;                                                                                         \
    (S).s64 += (N);                                                                               \
    (D).s64 += (N);                                                                               \
  }
// Flat REX_LOAD_U*(ea) / REX_STORE_U*(ea, val) form (used by FH1-nx generated code).
#define REX_SKIP_STORE_FLAT_(D, S, N, STORE, STOP)                                      \
  {                                                                                     \
    if ((N) == 8) STORE##U64((D).u32, REX_LOAD_U64((S).u32));                           \
    else if ((N) == 4) STORE##U32((D).u32, REX_LOAD_U32((S).u32));                      \
    else if ((N) == 2) STORE##U16((D).u32, REX_LOAD_U16((S).u32));                      \
    else STORE##U8((D).u32, REX_LOAD_U8((S).u32));                                      \
    STOP;                                                                               \
    (S).s64 += (N);                                                                     \
    (D).s64 += (N);                                                                     \
  }
#define REX_SKIP_COPY(D, S, LEFT, STORE, CARD, STOP)                                                      \
  while (const uint32_t rex_n_ = rex::ppc::CopyStep((D).u32, (S).u32, (LEFT).u32 - ((LEFT).u32 != 0))) { \
    REX_SKIP_STORE_(D, S, rex_n_, STORE, CARD, STOP)                                                      \
    (LEFT).u64 -= rex_n_;                                                                                 \
  }
#define REX_SKIP_COPY_FLAT(D, S, LEFT, STORE, STOP)                                                       \
  while (const uint32_t rex_n_ = rex::ppc::CopyStep((D).u32, (S).u32, (LEFT).u32 - ((LEFT).u32 != 0))) { \
    REX_SKIP_STORE_FLAT_(D, S, rex_n_, STORE, STOP)                                                       \
    (LEFT).u64 -= rex_n_;                                                                                 \
  }
#define REX_SKIP_STRCPY(D, S, STORE, CARD, STOP)                                       \
  for (uint32_t rex_t_ = 8; rex_t_ == 8;) {                                            \
    rex_t_ = rex::ppc::TextStep(base, (D).u32, (S).u32);                               \
    for (uint32_t rex_m_ = rex_t_; rex_m_;) {                                          \
      const uint32_t rex_n_ = rex_m_ >= 8 ? 8 : rex_m_ >= 4 ? 4 : rex_m_ >= 2 ? 2 : 1; \
      REX_SKIP_STORE_(D, S, rex_n_, STORE, CARD, STOP)                                 \
      rex_m_ -= rex_n_;                                                                \
    }                                                                                  \
  }
#define REX_SKIP_STRCPY_FLAT(D, S, STORE, STOP)                                        \
  for (uint32_t rex_t_ = 8; rex_t_ == 8;) {                                            \
    rex_t_ = rex::ppc::TextStep(base, (D).u32, (S).u32);                               \
    for (uint32_t rex_m_ = rex_t_; rex_m_;) {                                          \
      const uint32_t rex_n_ = rex_m_ >= 8 ? 8 : rex_m_ >= 4 ? 4 : rex_m_ >= 2 ? 2 : 1; \
      REX_SKIP_STORE_FLAT_(D, S, rex_n_, STORE, STOP)                                  \
      rex_m_ -= rex_n_;                                                                \
    }                                                                                  \
  }
