// renut-ultimate (2026-12-13, game-code idea 207): the 360 compiler's interlocked loops (lwarx; addi; stwcx.; bne-) as one pair
// of exclusives. tools/interlocked.py writes REX_INTERLOCKED_ADD / _SET in their place, the old statements behind #else.
//
// Ported to sdk-fh1nx (Wave 7-2): added kRelease template parameter so FH1-nx's std::memory_order_acq_rel CAS uses
// exact ldaxr + stlxr acquire-release ordering.
#pragma once

#include <cstdint>

#if defined(__aarch64__) && !defined(REX_GUEST_CAS_LEGACY) && !defined(REX_GUEST_CAS_SEQ_CST) && !defined(REX_NX_CENSUS_ON) && \
    !defined(REX_INTERLOCKED_OFF)
#define REX_INTERLOCKED 1

#ifndef REX_GUEST_CAS_ORDER
#define REX_GUEST_CAS_ORDER __ATOMIC_ACQ_REL
#endif

namespace rex::ppc {

#define REX_IL_ASM_(LOAD, STORE, OP)                                                                                        \
  __asm__ __volatile__("prfm pstl1keep, %3\n1:\t" LOAD " %w0, %3\n\trev %w1, %w0\n\t" OP " %w1, %w1, %w4\n\trev %w1, %w1\n\t" \
                       STORE " %w2, %w1, %3\n\tcbnz %w2, 1b"                                                                \
                       : "=&r"(old), "=&r"(sum), "=&r"(failed), "+Q"(*p)                                                    \
                       : "rI"(k)                                                                                            \
                       : "memory")
template <bool kAcquire, bool kSub, bool kRelease = false>
[[gnu::always_inline]] inline uint32_t InterlockedAdd(uint32_t* p, uint32_t k) {
  uint32_t old, sum, failed;
  if constexpr (kAcquire && kRelease && kSub) REX_IL_ASM_("ldaxr", "stlxr", "sub");
  else if constexpr (kAcquire && kRelease) REX_IL_ASM_("ldaxr", "stlxr", "add");
  else if constexpr (kAcquire && kSub) REX_IL_ASM_("ldaxr", "stxr", "sub");
  else if constexpr (kAcquire) REX_IL_ASM_("ldaxr", "stxr", "add");
  else if constexpr (kSub) REX_IL_ASM_("ldxr", "stxr", "sub");
  else REX_IL_ASM_("ldxr", "stxr", "add");
  return old;
}
#undef REX_IL_ASM_

// Game-code idea 253 (2026-12-14): both values out of the loop that makes them, the word before (its 32 bits, the rest zero) and
// the sum (all 64 bits, as addi gives it).
struct InterlockedPair {
  uint64_t before, sum;
};
#define REX_IL_ASM_(LOAD, STORE, OP)                                                                                         \
  __asm__ __volatile__("prfm pstl1keep, %4\n1:\t" LOAD " %w0, %4\n\trev %w0, %w0\n\t" OP " %x1, %x0, %x5\n\trev %w2, %w1\n\t" \
                       STORE " %w3, %w2, %4\n\tcbnz %w3, 1b"                                                                 \
                       : "=&r"(out.before), "=&r"(out.sum), "=&r"(stored), "=&r"(failed), "+Q"(*p)                           \
                       : "rI"(k)                                                                                             \
                       : "memory")
template <bool kAcquire, bool kSub, bool kRelease = false>
[[gnu::always_inline]] inline InterlockedPair InterlockedAddBoth(uint32_t* p, uint64_t k) {
  InterlockedPair out;
  uint32_t stored, failed;
  if constexpr (kAcquire && kRelease && kSub) REX_IL_ASM_("ldaxr", "stlxr", "sub");
  else if constexpr (kAcquire && kRelease) REX_IL_ASM_("ldaxr", "stlxr", "add");
  else if constexpr (kAcquire && kSub) REX_IL_ASM_("ldaxr", "stxr", "sub");
  else if constexpr (kAcquire) REX_IL_ASM_("ldaxr", "stxr", "add");
  else if constexpr (kSub) REX_IL_ASM_("ldxr", "stxr", "sub");
  else REX_IL_ASM_("ldxr", "stxr", "add");
  return out;
}
#undef REX_IL_ASM_

// The word before; `to` (as it shall lie in memory, big-endian) is stored.
template <bool kAcquire, bool kRelease = false>
[[gnu::always_inline]] inline uint32_t InterlockedSet(uint32_t* p, uint32_t to) {
  uint32_t old, failed;
  if constexpr (kAcquire && kRelease)
    __asm__ __volatile__("prfm pstl1keep, %2\n1:\tldaxr %w0, %2\n\tstlxr %w1, %w3, %2\n\tcbnz %w1, 1b"
                         : "=&r"(old), "=&r"(failed), "+Q"(*p)
                         : "r"(to)
                         : "memory");
  else if constexpr (kAcquire)
    __asm__ __volatile__("prfm pstl1keep, %2\n1:\tldaxr %w0, %2\n\tstxr %w1, %w3, %2\n\tcbnz %w1, 1b"
                         : "=&r"(old), "=&r"(failed), "+Q"(*p)
                         : "r"(to)
                         : "memory");
  else
    __asm__ __volatile__("prfm pstl1keep, %2\n1:\tldxr %w0, %2\n\tstxr %w1, %w3, %2\n\tcbnz %w1, 1b"
                         : "=&r"(old), "=&r"(failed), "+Q"(*p)
                         : "r"(to)
                         : "memory");
  return old;
}

}  // namespace rex::ppc

#define REX_INTERLOCKED_ACQUIRE_ (REX_GUEST_CAS_ORDER != __ATOMIC_RELAXED)
#define REX_INTERLOCKED_RELEASE_ (REX_GUEST_CAS_ORDER == __ATOMIC_ACQ_REL || REX_GUEST_CAS_ORDER == __ATOMIC_RELEASE)

#if !defined(REX_INTERLOCKED_SUM_AGAIN)
#define REX_INTERLOCKED_ADD(T, S, RES, EA, K, CARD)                                                                       \
  do {                                                                                                                    \
    const uint32_t rex_il_ea_ = (EA);                                                                                     \
    const int64_t rex_il_k_ = (int64_t)(K);                                                                               \
    uint32_t* const rex_il_p_ = reinterpret_cast<uint32_t*>(REX_RAW_ADDR(rex_il_ea_));                                    \
    CARD(rex_il_ea_);                                                                                                     \
    const rex::ppc::InterlockedPair rex_il_o_ =                                                                           \
        __builtin_constant_p(rex_il_k_) && rex_il_k_ < 0                                                                  \
            ? rex::ppc::InterlockedAddBoth<REX_INTERLOCKED_ACQUIRE_, true, REX_INTERLOCKED_RELEASE_>(                     \
                  rex_il_p_, (uint64_t)-rex_il_k_)                                                                        \
            : rex::ppc::InterlockedAddBoth<REX_INTERLOCKED_ACQUIRE_, false, REX_INTERLOCKED_RELEASE_>(                    \
                  rex_il_p_, (uint64_t)rex_il_k_);                                                                        \
    (RES).u32 = __builtin_bswap32((uint32_t)rex_il_o_.before);                                                            \
    (T).u64 = rex_il_o_.before;                                                                                           \
    (S).u64 = rex_il_o_.sum;                                                                                              \
    (void)(RES);                                                                                                          \
  } while (0)
#else
#define REX_INTERLOCKED_ADD(T, S, RES, EA, K, CARD)                                                                       \
  do {                                                                                                                    \
    const uint32_t rex_il_ea_ = (EA);                                                                                     \
    const int64_t rex_il_k_ = (int64_t)(K);                                                                               \
    uint32_t* const rex_il_p_ = reinterpret_cast<uint32_t*>(REX_RAW_ADDR(rex_il_ea_));                                    \
    CARD(rex_il_ea_);                                                                                                     \
    if (__builtin_constant_p(rex_il_k_) && rex_il_k_ < 0)                                                                 \
      (RES).u32 = rex::ppc::InterlockedAdd<REX_INTERLOCKED_ACQUIRE_, true, REX_INTERLOCKED_RELEASE_>(                     \
          rex_il_p_, (uint32_t)-rex_il_k_);                                                                               \
    else                                                                                                                  \
      (RES).u32 = rex::ppc::InterlockedAdd<REX_INTERLOCKED_ACQUIRE_, false, REX_INTERLOCKED_RELEASE_>(                    \
          rex_il_p_, (uint32_t)rex_il_k_);                                                                                \
    (T).u64 = __builtin_bswap32((RES).u32);                                                                               \
    (S).s64 = (T).s64 + rex_il_k_;                                                                                        \
  } while (0)
#endif

#define REX_INTERLOCKED_SET(T, RES, EA, V, CARD)                                                                          \
  do {                                                                                                                    \
    const uint32_t rex_il_ea_ = (EA);                                                                                     \
    uint32_t* const rex_il_p_ = reinterpret_cast<uint32_t*>(REX_RAW_ADDR(rex_il_ea_));                                    \
    CARD(rex_il_ea_);                                                                                                     \
    (RES).u32 = rex::ppc::InterlockedSet<REX_INTERLOCKED_ACQUIRE_, REX_INTERLOCKED_RELEASE_>(                             \
        rex_il_p_, __builtin_bswap32((uint32_t)(V)));                                                                     \
    (T).u64 = __builtin_bswap32((RES).u32);                                                                               \
  } while (0)

#define REX_INTERLOCKED_SOON(EA) __asm__ __volatile__("prfm pstl1keep, %0" : : "Q"(*reinterpret_cast<const uint32_t*>(REX_RAW_ADDR(EA))))
#endif
#if !defined(REX_INTERLOCKED_SOON)
#define REX_INTERLOCKED_SOON(EA) ((void)0)
#endif
