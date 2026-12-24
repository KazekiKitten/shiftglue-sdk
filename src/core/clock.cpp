/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2019 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <atomic>
#include <deque>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include <rex/chrono/clock.h>
#include <rex/cvar.h>
#include <rex/math.h>
#include <rex/perf/counter.h>
#include <rex/session_probe.h>
#include <rex/cs_scheduler.h>
#include <rex/sys_counters.h>

#if !defined(__SWITCH__)
// The runtime census (sys_counters.h): off the Switch, what REX_SYS_COUNT / REX_SYS_CENSUS count into.
namespace rex::syscount {
static std::atomic<uint64_t> g_census[kCensusCount]{};

namespace {
struct ExportEntry {
  const char* name;
  std::atomic<uint64_t> count{0};
};
std::mutex g_export_mutex;
std::deque<ExportEntry>& ExportEntries() {
  static std::deque<ExportEntry> entries;  // a deque: the counters never move
  return entries;
}
}  // namespace

std::atomic<uint64_t>* ExportCounter(const char* name) {
  std::lock_guard<std::mutex> lock(g_export_mutex);
  ExportEntry& entry = ExportEntries().emplace_back();
  entry.name = name;
  return &entry.count;
}

size_t ExportCensus(const char** names, uint64_t* counts, size_t capacity) {
  std::vector<std::pair<uint64_t, const char*>> all;
  {
    std::lock_guard<std::mutex> lock(g_export_mutex);
    for (const ExportEntry& entry : ExportEntries()) {
      const uint64_t n = entry.count.load(std::memory_order_relaxed);
      if (n) all.emplace_back(n, entry.name);
    }
  }
  std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  const size_t n = std::min(capacity, all.size());
  for (size_t i = 0; i < n; ++i) {
    names[i] = all[i].second;
    counts[i] = all[i].first;
  }
  return n;
}
void Census(unsigned id, uint64_t n) {
  if (id < kCensusCount)
    g_census[id].store(g_census[id].load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
}
uint64_t CensusRead(unsigned id) {
  return id < kCensusCount ? g_census[id].load(std::memory_order_relaxed) : 0;
}

namespace {
struct Site {
  std::atomic<uint64_t> address{0}, count{0};
};
constexpr size_t kSites = size_t(1) << 16;
Site g_sites[kSites];
std::atomic<bool> g_sites_on{false};
}  // namespace

void CensusSitesEnable(bool on) {
  g_sites_on.store(on, std::memory_order_relaxed);
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
void CensusSite(unsigned id) {
  Census(id, 1);
  if (!g_sites_on.load(std::memory_order_relaxed)) return;
#if defined(__clang__) || defined(__GNUC__)
  const uint64_t a = reinterpret_cast<uint64_t>(__builtin_return_address(0));
#else
  const uint64_t a = 1;
#endif
  size_t i = size_t((a * 0x9E3779B97F4A7C15ull) >> 48);
  for (size_t probe = 0; probe < 64; ++probe, i = (i + 1) & (kSites - 1)) {
    uint64_t have = g_sites[i].address.load(std::memory_order_relaxed);
    if (have == 0 && g_sites[i].address.compare_exchange_strong(have, a, std::memory_order_relaxed)) have = a;
    if (have == a) {
      g_sites[i].count.store(g_sites[i].count.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
      return;
    }
  }
}

size_t CensusSites(uint64_t* addresses, uint64_t* counts, size_t capacity) {
  size_t n = 0;
  for (size_t i = 0; i < kSites; ++i) {
    const uint64_t c = g_sites[i].count.load(std::memory_order_relaxed);
    if (!c) continue;
    const uint64_t a = g_sites[i].address.load(std::memory_order_relaxed);
    // Insertion into the list sorted by count, largest first.
    size_t at = n < capacity ? n : capacity;
    while (at > 0 && counts[at - 1] < c) --at;
    if (at >= capacity) continue;
    const size_t last = n < capacity ? n : capacity - 1;
    for (size_t k = last; k > at; --k) {
      addresses[k] = addresses[k - 1];
      counts[k] = counts[k - 1];
    }
    addresses[at] = a;
    counts[at] = c;
    if (n < capacity) ++n;
  }
  return n;
}
}  // namespace rex::syscount
#endif

REXCVAR_DEFINE_BOOL(clock_no_scaling, false, "Clock",
                    "Disable clock scaling (inverted: false = scaling enabled)");

REXCVAR_DEFINE_BOOL(clock_source_raw, false, "Clock", "Use raw clock source without scaling");

REXCVAR_DEFINE_BOOL(clock_nonblocking, true, "Clock",
                    "UpdateGuestClock never blocks on the clock mutex: a caller that finds another thread in the "
                    "middle of an update returns that thread's published count (equivalent to waiting for it "
                    "and reading the same value, without the wait). false = the original blocking path");

// ShiftGlue (Pinyon Shift): read by the vblank and presenter pacing (rex::thread::SleepUntil).
REXCVAR_DEFINE_BOOL(high_resolution_timer_waits, true, "Clock",
                    "Pace the guest vblank and host presentation with a high-resolution "
                    "waitable timer that learns its own overshoot and a short spin, instead of "
                    "a sleep and a 500 us yield spin")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace rex::chrono {

// Time scalar applied to all time operations.
double guest_time_scalar_ = 1.0;
// Tick frequency of guest.
uint64_t guest_tick_frequency_ = Clock::host_tick_frequency_platform();
// Base FILETIME of the guest system from app start.
uint64_t guest_system_time_base_ = Clock::QueryHostSystemTime();
// Combined time and frequency ratio between host and guest.
// Split in numerator (first) and denominator (second).
// Computed by RecomputeGuestTickScalar.
std::pair<uint64_t, uint64_t> guest_tick_ratio_ = std::make_pair(1, 1);

// Serializes rare epoch transitions (scalar/frequency/pause changes). Readers never take this mutex.
std::mutex tick_mutex_;

// FH1-nx (ShiftGlue's Clock::set_guest_time_paused, which its app calls while the window is in the background): while
// set, UpdateGuestClock advances no guest ticks.
std::atomic<bool> guest_time_paused_{false};

inline uint64_t ScaleTicks(uint64_t delta, uint64_t num, uint64_t den, uint64_t max_safe_delta) noexcept {
  if (num == den) {
    return delta;
  }
  if (delta <= max_safe_delta) [[likely]] {
    return (delta * num) / den;
  }
#if defined(__SIZEOF_INT128__) && !defined(_WIN32)  // clang on Windows links no __udivti3
  return static_cast<uint64_t>((static_cast<unsigned __int128>(delta) * num) / den);
#else
  return (delta / den) * num + ((delta % den) * num) / den;
#endif
}

// Lock-free seqlock epoch: stays read-only (Shared in L1 across all cores) during gameplay,
// eliminating mutex contention and cache-line bouncing on UpdateGuestClock (40k+ calls/sec).
// Atomic relaxed fields avoid C++ data-race UB while compiling to plain loads/stores on AArch64/x86-64.
struct alignas(64) GuestClockEpoch {
  std::atomic<uint64_t> seq{0};  // even = stable, odd = writer in progress
  std::atomic<uint64_t> host_base{0};
  std::atomic<uint64_t> guest_base{0};
  std::atomic<uint64_t> ratio_num{1};
  std::atomic<uint64_t> ratio_den{1};
  std::atomic<uint64_t> max_safe_delta{std::numeric_limits<uint64_t>::max()};
  std::atomic<uint64_t> paused{0};
  std::atomic<uint64_t> sys_num{1};
  std::atomic<uint64_t> sys_den{1};
  std::atomic<uint64_t> sys_max_safe{std::numeric_limits<uint64_t>::max()};

  GuestClockEpoch() {
    host_base.store(Clock::QueryHostTickCount(), std::memory_order_relaxed);
    uint64_t sn = 10000000;
    uint64_t sd = guest_tick_frequency_;
    if (sd == 0) {
      sd = 1;
    }
    reduce_fraction(sn, sd);
    sys_num.store(sn, std::memory_order_relaxed);
    sys_den.store(sd, std::memory_order_relaxed);
    sys_max_safe.store(sn ? std::numeric_limits<uint64_t>::max() / sn : std::numeric_limits<uint64_t>::max(),
                       std::memory_order_relaxed);
  }
};

GuestClockEpoch guest_clock_epoch_;

// Caller must hold tick_mutex_.
void PublishGuestClockEpochLocked(uint64_t new_num, uint64_t new_den, bool new_paused, uint64_t new_guest_freq) {
  if (new_den == 0) {
    new_den = 1;
  }
  uint64_t sn = 10000000;
  uint64_t sd = new_guest_freq ? new_guest_freq : 1;
  reduce_fraction(sn, sd);

  const uint64_t s = guest_clock_epoch_.seq.load(std::memory_order_relaxed);
  // Publish odd sequence BEFORE reading host tick count so any reader completing on the old epoch
  // sampled host_now <= now, preserving global monotonicity across epoch transitions.
  guest_clock_epoch_.seq.store(s + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);

  const uint64_t now = Clock::QueryHostTickCount();
  const uint64_t old_host = guest_clock_epoch_.host_base.load(std::memory_order_relaxed);
  const uint64_t old_guest = guest_clock_epoch_.guest_base.load(std::memory_order_relaxed);
  const uint64_t old_num = guest_clock_epoch_.ratio_num.load(std::memory_order_relaxed);
  const uint64_t old_den = guest_clock_epoch_.ratio_den.load(std::memory_order_relaxed);
  const uint64_t old_max = guest_clock_epoch_.max_safe_delta.load(std::memory_order_relaxed);
  const bool old_paused = guest_clock_epoch_.paused.load(std::memory_order_relaxed) != 0;

  const uint64_t delta = now > old_host ? now - old_host : 0;
  const uint64_t new_guest = old_paused ? old_guest : old_guest + ScaleTicks(delta, old_num, old_den, old_max);

  guest_clock_epoch_.host_base.store(now, std::memory_order_relaxed);
  guest_clock_epoch_.guest_base.store(new_guest, std::memory_order_relaxed);
  guest_clock_epoch_.ratio_num.store(new_num, std::memory_order_relaxed);
  guest_clock_epoch_.ratio_den.store(new_den, std::memory_order_relaxed);
  guest_clock_epoch_.max_safe_delta.store(
      new_num ? std::numeric_limits<uint64_t>::max() / new_num : std::numeric_limits<uint64_t>::max(),
      std::memory_order_relaxed);
  guest_clock_epoch_.paused.store(new_paused ? 1u : 0u, std::memory_order_relaxed);
  guest_clock_epoch_.sys_num.store(sn, std::memory_order_relaxed);
  guest_clock_epoch_.sys_den.store(sd, std::memory_order_relaxed);
  guest_clock_epoch_.sys_max_safe.store(
      sn ? std::numeric_limits<uint64_t>::max() / sn : std::numeric_limits<uint64_t>::max(),
      std::memory_order_relaxed);

  guest_clock_epoch_.seq.store(s + 2, std::memory_order_release);
}

void RecomputeGuestTickScalar() {
  // Create a rational number with numerator (first) and denominator (second)
  auto frac = std::make_pair(guest_tick_frequency_, Clock::QueryHostTickFrequency());
  // Doing it this way ensures we don't mess up our frequency scaling and
  // precisely controls the precision the guest_time_scalar_ can have.
  if (guest_time_scalar_ > 1.0) {
    frac.first *= static_cast<uint64_t>(guest_time_scalar_ * 10.0);
    frac.second *= 10;
  } else {
    frac.first *= 10;
    frac.second *= static_cast<uint64_t>(10.0 / guest_time_scalar_);
  }
  // Keep this a rational calculation and reduce the fraction
  reduce_fraction(frac);

  std::lock_guard<std::mutex> lock(tick_mutex_);
  guest_tick_ratio_ = frac;
  PublishGuestClockEpochLocked(frac.first, frac.second, guest_time_paused_.load(std::memory_order_relaxed),
                               guest_tick_frequency_);
}

// Update the guest timer for all threads (lock-free seqlock read).
uint64_t UpdateGuestClock() {
  if (cs_scheduler::Enabled()) [[unlikely]] {
    const auto ns = cs_scheduler::ClockRead(__builtin_return_address(0));
    return ns / 1000000000 * guest_tick_frequency_ +
           ns % 1000000000 * guest_tick_frequency_ / 1000000000;
  }
  if (REXCVAR_GET(clock_no_scaling)) [[unlikely]] {
    const uint64_t host_tick_count = Clock::QueryHostTickCount();
    return host_tick_count * guest_tick_ratio_.first / guest_tick_ratio_.second;
  }

#if !defined(__SWITCH__)
  REX_SYS_COUNT(rex::syscount::kClockCall, 1);
#endif
  for (;;) {
    const uint64_t s1 = guest_clock_epoch_.seq.load(std::memory_order_acquire);
    if (s1 & 1u) [[unlikely]] {
      continue;
    }
    const uint64_t host_base = guest_clock_epoch_.host_base.load(std::memory_order_relaxed);
    const uint64_t guest_base = guest_clock_epoch_.guest_base.load(std::memory_order_relaxed);
    const uint64_t ratio_num = guest_clock_epoch_.ratio_num.load(std::memory_order_relaxed);
    const uint64_t ratio_den = guest_clock_epoch_.ratio_den.load(std::memory_order_relaxed);
    const uint64_t max_safe = guest_clock_epoch_.max_safe_delta.load(std::memory_order_relaxed);
    const uint64_t paused = guest_clock_epoch_.paused.load(std::memory_order_relaxed);
    const uint64_t host_now = paused ? host_base : Clock::QueryHostTickCount();
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t s2 = guest_clock_epoch_.seq.load(std::memory_order_relaxed);
    if (s1 == s2) [[likely]] {
      if (paused || host_now <= host_base) {
        return guest_base;
      }
      return guest_base + ScaleTicks(host_now - host_base, ratio_num, ratio_den, max_safe);
    }
  }
}

// Offset of the current guest system file time relative to the guest base time.
inline uint64_t QueryGuestSystemTimeOffset() {
  if (cs_scheduler::Enabled()) [[unlikely]] {
    return cs_scheduler::ClockRead(__builtin_return_address(0)) / 100;
  }
  if (REXCVAR_GET(clock_no_scaling)) [[unlikely]] {
    return Clock::QueryHostSystemTime() - guest_system_time_base_;
  }

#if !defined(__SWITCH__)
  REX_SYS_COUNT(rex::syscount::kClockCall, 1);
#endif
  for (;;) {
    const uint64_t s1 = guest_clock_epoch_.seq.load(std::memory_order_acquire);
    if (s1 & 1u) [[unlikely]] {
      continue;
    }
    const uint64_t host_base = guest_clock_epoch_.host_base.load(std::memory_order_relaxed);
    const uint64_t guest_base = guest_clock_epoch_.guest_base.load(std::memory_order_relaxed);
    const uint64_t ratio_num = guest_clock_epoch_.ratio_num.load(std::memory_order_relaxed);
    const uint64_t ratio_den = guest_clock_epoch_.ratio_den.load(std::memory_order_relaxed);
    const uint64_t max_safe = guest_clock_epoch_.max_safe_delta.load(std::memory_order_relaxed);
    const uint64_t paused = guest_clock_epoch_.paused.load(std::memory_order_relaxed);
    const uint64_t sys_num = guest_clock_epoch_.sys_num.load(std::memory_order_relaxed);
    const uint64_t sys_den = guest_clock_epoch_.sys_den.load(std::memory_order_relaxed);
    const uint64_t sys_max = guest_clock_epoch_.sys_max_safe.load(std::memory_order_relaxed);
    const uint64_t host_now = paused ? host_base : Clock::QueryHostTickCount();
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t s2 = guest_clock_epoch_.seq.load(std::memory_order_relaxed);
    if (s1 == s2) [[likely]] {
      const uint64_t guest_tick_count =
          (paused || host_now <= host_base)
              ? guest_base
              : guest_base + ScaleTicks(host_now - host_base, ratio_num, ratio_den, max_safe);
      return ScaleTicks(guest_tick_count, sys_num, sys_den, sys_max);
    }
  }
}

uint64_t Clock::QueryHostTickFrequency() {
#if REX_CLOCK_RAW_AVAILABLE
  if (REXCVAR_GET(clock_source_raw)) {
    return host_tick_frequency_raw();
  }
#endif
  return host_tick_frequency_platform();
}
uint64_t Clock::QueryHostTickCount() {
#if REX_CLOCK_RAW_AVAILABLE
  if (REXCVAR_GET(clock_source_raw)) {
    return host_tick_count_raw();
  }
#endif
  return host_tick_count_platform();
}

double Clock::guest_time_scalar() {
  return guest_time_scalar_;
}

void Clock::set_guest_time_scalar(double scalar) {
  if (REXCVAR_GET(clock_no_scaling)) {
    return;
  }

  guest_time_scalar_ = scalar;
  RecomputeGuestTickScalar();
}

void Clock::set_guest_time_paused(bool paused) {
  if (REXCVAR_GET(clock_no_scaling)) {
    return;
  }
  std::lock_guard<std::mutex> lock(tick_mutex_);
  guest_time_paused_.store(paused, std::memory_order_relaxed);
  PublishGuestClockEpochLocked(guest_tick_ratio_.first, guest_tick_ratio_.second, paused, guest_tick_frequency_);
}

bool Clock::guest_time_paused() {
  return guest_time_paused_.load(std::memory_order_relaxed);
}

std::pair<uint64_t, uint64_t> Clock::guest_tick_ratio() {
  std::lock_guard<std::mutex> lock(tick_mutex_);
  return guest_tick_ratio_;
}

uint64_t Clock::guest_tick_frequency() {
  return session_probe::Enabled() ? session_probe::Scalar(session_probe::Kind::kPerformanceFrequency, session_probe::Site(__builtin_return_address(0)), guest_tick_frequency_, true) : guest_tick_frequency_;
}

void Clock::set_guest_tick_frequency(uint64_t frequency) {
  guest_tick_frequency_ = frequency;
  RecomputeGuestTickScalar();
}

uint64_t Clock::guest_system_time_base() {
  if (cs_scheduler::Enabled()) return cs_scheduler::Epoch();
  return session_probe::Enabled() ? session_probe::Scalar(session_probe::Kind::kHostEpoch, 0, guest_system_time_base_, true) : guest_system_time_base_;
}

void Clock::set_guest_system_time_base(uint64_t time_base) {
  guest_system_time_base_ = time_base;
}

uint64_t Clock::QueryGuestTickCount() {
  auto guest_tick_count = UpdateGuestClock();
  if (session_probe::Enabled())
    return session_probe::Scalar(session_probe::Kind::kTimebase, session_probe::Site(__builtin_return_address(0)), guest_tick_count, true);
  return guest_tick_count;
}

uint64_t Clock::QueryGuestSystemTime() {
  if (cs_scheduler::Enabled()) return cs_scheduler::Epoch() +
      cs_scheduler::ClockRead(__builtin_return_address(0)) / 100;
  if (REXCVAR_GET(clock_no_scaling)) {
    const auto now = Clock::QueryHostSystemTime();
    return session_probe::Enabled() ? session_probe::Scalar(session_probe::Kind::kSystemTime, session_probe::Site(__builtin_return_address(0)), now, true) : now;
  }

  auto guest_system_time_offset = QueryGuestSystemTimeOffset();
  const auto now = guest_system_time_base_ + guest_system_time_offset;
  return session_probe::Enabled() ? session_probe::Scalar(session_probe::Kind::kSystemTime, session_probe::Site(__builtin_return_address(0)), now, true) : now;
}

uint32_t Clock::QueryGuestUptimeMillis() {
  const auto value = static_cast<uint32_t>(std::min<uint64_t>(QueryGuestSystemTimeOffset() / 10000,
                                                  std::numeric_limits<uint32_t>::max()));
  return session_probe::Enabled() ? uint32_t(session_probe::Scalar(session_probe::Kind::kUptime, session_probe::Site(__builtin_return_address(0)), value, true)) : value;
}

void Clock::SetGuestSystemTime(uint64_t system_time) {
  if (REXCVAR_GET(clock_no_scaling)) {
    // Time is fixed to host time.
    return;
  }

  // Query the filetime offset to calculate a new base time.
  auto guest_system_time_offset = QueryGuestSystemTimeOffset();
  guest_system_time_base_ = system_time - guest_system_time_offset;
}

uint32_t Clock::ScaleGuestDurationMillis(uint32_t guest_ms) {
  if (REXCVAR_GET(clock_no_scaling)) {
    return guest_ms;
  }

  constexpr uint64_t max = std::numeric_limits<uint32_t>::max();

  if (guest_ms >= max) {
    return max;
  } else if (!guest_ms) {
    return 0;
  }
  uint64_t scaled_ms =
      static_cast<uint64_t>((static_cast<uint64_t>(guest_ms) * guest_time_scalar_));
  return static_cast<uint32_t>(std::min(scaled_ms, max));
}

int64_t Clock::ScaleGuestDurationFileTime(int64_t guest_file_time) {
  if (REXCVAR_GET(clock_no_scaling)) {
    return static_cast<uint64_t>(guest_file_time);
  }

  if (!guest_file_time) {
    return 0;
  } else if (guest_file_time > 0) {
    // Absolute time.
    uint64_t guest_time = Clock::QueryGuestSystemTime();
    int64_t relative_time = guest_file_time - static_cast<int64_t>(guest_time);
    int64_t scaled_time = static_cast<int64_t>(relative_time * guest_time_scalar_);
    return static_cast<int64_t>(guest_time) + scaled_time;
  } else {
    // Relative time.
    uint64_t scaled_file_time =
        static_cast<uint64_t>((static_cast<uint64_t>(guest_file_time) * guest_time_scalar_));
    // TODO(benvanik): check for overflow?
    return scaled_file_time;
  }
}

void Clock::ScaleGuestDurationTimeval(int32_t* tv_sec, int32_t* tv_usec) {
  if (REXCVAR_GET(clock_no_scaling)) {
    return;
  }

  uint64_t scaled_sec = static_cast<uint64_t>(static_cast<uint64_t>(*tv_sec) * guest_time_scalar_);
  uint64_t scaled_usec =
      static_cast<uint64_t>(static_cast<uint64_t>(*tv_usec) * guest_time_scalar_);
  if (scaled_usec > std::numeric_limits<uint32_t>::max()) {
    uint64_t overflow_sec = scaled_usec / 1000000;
    scaled_usec -= overflow_sec * 1000000;
    scaled_sec += overflow_sec;
  }
  *tv_sec = int32_t(scaled_sec);
  *tv_usec = int32_t(scaled_usec);
}

}  // namespace rex::chrono
