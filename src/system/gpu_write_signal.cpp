#include <rex/system/gpu_write_signal.h>
#include <rex/platform.h>
#include <rex/cs_scheduler.h>

#include <atomic>
#include <condition_variable>
#include <mutex>

#if REX_PLATFORM_SWITCH
extern "C" {
bool RexSwitchWaitIfEqual(volatile uint32_t* word, uint32_t value, int64_t ns);
void RexSwitchWakeAddress(volatile uint32_t* word, int32_t count);
}
#endif

namespace rex::system {
namespace {

alignas(64) std::atomic<uint32_t> g_sequence{0};
// Waiters announce themselves before checking the sequence and the signal
// checks for them after bumping it (both sequentially consistent), so either
// the waiter sees the new sequence or the signal sees the waiter.
alignas(64) std::atomic<uint32_t> g_waiters{0};
#if !REX_PLATFORM_SWITCH
std::mutex g_mutex;
std::condition_variable g_condition;
#endif

}  // namespace

uint32_t GpuWriteSequence() { return g_sequence.load(std::memory_order_acquire); }

void SignalGpuWrite() {
  g_sequence.fetch_add(1, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (g_waiters.load(std::memory_order_relaxed) != 0) [[unlikely]] {
#if REX_PLATFORM_SWITCH
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));
    RexSwitchWakeAddress(reinterpret_cast<volatile uint32_t*>(&g_sequence), -1);
#else
    // A waiter between its check and its wait holds the mutex.
    { std::lock_guard<std::mutex> lock(g_mutex); }
    g_condition.notify_all();
#endif
  }
}

void WaitForGpuWrite(uint32_t seen, std::chrono::microseconds timeout) {
  if (cs_scheduler::InActor()) [[unlikely]] {
    const auto start = cs_scheduler::Now();
    const auto ns = uint64_t(timeout.count()) * 1000;
    while (g_sequence.load() == seen && cs_scheduler::Now() - start < ns)
      cs_scheduler::Point(seen, cs_scheduler::PointKind::kWait, true, 100000);
    return;
  }
#if REX_PLATFORM_SWITCH
  g_waiters.fetch_add(1, std::memory_order_seq_cst);
  if (g_sequence.load(std::memory_order_seq_cst) == seen) {
    const int64_t ns = timeout.count() > 0 ? int64_t(timeout.count()) * 1000 : 0;
    RexSwitchWaitIfEqual(reinterpret_cast<volatile uint32_t*>(&g_sequence), seen, ns);
  }
  g_waiters.fetch_sub(1, std::memory_order_relaxed);
#else
  std::unique_lock<std::mutex> lock(g_mutex);
  g_waiters.fetch_add(1);
  g_condition.wait_for(lock, timeout, [seen] { return g_sequence.load() != seen; });
  g_waiters.fetch_sub(1);
#endif
}

}  // namespace rex::system
