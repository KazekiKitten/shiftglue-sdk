/**
 * @file        rex/thread/fiber.h
 * @brief       Host OS fiber primitive for cooperative context switching
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <rex/platform.h>
#include <cstddef>

// Linux and Android on x86-64 and AArch64 switch fibers with a few
// instructions of their own (fiber_posix.cpp) instead of ucontext: Android's
// libc has no makecontext or swapcontext, and glibc's swapcontext makes a
// sigprocmask system call on every switch. Other POSIX targets (macOS) keep
// ucontext. Defining REX_FIBER_STACK_SWITCH to 0 forces ucontext. FH1-nx: not
// on the Switch, which platform.h also marks Linux and which has its own
// switch (fiber_switch.cpp).
#ifndef REX_FIBER_STACK_SWITCH
#if REX_PLATFORM_LINUX && !REX_PLATFORM_SWITCH && (REX_ARCH_AMD64 || REX_ARCH_ARM64)
#define REX_FIBER_STACK_SWITCH 1
#else
#define REX_FIBER_STACK_SWITCH 0
#endif
#endif

// Switch goes before Linux on purpose: platform.h turns on both, and
// Horizon has no <ucontext.h>.
#if REX_PLATFORM_SWITCH
#include <cstdint>
#include <vector>
#elif REX_PLATFORM_LINUX || REX_PLATFORM_MAC
#if !REX_FIBER_STACK_SWITCH
#if REX_PLATFORM_MAC && !defined(_XOPEN_SOURCE)
// Darwin hides the deprecated ucontext APIs unless _XOPEN_SOURCE is defined
// before including <ucontext.h>.
#define _XOPEN_SOURCE 700
#endif
#include <ucontext.h>
#endif
#include <cstdint>
#include <vector>
#endif

#if REX_PLATFORM_SWITCH
/// First C++ code that runs on a new Horizon fiber. It is called by the
/// assembly trampoline in fiber_switch.cpp, and never returns.
extern "C" [[noreturn]] void rex_fiber_trampoline(void);
#endif

namespace rex::thread {

/// Host OS fiber primitive.
/// Each guest fiber gets one Fiber. Switching preserves the entire C++ call
/// stack, so mid-function resume works without any LR lookup.
struct Fiber {
  /// Convert the calling thread into a fiber.
  /// Must be called once on a thread before any SwitchTo.
  /// Returns a handle for the thread's current execution context.
  static Fiber* ConvertCurrentThread();

  /// Create a new fiber with its own host stack.
  /// entry(arg) is called when the fiber is first switched to.
  static Fiber* Create(size_t stack_size, void (*entry)(void*), void* arg);

  /// Suspend the current fiber and resume target.
  /// Returns when another fiber calls SwitchTo back to this one.
  static void SwitchTo(Fiber* target);

  /// Destroy this fiber. Must not be called while it is executing.
  void Destroy();

  /// Returns the fiber currently executing on this thread, or nullptr.
  static Fiber* Current() { return tls_current_; }

 private:
  static thread_local Fiber* tls_current_;

#if REX_PLATFORM_WIN32
  void* handle_ = nullptr;
  bool is_thread_fiber_ = false;
#elif REX_PLATFORM_SWITCH
 public:
  /// Registers AAPCS64 requires the callee to preserve. They are all that needs saving in a
  /// cooperative context switch: the compiler has already saved the volatile ones before calling
  /// SwitchTo.
  ///
  /// The order matters: fiber_switch.cpp reads it from assembly at fixed offsets, and checks with
  /// static_assert that it has not moved.
  struct Context {
    uint64_t x19, x20, x21, x22, x23, x24, x25, x26, x27, x28;
    uint64_t fp;   // x29
    uint64_t lr;   // x30, where ret jumps to
    uint64_t sp;
    uint64_t d8, d9, d10, d11, d12, d13, d14, d15;  // only the low 64 bits
  };

 private:
  Context context_{};
  std::vector<uint8_t> stack_;
  void (*entry_)(void*) = nullptr;
  void* arg_ = nullptr;
  bool is_thread_fiber_ = false;

  friend void ::rex_fiber_trampoline(void);
#elif REX_PLATFORM_LINUX || REX_PLATFORM_MAC
#if REX_FIBER_STACK_SWITCH
  // The suspended fiber's stack pointer, where the switch saved its
  // callee-saved registers and floating-point control state.
  void* stack_pointer_ = nullptr;
#else
  ucontext_t context_{};
#endif
  std::vector<uint8_t> stack_;
  void (*entry_)(void*) = nullptr;
  void* arg_ = nullptr;
  bool is_thread_fiber_ = false;

#if !REX_FIBER_STACK_SWITCH
  static void Trampoline();
#endif
#endif
};

}  // namespace rex::thread
