/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <chrono>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <rex/chrono/clock.h>
#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/session_probe.h>
#include <rex/stream.h>
#include <rex/system/kernel_state.h>
#include <rex/system/util/string_utils.h>  // For TranslateAnsiStringAddress
#include <rex/system/xobject.h>
// #include <rex/kernel/xboxkrnl/private.h>  // TODO: JIT only
#include <rex/system/xenumerator.h>
#include <rex/system/xevent.h>
#include <rex/system/xfile.h>
#include <rex/system/xmodule.h>
#include <rex/system/xmutant.h>
#include <rex/system/xnotifylistener.h>
#include <rex/system/xsemaphore.h>
#include <rex/system/xsymboliclink.h>
#include <rex/system/xthread.h>

namespace rex::system {

namespace {
// On Horizon (Switch), MaybeYield() invokes svcSleepThread(-1) + memory barrier.
// A wait with timeout_ms > 0 already slept in the kernel; yielding again is pure
// overhead. For non-blocking polls (timeout == 0), yield every 8th consecutive
// timeout so tight spin-wait loops still yield to same-core threads while single
// non-blocking polls avoid kernel traps.
thread_local uint32_t g_zero_timeout_streak = 0;

inline void NoteWaitCompleted() {
  g_zero_timeout_streak = 0;
}

inline void MaybeYieldOnWaitTimeout(std::chrono::milliseconds timeout_ms) {
#if defined(__SWITCH__)
  if (timeout_ms.count() > 0) {
    g_zero_timeout_streak = 0;
    return;
  }
  if ((++g_zero_timeout_streak & 7u) == 0u) {
    rex::thread::MaybeYield();
  }
#else
  (void)timeout_ms;
  rex::thread::MaybeYield();
#endif
}
}  // namespace

XObject::XObject(Type type) : kernel_state_(nullptr), pointer_ref_count_(1), type_(type) {
  handles_.reserve(10);
}

XObject::XObject(KernelState* kernel_state, Type type)
    : kernel_state_(kernel_state),
      type_(type),
      pointer_ref_count_(1),
      guest_object_ptr_(0),
      allocated_guest_object_(false) {
  handles_.reserve(10);

  // TODO: Assert kernel_state != nullptr in this constructor.
  if (kernel_state) {
    kernel_state->object_table()->AddHandle(this, nullptr);
  }
}

XObject::~XObject() {
  // TODO: these are being asserted true... find out why
  // assert_true(handles_.empty());
  // assert_zero(pointer_ref_count_);

  if (allocated_guest_object_) {
    uint32_t ptr = guest_object_ptr_ - sizeof(X_OBJECT_HEADER);
    auto header = memory()->TranslateVirtual<X_OBJECT_HEADER*>(ptr);

    // Free the object creation info
    if (header->object_type_ptr) {
      memory()->SystemHeapFree(header->object_type_ptr);
    }

    memory()->SystemHeapFree(ptr);
  }
}

rex::Runtime* XObject::emulator() const {
  return kernel_state_->emulator_;
}
KernelState* XObject::kernel_state() const {
  return kernel_state_;
}
rex::memory::Memory* XObject::memory() const {
  return kernel_state_->memory();
}

XObject::Type XObject::type() const {
  return type_;
}

void XObject::RetainHandle() {
  kernel_state_->object_table()->RetainHandle(handles_[0]);
}

bool XObject::ReleaseHandle() {
  // FIXME: Return true when handle is actually released.
  return kernel_state_->object_table()->ReleaseHandle(handles_[0]) == X_STATUS_SUCCESS;
}

X_STATUS XObject::Delete() {
  if (kernel_state_ == nullptr) {
    // Fake return value for api-scanner
    return X_STATUS_SUCCESS;
  } else {
    if (!name_.empty()) {
      kernel_state_->object_table()->RemoveNameMapping(name_);
    }
    return kernel_state_->object_table()->RemoveHandle(handles_[0]);
  }
}

bool XObject::SaveObject(stream::ByteStream* stream) {
  stream->Write<uint32_t>(allocated_guest_object_);
  stream->Write<uint32_t>(guest_object_ptr_);

  stream->Write(uint32_t(handles_.size()));
  stream->Write(&handles_[0], handles_.size() * sizeof(X_HANDLE));

  return true;
}

bool XObject::RestoreObject(stream::ByteStream* stream) {
  allocated_guest_object_ = stream->Read<uint32_t>() > 0;
  guest_object_ptr_ = stream->Read<uint32_t>();

  handles_.resize(stream->Read<uint32_t>());
  stream->Read(&handles_[0], handles_.size() * sizeof(X_HANDLE));

  // Restore our pointer to our handles in the object table.
  for (size_t i = 0; i < handles_.size(); i++) {
    kernel_state_->object_table()->RestoreHandle(handles_[i], this);
  }

  return true;
}

object_ref<XObject> XObject::Restore(KernelState* kernel_state, Type type,
                                     stream::ByteStream* stream) {
  switch (type) {
    case Type::Enumerator:
      break;
    case Type::Event:
      return XEvent::Restore(kernel_state, stream);
    case Type::File:
      return XFile::Restore(kernel_state, stream);
    case Type::IOCompletion:
      break;
    case Type::Module:
      return XModule::Restore(kernel_state, stream);
    case Type::Mutant:
      return XMutant::Restore(kernel_state, stream);
    case Type::NotifyListener:
      return XNotifyListener::Restore(kernel_state, stream);
    case Type::Semaphore:
      return XSemaphore::Restore(kernel_state, stream);
    case Type::Session:
      break;
    case Type::Socket:
      break;
    case Type::SymbolicLink:
      return XSymbolicLink::Restore(kernel_state, stream);
    case Type::Thread:
      return XThread::Restore(kernel_state, stream);
    case Type::Timer:
      break;
    case Type::Undefined:
      break;
  }

  assert_always("No restore handler exists for this object!");
  return nullptr;
}

void XObject::SetAttributes(uint32_t obj_attributes_ptr) {
  if (!obj_attributes_ptr) {
    return;
  }

  auto name = util::TranslateAnsiStringAddress(
      memory(),
      memory::load_and_swap<uint32_t>(memory()->TranslateVirtual(obj_attributes_ptr + 4)));
  if (!name.empty()) {
    name_ = std::string(name);
    kernel_state_->object_table()->AddNameMapping(name_, handles_[0]);
  }
}

uint32_t XObject::TimeoutTicksToMs(int64_t timeout_ticks) {
  if (timeout_ticks > 0) {
    // Absolute time, based on January 1, 1601.
    // TODO(benvanik): convert time to relative time.
    assert_always();
    return 0;
  } else if (timeout_ticks < 0) {
    // Relative time.
    return (uint32_t)(-timeout_ticks / 10000);  // Ticks -> MS
  } else {
    return 0;
  }
}

// FH1-nx (2026-11-14, switch_log_waits): what each thread waits on. The game's three threads are each ~45 % idle in a
// heavy race while nothing is at 100 %, and the stacks of recompiled code are flat, so the profiler cannot say which wait
// it is. Per thread, per object: every 10 s the threads that waited at least 300 ms in all log the top three objects
// (handle, guest address, type, number of waits, total and longest).
REXCVAR_DEFINE_BOOL(switch_log_waits, false, "Switch",
                    "Log, every 10 s, the objects the threads of switch_log_waits_threads spent their waits on "
                    "(profiling)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(switch_log_waits_threads, "Guest 8255AE10,Guest 825A6320,GPU", "Switch",
                      "switch_log_waits: the threads logged, by the start of their names, comma separated")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
extern "C" const char* RexThreadDiagName();  // xthread.cpp
namespace {
struct WaitStat {
  uint64_t n = 0, ns = 0, max = 0;
  uint32_t guest = 0, type = 0;
};
struct WaitLog {
  std::unordered_map<uint32_t, WaitStat> by_handle;
  std::chrono::steady_clock::time_point window{};
  uint64_t total_ns = 0;
};
thread_local WaitLog t_wait_log;

// Whether this thread is one of switch_log_waits_threads (decided at its first wait).
bool LoggedThread() {
  thread_local int logged = -1;
  if (logged < 0) {
    logged = 0;
    const std::string_view name = RexThreadDiagName();
    const std::string list = REXCVAR_GET(switch_log_waits_threads);
    for (size_t at = 0; at < list.size();) {
      const size_t end = std::min(list.find(',', at), list.size());
      if (end > at && name.starts_with(std::string_view(list).substr(at, end - at))) logged = 1;
      at = end + 1;
    }
  }
  return logged == 1;
}

void NoteWait(uint32_t handle, uint32_t guest, uint32_t type, uint64_t ns) {
  if (!LoggedThread()) return;
  WaitLog& log = t_wait_log;
  const auto now = std::chrono::steady_clock::now();
  if (log.window == std::chrono::steady_clock::time_point{}) {
    log.window = now;
  }
  WaitStat& st = log.by_handle[handle];
  ++st.n;
  st.ns += ns;
  st.max = std::max(st.max, ns);
  st.guest = guest;
  st.type = type;
  log.total_ns += ns;
  if (now - log.window < std::chrono::seconds(10)) {
    return;
  }
  if (log.total_ns >= 300ull * 1000000) {
    std::vector<std::pair<uint32_t, WaitStat>> rows(log.by_handle.begin(), log.by_handle.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
    const double window_ms = std::chrono::duration<double, std::milli>(now - log.window).count();
    std::string text;
    for (size_t i = 0; i < rows.size() && i < 3; ++i) {
      const WaitStat& r = rows[i].second;
      text += fmt::format(" | handle {:X} (object {:08X}, type {}): {} waits, {:.0f} ms, longest {:.1f} ms", rows[i].first,
                          r.guest, r.type, r.n, double(r.ns) / 1e6, double(r.max) / 1e6);
    }
    REXSYS_INFO("[waits] {}: {:.0f} ms of {:.0f} ms waiting{}", RexThreadDiagName(), double(log.total_ns) / 1e6,
                window_ms, text);
  }
  log.by_handle.clear();
  log.total_ns = 0;
  log.window = now;
}
}  // namespace

X_STATUS XObject::Wait(uint32_t wait_reason, uint32_t processor_mode, uint32_t alertable,
                       uint64_t* opt_timeout) {
  session_probe::SyncBoundary trace(session_probe::ObjectKey(this), opt_timeout ? *opt_timeout : UINT64_MAX);
  auto wait_handle = GetWaitHandle();
  if (!wait_handle) {
    // Object doesn't support waiting.
    return trace.Finish(X_STATUS_SUCCESS);
  }

  auto timeout_ms = opt_timeout ? std::chrono::milliseconds(chrono::Clock::ScaleGuestDurationMillis(
                                      TimeoutTicksToMs(*opt_timeout)))
                                : std::chrono::milliseconds::max();

  XThread::CheckTitleTermination();
  // Read at every wait (a cvar read): a wait before the toml is loaded must not decide it for the run.
  const bool log_waits = REXCVAR_GET(switch_log_waits);
  const auto wait_start = log_waits ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (trace.expected) {
    if (*trace.expected == X_STATUS_TIMEOUT) {
      rex::thread::MaybeYield();
      return trace.Finish(X_STATUS_TIMEOUT);
    }
    timeout_ms = std::chrono::milliseconds::max();
    alertable = *trace.expected == X_STATUS_USER_APC;
  }
  auto result = rex::thread::Wait(wait_handle, alertable ? true : false, timeout_ms);
  if (log_waits) {
    NoteWait(handle(), guest_object(), uint32_t(type()),
             uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait_start)
                          .count()));
  }
  XThread::CheckTitleTermination();
  switch (result) {
    case rex::thread::WaitResult::kSuccess:
      NoteWaitCompleted();
      WaitCallback();
      return trace.Finish(X_STATUS_SUCCESS);
    case rex::thread::WaitResult::kUserCallback:
      NoteWaitCompleted();
      // Or X_STATUS_ALERTED?
      return trace.Finish(X_STATUS_USER_APC);
    case rex::thread::WaitResult::kTimeout:
      MaybeYieldOnWaitTimeout(timeout_ms);
      return trace.Finish(X_STATUS_TIMEOUT);
    default:
    case rex::thread::WaitResult::kAbandoned:
    case rex::thread::WaitResult::kFailed:
      NoteWaitCompleted();
      return trace.Finish(X_STATUS_ABANDONED_WAIT_0);
  }
}

X_STATUS XObject::SignalAndWait(XObject* signal_object, XObject* wait_object, uint32_t wait_reason,
                                uint32_t processor_mode, uint32_t alertable,
                                uint64_t* opt_timeout) {
  const uint64_t identities[] = {session_probe::ObjectKey(signal_object), session_probe::ObjectKey(wait_object)};
  session_probe::SyncBoundary trace(session_probe::Digest(identities, sizeof(identities)),
                                    opt_timeout ? *opt_timeout : UINT64_MAX);
  auto timeout_ms = opt_timeout ? std::chrono::milliseconds(chrono::Clock::ScaleGuestDurationMillis(
                                      TimeoutTicksToMs(*opt_timeout)))
                                : std::chrono::milliseconds::max();

  if (trace.expected && *trace.expected != X_STATUS_TIMEOUT) {
    timeout_ms = std::chrono::milliseconds::max();
    alertable = *trace.expected == X_STATUS_USER_APC;
  }

  auto result =
      rex::thread::SignalAndWait(signal_object->GetWaitHandle(), wait_object->GetWaitHandle(),
                                 alertable ? true : false, timeout_ms);
  switch (result) {
    case rex::thread::WaitResult::kSuccess:
      NoteWaitCompleted();
      wait_object->WaitCallback();
      return trace.Finish(X_STATUS_SUCCESS);
    case rex::thread::WaitResult::kUserCallback:
      NoteWaitCompleted();
      // Or X_STATUS_ALERTED?
      return trace.Finish(X_STATUS_USER_APC);
    case rex::thread::WaitResult::kTimeout:
      MaybeYieldOnWaitTimeout(timeout_ms);
      return trace.Finish(X_STATUS_TIMEOUT);
    default:
    case rex::thread::WaitResult::kAbandoned:
    case rex::thread::WaitResult::kFailed:
      NoteWaitCompleted();
      return trace.Finish(X_STATUS_ABANDONED_WAIT_0);
  }
}

X_STATUS XObject::WaitMultiple(uint32_t count, XObject** objects, uint32_t wait_type,
                               uint32_t wait_reason, uint32_t processor_mode, uint32_t alertable,
                               uint64_t* opt_timeout) {
  uint64_t key = (uint64_t(wait_type) << 32) | count;
  if (session_probe::Enabled()) {
    for (uint32_t i = 0; i < count; ++i) key = (key ^ session_probe::ObjectKey(objects[i])) * UINT64_C(1099511628211);
  }
  session_probe::SyncBoundary trace(key, opt_timeout ? *opt_timeout : UINT64_MAX);
  constexpr size_t kStackWaitHandles = 64;
  rex::thread::WaitHandle* stack_handles[kStackWaitHandles];
  std::vector<rex::thread::WaitHandle*> heap_handles;
  rex::thread::WaitHandle** wait_handles = stack_handles;
  if (count > kStackWaitHandles) [[unlikely]] {
    heap_handles.resize(count);
    wait_handles = heap_handles.data();
  }
  for (size_t i = 0; i < count; ++i) {
    wait_handles[i] = objects[i]->GetWaitHandle();
    assert_not_null(wait_handles[i]);
  }

  auto timeout_ms = opt_timeout ? std::chrono::milliseconds(chrono::Clock::ScaleGuestDurationMillis(
                                      TimeoutTicksToMs(*opt_timeout)))
                                : std::chrono::milliseconds::max();

  XThread::CheckTitleTermination();
  if (trace.expected) {
    if (*trace.expected == X_STATUS_TIMEOUT) {
      rex::thread::MaybeYield();
      return trace.Finish(X_STATUS_TIMEOUT);
    }
    timeout_ms = std::chrono::milliseconds::max();
    alertable = *trace.expected == X_STATUS_USER_APC;
    if (wait_type && *trace.expected < count) {
      auto result = rex::thread::Wait(wait_handles[*trace.expected], false, timeout_ms);
      XThread::CheckTitleTermination();
      if (result == rex::thread::WaitResult::kSuccess) {
        objects[*trace.expected]->WaitCallback();
        return trace.Finish(X_STATUS(*trace.expected));
      }
      return trace.Finish(X_STATUS_UNSUCCESSFUL);
    }
  }
  if (wait_type) {
    auto result =
        rex::thread::WaitAny(wait_handles, count, alertable ? true : false, timeout_ms);
    XThread::CheckTitleTermination();
    switch (result.first) {
      case rex::thread::WaitResult::kSuccess:
        NoteWaitCompleted();
        objects[result.second]->WaitCallback();

        return trace.Finish(X_STATUS(result.second));
      case rex::thread::WaitResult::kUserCallback:
        NoteWaitCompleted();
        // Or X_STATUS_ALERTED?
        return trace.Finish(X_STATUS_USER_APC);
      case rex::thread::WaitResult::kTimeout:
        MaybeYieldOnWaitTimeout(timeout_ms);
        return trace.Finish(X_STATUS_TIMEOUT);
      default:
      case rex::thread::WaitResult::kAbandoned:
        NoteWaitCompleted();
        return trace.Finish(X_STATUS(X_STATUS_ABANDONED_WAIT_0 + result.second));
      case rex::thread::WaitResult::kFailed:
        NoteWaitCompleted();
        return trace.Finish(X_STATUS_UNSUCCESSFUL);
    }
  } else {
    auto result =
        rex::thread::WaitAll(wait_handles, count, alertable ? true : false, timeout_ms);
    XThread::CheckTitleTermination();
    switch (result) {
      case rex::thread::WaitResult::kSuccess:
        NoteWaitCompleted();
        for (uint32_t i = 0; i < count; i++) {
          objects[i]->WaitCallback();
        }

        return trace.Finish(X_STATUS_SUCCESS);
      case rex::thread::WaitResult::kUserCallback:
        NoteWaitCompleted();
        // Or X_STATUS_ALERTED?
        return trace.Finish(X_STATUS_USER_APC);
      case rex::thread::WaitResult::kTimeout:
        MaybeYieldOnWaitTimeout(timeout_ms);
        return trace.Finish(X_STATUS_TIMEOUT);
      default:
      case rex::thread::WaitResult::kAbandoned:
      case rex::thread::WaitResult::kFailed:
        NoteWaitCompleted();
        return trace.Finish(X_STATUS_ABANDONED_WAIT_0);
    }
  }
}

uint8_t* XObject::CreateNative(uint32_t size) {
  auto global_lock = rex::thread::global_critical_region::AcquireDirect();

  uint32_t total_size = size + sizeof(X_OBJECT_HEADER);

  auto mem = memory()->SystemHeapAlloc(total_size);
  if (!mem) {
    // Out of memory!
    return nullptr;
  }

  allocated_guest_object_ = true;
  memory()->Zero(mem, total_size);
  SetNativePointer(mem + sizeof(X_OBJECT_HEADER), true);

  auto header = memory()->TranslateVirtual<X_OBJECT_HEADER*>(mem);

  auto object_type = memory()->SystemHeapAlloc(sizeof(X_OBJECT_TYPE));
  if (object_type) {
    // Set it up in the header.
    // Some kernel method is accessing this struct and dereferencing a member
    // @ offset 0x14
    header->object_type_ptr = object_type;
  }

  return memory()->TranslateVirtual(guest_object_ptr_);
}

void XObject::SetNativePointer(uint32_t native_ptr, bool uninitialized) {
  auto global_lock = rex::thread::global_critical_region::AcquireDirect();

  // If hit: We've already setup the native ptr with CreateNative!
  assert_zero(guest_object_ptr_);

  auto header = kernel_state_->memory()->TranslateVirtual<X_DISPATCH_HEADER*>(native_ptr);

  // Memory uninitialized, so don't bother with the check.
  if (!uninitialized) {
    assert_true(!(header->wait_list_blink & 0x1));
  }

  // Stash pointer in struct.
  // FIXME: This assumes the object has a dispatch header (some don't!)
  StashHandle(header, handle());

  guest_object_ptr_ = native_ptr;
}

object_ref<XObject> XObject::GetNativeObject(KernelState* kernel_state, void* native_ptr,
                                             int32_t as_type) {
  assert_not_null(native_ptr);

  // Unfortunately the XDK seems to inline some KeInitialize calls, meaning
  // we never see it and just randomly start getting passed events/timers/etc.
  // Luckily it seems like all other calls (Set/Reset/Wait/etc) are used and
  // we don't have to worry about PPC code poking the struct. Because of that,
  // we init on first use, store our handle in the struct, and dereference it
  // each time.
  // We identify this by setting wait_list_flink to a magic value. When set,
  // wait_list_blink will hold a handle to our object.

  auto global_lock =
      rex::thread::global_critical_region::AcquireDirect(rex::thread::LockSource::kNativeObject);

  auto header = reinterpret_cast<X_DISPATCH_HEADER*>(native_ptr);

  if (as_type == -1) {
    as_type = header->type;
  }

  if (header->wait_list_flink == kXObjSignature) {
    // Already initialized.
    // TODO: assert if the type of the object != as_type
    uint32_t handle = header->wait_list_blink;
    auto object = kernel_state->object_table()->LookupObject<XObject>(handle);

    // TODO(benvanik): assert nothing has been changed in the struct.
    return object;
  } else {
    // First use, create new.
    const bool trace = session_probe::Enabled();
    std::optional<session_probe::Suppress> private_identity;
    if (trace) private_identity.emplace();
    // https://www.nirsoft.net/kernel_struct/vista/KOBJECTS.html
    XObject* object = nullptr;
    switch (as_type) {
      case 0:  // EventNotificationObject
      case 1:  // EventSynchronizationObject
      {
        auto ev = new XEvent(kernel_state);
        ev->InitializeNative(native_ptr, header);
        object = ev;
      } break;
      case 2:  // MutantObject
      {
        auto mutant = new XMutant(kernel_state);
        mutant->InitializeNative(native_ptr, header);
        object = mutant;
      } break;
      case 5:  // SemaphoreObject
      {
        auto sem = new XSemaphore(kernel_state);
        auto success = sem->InitializeNative(native_ptr, header);
        // Can't report failure to the guest at late initialization:
        assert_true(success);
        object = sem;
      } break;
      case 3:   // ProcessObject
      case 4:   // QueueObject
      case 6:   // ThreadObject
      case 7:   // GateObject
      case 8:   // TimerNotificationObject
      case 9:   // TimerSynchronizationObject
      case 18:  // ApcObject
      case 19:  // DpcObject
      case 20:  // DeviceQueueObject
      case 21:  // EventPairObject
      case 22:  // InterruptObject
      case 23:  // ProfileObject
      case 24:  // ThreadedDpcObject
      default:
        assert_always();
        return NULL;
    }

    // Stash pointer in struct.
    // FIXME: This assumes the object contains a dispatch header (some don't!)
    StashHandle(header, object->handle());
    if (trace) object->guest_object_ptr_ = uint32_t(reinterpret_cast<uint8_t*>(native_ptr) -
        kernel_state->memory()->virtual_membase());

    return object_ref<XObject>(object);
  }
}

}  // namespace rex::system

#if defined(REXGLUE_ENABLE_CS_PROBES)
namespace rex::session_probe {
uint64_t ObjectKey(const system::XObject* object) {
  const auto address = Enabled() ? object->guest_object() : 0;
  return address ? (UINT64_C(1) << 63) | address : object->handle();
}
}  // namespace rex::session_probe
#endif
