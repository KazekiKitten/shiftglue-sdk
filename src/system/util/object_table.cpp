/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <cstring>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/session_probe.h>
#include <rex/stream.h>
#include <rex/system/util/object_slot_scan.h>
#include <rex/system/util/object_table.h>
#include <rex/system/xobject.h>
#include <rex/system/xthread.h>
#include <rex/thread.h>

REXCVAR_DEFINE_BOOL(kernel_handle_lookup_own_lock, true, "Kernel",
                    "ObjectTable::LookupObject uses dedicated table_mutex_ instead of global_critical_region_");
REXCVAR_DEFINE_INT32(kernel_handle_lookup_spin, 64, "Kernel",
                     "Bounded CPU-relax spin iterations on table_mutex_ before blocking (0 = off)")
    .range(0, 4096);
REXCVAR_DEFINE_BOOL(kernel_handle_scan_hint, true, "Kernel",
                    "Port 588 (renut-ultimate, exact): resume ObjectTable::FindFreeSlot from last found slot")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_BOOL(kernel_handle_release_unlocked, true, "Kernel",
                    "Port 589 (renut-ultimate): run XObject::Release() after leaving global_critical_region_")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

namespace rex::system::util {

ObjectTable::ObjectTable() {}

ObjectTable::~ObjectTable() {
  Reset();
}

void ObjectTable::Reset() {
  auto global_lock = global_critical_region_.Acquire();

  ObjectTableEntry* old_table = nullptr;
  uint32_t old_capacity = 0;
  {
    std::lock_guard<std::mutex> table_lock(table_mutex_);
    old_table = table_;
    old_capacity = table_capacity_;
    table_ = nullptr;
    table_capacity_ = 0;
    last_free_entry_ = 0;
    scan_from_ = 0;
  }

  // Release all objects outside table_mutex_.
  for (uint32_t n = 0; n < old_capacity; n++) {
    ObjectTableEntry& entry = old_table[n];
    if (entry.object) {
      entry.object->Release();
    }
  }
  free(old_table);
}

X_STATUS ObjectTable::FindFreeSlot(uint32_t* out_slot) {
  // Find a free slot (Port 588 + 638: resume from scan_from_ hint).
  uint32_t slot = last_free_entry_;
  uint32_t scan_count = 0;
  static const bool use_hint = REXCVAR_GET(kernel_handle_scan_hint);
  const bool hint_active = use_hint && !session_probe::Enabled();
  if (hint_active) {
    const uint32_t start = ObjectSlotScanStart(scan_from_, last_free_entry_, table_capacity_);
    const uint32_t rank = ObjectSlotScanRank(start, last_free_entry_, table_capacity_);
    if (rank != UINT32_MAX) {
      slot = start;
      scan_count = rank;
    }
  }
  while (scan_count < table_capacity_) {
    ObjectTableEntry& entry = table_[slot];
    if (!entry.object && (!session_probe::Enabled() || !session_slots_.contains(slot))) {
      if (hint_active) {
        scan_from_ = slot;
      }
      *out_slot = slot;
      return X_STATUS_SUCCESS;
    }
    scan_count++;
    slot = (slot + 1) % table_capacity_;
    if (slot == 0) {
      // Never allow 0 handles.
      scan_count++;
      slot++;
    }
  }

  // Table out of slots, expand.
  uint32_t new_table_capacity = std::max(16 * 1024u, table_capacity_ * 2);
  if (!Resize(new_table_capacity)) {
    return X_STATUS_NO_MEMORY;
  }

  // Never allow 0 handles.
  slot = ++last_free_entry_;
  *out_slot = slot;

  return X_STATUS_SUCCESS;
}

bool ObjectTable::Resize(uint32_t new_capacity) {
  std::lock_guard<std::mutex> table_lock(table_mutex_);
  uint32_t new_size = new_capacity * sizeof(ObjectTableEntry);
  uint32_t old_size = table_capacity_ * sizeof(ObjectTableEntry);
  auto new_table = reinterpret_cast<ObjectTableEntry*>(realloc(table_, new_size));
  if (!new_table) {
    return false;
  }

  // Zero out new entries.
  if (new_size > old_size) {
    std::memset(reinterpret_cast<uint8_t*>(new_table) + old_size, 0, new_size - old_size);
  }

  last_free_entry_ = table_capacity_;
  scan_from_ = 0;
  table_capacity_ = new_capacity;
  table_ = new_table;

  return true;
}

X_STATUS ObjectTable::AddHandle(XObject* object, X_HANDLE* out_handle) {
  X_STATUS result = X_STATUS_SUCCESS;

  uint32_t handle = 0;
  {
    auto global_lock = global_critical_region_.Acquire();

    // Find a free slot.
    uint32_t slot = 0;
    if (session_probe::Active() && !session_probe::Enabled()) {
      // Lazy guest-memory objects have private handles. Their first caller
      // may differ between runs, so keep them out of published identities.
      constexpr uint32_t first_private_slot = 1u << 20;
      if (table_capacity_ <= first_private_slot && !Resize(first_private_slot * 2))
        return X_STATUS_NO_MEMORY;
      for (slot = first_private_slot; slot < table_capacity_ && table_[slot].object; ++slot) {}
      if (slot == table_capacity_ && !Resize(table_capacity_ * 2)) return X_STATUS_NO_MEMORY;
    } else result = FindFreeSlot(&slot);
    if (session_probe::Enabled()) {
      const auto packed = session_probe::Scalar(session_probe::Kind::kObjectSlot,
          uint32_t(object->type()), (uint64_t(result) << 32) | slot, true);
      result = X_STATUS(packed >> 32); slot = uint32_t(packed);
      if (XSUCCEEDED(result)) {
        session_probe::Require(slot && slot < (1u << 24), "capture incomplete: handle slot range");
        if (slot >= table_capacity_ && !Resize(std::max(slot + 1, 16 * 1024u)))
          session_probe::Require(false, "capture incomplete: handle table resize");
        session_probe::Require(!table_[slot].object,
            "capture incomplete: recorded handle slot occupied");
      }
    }

    // Stash.
    if (XSUCCEEDED(result)) {
      if (session_probe::Enabled()) session_slots_.insert(slot);
      handle = XObject::kHandleBase + (slot << 2);
      object->handles().push_back(handle);

      // Retain so long as the object is in the table, then publish under table_mutex_.
      object->Retain();
      {
        std::lock_guard<std::mutex> table_lock(table_mutex_);
        ObjectTableEntry& entry = table_[slot];
        entry.object = object;
        entry.handle_ref_count = 1;
      }

      REXSYS_NOISY_DEBUG("Added handle:{:08X} for {}", handle, typeid(*object).name());
    }
  }

  if (XSUCCEEDED(result)) {
    if (out_handle) {
      *out_handle = handle;
    }
  }

  return result;
}

X_STATUS ObjectTable::DuplicateHandle(X_HANDLE handle, X_HANDLE* out_handle) {
  X_STATUS result = X_STATUS_SUCCESS;
  handle = TranslateHandle(handle);

  XObject* object = LookupObject(handle, false);
  if (object) {
    result = AddHandle(object, out_handle);
    object->Release();  // Release the ref that LookupObject took
  } else {
    result = X_STATUS_INVALID_HANDLE;
  }

  return result;
}

X_STATUS ObjectTable::RetainHandle(X_HANDLE handle) {
  auto global_lock = global_critical_region_.Acquire();

  ObjectTableEntry* entry = LookupTable(handle);
  if (!entry) {
    return X_STATUS_INVALID_HANDLE;
  }

  entry->handle_ref_count++;
  return X_STATUS_SUCCESS;
}

X_STATUS ObjectTable::ReleaseHandle(X_HANDLE handle) {
  auto global_lock = global_critical_region_.Acquire();

  ObjectTableEntry* entry = LookupTable(handle);
  if (!entry) {
    return X_STATUS_INVALID_HANDLE;
  }

  if (--entry->handle_ref_count == 0) {
    // No more references. Remove it from the table.
    // Port 589: release XObject outside global_critical_region_ so slow destructors (SD file close)
    // do not stall other threads.
    static const bool release_unlocked = REXCVAR_GET(kernel_handle_release_unlocked);
    if (!release_unlocked) {
      return RemoveHandle(handle);
    }
    XObject* released = nullptr;
    const X_STATUS result = RemoveHandleLocked(handle, &released);
    global_lock.unlock();
    if (released) {
      released->Release();
    }
    return result;
  }

  // FIXME: Return a status code telling the caller it wasn't released
  // (but not a failure code)
  return X_STATUS_SUCCESS;
}

X_STATUS ObjectTable::RemoveHandle(X_HANDLE handle) {
  static const bool release_unlocked = REXCVAR_GET(kernel_handle_release_unlocked);
  XObject* released = nullptr;
  X_STATUS result;
  {
    auto global_lock = global_critical_region_.Acquire();
    result = RemoveHandleLocked(handle, &released);
    if (released && !release_unlocked) {
      released->Release();
      released = nullptr;
    }
  }
  if (released) {
    released->Release();
  }
  return result;
}

X_STATUS ObjectTable::RemoveHandleLocked(X_HANDLE handle, XObject** out_release) {
  *out_release = nullptr;

  handle = TranslateHandle(handle);
  if (!handle) {
    return X_STATUS_INVALID_HANDLE;
  }

  ObjectTableEntry* entry = LookupTable(handle);
  if (!entry) {
    return X_STATUS_INVALID_HANDLE;
  }

  if (entry->object) {
    XObject* object = nullptr;
    {
      std::lock_guard<std::mutex> table_lock(table_mutex_);
      object = entry->object;
      entry->object = nullptr;
      assert_zero(entry->handle_ref_count);
      entry->handle_ref_count = 0;
    }
    scan_from_ =
        ObjectSlotScanHintAfterFree(scan_from_, GetHandleSlot(handle), last_free_entry_, table_capacity_);
    if (!object) {
      return X_STATUS_SUCCESS;
    }

    // Walk the object's handles and remove this one.
    auto handle_entry = std::find(object->handles().begin(), object->handles().end(), handle);
    if (handle_entry != object->handles().end()) {
      object->handles().erase(handle_entry);
    }

    REXSYS_NOISY_DEBUG("Removed handle:{:08X} for {}", handle, typeid(*object).name());

    // Remove object name from mapping to prevent naming collision.
    if (!object->name().empty()) {
      RemoveNameMapping(object->name());
    }
    *out_release = object;
  }

  return X_STATUS_SUCCESS;
}

std::vector<object_ref<XObject>> ObjectTable::GetAllObjects() {
  auto lock = global_critical_region_.Acquire();
  std::vector<object_ref<XObject>> results;

  for (uint32_t slot = 0; slot < table_capacity_; slot++) {
    auto& entry = table_[slot];
    if (entry.object && std::find(results.begin(), results.end(), entry.object) == results.end()) {
      entry.object->Retain();
      results.push_back(object_ref<XObject>(entry.object));
    }
  }

  return results;
}

void ObjectTable::PurgeAllObjects() {
  auto lock = global_critical_region_.Acquire();
  std::vector<XObject*> to_release;
  {
    std::lock_guard<std::mutex> table_lock(table_mutex_);
    for (uint32_t slot = 0; slot < table_capacity_; slot++) {
      auto& entry = table_[slot];
      if (entry.object && !entry.object->is_host_object()) {
        entry.handle_ref_count = 0;
        to_release.push_back(entry.object);
        entry.object = nullptr;
      }
    }
    scan_from_ = 0;
  }
  for (XObject* obj : to_release) {
    obj->Release();
  }
}

ObjectTable::ObjectTableEntry* ObjectTable::LookupTable(X_HANDLE handle) {
  handle = TranslateHandle(handle);
  if (!handle) {
    return nullptr;
  }

  auto global_lock = global_critical_region_.Acquire();

  // Lower 2 bits are ignored.
  uint32_t slot = GetHandleSlot(handle);
  if (slot < table_capacity_) {
    return &table_[slot];
  }

  return nullptr;
}

// Generic lookup
template <>
object_ref<XObject> ObjectTable::LookupObject<XObject>(X_HANDLE handle) {
  auto object = ObjectTable::LookupObject(handle, false);
  auto result = object_ref<XObject>(reinterpret_cast<XObject*>(object));
  return result;
}

XObject* ObjectTable::LookupObject(X_HANDLE handle, bool already_locked) {
  handle = TranslateHandle(handle);
  if (!handle) {
    return nullptr;
  }

  XObject* object = nullptr;
  static const bool own_lock = REXCVAR_GET(kernel_handle_lookup_own_lock);
  if (own_lock) {
    std::unique_lock<std::mutex> table_lock(table_mutex_, std::try_to_lock);
    if (!table_lock.owns_lock()) {
      const int32_t spin = REXCVAR_GET(kernel_handle_lookup_spin);
      bool got = false;
      for (int32_t i = 0; i < spin && !got; ++i) {
        rex::thread::SpinPause();
        got = table_lock.try_lock();
      }
      if (!got) {
        table_lock.lock();
      }
    }
    uint32_t slot = GetHandleSlot(handle);
    if (slot < table_capacity_) {
      ObjectTableEntry& entry = table_[slot];
      if (entry.object) {
        object = entry.object;
        object->Retain();
      }
    }
    return object;
  }

  if (!already_locked) {
    global_critical_region_.LockCounted(rex::thread::LockSource::kObjectLookup);
  }

  // Lower 2 bits are ignored.
  uint32_t slot = GetHandleSlot(handle);

  // Verify slot.
  if (slot < table_capacity_) {
    ObjectTableEntry& entry = table_[slot];
    if (entry.object) {
      object = entry.object;
    }
  }

  // Retain the object pointer.
  if (object) {
    object->Retain();
  }

  if (!already_locked) {
    global_critical_region_.mutex().unlock();
  }

  return object;
}

void ObjectTable::GetObjectsByType(XObject::Type type, std::vector<object_ref<XObject>>* results) {
  auto global_lock = global_critical_region_.Acquire();
  for (uint32_t slot = 0; slot < table_capacity_; ++slot) {
    auto& entry = table_[slot];
    if (entry.object) {
      if (entry.object->type() == type) {
        entry.object->Retain();
        results->push_back(object_ref<XObject>(entry.object));
      }
    }
  }
}

X_HANDLE ObjectTable::TranslateHandle(X_HANDLE handle) {
  if (handle == 0xFFFFFFFF) {
    // CurrentProcess
    // assert_always();
    return 0;
  } else if (handle == 0xFFFFFFFE) {
    // CurrentThread
    return XThread::GetCurrentThreadHandle();
  } else {
    return handle;
  }
}

X_STATUS ObjectTable::AddNameMapping(const std::string_view name, X_HANDLE handle) {
  std::lock_guard<std::mutex> name_lock(name_mutex_);
  if (name_table_.count(string::string_key_case(name))) {
    return X_STATUS_OBJECT_NAME_COLLISION;
  }
  name_table_.insert({string::string_key_case::create(name), handle});
  return X_STATUS_SUCCESS;
}

void ObjectTable::RemoveNameMapping(const std::string_view name) {
  // Names are case-insensitive.
  std::lock_guard<std::mutex> name_lock(name_mutex_);
  auto it = name_table_.find(string::string_key_case(name));
  if (it != name_table_.end()) {
    name_table_.erase(it);
  }
}

X_STATUS ObjectTable::GetObjectByName(const std::string_view name, X_HANDLE* out_handle) {
  // Names are case-insensitive.
  // Look up handle under name lock only -- do NOT hold name_mutex_ while
  // acquiring global lock (RemoveHandle takes global -> name ordering).
  X_HANDLE handle;
  {
    std::lock_guard<std::mutex> name_lock(name_mutex_);
    auto it = name_table_.find(string::string_key_case(name));
    if (it == name_table_.end()) {
      *out_handle = X_INVALID_HANDLE_VALUE;
      return X_STATUS_OBJECT_NAME_NOT_FOUND;
    }
    handle = it->second;
  }
  *out_handle = handle;

  // Retain under global lock via normal LookupObject path.
  // The handle may have been removed between releasing name_mutex_ and
  // acquiring global lock -- LookupObject returns nullptr in that case.
  auto obj = LookupObject(handle, false);
  if (obj) {
    obj->RetainHandle();
    obj->Release();
  }

  return X_STATUS_SUCCESS;
}

bool ObjectTable::Save(stream::ByteStream* stream) {
  stream->Write<uint32_t>(table_capacity_);
  for (uint32_t i = 0; i < table_capacity_; i++) {
    auto& entry = table_[i];
    stream->Write<int32_t>(entry.handle_ref_count);
  }

  return true;
}

bool ObjectTable::Restore(stream::ByteStream* stream) {
  Resize(stream->Read<uint32_t>());
  for (uint32_t i = 0; i < table_capacity_; i++) {
    auto& entry = table_[i];
    // entry.object = nullptr;
    entry.handle_ref_count = stream->Read<int32_t>();
  }

  return true;
}

X_STATUS ObjectTable::RestoreHandle(X_HANDLE handle, XObject* object) {
  std::lock_guard<std::mutex> table_lock(table_mutex_);
  uint32_t slot = GetHandleSlot(handle);
  assert_true(table_capacity_ > slot);

  if (table_capacity_ > slot) {
    auto& entry = table_[slot];
    entry.object = object;
    object->Retain();
  }

  return X_STATUS_SUCCESS;
}

}  // namespace rex::system::util
