/**
 * @file        rex/core/memory_switch2.cpp
 * @brief       rex::memory on Switch 2 (libounce homebrew); FH1-nx
 *
 * What memory_switch.cpp builds on the first Switch (process and code memory mapped several times,
 * pages taken away to be told of an access) does not exist here: a homebrew gets one heap, readable
 * and writable from the start, and a fault ends the process. So, after the Switch 2 port of the
 * ReXGlue SDK in fastcars-recomp-nx2 (memory_switch2.cpp):
 *
 *  - the guest space is one block of the heap, zeroed once. Committing, decommitting and releasing
 * guest pages does nothing to it: the SDK never gave guest pages back on any system, and the
 * contents stay as they do there;
 *  - permissions are accepted and not applied: nothing may count on a fault;
 *  - there are no file mappings. The Xbox 360's mirrors are one copy reached by address arithmetic
 *    (rex::memory::detail::PhysicalHostOffset in rex/system/xmemory.h).
 */
#include <rex/platform.h>

static_assert(REX_PLATFORM_SWITCH2, "This file is for the Switch 2 only");

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <rex/logging.h>
#include <rex/memory/utils.h>

#include "guest_arena_switch2.h"

namespace rex::memory {

namespace {
constexpr size_t kPage = 0x1000;
constexpr size_t kGranularity = 0x10000;

uint8_t* g_arena = nullptr;
size_t g_arena_size = 0;

constexpr size_t AlignUp(size_t v, size_t a) {
  return (v + a - 1) & ~(a - 1);
}

bool InArena(const void* p, size_t length) {
  const auto a = reinterpret_cast<uintptr_t>(p), b = reinterpret_cast<uintptr_t>(g_arena);
  return g_arena && a >= b && a + length <= b + g_arena_size;
}
}  // namespace

void* AllocateGuestArena(size_t size) {
  if (g_arena)
    return nullptr;
  size = AlignUp(size, kGranularity);
  auto* p = static_cast<uint8_t*>(std::aligned_alloc(kGranularity, size));
  if (!p)
    return nullptr;
  std::memset(p, 0, size);
  g_arena = p;
  g_arena_size = size;
  return p;
}

void FreeGuestArena() {
  std::free(g_arena);
  g_arena = nullptr;
  g_arena_size = 0;
}

size_t page_size() {
  return kPage;
}

// More than a page, so the 0xE0000000 heap keeps its 4 KB as host_address_offset
// (PhysicalHeap::Initialize).
size_t allocation_granularity() {
  return kGranularity;
}
bool MapFileViewOffsetsAreExact() {
  return false;
}

bool IsWritableExecutableMemorySupported() {
  return false;
}

void* GetFileMappingBase(FileMappingHandle) {
  return g_arena;
}

void* AllocFixed(void* base_address, size_t length, AllocationType, PageAccess) {
  if (length == 0)
    return nullptr;
  if (!base_address) {
    const size_t size = AlignUp(length, kPage);
    void* p = std::aligned_alloc(kPage, size);
    if (p)
      std::memset(p, 0, size);
    return p;
  }
  if (!InArena(base_address, length)) {
    REXLOG_ERROR("AllocFixed outside the guest memory: 0x{:016X} (0x{:X} bytes)",
                 reinterpret_cast<uintptr_t>(base_address), length);
    return nullptr;
  }
  return base_address;
}

bool DeallocFixed(void* base_address, size_t, DeallocationType deallocation_type) {
  if (!base_address)
    return false;
  if (!InArena(base_address, 1) && deallocation_type == DeallocationType::kRelease)
    std::free(base_address);
  return true;
}

bool Protect(void*, size_t, PageAccess, PageAccess* out_old_access) {
  if (out_old_access)
    *out_old_access = PageAccess::kReadWrite;
  return true;
}

bool QueryProtect(void* base_address, size_t& length, PageAccess& access_out) {
  if (!InArena(base_address, 1)) {
    length = 0;
    access_out = PageAccess::kNoAccess;
    return false;
  }
  length = size_t(g_arena + g_arena_size - static_cast<uint8_t*>(base_address));
  access_out = PageAccess::kReadWrite;
  return true;
}

// For the checks of guest pointers before reading them: the guest's first 64 KB are where the null
// ones point.
bool IsHostReadable(const void* address) {
  return InArena(address, 1) && static_cast<const uint8_t*>(address) >= g_arena + kGranularity;
}

FileMappingHandle CreateFileMappingHandle(const std::filesystem::path&, size_t, PageAccess, bool) {
  return kFileMappingHandleInvalid;
}
void CloseFileMappingHandle(FileMappingHandle, const std::filesystem::path&) {}
void* MapFileView(FileMappingHandle, void*, size_t, PageAccess, size_t) {
  return nullptr;
}
bool UnmapFileView(FileMappingHandle, void*, size_t) {
  return false;
}

}  // namespace rex::memory
