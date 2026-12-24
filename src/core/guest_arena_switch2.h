/**
 * @file        rex/core/guest_arena_switch2.h
 * @brief       The guest memory block on Switch 2 (memory_switch2.cpp); FH1-nx
 */
#pragma once

#include <cstddef>

namespace rex::memory {

/// One zeroed, 64 KB aligned block of the heap for the whole guest space, or nullptr without room.
/// One per process.
void* AllocateGuestArena(size_t size);
void FreeGuestArena();

}  // namespace rex::memory
