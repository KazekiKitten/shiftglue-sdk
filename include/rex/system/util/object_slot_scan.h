// Port 588 (renut-ultimate / ds2-nx): free-slot scan hint for ObjectTable::FindFreeSlot.
#pragma once

#include <cstdint>

namespace rex::system::util {

inline uint32_t ObjectSlotScanRank(uint32_t slot, uint32_t last_free, uint32_t capacity) {
  if (capacity == 0 || slot >= capacity || last_free >= capacity)
    return UINT32_MAX;
  return slot >= last_free ? slot - last_free : capacity - last_free + slot;
}

inline uint32_t ObjectSlotScanStart(uint32_t hint, uint32_t last_free, uint32_t capacity) {
  return (hint != 0 && hint < capacity) ? hint : last_free;
}

inline uint32_t ObjectSlotScanHintAfterFree(uint32_t hint, uint32_t freed, uint32_t last_free,
                                            uint32_t capacity) {
  if (hint == 0)
    return 0;
  const uint32_t hr = ObjectSlotScanRank(hint, last_free, capacity);
  const uint32_t fr = ObjectSlotScanRank(freed, last_free, capacity);
  if (hr == UINT32_MAX || fr == UINT32_MAX || freed == 0)
    return 0;
  return fr < hr ? freed : hint;
}

}  // namespace rex::system::util
