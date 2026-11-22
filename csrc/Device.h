// Metal device queries (Objective-C++, Metal framework).
#pragma once

#include <cstdint>
#include <string>

namespace mtl {

struct DeviceInfo {
  bool present = false;
  std::string name;
  // The highest Apple GPU family the device supports, as "apple7" ... "apple11".
  std::string family;
  uint64_t maxThreadgroupMemory = 0;
  uint64_t maxThreadsPerThreadgroup = 0;
  // GPU cores, from the IORegistry (not a Metal API); 0 when not found.
  uint64_t coreCount = 0;
};

DeviceInfo deviceInfo();

} // namespace mtl
