#include "Device.h"

#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

namespace mtl {
namespace {

// Metal reports no core count. The GPU's IORegistry entry (class
// AGXAccelerator) carries it as "gpu-core-count", a key Apple does not
// document, so a missing or malformed key gives 0 and the caller decides.
uint64_t gpuCoreCount() {
  uint64_t count = 0;
  io_iterator_t it = IO_OBJECT_NULL;
  if (IOServiceGetMatchingServices(kIOMainPortDefault,
                                   IOServiceMatching("AGXAccelerator"),
                                   &it) != KERN_SUCCESS)
    return 0;
  for (io_object_t entry; count == 0 && (entry = IOIteratorNext(it));) {
    CFTypeRef value = IORegistryEntryCreateCFProperty(
        entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (value != nullptr) {
      long long n = 0;
      if (CFGetTypeID(value) == CFNumberGetTypeID() &&
          CFNumberGetValue((CFNumberRef)value, kCFNumberLongLongType, &n) && n > 0)
        count = static_cast<uint64_t>(n);
      CFRelease(value);
    }
    IOObjectRelease(entry);
  }
  IOObjectRelease(it);
  return count;
}

} // namespace

DeviceInfo deviceInfo() {
  DeviceInfo info;
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil)
      return info;
    info.present = true;
    info.name = [[device name] UTF8String];
    // MTLGPUFamilyApple<N> is 1000 + N.
    for (int n = 11; n >= 7; --n)
      if ([device supportsFamily:(MTLGPUFamily)(1000 + n)]) {
        info.family = "apple" + std::to_string(n);
        break;
      }
    info.maxThreadgroupMemory = [device maxThreadgroupMemoryLength];
    info.maxThreadsPerThreadgroup = [device maxThreadsPerThreadgroup].width;
    info.coreCount = gpuCoreCount();
  }
  return info;
}

} // namespace mtl
