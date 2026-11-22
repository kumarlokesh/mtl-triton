#include "Device.h"

#import <Metal/Metal.h>

namespace mtl {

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
  }
  return info;
}

} // namespace mtl
