#pragma once

#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

namespace sglang {

__global__ void dummy_probe_kernel() {}

uint32_t get_max_active_clusters(uint32_t cluster_size, uint32_t num_waves) {
#if !SGL_ARCH_HOPPER_OR_GREATER
  host::Panic("cluster is not supported on arch before CUDA sm90");
#else
  int device;
  int max_threads_per_sm;
  int smem_per_sm;
  int smem_per_block;
  int num_clusters;
  CHECK_CUDA(hggcGetDevice(&device));
  CHECK_CUDA(hggcDeviceGetAttribute(&max_threads_per_sm, hggcDevAttrMaxThreadsPerMultiProcessor, device));
  CHECK_CUDA(hggcDeviceGetAttribute(&smem_per_sm, hggcDevAttrMaxSharedMemoryPerMultiprocessor, device));
  CHECK_CUDA(hggcDeviceGetAttribute(&smem_per_block, hggcDevAttrMaxSharedMemoryPerBlockOptin, device));

  // A block caps at 1024 threads, so threads alone cannot pin `num_waves` blocks
  // per SM; spend the shared budget instead, less the per-block driver reserve,
  // floored to the 1 KiB granularity so the driver cannot round it back up.
  const auto reserved = static_cast<uint32_t>(smem_per_sm - smem_per_block);
  const auto budget = static_cast<uint32_t>(smem_per_sm) / num_waves;
  const auto smem = (std::min(budget - std::min(budget, reserved), static_cast<uint32_t>(smem_per_block))) & ~1023u;
  const auto num_warps = std::max(1u, std::min(1024u, static_cast<uint32_t>(max_threads_per_sm) / num_waves) / 32);

  // Widths above 8 are non-portable and the query rejects them without this.
  CHECK_CUDA(hggcFuncSetAttribute(
      reinterpret_cast<const void*>(dummy_probe_kernel), hggcFuncAttributeNonPortableClusterSizeAllowed, 1));
  CHECK_CUDA(hggcFuncSetAttribute(
      reinterpret_cast<const void*>(dummy_probe_kernel),
      hggcFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem)));

  hggcLaunchConfig_t config = {};  // stream/dynamicSmemBytes must not be garbage
  config.gridDim = dim3{cluster_size, 1024u};
  config.blockDim = dim3{32, num_warps};
  config.dynamicSmemBytes = smem;
  config.numAttrs = 1;
  hggcLaunchAttribute attr = {};
  attr.id = hggcLaunchAttributeClusterDimension;
  attr.val.clusterDim = {cluster_size, 1, 1};
  config.attrs = &attr;
  CHECK_CUDA(hggcOccupancyMaxActiveClusters(&num_clusters, dummy_probe_kernel, &config));
  return num_clusters;
#endif
}

}  // namespace sglang
