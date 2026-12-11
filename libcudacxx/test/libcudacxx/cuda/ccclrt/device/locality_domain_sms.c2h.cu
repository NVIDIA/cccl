//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__device/logical_device_ref.h>
#include <cuda/__driver/driver_api.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/memory_resource>
#include <cuda/ptxs/get_sreg.h>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/stream>

#include <nv/target>

#include <set>

#include <cooperative_groups.h>
#include <testing.cuh>

// Supplemental SM selection and the locality domain registers require CUDA 13.5.
#if _CCCL_CTK_AT_LEAST(13, 5)

#  if __cccl_ptx_isa >= 950
namespace
{
_CCCL_KERNEL_ATTRIBUTES void record_locality_domain_sms(unsigned int* records, unsigned int expected_domain)
{
  NV_IF_TARGET(NV_PROVIDES_SM_100, (if (threadIdx.x == 0) {
                 unsigned int domain_id;
                 unsigned int supplemental;

                 // cuda::ptx has no wrappers for these PTX 9.5 registers.
                 // https://docs.nvidia.com/cuda/parallel-thread-execution/#special-registers-locality-domain-id
                 asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(domain_id));
                 asm volatile("mov.u32 %0, %%locality_domain_supplemental_sm;" : "=r"(supplemental));
                 assert(domain_id == expected_domain);
                 records[blockIdx.x]                 = cuda::ptx::get_sreg_smid();
                 records[gridDim.x + blockIdx.x]     = domain_id;
                 records[2 * gridDim.x + blockIdx.x] = supplemental;
               }))

  // A full-occupancy cooperative grid cannot retire blocks before every assigned SM participates.
  cooperative_groups::this_grid().sync();
}
} // namespace

C2H_CCCLRT_TEST("Cached locality domain contexts execute on their assigned SMs", "[device][locality_domain]")
{
  for (auto dev : cuda::devices)
  {
    CAPTURE(dev.get());

    if (dev.attribute(cuda::device_attributes::compute_capability_major) < 10)
    {
      SUCCEED("Locality domain registers require SM 100 or later");
      continue;
    }

    const auto domains = dev.__locality_domains();

    REQUIRE(!domains.empty());

    const auto guaranteed_sms = dev.attribute<cudaDevAttrLocalityDomainMultiprocessorCount>();

    // The host SM IDs serve as an independent check that different domains do not share SMs.
    std::set<unsigned int> device_sms;

    for (cuda::std::size_t i = 0; i < domains.size(); ++i)
    {
      CAPTURE(i);

      const auto resource = cuda::__driver::__ctxGetDevResource(domains[i].context(), CU_DEV_RESOURCE_TYPE_SM);

      REQUIRE(resource.sm.smCount > 0);

      const cuda::__ensure_current_context domain_guard{domains[i]};
      cuda::stream stream{domains[i]};

      const auto function = cuda::__get_cufunction_of(reinterpret_cast<const void*>(record_locality_domain_sms));

      constexpr int block_size = 32;
      int blocks_per_sm        = 0;
      const auto occupancy     = _CCCLRT_GET_DRIVER_FUNCTION(cuOccupancyMaxActiveBlocksPerMultiprocessor);

      _CCCLRT_TRY_DRIVER_FUNCTION(
        occupancy, "Failed to query kernel occupancy", &blocks_per_sm, function, block_size, 0);
      REQUIRE(blocks_per_sm > 0);

      const auto block_count = resource.sm.smCount * static_cast<unsigned int>(blocks_per_sm);
      cuda::mr::legacy_managed_memory_resource resource_memory{CU_MEM_ATTACH_GLOBAL, dev};
      cuda::buffer<unsigned int, cuda::mr::host_accessible, cuda::mr::device_accessible> records{
        stream, resource_memory, 3 * block_count, ~0u};
      const auto config =
        cuda::make_config(cuda::grid_dims(block_count), cuda::block_dims<block_size>(), cuda::cooperative_launch{});

      cuda::launch(stream, config, record_locality_domain_sms, records.data(), static_cast<unsigned int>(i));
      stream.sync();

      std::set<unsigned int> domain_sms;
      unsigned int supplemental_sms = 0;

      for (unsigned int block = 0; block < block_count; ++block)
      {
        const auto sm_id        = records[block];
        const auto domain_id    = records[block_count + block];
        const auto supplemental = records[2 * block_count + block];

        CAPTURE(block, sm_id, domain_id, supplemental);
        REQUIRE(domain_id == i);
        REQUIRE(supplemental <= 1);
        if (domain_sms.insert(sm_id).second)
        {
          REQUIRE(device_sms.insert(sm_id).second);
          supplemental_sms += supplemental;
        }
      }
      REQUIRE(domain_sms.size() == resource.sm.smCount);
      REQUIRE(domain_sms.size() - supplemental_sms == static_cast<unsigned int>(guaranteed_sms));
    }

    REQUIRE(
      device_sms.size() == static_cast<unsigned int>(dev.attribute(cuda::device_attributes::multiprocessor_count)));
  }
}
#  else // __cccl_ptx_isa >= 950

C2H_CCCLRT_TEST("Locality domain registers require PTX ISA 9.5", "[device][locality_domain]")
{
  SUCCEED("The compiler does not support PTX ISA 9.5");
}

#  endif // __cccl_ptx_isa >= 950

#else // _CCCL_CTK_AT_LEAST(13, 5)

C2H_CCCLRT_TEST("Supplemental locality domain SMs require CTK 13.5", "[device][locality_domain]")
{
  SUCCEED("Supplemental SM selection is unavailable before CTK 13.5");
}

#endif // _CCCL_CTK_AT_LEAST(13, 5)
