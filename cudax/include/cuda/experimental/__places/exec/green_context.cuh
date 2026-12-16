//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Implementation of green context places
 */

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__device/device_ref.h>
#include <cuda/__memory_pool/memory_pool_base.h>
#include <cuda/__runtime/ensure_current_context.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/memory>
#include <cuda/std/cassert>

#include <cuda/experimental/__places/data_place_interface.cuh>
#include <cuda/experimental/__places/exec/cuda_context.cuh>
#include <cuda/experimental/__places/exec/green_ctx_view.cuh>
#include <cuda/experimental/__places/places.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/hash.cuh>

#include <string>
#include <vector>

#include <cuda.h>

#ifdef UNITTESTED_FILE
#  include <unordered_map>
#endif // UNITTESTED_FILE

// Used only for unit tests, not in the actual implementation
#ifdef UNITTESTED_FILE
#  include <map>
#endif

#if _CCCL_CTK_AT_LEAST(12, 4)

namespace cuda::experimental::places
{
/* Get the unique ID associated with a context (overloaded) */
_CCCL_HOST_API inline unsigned long long get_cuda_context_id(CUcontext ctx)
{
  return ::cuda::experimental::places::cuda_try<cuCtxGetId>(ctx);
}

/* Get the unique ID associated with a green context (overloaded) */
_CCCL_HOST_API inline unsigned long long get_cuda_context_id(CUgreenCtx gctx)
{
  return ::cuda::experimental::places::get_cuda_context_id(
    ::cuda::experimental::places::cuda_try<cuCtxFromGreenCtx>(gctx));
}

/**
 * @brief data_place_interface implementation for green contexts
 *
 * Green contexts allow partitioning GPU resources (SMs, memory bandwidth)
 * for fine-grained control over execution. This class provides the
 * data_place_interface for green context-based data locations.
 */
class green_ctx_data_place_impl : public data_place_interface
{
public:
  _CCCL_HOST_API explicit green_ctx_data_place_impl(green_ctx_view view)
      : view_(::cuda::experimental::places::mv(view))
  {}

  _CCCL_HOST_API bool is_resolved() const override
  {
    return true;
  }

  _CCCL_HOST_API int get_device_ordinal() const override
  {
    return view_.devid;
  }

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return "green_ctx(dev=" + ::std::to_string(view_.devid)
         + ", ctx=" + ::std::to_string(::cuda::experimental::places::get_cuda_context_id(view_.g_ctx)) + ")";
  }

  _CCCL_HOST_API size_t hash() const override
  {
    return ::cuda::experimental::places::hash_all(view_.g_ctx, view_.devid);
  }

  _CCCL_HOST_API int cmp(const data_place_interface& other) const override
  {
    if (typeid(*this) != typeid(other))
    {
      return typeid(*this).before(typeid(other)) ? -1 : 1;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- typeid checked just above
    const auto& o = static_cast<const green_ctx_data_place_impl&>(other);
    return (o.view_ < view_) - (view_ < o.view_);
  }

  _CCCL_HOST_API const green_ctx_view& get_view() const
  {
    return view_;
  }

  _CCCL_HOST_API void* allocate(::std::ptrdiff_t size, cudaStream_t stream) const override
  {
    // The device's primary context must be current for a driver allocation on
    // the null stream (cudaMallocAsync created it on demand; the driver call
    // does not): libcu++'s scope pushes it, initializing it on first use.
    const ::cuda::__ensure_current_context __ctx{::cuda::device_ref{view_.devid}};
    // The device's default pool, resolved through libcu++'s policy site (which
    // also sets the release threshold): places do not manage pool properties.
    // Filled member by member: the layout of CUmemLocation differs between
    // toolkits (its id became a member of an anonymous union).
    CUmemLocation location{};
    location.type           = CU_MEM_LOCATION_TYPE_DEVICE;
    location.id             = view_.devid;
    const CUmemoryPool pool = ::cuda::__get_default_memory_pool(location, ::CU_MEM_ALLOCATION_TYPE_PINNED);
    CUdeviceptr ptr         = 0;
    ::cuda::experimental::places::cuda_try(
      ::cuMemAllocFromPoolAsync(&ptr, static_cast<size_t>(size), pool, reinterpret_cast<CUstream>(stream)));
    return reinterpret_cast<void*>(ptr); // NOLINT(performance-no-int-to-ptr)
  }

  _CCCL_HOST_API void deallocate(void* ptr, size_t /*size*/, cudaStream_t stream) const override
  {
    const ::cuda::__ensure_current_context __ctx{::cuda::device_ref{view_.devid}};
    ::cuda::experimental::places::cuda_try(
      ::cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(ptr), reinterpret_cast<CUstream>(stream)));
  }

  _CCCL_HOST_API bool allocation_is_stream_ordered() const override
  {
    return true;
  }

  _CCCL_HOST_API CUresult mem_create(CUmemGenericAllocationHandle* handle, size_t size) const override
  {
    CUmemAllocationProp prop = {};
    prop.type                = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type       = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id         = view_.devid;
    return ::cuMemCreate(handle, size, &prop, 0);
  }

  ::std::shared_ptr<void> get_affine_exec_impl() const override;

private:
  green_ctx_view view_;
};

/**
 * @brief Create a green context data place
 *
 * @param gc_view The green context view
 * @return data_place for the green context
 */
_CCCL_HOST_API inline data_place make_green_ctx_data_place(const green_ctx_view& gc_view)
{
  return data_place(::std::make_shared<green_ctx_data_place_impl>(gc_view));
}

/**
 * @brief Helper class to create views of green contexts that can be used as execution places
 */
class green_context_helper
{
public:
  /* Create green contexts with sm_count SMs per context on a specific device (current device by default) */
  _CCCL_HOST_API green_context_helper(int sm_count, int devid = ::cuda::experimental::places::cuda_try<cudaGetDevice>())
      : devid(devid)
      , numsm(sm_count)
  {
    assert(devid >= 0);
    const int old_device = ::cuda::experimental::places::cuda_try<cudaGetDevice>();
    // Change device only if necessary.
    if (devid != old_device)
    {
      ::cuda::experimental::places::cuda_try(::cudaSetDevice(devid));
    }

    /* Make sure we aren't requesting more SMs than the GPU has available */
    const int max_SMs =
      ::cuda::experimental::places::cuda_try<cudaDeviceGetAttribute>(cudaDevAttrMultiProcessorCount, devid);
    assert(max_SMs >= int(numsm));

    /* Determine the device's resources */
    const CUdevice device = ::cuda::experimental::places::cuda_try<cuDeviceGet>(devid);

    /* Retain the primary ctx in order to get a set of SM resources for that device */
    CUdevResource input;
    CUcontext primaryCtx = ::cuda::experimental::places::cuda_try<cuDevicePrimaryCtxRetain>(device);
    const auto status    = ::cuCtxGetDevResource(primaryCtx, &input, CU_DEV_RESOURCE_TYPE_SM);
    cuDevicePrimaryCtxRelease(device);
    // Release the retained context before reporting a resource-query failure.
    ::cuda::experimental::places::cuda_try(status);

    // First we query how many groups should be created
    unsigned int nbGroups;
    ::cuda::experimental::places::cuda_try(
      ::cuDevSmResourceSplitByCount(nullptr, &nbGroups, &input, nullptr, 0, sm_count));

    // Split the resources as requested
    assert(nbGroups >= 1);
    resources.resize(nbGroups);
    ::cuda::experimental::places::cuda_try(
      ::cuDevSmResourceSplitByCount(resources.data(), &nbGroups, &input, &remainder, 0, sm_count));

    /* Create a green context for each group */
    ctxs.resize(nbGroups);

    // Create pools of CUDA streams
    pools.reserve(nbGroups);

    for (int i = 0; i < static_cast<int>(nbGroups); i++)
    {
      if (resources[i].type != CU_DEV_RESOURCE_TYPE_INVALID)
      {
        // Create a descriptor and a green context with that descriptor:
        /* The generated resource descriptor is necessary for the creation of green contexts via the
         * cuGreenCtxCreate API. The API expects nbResources == 1, as there is only one type of resource and
         * merging the same types of resource is currently not supported. */
        CUdevResourceDesc localdesc =
          ::cuda::experimental::places::cuda_try<cuDevResourceGenerateDesc>(&resources[i], 1);
        // Create a green context
        ctxs[i] =
          ::cuda::experimental::places::cuda_try<cuGreenCtxCreate>(localdesc, device, CU_GREEN_CTX_DEFAULT_STREAM);

        pools.emplace_back(exec_place::impl::pool_size);
      }
    }
  }

  _CCCL_HIDE_FROM_ABI green_context_helper()  = default;
  _CCCL_HIDE_FROM_ABI ~green_context_helper() = default;

  _CCCL_HOST_API size_t get_device_id() const
  {
    return devid;
  }
  _CCCL_HOST_API CUgreenCtx partition(size_t partition = 0)
  {
    return ctxs[partition];
  }

  _CCCL_HOST_API green_ctx_view get_view(size_t id)
  {
    return green_ctx_view(ctxs[id], pools[id], devid);
  }

  _CCCL_HOST_API stream_pool& get_pool(size_t gc_id)
  {
    assert(gc_id < pools.size());
    return pools[gc_id];
  }

  _CCCL_HOST_API size_t get_count() const
  {
    return ctxs.size();
  }

private:
  friend class exec_place;

  // resources to define how we split the device(s) into green contexts
  ::std::vector<CUdevResource> resources;

  ::std::vector<stream_pool> pools;

  CUdevResource remainder = {};
  int devid               = -1;

  // Number of SMs requested per green context
  size_t numsm = 0;

  ::std::vector<CUgreenCtx> ctxs;
};

/*
 * Green-context execution places are implemented with the generic
 * externally-owned-context place (`exec_place_cuda_ctx_impl`): the only
 * functional use of the CUgreenCtx is deriving its CUcontext, and
 * cuCtxFromGreenCtx returns the same CUcontext on every call, so the
 * conversion is done once here and the CUcontext is the canonical identity
 * of the place. As a consequence, a place built from a green_ctx_view and a
 * place built with exec_place::cuda_context() from the converted context
 * compare equal, which is the desired semantics.
 *
 * The user is responsible for keeping the underlying CUgreenCtx alive while
 * the place (and its stream pool) is in use.
 */
_CCCL_HOST_API inline exec_place exec_place::green_ctx(const green_ctx_view& gc_view, bool use_green_ctx_data_place)
{
  CUcontext ctx     = ::cuda::experimental::places::cuda_try<cuCtxFromGreenCtx>(gc_view.g_ctx);
  data_place affine = use_green_ctx_data_place ? ::cuda::experimental::places::make_green_ctx_data_place(gc_view)
                                               : data_place::device(gc_view.devid);
  return exec_place(::std::make_shared<exec_place_cuda_ctx_impl>(
    ctx, gc_view.devid, gc_view.pool, ::cuda::experimental::places::mv(affine)));
}

_CCCL_HOST_API inline ::std::shared_ptr<void> green_ctx_data_place_impl::get_affine_exec_impl() const
{
  return exec_place::green_ctx(view_).get_impl();
}

_CCCL_HOST_API inline data_place data_place::green_ctx(const green_ctx_view& gc_view)
{
  return ::cuda::experimental::places::make_green_ctx_data_place(gc_view);
}

#  ifdef UNITTESTED_FILE
UNITTEST("green context exec_place equality")
{
  green_context_helper gc_helper(8, 0); // 8 SMs per green context

  // Need at least 2 green contexts for the test
  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  // Create exec_places from different green contexts (default: use_green_ctx_data_place=false)
  const auto p0a = exec_place::green_ctx(gc0_view);
  const auto p0b = exec_place::green_ctx(gc0_view); // same green context as p0a
  const auto p1  = exec_place::green_ctx(gc1_view); // different green context

  // Same green context should be equal
  EXPECT(p0a == p0b);
  EXPECT(!(p0a != p0b));

  // Different green contexts should NOT be equal
  EXPECT(p0a != p1);
  EXPECT(!(p0a == p1));

  // Green context exec_place should not be equal to regular device exec_place
  const auto dev0 = exec_place::device(0);
  EXPECT(p0a != dev0);
  EXPECT(!(p0a == dev0));
};

UNITTEST("green_ctx place equals the cuda_context place wrapping the same partition")
{
  green_context_helper gc_helper(8, 0); // 8 SMs per green context

  if (gc_helper.get_count() < 1)
  {
    return;
  }

  const auto view = gc_helper.get_view(0);

  // Identity is keyed on the converted CUcontext, which is a stable accessor
  // (cuCtxFromGreenCtx returns the same handle on every call), so both
  // construction routes must yield equal places.
  const auto p_green = exec_place::green_ctx(view);
  const auto p_ctx =
    exec_place::cuda_context(::cuda::experimental::places::cuda_try<cuCtxFromGreenCtx>(view.g_ctx), view.devid);

  EXPECT(p_green == p_ctx);
  EXPECT(!(p_green != p_ctx));
};

UNITTEST("green context data_place equality")
{
  green_context_helper gc_helper(8, 0);

  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  // Create green context data places
  const auto dp0a = data_place::green_ctx(gc0_view);
  const auto dp0b = data_place::green_ctx(gc0_view);
  const auto dp1  = data_place::green_ctx(gc1_view);

  // Same green context data place should be equal
  EXPECT(dp0a == dp0b);
  EXPECT(!(dp0a != dp0b));

  // Different green context data places should NOT be equal
  EXPECT(dp0a != dp1);
  EXPECT(!(dp0a == dp1));

  // Green context data place should not be equal to regular device data place
  const auto dev0 = data_place::device(0);
  EXPECT(dp0a != dev0);
  EXPECT(!(dp0a == dev0));

  // Green context data place should be resolved but not a plain device
  EXPECT(dp0a.is_resolved());
  EXPECT(!dp0a.is_device());
  EXPECT(dev0.is_resolved());
  EXPECT(dev0.is_device());
};

UNITTEST("green context data_place to_string distinguishes contexts on the same device")
{
  green_context_helper gc_helper(8, 0);

  // Two green contexts on the same device are needed to exercise the fact that
  // to_string() embeds the green context handle in addition to the device id.
  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  const auto dp0 = data_place::green_ctx(gc0_view);
  const auto dp1 = data_place::green_ctx(gc1_view);

  const ::std::string s0 = dp0.to_string();
  const ::std::string s1 = dp1.to_string();

  // Both places live on device 0 and expose the green context in their name.
  EXPECT(s0.find("dev=0") != ::std::string::npos);
  EXPECT(s1.find("dev=0") != ::std::string::npos);
  EXPECT(s0.find("ctx=") != ::std::string::npos);
  EXPECT(s1.find("ctx=") != ::std::string::npos);

  // Different green contexts on the same device must produce different names.
  EXPECT(s0 != s1);

  // A fresh place for the same green context yields the same name.
  const auto dp0_copy = data_place::green_ctx(gc0_view);
  EXPECT(dp0.to_string() == dp0_copy.to_string());
};

UNITTEST("green context exec_place equality with green_ctx_data_place flag")
{
  green_context_helper gc_helper(8, 0);

  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  // Create exec_places with use_green_ctx_data_place=true
  const auto p0a = exec_place::green_ctx(gc0_view, true);
  const auto p0b = exec_place::green_ctx(gc0_view, true);
  const auto p1  = exec_place::green_ctx(gc1_view, true);

  // Same green context should be equal
  EXPECT(p0a == p0b);

  // Different green contexts should NOT be equal
  EXPECT(p0a != p1);

  // Affine data place should be resolved but not a plain device when use_green_ctx_data_place=true
  EXPECT(p0a.affine_data_place().is_resolved());
  EXPECT(!p0a.affine_data_place().is_device());
};

UNITTEST("green context exec_place and data_place with different data place modes")
{
  green_context_helper gc_helper(8, 0);

  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  // Create exec_places for same green context with different use_green_ctx_data_place settings
  const auto ep0_device_affine = exec_place::green_ctx(gc0_view, false); // affine = device data place
  const auto ep0_green_affine  = exec_place::green_ctx(gc0_view, true); // affine = green ctx data place

  // Same green context exec_places should be equal regardless of data place mode
  // (exec_place identity is about the green context, not the affine data place)
  EXPECT(ep0_device_affine == ep0_green_affine);

  // But their affine data places should be different
  EXPECT(ep0_device_affine.affine_data_place() != ep0_green_affine.affine_data_place());
  EXPECT(ep0_device_affine.affine_data_place().is_device());
  EXPECT(!ep0_green_affine.affine_data_place().is_device());

  // Different green contexts should NOT be equal, regardless of data place mode
  const auto ep1_device_affine = exec_place::green_ctx(gc1_view, false);
  const auto ep1_green_affine  = exec_place::green_ctx(gc1_view, true);

  EXPECT(ep0_device_affine != ep1_device_affine);
  EXPECT(ep0_device_affine != ep1_green_affine);
  EXPECT(ep0_green_affine != ep1_device_affine);
  EXPECT(ep0_green_affine != ep1_green_affine);

  // Test green context data places directly
  const auto dp0 = data_place::green_ctx(gc0_view);
  const auto dp1 = data_place::green_ctx(gc1_view);

  // Different green context data places should NOT be equal
  EXPECT(dp0 != dp1);

  // Green context data place should NOT equal regular device data place
  EXPECT(dp0 != data_place::device(0));

  // Green context data place should equal affine of exec_place with use_green_ctx_data_place=true
  EXPECT(dp0 == ep0_green_affine.affine_data_place());
};

UNITTEST("green context data_place as unordered_map key")
{
  green_context_helper gc_helper(8, 0);

  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  // Create green context-specific data places (the kind used when
  // use_green_ctx_data_place = true). These are distinct from data_place::device(0).
  const auto dp0 = data_place::green_ctx(gc0_view);
  const auto dp1 = data_place::green_ctx(gc1_view);

  // Different green contexts on the same device must be distinguished as different keys.
  EXPECT(dp0 != dp1);
  // Both are different from the regular device data place
  EXPECT(dp0 != data_place::device(0));
  EXPECT(dp1 != data_place::device(0));

  ::std::unordered_map<data_place, int, hash<data_place>> map;

  // Insert green context data places - different green contexts should be different keys
  map[dp0] = 100;
  map[dp1] = 200;

  // Verify lookups work correctly
  EXPECT(map[dp0] == 100);
  EXPECT(map[dp1] == 200);
  EXPECT(map.size() == 2);

  // Verify that a new data_place for the same green context finds the same entry
  const auto dp0_copy = data_place::green_ctx(gc0_view);
  EXPECT(map[dp0_copy] == 100);

  // Mix with regular device data place
  map[data_place::device(0)] = 300;
  EXPECT(map.size() == 3);
  EXPECT(map[data_place::device(0)] == 300);

  // Green context data place and device data place should be different keys
  EXPECT(map[dp0] == 100); // Still 100, not overwritten
};

UNITTEST("green context exec_place as unordered_map key")
{
  green_context_helper gc_helper(8, 0);

  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  // Create exec_places without use_green_ctx_data_place flag (default).
  // Their affine data_place is data_place::device(0), not a green context-specific one.
  const auto ep0 = exec_place::green_ctx(gc0_view);
  const auto ep1 = exec_place::green_ctx(gc1_view);

  // Both share the same affine data_place (the device), but they must still be
  // distinguished as different exec_place keys in the map.
  EXPECT(ep0.affine_data_place() == ep1.affine_data_place());
  EXPECT(ep0.affine_data_place() == data_place::device(0));
  EXPECT(ep0 != ep1);

  ::std::unordered_map<exec_place, int, hash<exec_place>> map;

  // Insert green context exec places - different green contexts should be different keys
  // even though they share the same affine data_place
  map[ep0] = 100;
  map[ep1] = 200;

  // Verify lookups work correctly
  EXPECT(map[ep0] == 100);
  EXPECT(map[ep1] == 200);
  EXPECT(map.size() == 2);

  // Verify that a new exec_place for the same green context finds the same entry
  const auto ep0_copy = exec_place::green_ctx(gc0_view);
  EXPECT(map[ep0_copy] == 100);

  // Mix with regular device exec place - should be a different key
  map[exec_place::device(0)] = 300;
  EXPECT(map.size() == 3);
  EXPECT(map[exec_place::device(0)] == 300);

  // Green context exec place should still have its value
  EXPECT(map[ep0] == 100);
};

UNITTEST("green context data_place as std::map key")
{
  green_context_helper gc_helper(8, 0);

  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  const auto dp0 = data_place::green_ctx(gc0_view);
  const auto dp1 = data_place::green_ctx(gc1_view);

  // Different green contexts must be distinguished
  EXPECT(dp0 != dp1);

  ::std::map<data_place, int> map;

  // Insert green context data places
  map[dp0] = 100;
  map[dp1] = 200;

  // Verify lookups work correctly
  EXPECT(map[dp0] == 100);
  EXPECT(map[dp1] == 200);
  EXPECT(map.size() == 2);

  // Verify that a new data_place for the same green context finds the same entry
  const auto dp0_copy = data_place::green_ctx(gc0_view);
  EXPECT(map[dp0_copy] == 100);

  // Mix with regular device data place
  map[data_place::device(0)] = 300;
  EXPECT(map.size() == 3);
  EXPECT(map[data_place::device(0)] == 300);
  EXPECT(map[dp0] == 100); // Still 100, not overwritten
};

UNITTEST("green context exec_place as std::map key")
{
  green_context_helper gc_helper(8, 0);

  if (gc_helper.get_count() < 2)
  {
    return;
  }

  const auto gc0_view = gc_helper.get_view(0);
  const auto gc1_view = gc_helper.get_view(1);

  const auto ep0 = exec_place::green_ctx(gc0_view);
  const auto ep1 = exec_place::green_ctx(gc1_view);

  // Both share the same affine data_place but must be distinguished
  EXPECT(ep0.affine_data_place() == ep1.affine_data_place());
  EXPECT(ep0 != ep1);

  ::std::map<exec_place, int> map;

  // Insert green context exec places
  map[ep0] = 100;
  map[ep1] = 200;

  // Verify lookups work correctly
  EXPECT(map[ep0] == 100);
  EXPECT(map[ep1] == 200);
  EXPECT(map.size() == 2);

  // Verify that a new exec_place for the same green context finds the same entry
  const auto ep0_copy = exec_place::green_ctx(gc0_view);
  EXPECT(map[ep0_copy] == 100);

  // Mix with regular device exec place
  map[exec_place::device(0)] = 300;
  EXPECT(map.size() == 3);
  EXPECT(map[exec_place::device(0)] == 300);
  EXPECT(map[ep0] == 100); // Still 100
};

UNITTEST("green context data_place allocate/deallocate preserve the current device")
{
  // The leak is only observable when the place's device differs from the
  // calling thread's current device, so this needs two GPUs.
  const int ndevs = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  if (ndevs < 2)
  {
    return;
  }

  // Leave the device we entered with, not device 0, so later tests do not
  // inherit changed state (the helper constructor itself switches devices).
  const int entry_dev = ::cuda::experimental::places::cuda_try<cudaGetDevice>();
  SCOPE(exit)
  {
    ::cuda::experimental::places::cuda_try(::cudaSetDevice(entry_dev));
  };

  green_context_helper gc_helper(8, 0);
  if (gc_helper.get_count() < 1)
  {
    return;
  }

  const auto dp = data_place::green_ctx(gc_helper.get_view(0));

  ::cuda::experimental::places::cuda_try(::cudaSetDevice(1));

  void* const ptr = dp.allocate(1024 * 1024);
  EXPECT(::cuda::experimental::places::cuda_try<cudaGetDevice>() == 1);

  dp.deallocate(ptr, 1024 * 1024);
  EXPECT(::cuda::experimental::places::cuda_try<cudaGetDevice>() == 1);
};
#  endif // UNITTESTED_FILE
} // end namespace cuda::experimental::places

#endif // _CCCL_CTK_AT_LEAST(12, 4)
