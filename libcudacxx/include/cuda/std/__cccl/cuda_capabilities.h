//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CCCL_CUDA_CAPABILITIES
#define __CCCL_CUDA_CAPABILITIES

#include <cuda/std/__cccl/system_header.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cccl/cuda_toolkit.h>
#include <cuda/std/__cccl/ptx_isa.h> // the targets that the built-in <nv/target> of older NVRTC versions lacks

#include <nv/target>

/// In device code, _CCCL_PTX_ARCH() expands to the PTX version for which we are compiling.
/// In host code, _CCCL_PTX_ARCH()'s value is implementation defined.
#if _CCCL_CUDA_COMPILER(NVHPC)
// NV_TARGET_MINIMUM_SM_INTEGER is the oldest target PTX version, and is defined when compiling both host code and
// device code.
#  define _CCCL_PTX_ARCH() (NV_TARGET_MINIMUM_SM_INTEGER * 10)
#elif !defined(__CUDA_ARCH__)
#  define _CCCL_PTX_ARCH() 0
#else
#  define _CCCL_PTX_ARCH() __CUDA_ARCH__
#endif

// NVVM-latest is currently enabled for SM100 and later
#define _CCCL_IF_ELSE_NVVM_LATEST_TARGET(_Then, _Else) NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100, _Then, _Else)
#define _CCCL_IF_NVVM_LATEST_TARGET(...)               _CCCL_IF_ELSE_NVVM_LATEST_TARGET((__VA_ARGS__), ())

// Dispatch to SM versions with slow FP64 (32:1 or 64:1 FP32/FP64 ratio)
// This generally matches desktop GPUs. SM_103a is an exception because it represents datacenter GPUs with slow FP64.
// The listed SM versions are conservative because, for example, sm_80 SASS runs on both sm_80 and sm_86 GPUs, and there
// is not way to disambiguate them.
#if _CCCL_CUDA_COMPILER(NVHPC)
#  define _CCCL_DISPATCH_SLOW_FP64_TARGET(...) \
    NV_DISPATCH_TARGET(                        \
      NV_IS_EXACTLY_SM_75,                     \
      (__VA_ARGS__),                           \
      NV_IS_EXACTLY_SM_86,                     \
      (__VA_ARGS__),                           \
      NV_IS_EXACTLY_SM_87,                     \
      (__VA_ARGS__),                           \
      NV_IS_EXACTLY_SM_88,                     \
      (__VA_ARGS__),                           \
      NV_IS_EXACTLY_SM_89,                     \
      (__VA_ARGS__),                           \
      NV_HAS_FEATURE_SM_103a,                  \
      (__VA_ARGS__),                           \
      NV_IS_EXACTLY_SM_110,                    \
      (__VA_ARGS__),                           \
      NV_IS_EXACTLY_SM_120,                    \
      (__VA_ARGS__),                           \
      NV_IS_EXACTLY_SM_121,                    \
      (__VA_ARGS__))
// Every other compiler knows the target when it preprocesses. Select the branch here: NV_DISPATCH_TARGET would expand
// all nine conditions and their branches at every use.
#elif _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_75 || _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_86   \
  || _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_87 || _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_88    \
  || _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_89 || _NV_TARGET_BOOL___NV_HAS_FEATURE_SM_103a \
  || _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_110 || _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_120  \
  || _NV_TARGET_BOOL___NV_IS_EXACTLY_SM_121
#  define _CCCL_DISPATCH_SLOW_FP64_TARGET(...) {__VA_ARGS__}
#else // ^^^ slow FP64 ^^^ / vvv fast FP64 vvv
#  define _CCCL_DISPATCH_SLOW_FP64_TARGET(...) \
    {                                          \
    }
#endif // ^^^ fast FP64 ^^^

#ifdef _CCCL_DOXYGEN_INVOKED // Only parse this during doxygen passes:
//! When this macro is defined, Programmatic Dependent Launch (PDL) is disabled across CCCL
#  define CCCL_DISABLE_PDL
#endif // _CCCL_DOXYGEN_INVOKED

#ifdef CCCL_DISABLE_PDL
#  define _CCCL_HAS_PDL() 0
#else // CCCL_DISABLE_PDL
#  define _CCCL_HAS_PDL() 1
#endif // CCCL_DISABLE_PDL

#if _CCCL_HAS_PDL()
// Waits for the previous kernel to complete (when it reaches its final membar). Should be put before the first global
// memory access in a kernel.
#  define _CCCL_PDL_GRID_DEPENDENCY_SYNC() NV_IF_TARGET(NV_PROVIDES_SM_90, ::cudaGridDependencySynchronize();)
// Allows the subsequent kernel in the same stream to launch. Can be put anywhere in a kernel.
// Heuristic(ahendriksen): put it after the last load.
#  define _CCCL_PDL_TRIGGER_NEXT_LAUNCH() NV_IF_TARGET(NV_PROVIDES_SM_90, ::cudaTriggerProgrammaticLaunchCompletion();)
#else // _CCCL_HAS_PDL()
#  define _CCCL_PDL_GRID_DEPENDENCY_SYNC()
#  define _CCCL_PDL_TRIGGER_NEXT_LAUNCH()
#endif // _CCCL_HAS_PDL()

// Internal opt-out: when `_CCCL_DISABLE_DYNAMIC_CLUSTER_LAUNCH` is defined, CCCL device algorithms do not launch
// kernels with runtime (dynamic) thread-block cluster extents (in particular, CUB's DeviceBatchedTopK cluster backend
// is disabled). Kernels with static cluster extents (`__cluster_dims__`) and the standalone `cuda::launch` cluster APIs
// are unaffected.
#ifdef _CCCL_DISABLE_DYNAMIC_CLUSTER_LAUNCH
#  define _CCCL_HAS_DYNAMIC_CLUSTER_LAUNCH() 0
#else // _CCCL_DISABLE_DYNAMIC_CLUSTER_LAUNCH
#  define _CCCL_HAS_DYNAMIC_CLUSTER_LAUNCH() 1
#endif // _CCCL_DISABLE_DYNAMIC_CLUSTER_LAUNCH

// Check whether the relocatable device code (RDC) is being generated.
#if defined(__CUDACC_RDC__) || defined(__CLANG_RDC__) || defined(_NVHPC_RDC)
#  define _CCCL_HAS_RDC() 1
#else // ^^^ has RDC ^^^ / vvv no RDC vvv
#  define _CCCL_HAS_RDC() 0
#endif // ^^^ no RDC ^^^

// Check whether extensible whole program is being compiled.
#ifdef __CUDACC_EWP__
#  define _CCCL_HAS_EWP() 1
#else // ^^^ has EWP ^^^ / vvv no EWP vvv
#  define _CCCL_HAS_EWP() 0
#endif // ^^^ no EWP ^^^

// Control whether device runtime APIs can be used, because they require libcudadevrt to be linked. Defaults to true
// when RDC or EWP are enabled. Can be disabled by defining CCCL_DISABLE_DEVICE_RUNTIME.
#if (_CCCL_HAS_RDC() || _CCCL_HAS_EWP()) && !defined(CCCL_DISABLE_DEVICE_RUNTIME)
#  define _CCCL_HAS_DEVICE_RUNTIME() 1
#else // ^^^ has device runtime ^^^ / vvv no device runtime vvv
#  define _CCCL_HAS_DEVICE_RUNTIME() 0
#endif // ^^^ no device runtime ^^^

// Some functions can be called from host or device code and launch kernels inside. Thus, they use CUDA Dynamic
// Parallelism (CDP) and require compiling with Relocatable Device Code (RDC) or extensible whole program (EWP) and link
// with device runtime library. CDP is unsupported with clang-cuda below 22.
// TODO(bgruber): remove CUB_DISABLE_CDP in CCCL 4.0
#if _CCCL_HAS_DEVICE_RUNTIME() && !defined(CCCL_DISABLE_CDP) && !defined(CUB_DISABLE_CDP) \
  && !_CCCL_CUDA_COMPILER(CLANG, <, 22)
// We have CDP, so host and device APIs can call kernels
#  define _CCCL_HAS_CDP() 1
#else // ^^^ has CDP ^^^ / vvv no CDP vvv
// We don't have CDP, only host APIs can call kernels
#  define _CCCL_HAS_CDP() 0
#endif // ^^^ no CDP ^^^

// When RDC is enabled, __launch_bounds__ cannot be used reliably. See #902.
#if !_CCCL_HAS_RDC() && !defined(CCCL_DISABLE_LAUNCH_BOUNDS)
#  define _CCCL_LAUNCH_BOUNDS(...) __launch_bounds__(__VA_ARGS__)
#else // ^^^ has launch bounds attribute ^^^ / vvv no launch bounds attribute vvv
#  define _CCCL_LAUNCH_BOUNDS(...)
#endif // ^^^ no launch bounds attribute ^^^

// __block_size__ attribute is available for nvcc and nvrtc 12.9+ for hopper+ architectures. For older nvcc and nvrtc,
// we can fallback to __cluster_dims__ attribute only specifying the ncta per cluster.
// This attribute should be used only for cluster launches.
#if (_CCCL_CUDA_COMPILER(NVCC, >=, 12, 9) || _CCCL_CUDA_COMPILER(NVRTC, >=, 12, 9)) && _CCCL_PTX_ARCH() >= 900
#  define _CCCL_BLOCK_SIZE(_NTID, _NCTA_PER_CLUSTER) __block_size__(_NTID, _NCTA_PER_CLUSTER)
#elif (_CCCL_CUDA_COMPILER(NVCC) || _CCCL_CUDA_COMPILER(NVRTC)) && _CCCL_PTX_ARCH() >= 900
#  define _CCCL_BLOCK_SIZE(_NTID, _NCTA_PER_CLUSTER) __cluster_dims__ _NCTA_PER_CLUSTER
#else // ^^ has __block_size__ attribute ^^^ / vvv no __block_size__ attribute vvv
#  define _CCCL_BLOCK_SIZE(_NTID, _NCTA_PER_CLUSTER)
#endif // ^^^ no __block_size__ attribute ^^^

// `_CCCL_LAUNCH_BOUNDS` plus the optional third `maxBlocksPerCluster` operand, which nvcc, nvrtc, and clang-cuda 18+
// (clang gained `.maxclusterrank` in 18) accept on the SM90+ device pass but reject on host/pre-SM90 passes. So emit it
// only there and fall back to the 2-argument form elsewhere -- those passes never launch clusters.
#if (_CCCL_CUDA_COMPILER(NVCC) || _CCCL_CUDA_COMPILER(NVRTC) || _CCCL_CUDA_COMPILER(CLANG, >=, 18)) \
  && _CCCL_PTX_ARCH() >= 900
#  define _CCCL_LAUNCH_BOUNDS_CLUSTER(_MAX_THREADS_PER_BLOCK, _MIN_BLOCKS_PER_SM, _MAX_BLOCKS_PER_CLUSTER) \
    _CCCL_LAUNCH_BOUNDS(_MAX_THREADS_PER_BLOCK, _MIN_BLOCKS_PER_SM, _MAX_BLOCKS_PER_CLUSTER)
#else // ^^^ SM90+ device pass ^^^ / vvv host / pre-SM90 / non-CUDA pass vvv
#  define _CCCL_LAUNCH_BOUNDS_CLUSTER(_MAX_THREADS_PER_BLOCK, _MIN_BLOCKS_PER_SM, _MAX_BLOCKS_PER_CLUSTER) \
    _CCCL_LAUNCH_BOUNDS(_MAX_THREADS_PER_BLOCK, _MIN_BLOCKS_PER_SM)
#endif // SM90+ CUDA device pass (nvcc / nvrtc / clang-cuda)

#if _CCCL_HAS_CDP()
#  ifdef CUDA_FORCE_CDP1_IF_SUPPORTED
#    error "CUDA Dynamic Parallelism 1 is no longer supported. Please undefine CUDA_FORCE_CDP1_IF_SUPPORTED."
#  endif // CUDA_FORCE_CDP1_IF_SUPPORTED
#endif // _CCCL_HAS_CDP()

#endif // __CCCL_CUDA_CAPABILITIES
