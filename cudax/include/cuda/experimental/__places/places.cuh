//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/** @file
 *
 * @brief Defines abstractions for places where data is stored and places where execution is carried.
 *
 * @note Places should not depend on STF. Remaining STF utility includes below are legacy coupling;
 *       new code should avoid deepening it. STF pulls `places` API into `cuda::experimental::stf`
 *       from STF-only headers (e.g. `stf_places_into_stf_core.cuh`), not the other way around.
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__exception/exception_macros.h>
#include <cuda/std/__exception/throw_error.h>
#include <cuda/std/__host_stdlib/memory>
#include <cuda/std/__host_stdlib/mutex>

#include <cuda/experimental/__places/data_place_impl.cuh>
#include <cuda/experimental/__places/data_place_interface.cuh>
#include <cuda/experimental/__places/exec/green_ctx_view.cuh>
#include <cuda/experimental/__places/exec/locality_domain_view.cuh>
#include <cuda/experimental/__places/exec_place_resources.cuh>
#include <cuda/experimental/__places/stream_pool.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <stdexcept>
#include <string>
#include <tuple>
#include <typeinfo>
#include <vector>

#include <cuda.h>

#include <sys/types.h>

#ifdef UNITTESTED_FILE
#  include <unordered_map>
#endif // UNITTESTED_FILE

// Used only for unit tests, not in the actual implementation
#ifdef UNITTESTED_FILE
#  include <map>
#endif
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/dimensions.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>

// Sync only will not move data....
// Data place none?

// Forward-declare so places.cuh can take async_resources_handle& as a
// convenience overload parameter without depending on STF headers.
namespace cuda::experimental::stf
{
class async_resources_handle;
} // namespace cuda::experimental::stf

namespace cuda::experimental::places
{
namespace sump = ::cuda::experimental::stf::sump;
using ::cuda::experimental::stf::box;
using ::cuda::experimental::stf::cuda_safe_call;
using ::cuda::experimental::stf::cuda_try;
using ::cuda::experimental::stf::dim4;
using ::cuda::experimental::stf::each;
using ::cuda::experimental::stf::hash_all;
using ::cuda::experimental::stf::hash_combine;
using ::cuda::experimental::stf::mv;
using ::cuda::experimental::stf::pos4;

template <typename T>
struct hash;

class exec_place;

// Green contexts are only supported since CUDA 12.4

class data_place_composite;

// Forward declarations of composite allocator functions — defined in localized_array.cuh
void* allocate_composite_data_place(const data_place_composite& p, dim4 data_dims, size_t elemsize);
void deallocate_composite_data_place(void* ptr);

/**
 * @brief Designates where data will be stored (CPU memory vs. on device 0 (first GPU), device 1 (second GPU), ...)
 *
 * This class uses a polymorphic design where all place types (host, managed, device,
 * composite, future extensions) implement a common data_place_interface. The data_place class
 * holds a shared_ptr to this interface and delegates operations to it.
 */
//! Tag selecting which grid axes a replicated data place replicates over
//! (the remaining axes are SHARED: their fibers use one common instance)
template <size_t... axes>
struct replicate_over_t
{};
template <size_t... axes>
inline constexpr replicate_over_t<axes...> replicate_over{};

class data_place
{
  template <typename T>
  _CCCL_HOST_API static ::std::shared_ptr<data_place_interface> make_static_instance()
  {
    static T instance;
    // Build the aliasing shared_ptr exactly once and hand out copies. Besides
    // avoiding a redundant control block per call, this keeps the factory
    // thread-safe if T ever derives from enable_shared_from_this: constructing
    // a shared_ptr from a raw pointer writes the object's weak-this member, so
    // doing it on every call would race across host threads. The guarded
    // function-local static performs that write once; later calls only copy
    // the handle (atomic refcount bump).
    static const ::std::shared_ptr<data_place_interface> handle{&instance, [](data_place_interface*) {}};
    return handle;
  }

public:
  _CCCL_HOST_API explicit data_place(::std::shared_ptr<data_place_interface> impl)
      : pimpl_(::cuda::experimental::places::mv(impl))
  {}
  /**
   * @brief Default constructor. The object is initialized as invalid.
   */
  _CCCL_HOST_API data_place()
      : pimpl_(make_static_instance<data_place_invalid>())
  {}

  _CCCL_HIDE_FROM_ABI data_place(const data_place&)            = default;
  _CCCL_HIDE_FROM_ABI data_place(data_place&&)                 = default;
  _CCCL_HIDE_FROM_ABI data_place& operator=(const data_place&) = default;
  _CCCL_HIDE_FROM_ABI data_place& operator=(data_place&&)      = default;

  /**
   * @brief Represents an invalid `data_place` object.
   */
  _CCCL_HOST_API static data_place invalid()
  {
    return data_place(make_static_instance<data_place_invalid>());
  }

  /**
   * @brief Represents the host CPU as the `data_place` (pinned host memory, or
   * memory which should be pinned by CUDASTF).
   */
  _CCCL_HOST_API static data_place host()
  {
    return data_place(make_static_instance<data_place_host>());
  }

  /**
   * @brief Represents a managed memory location as the `data_place`.
   */
  _CCCL_HOST_API static data_place managed()
  {
    return data_place(make_static_instance<data_place_managed>());
  }

  /// This actually does not define a data_place, but means that we should use
  /// the data place affine to the execution place
  _CCCL_HOST_API static data_place affine()
  {
    return data_place(make_static_instance<data_place_affine>());
  }

  /**
   * @brief Constant representing a placeholder that lets the library automatically select a GPU device as the
   * `data_place`.
   */
  _CCCL_HOST_API static data_place device_auto()
  {
    return data_place(make_static_instance<data_place_device_auto>());
  }

  /** @brief Data is placed on device with index dev_id. */
  _CCCL_HOST_API static data_place device(int dev_id = 0)
  {
    static int const ndevs = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();

    EXPECT((dev_id >= 0 && dev_id < ndevs), "Invalid device ID ", dev_id);

    static data_place_device* impls = [] {
      auto* result = static_cast<data_place_device*>(::operator new[](ndevs * sizeof(data_place_device)));
      for (int i = 0; i < ndevs; ++i)
      {
        new (result + i) data_place_device(i);
      }
      return result;
    }();
    return data_place(::std::shared_ptr<data_place_interface>(&impls[dev_id], [](data_place_interface*) {}));
  }

  /**
   * @brief Select the embedded memory of the current device as `data_place`.
   */
  _CCCL_HOST_API static data_place current_device()
  {
    return device(::cuda::experimental::places::cuda_try<cudaGetDevice>());
  }

  // User-visible API when using a different partitioner than the one of the grid.
  // Constrained to partitioner objects so a raw partition function still picks
  // the partition_mapper overload below rather than being deduced here.
  template <
    typename partitioner_t,
    typename = ::cuda::std::enable_if_t<::cuda::std::is_class_v<partitioner_t>> /*, typename scalar_exec_place_t */>
  _CCCL_HOST_API static data_place composite(partitioner_t p, const exec_place& g);

  _CCCL_HOST_API static data_place composite(partition_mapper f, const exec_place& grid);

  /**
   * @brief Replicated data place: one full copy of the data in the affine
   * memory of every member of \p grid. READ-ONLY: tasks may only take read
   * access at this place (mutate the data at another place; the next
   * replicated read re-broadcasts). A single-place grid degenerates to that
   * place's affine data place (a plain place, not replicated): a live
   * replicated place always has at least two instances.
   */
  _CCCL_HOST_API static data_place replicated(const exec_place& grid);

  /**
   * @brief Deferred replicated data place: replicated over the grid of
   * whichever task the dependency is used with (materialized at task
   * acquisition; a scalar execution place degenerates to its affine data
   * place). The counterpart of affine() for replication. The deferred form
   * always replicates over every grid axis (axis grouping requires the
   * explicit replicate_over overload).
   */
  _CCCL_HOST_API static data_place replicated();

  /**
   * @brief Axis-grouped replication: one copy per coordinate of the
   * REPLICATED axes; the remaining (shared) axes' fibers share their
   * coordinate's instance. Fiber members must be co-located (equal affine
   * data places) -- validated at construction. Example: on a (K, 2) grid of
   * K devices x 2 domains, replicated(grid, replicate_over<0>) places one
   * copy per device, shared by the device's two domains. When the replicated
   * axes multiply out to a single instance, the result degenerates to the
   * shared members' (co-located) affine data place, like the single-place
   * grid of the all-axes overload.
   */
  template <size_t... axes>
  _CCCL_HOST_API static data_place replicated(const exec_place& grid, replicate_over_t<axes...>);

#if _CCCL_CTK_AT_LEAST(12, 4)
  _CCCL_HOST_API static data_place green_ctx(const green_ctx_view& gc_view);
#endif // _CCCL_CTK_AT_LEAST(12, 4)

  /**
   * @brief Create a data place pinned to one locality domain of a device
   *
   * Defined in `exec/locality_domain.cuh`. On toolkits older than CUDA 13.4
   * the place gracefully degrades to plain device memory.
   */
  static data_place locality_domain(const locality_domain_view& view);
  static data_place locality_domain(int dev_id, int domain_id);

  _CCCL_HOST_API bool operator==(const data_place& rhs) const
  {
    // Same pointer means same place
    if (pimpl_.get() == rhs.pimpl_.get())
    {
      return true;
    }
    return pimpl_->cmp(*rhs.pimpl_) == 0;
  }

  _CCCL_HOST_API bool operator!=(const data_place& rhs) const
  {
    return !(*this == rhs);
  }

  // To use in a ::std::map indexed by data_place
  _CCCL_HOST_API bool operator<(const data_place& rhs) const
  {
    return pimpl_->cmp(*rhs.pimpl_) < 0;
  }

  _CCCL_HOST_API bool operator>(const data_place& rhs) const
  {
    return rhs < *this;
  }

  _CCCL_HOST_API bool operator<=(const data_place& rhs) const
  {
    return !(rhs < *this);
  }

  _CCCL_HOST_API bool operator>=(const data_place& rhs) const
  {
    return !(*this < rhs);
  }

  // Defined later after data_place_composite is complete
  _CCCL_HOST_API bool is_composite() const;
  _CCCL_HOST_API bool is_replicated() const noexcept;

  //! Number of data instances a dependency at this place resolves to
  _CCCL_HOST_API size_t instance_count() const;
  //! Data place of the r-th instance (r < instance_count()); *this when
  //! the place resolves to a single instance
  _CCCL_HOST_API data_place member(size_t r) const;
  //! Instance index the given (linear) grid place resolves to; 0 when the
  //! place resolves to a single instance. With axis-grouped replication,
  //! places differing only along SHARED axes map to the same instance.
  _CCCL_HOST_API size_t instance_of(size_t place_index) const;

  _CCCL_HOST_API bool is_invalid() const
  {
    const auto& ref = *pimpl_;
    return typeid(ref) == typeid(data_place_invalid);
  }

  _CCCL_HOST_API bool is_host() const
  {
    const auto& ref = *pimpl_;
    return typeid(ref) == typeid(data_place_host);
  }

  _CCCL_HOST_API bool is_managed() const
  {
    const auto& ref = *pimpl_;
    return typeid(ref) == typeid(data_place_managed);
  }

  _CCCL_HOST_API bool is_affine() const
  {
    const auto& ref = *pimpl_;
    return typeid(ref) == typeid(data_place_affine);
  }

  _CCCL_HOST_API bool is_device() const
  {
    const auto& ref = *pimpl_;
    return typeid(ref) == typeid(data_place_device);
  }

  _CCCL_HOST_API bool is_device_auto() const
  {
    const auto& ref = *pimpl_;
    return typeid(ref) == typeid(data_place_device_auto);
  }

  _CCCL_HOST_API bool is_resolved() const
  {
    return pimpl_->is_resolved();
  }

  _CCCL_HOST_API ::std::string to_string() const
  {
    return pimpl_->to_string();
  }

  /**
   * @brief Whether the ordinal index fully identifies this data place.
   *
   * Managed memory, host memory and ordinary devices are canonical.
   * For a canonical place `p`, `from_index(to_index(p)) == p`.
   * A resolved place can still require additional identity, such as a
   * green context handle or a locality domain ID.
   */
  _CCCL_HOST_API bool is_canonical() const
  {
    return is_device() || is_host() || is_managed();
  }

  /**
   * @brief Returns the index corresponding to the device ordinal of `p`.
   *
   * Distinct places can share an index. Only use the index as a place
   * identifier when `is_canonical()` holds for every place being indexed.
   *
   * @pre The ordinal is managed (-2), host (-1) or a valid device ordinal.
   */
  _CCCL_HOST_API friend size_t to_index(const data_place& p)
  {
    const int devid = p.pimpl_->get_device_ordinal();
    EXPECT(devid >= -2, "Data place with device id ", devid, " does not refer to a device.");
    _CCCL_ASSERT(devid < ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>(), "Invalid device id");
    return devid + 2;
  }

  /**
   * @brief Returns the canonical data place for an ordinal index.
   *
   * For every valid index, `to_index(from_index(n)) == n`. An index shared
   * by a green context and its device always decodes to the ordinary device.
   *
   * @pre `n` is 0 for managed memory, 1 for host memory or 2 plus a valid device ordinal.
   */
  _CCCL_HOST_API friend data_place from_index(size_t n)
  {
    if (n == 0)
    {
      return data_place::managed();
    }
    if (n == 1)
    {
      return data_place::host();
    }
    return data_place::device(static_cast<int>(n - 2));
  }

  /**
   * @brief Returns the device ordinal (0 = first GPU, 1 = second GPU, ... and by convention the CPU is -1)
   * Requires that `p` is initialized.
   */
  _CCCL_HOST_API friend int device_ordinal(const data_place& p)
  {
    return p.pimpl_->get_device_ordinal();
  }

  _CCCL_HOST_API const partition_mapper& get_partitioner() const
  {
    return pimpl_->get_partitioner();
  }

  // Defined later after exec_place is complete
  _CCCL_HOST_API exec_place affine_exec_place() const;

  /**
   * @brief Compute a hash value for this data place
   *
   * Used by std::hash specialization for unordered containers.
   */
  _CCCL_HOST_API size_t hash() const
  {
    return pimpl_->hash();
  }

  _CCCL_HOST_API augmented_stream getDataStream(exec_place_resources& res) const;

  /**
   * @brief Get the underlying interface pointer
   *
   * This is primarily for internal use and backward compatibility.
   */
  _CCCL_HOST_API const ::std::shared_ptr<data_place_interface>& get_impl() const
  {
    return pimpl_;
  }

  /**
   * @brief Create a physical memory allocation for this place (VMM API)
   *
   * Standalone call: the place does not need to be activated first, and the
   * calling thread's current device is left unchanged.
   */
  _CCCL_HOST_API CUresult mem_create(CUmemGenericAllocationHandle* handle, size_t size) const
  {
    return pimpl_->mem_create(handle, size);
  }

  /**
   * @brief Allocate memory at this data place (raw allocation)
   *
   * Standalone call: the place does not need to be activated first, and the
   * calling thread's current device is left unchanged.
   */
  _CCCL_HOST_API void* allocate(::std::ptrdiff_t size, cudaStream_t stream = nullptr) const
  {
    return pimpl_->allocate(size, stream);
  }

  /**
   * @brief Allocate memory at this data place for a tensor with the given
   * extents (geometry-aware allocation)
   *
   * For most places this is equivalent to allocate(prod(data_dims) * elemsize);
   * composite places use the geometry to back each block of the allocation on
   * the place that owns it according to the partitioner. Extents follow the
   * dimension-0-fastest convention of dim4::get_index().
   *
   * Standalone call: the place does not need to be activated first, and the
   * calling thread's current device is left unchanged.
   *
   * @throws std::invalid_argument if the product of the extents and elemsize
   * overflows size_t or exceeds PTRDIFF_MAX
   */
  _CCCL_HOST_API void* allocate_nd(dim4 data_dims, size_t elemsize, cudaStream_t stream = nullptr) const
  {
    // An unchecked x*y*z*t*elemsize product can wrap: an ordinary place would
    // then silently return a tiny allocation for an astronomically large
    // tensor, and a composite place would feed the degenerate size to its
    // partitioner. Reject any geometry whose byte count is not representable.
    size_t total_bytes = elemsize;
    for (const size_t extent : {data_dims.x, data_dims.y, data_dims.z, data_dims.t})
    {
      if (extent != 0 && total_bytes > (::cuda::std::numeric_limits<size_t>::max)() / extent)
      {
        _CCCL_THROW_STD(invalid_argument, "allocate_nd: extents and element size overflow the addressable byte count");
      }
      total_bytes *= extent;
    }
    if (total_bytes > static_cast<size_t>((::cuda::std::numeric_limits<::std::ptrdiff_t>::max)()))
    {
      _CCCL_THROW_STD(invalid_argument, "allocate_nd: allocation size exceeds PTRDIFF_MAX");
    }
    return pimpl_->allocate_nd(data_dims, elemsize, stream);
  }

  /**
   * @brief Deallocate memory at this data place (raw deallocation)
   *
   * Standalone call: the place does not need to be activated first, and the
   * calling thread's current device is left unchanged.
   */
  _CCCL_HOST_API void deallocate(void* ptr, size_t size, cudaStream_t stream = nullptr) const
  {
    pimpl_->deallocate(ptr, size, stream);
  }

  /**
   * @brief Returns true if allocation/deallocation is stream-ordered
   */
  _CCCL_HOST_API bool allocation_is_stream_ordered() const
  {
    return pimpl_->allocation_is_stream_ordered();
  }

private:
  ::std::shared_ptr<data_place_interface> pimpl_;
};

/** Declarations for unqualified lookup (friends are only found via ADL when a \c data_place argument is present). */
_CCCL_HOST_API inline data_place from_index(size_t n);
_CCCL_HOST_API inline size_t to_index(const data_place& p);
_CCCL_HOST_API inline int device_ordinal(const data_place& p);

// Forward declaration
class exec_place_scope;

/**
 * @brief Indicates where a computation takes place (CPU, dev0, dev1, ...)
 *
 * All execution places are modeled as grids. Scalar places (host, single device)
 * are simply 1-element grids. This unified model eliminates special-casing and
 * allows uniform iteration over any exec_place.
 */
class exec_place
{
public:
  /*
   * @brief Using the pimpl idiom. Public because a number of classes inherit from this.
   */
  class impl : public ::std::enable_shared_from_this<impl>
  {
  public:
    _CCCL_HIDE_FROM_ABI impl()          = default;
    impl(const impl&)                   = delete;
    impl& operator=(const impl&)        = delete;
    _CCCL_HIDE_FROM_ABI virtual ~impl() = default;

    _CCCL_HOST_API explicit impl(data_place place)
        : affine(::cuda::experimental::places::mv(place))
    {}

    // ===== Grid interface (all places are grids) =====

    /**
     * @brief Get the dimensions of this grid
     *
     * For scalar places, returns dim4(1, 1, 1, 1).
     */
    _CCCL_HOST_API virtual dim4 get_dims() const
    {
      return dim4(1, 1, 1, 1);
    }

    /**
     * @brief Get the total number of places in this grid
     */
    _CCCL_HOST_API virtual size_t size() const
    {
      return 1;
    }

    /**
     * @brief Get the impl of the sub-place at the given linear index
     *
     * For scalar places, idx must be 0 and returns shared_from_this().
     * For grids, returns the impl of the stored sub-place.
     */
    _CCCL_HOST_API virtual ::std::shared_ptr<impl> get_place(size_t idx);

    /**
     * @brief All sub-places of this grid, flattened in linear index order
     *
     * For scalar places, a single-element vector holding this place. Grids
     * override this to hand out their stored members wholesale.
     */
    _CCCL_HOST_API virtual ::std::vector<exec_place> places()
    {
      return {exec_place(shared_from_this())};
    }

    // ===== Activation/deactivation (indexed) =====

    /**
     * @brief Activate the sub-place at the given index
     *
     * For scalar places, idx must be 0.
     * Returns the previous execution state needed for deactivate().
     */
    virtual exec_place activate(size_t idx) const = 0;

    /**
     * @brief Deactivate the sub-place at the given index, restoring previous state
     */
    virtual void deactivate(const exec_place& prev, size_t idx) const = 0;

    // ===== Properties =====

    _CCCL_HOST_API virtual bool is_host() const
    {
      return false;
    }

    _CCCL_HOST_API virtual bool is_device() const
    {
      return false;
    }

    _CCCL_HOST_API virtual data_place affine_data_place() const
    {
      return affine;
    }

    _CCCL_HOST_API virtual ::std::string to_string() const
    {
      return "exec(" + affine.to_string() + ")";
    }

    _CCCL_HOST_API virtual void set_affine_data_place(data_place place)
    {
      affine = ::cuda::experimental::places::mv(place);
    }

    // ===== Comparison =====

    /**
     * @brief Three-way comparison
     * @return -1 if *this < rhs, 0 if *this == rhs, 1 if *this > rhs
     */
    _CCCL_HOST_API virtual int cmp(const impl& rhs) const
    {
      if (typeid(*this) != typeid(rhs))
      {
        return typeid(*this).before(typeid(rhs)) ? -1 : 1;
      }
      return (rhs.affine < affine) - (affine < rhs.affine);
    }

    _CCCL_HOST_API virtual size_t hash() const
    {
      return affine.hash();
    }

    // ===== Stream management =====

    /**
     * @brief Return the stream pool to draw streams from for this place.
     *
     * Pooled implementations (device, host) use the default body, which
     * looks up / lazily creates a per-place pool inside the supplied
     * registry, keyed by `this` (a stable singleton pointer for those
     * impls).
     *
     * Self-contained implementations (`exec_place_cuda_stream_impl`,
     * `exec_place_cuda_ctx_impl`) override this method and ignore the
     * registry, returning their embedded pool instead.
     *
     * The grid implementation forwards `res` to its first sub-place.
     *
     * @param for_computation If true, return the computation pool slot;
     *                        otherwise return the data-transfer slot.
     * @param res             Registry of per-place stream pools (typically
     *                        owned by an `async_resources_handle`).
     * @param self            The `exec_place` wrapping `*this` (kept for
     *                        derived overrides that need access to the
     *                        public-facing place).
     */
    [[nodiscard]] _CCCL_HOST_API virtual stream_pool&
    get_stream_pool(bool for_computation, exec_place_resources& res, [[maybe_unused]] const exec_place& self) const
    {
      auto& slot = res.get(this);
      return for_computation ? slot.compute : slot.data;
    }

    static constexpr size_t pool_size      = exec_place_default_pool_size;
    static constexpr size_t data_pool_size = exec_place_default_data_pool_size;

  private:
    friend class exec_place;
    data_place affine = data_place::invalid();
  };

  template <typename T>
  _CCCL_HOST_API static ::std::shared_ptr<impl> make_static_instance()
  {
    static T instance;
    // Build the aliasing shared_ptr exactly once and hand out copies.
    // exec_place::impl derives from enable_shared_from_this, so constructing a
    // shared_ptr from the raw &instance writes the object's weak-this member.
    // Doing that on every call races when multiple host threads request the
    // same singleton (e.g. concurrent parallel_for -> exec_place::current_device()).
    // The guarded function-local static performs that write once; later calls
    // only copy the handle (atomic refcount bump).
    static const ::std::shared_ptr<impl> handle{&instance, [](impl*) {}};
    return handle;
  }

  _CCCL_HIDE_FROM_ABI exec_place() = default;

  _CCCL_HOST_API bool operator==(const exec_place& rhs) const
  {
    if (pimpl.get() == rhs.pimpl.get())
    {
      return true;
    }
    return pimpl->cmp(*rhs.pimpl) == 0;
  }

  _CCCL_HOST_API bool operator!=(const exec_place& rhs) const
  {
    return !(*this == rhs);
  }

  _CCCL_HOST_API bool operator<(const exec_place& rhs) const
  {
    return pimpl->cmp(*rhs.pimpl) < 0;
  }

  _CCCL_HOST_API bool operator>(const exec_place& rhs) const
  {
    return rhs < *this;
  }

  _CCCL_HOST_API bool operator<=(const exec_place& rhs) const
  {
    return !(rhs < *this);
  }

  _CCCL_HOST_API bool operator>=(const exec_place& rhs) const
  {
    return !(*this < rhs);
  }

  _CCCL_HOST_API size_t hash() const
  {
    return pimpl->hash();
  }

  // ===== Grid interface (all places are grids) =====

  /**
   * @brief Get the dimensions of this grid
   *
   * For scalar places (host, single device), returns dim4(1, 1, 1, 1).
   */
  _CCCL_HOST_API dim4 get_dims() const
  {
    return pimpl->get_dims();
  }

  /**
   * @brief Get the total number of places in this grid
   */
  _CCCL_HOST_API size_t size() const
  {
    return pimpl->size();
  }

  /**
   * @brief Get the sub-place at the given linear index
   *
   * For scalar places, idx must be 0 and returns the place itself.
   */
  _CCCL_HOST_API exec_place get_place(size_t idx) const
  {
    return exec_place(pimpl->get_place(idx));
  }

  /**
   * @brief Get the sub-place at the given multi-dimensional position
   */
  _CCCL_HOST_API exec_place get_place(pos4 p) const
  {
    return get_place(get_dims().get_index(p));
  }

  /**
   * @brief All sub-places of this place, flattened in linear index order:
   * the grid's members, or a single-element vector for a scalar place.
   *
   * Equivalent to collecting `get_place(i)` for every `i < size()`, but grids
   * hand out their stored member vector wholesale.
   */
  [[nodiscard]] _CCCL_HOST_API ::std::vector<exec_place> places() const
  {
    return pimpl->places();
  }

  /**
   * @brief Return a grid with new dimensions and the same linear place order
   *
   * The product of @p dims must equal size(), and every extent must be
   * positive. This changes only the coordinate system: for every linear index
   * `i`, `result.get_place(i) == get_place(i)`.
   *
   * @param[in] dims New grid dimensions
   * @return A grid over the same places with dimensions @p dims
   */
  [[nodiscard]] _CCCL_HOST_API exec_place reshape(const dim4& dims) const;

  /**
   * @brief Collapse a contiguous inclusive range of grid axes
   *
   * Axes in [`first_axis`, `last_axis`] are replaced by one axis whose extent
   * is their product. Later axes shift left and trailing extents become one.
   * Linear place order is preserved.
   *
   * @param[in] first_axis First axis to collapse (inclusive)
   * @param[in] last_axis Last axis to collapse (inclusive)
   * @return A grid over the same places with the selected axes collapsed
   */
  [[nodiscard]] _CCCL_HOST_API exec_place collapse_axes(size_t first_axis, size_t last_axis) const;

  // ===== Activation =====

  /**
   * @brief Activate the sub-place at the given index
   *
   * Returns an exec_place_scope RAII guard that automatically deactivates when destroyed.
   * For scalar places, idx should be 0 (the default).
   *
   * @param idx The index of the sub-place to activate (default 0 for scalar places)
   * @return An exec_place_scope guard that manages the activation lifetime
   */
  _CCCL_HOST_API inline exec_place_scope activate(size_t idx = 0) const;

  // ===== Properties =====

  _CCCL_HOST_API ::std::string to_string() const
  {
    return pimpl->to_string();
  }

  _CCCL_HOST_API data_place affine_data_place() const
  {
    return pimpl->affine_data_place();
  }

  _CCCL_HOST_API void set_affine_data_place(data_place place)
  {
    pimpl->set_affine_data_place(::cuda::experimental::places::mv(place));
  }

  /**
   * @brief Get the stream pool associated with this place from the supplied
   * registry. Pooled places (device, host) lazily create their entry in
   * `res`; self-contained places (cuda_stream, green-context) ignore `res`
   * and return their embedded pool.
   */
  _CCCL_HOST_API stream_pool& get_stream_pool(bool for_computation, exec_place_resources& res) const
  {
    return pimpl->get_stream_pool(for_computation, res, *this);
  }

  /// @brief Convenience overload taking an `async_resources_handle`. Defined
  /// inline in `__stf/internal/async_resources_handle.cuh`.
  _CCCL_HOST_API inline stream_pool&
  get_stream_pool(bool for_computation, ::cuda::experimental::stf::async_resources_handle& h) const;

  _CCCL_HOST_API augmented_stream getStream(exec_place_resources& res, bool for_computation = true) const;

  /// @brief Convenience overload taking an `async_resources_handle`. Defined
  /// inline in `__stf/internal/async_resources_handle.cuh`.
  _CCCL_HOST_API inline augmented_stream
  getStream(::cuda::experimental::stf::async_resources_handle& h, bool for_computation = true) const;

  _CCCL_HOST_API cudaStream_t pick_stream(exec_place_resources& res, bool for_computation = true) const
  {
    return getStream(res, for_computation).stream;
  }

  /// @brief Convenience overload taking an `async_resources_handle`. Defined
  /// inline in `__stf/internal/async_resources_handle.cuh`.
  _CCCL_HOST_API inline cudaStream_t
  pick_stream(::cuda::experimental::stf::async_resources_handle& h, bool for_computation = true) const;

  /// @brief Number of streams in this place's pool (slots, not initialized).
  _CCCL_HOST_API inline size_t stream_pool_size(exec_place_resources& res) const;

  /// @brief Convenience overload taking an `async_resources_handle`. Defined
  /// inline in `__stf/internal/async_resources_handle.cuh`.
  _CCCL_HOST_API inline size_t stream_pool_size(::cuda::experimental::stf::async_resources_handle& h) const;

  /// @brief Materialize all streams in the pool as a vector. Triggers lazy
  /// creation of every empty slot.
  _CCCL_HOST_API ::std::vector<cudaStream_t> pick_all_streams(exec_place_resources& res) const;

  /// @brief Convenience overload taking an `async_resources_handle`. Defined
  /// inline in `__stf/internal/async_resources_handle.cuh`.
  _CCCL_HOST_API ::std::vector<cudaStream_t>
  pick_all_streams(::cuda::experimental::stf::async_resources_handle& h) const;

  _CCCL_HOST_API const ::std::shared_ptr<impl>& get_impl() const
  {
    return pimpl;
  }

  _CCCL_HOST_API bool is_host() const
  {
    return pimpl->is_host();
  }

  _CCCL_HOST_API bool is_device() const
  {
    return pimpl->is_device();
  }

  /**
   * @brief Get the dimension along a specific axis
   * @deprecated Use get_dims().get(axis_id) instead
   */
  _CCCL_HOST_API size_t grid_dim(int axis_id) const
  {
    return get_dims().get(axis_id);
  }

  /**
   * @brief Get all dimensions
   * @deprecated Use get_dims() instead
   */
  _CCCL_HOST_API dim4 grid_dims() const
  {
    return get_dims();
  }

  /**
   * @brief Returns *this for compatibility
   * @deprecated All places are grids now; use exec_place methods directly
   */
  _CCCL_HOST_API const exec_place& as_grid() const
  {
    EXPECT(size() > 1, "as_grid() called on scalar exec_place");
    return *this;
  }

  /* These helper methods provide convenient way to express execution places,
   * for example exec_place::host or exec_place::device(4).
   */
  _CCCL_HOST_API static exec_place host();
  _CCCL_HOST_API static exec_place device_auto();

  _CCCL_HOST_API static exec_place device(int devid);

// Green contexts are only supported since CUDA 12.4
#if _CCCL_CTK_AT_LEAST(12, 4)
  /**
   * @brief Create a green context execution place
   *
   * @param gc_view The green context view
   * @param use_green_ctx_data_place If true, use a green context data place as the
   *        affine data place. If false (default), use a regular device data place instead.
   */
  _CCCL_HOST_API static exec_place green_ctx(const green_ctx_view& gc_view, bool use_green_ctx_data_place = false);
#endif // _CCCL_CTK_AT_LEAST(12, 4)

  /**
   * @brief Create an execution place pinned to one locality domain of a device
   *
   * Defined in `exec/locality_domain.cuh`. On toolkits older than CUDA 13.4
   * the place gracefully degrades to the whole device.
   *
   * @param split Selects how the place's SM partition is carved out of the
   *        device (whole-device coverage vs. strict per-domain affinity);
   *        see `locality_domain_sm_split`. Ignored by backends without
   *        native locality-domain support.
   */
  static exec_place locality_domain(const locality_domain_view& view,
                                    locality_domain_sm_split split = locality_domain_sm_split::backfill);
  static exec_place
  locality_domain(int dev_id, int domain_id, locality_domain_sm_split split = locality_domain_sm_split::backfill);

  static exec_place cuda_stream(cudaStream_t stream);
  static exec_place cuda_stream(const augmented_stream& dstream);

  /**
   * @brief Create an execution place from an externally-owned CUDA driver context
   *
   * The place is non-owning: the caller must keep the context alive while the
   * place is in use. This is the natural entry point for contexts created by
   * other libraries (e.g. green contexts converted with cuCtxFromGreenCtx, such
   * as the ones produced by cuda.core in Python).
   *
   * @param ctx The CUDA driver context
   * @param devid The device ordinal of the context, or -1 to derive it from the context
   * @param pool_size Number of streams in the place's stream pool
   */
  _CCCL_HOST_API static exec_place cuda_context(CUcontext ctx, int devid = -1, size_t pool_size = impl::pool_size);

  /**
   * @brief Returns the currently active device.
   *
   * @return exec_place
   */
  _CCCL_HOST_API static exec_place current_device()
  {
    return exec_place::device(::cuda::experimental::places::cuda_try<cudaGetDevice>());
  }

  _CCCL_HOST_API static exec_place all_devices();

  /**
   * @brief Returns a grid of execution places over all locality domains of a device
   *
   * Single-device sugar over `make_locality_domain_grid(dev_id, split)`, the
   * counterpart of `all_devices()` one level down the hierarchy: one place per
   * locality domain of `dev_id` (a single whole-device place on devices without
   * locality-domain support). Defined in `exec/locality_domain.cuh`.
   *
   * @param[in] dev_id The CUDA device ordinal
   * @param[in] split SM split method applied to every place of the grid; see
   *        `locality_domain_sm_split`
   * @return exec_place grid with one place per locality domain
   */
  static exec_place locality_domains(int dev_id, locality_domain_sm_split split = locality_domain_sm_split::backfill);

  //! @brief Returns a grid of execution places over every locality domain of every visible device
  //!
  //! The counterpart of @c all_devices() one level down the hierarchy (as
  //! @c locality_domains(dev_id) is to @c device(dev_id)): one place per
  //! locality domain per device, in device-major order (devices without
  //! locality-domain support contribute a single whole-device place).
  //! Defined in @c exec/locality_domain.cuh.
  //!
  //! @param[in] split SM split method applied to every place of the grid; see
  //!        @c locality_domain_sm_split
  //! @return exec_place grid with one place per locality domain per device
  static exec_place all_locality_domains(locality_domain_sm_split split = locality_domain_sm_split::backfill);

  _CCCL_HOST_API static exec_place n_devices(size_t n, dim4 dims);

  _CCCL_HOST_API static exec_place n_devices(size_t n);

  // For debug purpose on a machine with a single GPU, for example
  _CCCL_HOST_API static exec_place repeat(const exec_place& e, size_t cnt);

  template <typename... Args>
  auto partition_by_scope(Args&&... args);

  /**
   * @brief Execute lambda on this place.
   *
   * This method accepts a functor, saves the current CUDA device, changes it to the current execution place,
   * invokes the lambda, and finally sets the current device back to the previous one. The last step is
   * taken even if the lambda throws an exception.
   *
   * @tparam Fun A callable entity type
   * @param fun Input functor that will be forwarded and executed
   *
   * @return auto the result of the executed functor.
   *
   */
  template <typename Fun>
  _CCCL_HOST_API auto operator->*(Fun&& fun) const;

  _CCCL_HOST_API exec_place(::std::shared_ptr<impl> pimpl)
      : pimpl(::cuda::experimental::places::mv(pimpl))
  {}

private:
  // No other state
  ::std::shared_ptr<impl> pimpl;
};

/**
 * @brief RAII guard that activates an execution place and restores the previous one on destruction.
 *
 * This class provides a scoped mechanism for temporarily switching the active execution place.
 * When constructed, it activates the given execution place (e.g., sets the current CUDA device).
 * When destroyed, it restores the previous execution place that was active before construction.
 *
 * For grids, the index specifies which sub-place to activate. For scalar places, the index
 * should be 0 (the default).
 *
 * The guard is non-copyable but movable (like std::unique_lock).
 *
 * Example usage:
 * @code
 * // Scalar place activation
 * {
 *   auto active = exec_place::device(1).activate();
 *   // Device 1 is now active
 *   // ... perform operations on device 1 ...
 * }
 * // Previous device is restored
 *
 * // Grid iteration
 * exec_place grid = make_grid(...);
 * for (size_t i = 0; i < grid.size(); i++) {
 *   auto active = grid.activate(i);
 *   // grid[i] is now active
 *   kernel<<<..., active.place().getStream(resources)>>>(...);
 * }
 * @endcode
 */
class exec_place_scope
{
public:
  /**
   * @brief Default constructor creates an inactive scope.
   */
  _CCCL_HIDE_FROM_ABI exec_place_scope() = default;

  /**
   * @brief Constructs the guard and activates the sub-place at the given index.
   *
   * @param place The execution place (or grid) containing the sub-place to activate
   * @param idx The index of the sub-place to activate (default 0 for scalar places)
   */
  _CCCL_HOST_API exec_place_scope(exec_place place, size_t idx = 0)
      : place_(::cuda::experimental::places::mv(place))
      , idx_(idx)
      , current_(place_.get_place(idx_))
      , prev_(place_.get_impl()->activate(idx_))
  {}

  /**
   * @brief Deleted constructor for data_place to prevent accidental misuse.
   *
   * Use data_place::affine_exec_place() to get the exec_place first.
   */
  template <typename T = void>
  _CCCL_HOST_API exec_place_scope(const data_place&)
  {
    static_assert(!::cuda::std::is_same_v<T, T>,
                  "exec_place_scope cannot be constructed from data_place; "
                  "use data_place::affine_exec_place() to get the exec_place first");
  }

  /**
   * @brief Destructor that restores the previous execution place (if not moved-from).
   */
  //! \brief Restores the previous execution place. Never throws.
  //!
  //! Returning to the device we came from must always succeed; if it does not, continuing would
  //! run every subsequent launch on the wrong device. deactivate() reaches cuda_try and can also
  //! allocate, so report and abort rather than propagate out of a destructor.
  _CCCL_HOST_API ~exec_place_scope()
  {
    if (place_.get_impl())
    {
      sump::abort->*[&] {
        place_.get_impl()->deactivate(prev_, idx_);
      };
    }
  }

  // Non-copyable
  exec_place_scope(const exec_place_scope&)            = delete;
  exec_place_scope& operator=(const exec_place_scope&) = delete;

  // Movable (like unique_lock)
  _CCCL_HOST_API exec_place_scope(exec_place_scope&& other) noexcept
      : place_(::cuda::experimental::places::mv(other.place_))
      , idx_(other.idx_)
      , current_(::cuda::experimental::places::mv(other.current_))
      , prev_(::cuda::experimental::places::mv(other.prev_))
  {
    other.place_ = exec_place(); // Mark other as inactive
  }

  _CCCL_HOST_API exec_place_scope& operator=(exec_place_scope&& other) noexcept
  {
    if (this != &other)
    {
      if (place_.get_impl())
      {
        // This operator is noexcept, so a throwing deactivate() would terminate without a report.
        sump::abort->*[&] {
          place_.get_impl()->deactivate(prev_, idx_);
        };
      }
      place_       = ::cuda::experimental::places::mv(other.place_);
      idx_         = other.idx_;
      current_     = ::cuda::experimental::places::mv(other.current_);
      prev_        = ::cuda::experimental::places::mv(other.prev_);
      other.place_ = exec_place(); // Mark other as inactive
    }
    return *this;
  }

  /**
   * @brief Get the currently active sub-place
   */
  _CCCL_HOST_API const exec_place& place() const
  {
    return current_;
  }

  /**
   * @brief Get the index within the grid (0 for scalar places)
   */
  _CCCL_HOST_API size_t index() const
  {
    return idx_;
  }

  /**
   * @brief Check if this scope is active (not moved-from)
   */
  _CCCL_HOST_API bool is_active() const
  {
    return place_.get_impl() != nullptr;
  }

  /**
   * @brief Early deactivation - restores previous state and marks scope as inactive.
   *
   * After calling reset(), the destructor becomes a no-op.
   * Calling reset() on an inactive scope is safe (no-op).
   */
  _CCCL_HOST_API void reset()
  {
    if (place_.get_impl())
    {
      sump::abort->*[&] {
        place_.get_impl()->deactivate(prev_, idx_);
      };
      place_ = exec_place(); // Mark as inactive
    }
  }

private:
  exec_place place_; // The grid (or scalar place); empty means inactive
  size_t idx_ = 0; // Index within grid
  exec_place current_; // The activated sub-place
  exec_place prev_; // Previous state to restore
};

_CCCL_HOST_API inline exec_place_scope exec_place::activate(size_t idx) const
{
  return exec_place_scope(*this, idx);
}

template <typename Fun>
_CCCL_HOST_API auto exec_place::operator->*(Fun&& fun) const
{
  auto active = activate();
  return ::cuda::std::forward<Fun>(fun)();
}

_CCCL_HOST_API inline augmented_stream stream_pool::next(const exec_place& place)
{
  _CCCL_ASSERT(pimpl, "stream_pool::next called on empty pool");
  const ::std::scoped_lock locker(pimpl->mtx);
  _CCCL_ASSERT(pimpl->index < pimpl->payload.size(), "stream_pool::next index out of range");

  auto& result = pimpl->payload.at(pimpl->index);

  if (result.stream != nullptr)
  {
    CUcontext ctx             = nullptr;
    const CUresult stream_err = ::cuStreamGetCtx(CUstream(result.stream), &ctx);

    // External runtime users (Numba / PyTorch / raw CUDA) may call
    // cudaDeviceReset(), which destroys the primary context and all streams
    // associated with it. The pool itself is process-global, so a non-null
    // cached handle is not sufficient to prove the stream is still usable.
    if (stream_err == CUDA_ERROR_CONTEXT_IS_DESTROYED || stream_err == CUDA_ERROR_INVALID_CONTEXT
        || stream_err == CUDA_ERROR_INVALID_HANDLE || ctx == nullptr)
    {
      result = augmented_stream(nullptr, k_no_stream_id, -1);
    }
    else
    {
      ::cuda::experimental::places::cuda_try(stream_err);
    }
  }

  if (!result.stream)
  {
    auto active   = place.activate();
    result.stream = ::cuda::experimental::places::cuda_try<cudaStreamCreateWithFlags>(cudaStreamNonBlocking);
    result.id     = ::cuda::experimental::places::get_stream_id(result.stream);
    result.dev_id = ::cuda::experimental::places::get_device_from_stream(result.stream);
  }

  _CCCL_ASSERT(result.stream != nullptr && result.dev_id != -1, "stream_pool slot invalid after creation");

  if (++pimpl->index >= pimpl->payload.size())
  {
    pimpl->index = 0;
  }

  return result;
}

_CCCL_HOST_API inline augmented_stream exec_place::getStream(exec_place_resources& res, bool for_computation) const
{
  return get_stream_pool(for_computation, res).next(*this);
}

_CCCL_HOST_API inline size_t exec_place::stream_pool_size(exec_place_resources& res) const
{
  return get_stream_pool(true, res).size();
}

_CCCL_HOST_API inline ::std::vector<cudaStream_t> exec_place::pick_all_streams(exec_place_resources& res) const
{
  auto& pool = get_stream_pool(true, res);
  ::std::vector<cudaStream_t> result;
  result.reserve(pool.size());
  for (size_t i = 0; i < pool.size(); ++i)
  {
    result.push_back(pool.next(*this).stream);
  }
  return result;
}

/**
 * @brief Host execution place implementation.
 *
 * Host is modeled as a 1-element grid containing the host execution context.
 */
class exec_place_host_impl : public exec_place::impl
{
public:
  _CCCL_HOST_API exec_place_host_impl()
      : exec_place::impl(data_place::host())
  {}

  // Grid interface - host is a 1-element grid
  _CCCL_HOST_API ::std::shared_ptr<exec_place::impl> get_place(size_t idx) override
  {
    _CCCL_ASSERT(idx == 0, "Index out of bounds for host exec_place");
    // This singleton is owned by the permanent shared_ptr created once in
    // make_static_instance(), so shared_from_this() is valid here. Unlike
    // re-wrapping ``this`` in a fresh shared_ptr, it does not mutate the
    // enable_shared_from_this weak-this member; it only bumps the atomic
    // reference count, which is safe to call concurrently from host threads.
    return shared_from_this();
  }

  // Activation - no-op for host
  _CCCL_HOST_API exec_place activate(size_t idx) const override
  {
    _CCCL_ASSERT(idx == 0, "Index out of bounds for host exec_place");
    return exec_place();
  }

  _CCCL_HOST_API void deactivate(const exec_place& prev, size_t idx) const override
  {
    _CCCL_ASSERT(idx == 0, "Index out of bounds for host exec_place");
    _CCCL_ASSERT(!prev.get_impl(), "Host deactivate expects empty prev");
  }

  _CCCL_HOST_API bool is_host() const override
  {
    return true;
  }

  _CCCL_HOST_API data_place affine_data_place() const override
  {
    return data_place::host();
  }

  _CCCL_HOST_API stream_pool&
  get_stream_pool(bool for_computation, exec_place_resources& res, const exec_place&) const override
  {
    // Forward to the current device place: host work that needs a CUDA stream
    // borrows the current device's pool entry from the same registry.
    auto cur = exec_place::current_device();
    return cur.get_stream_pool(for_computation, res);
  }

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return "host";
  }
};

_CCCL_HOST_API inline exec_place exec_place::host()
{
  return exec_place(make_static_instance<exec_place_host_impl>());
}

// Implementation for device_auto placeholder
class exec_place_device_auto_impl : public exec_place::impl
{
public:
  _CCCL_HOST_API exec_place_device_auto_impl()
      : exec_place::impl(data_place::device_auto())
  {}

  _CCCL_HOST_API exec_place activate(size_t) const override
  {
    _CCCL_THROW(::std::logic_error, "activate() called on device_auto exec_place - should be resolved first");
  }

  _CCCL_HOST_API void deactivate(const exec_place&, size_t) const override
  {
    _CCCL_THROW(::std::logic_error, "deactivate() called on device_auto exec_place - should be resolved first");
  }

  _CCCL_HOST_API bool is_device() const override
  {
    return true;
  }

  _CCCL_HOST_API ::std::shared_ptr<exec_place::impl> get_place(size_t idx) override
  {
    _CCCL_ASSERT(idx == 0, "Index out of bounds for device_auto exec_place");
    // This singleton is owned by the permanent shared_ptr created once in
    // make_static_instance(), so shared_from_this() is valid here. Unlike
    // re-wrapping ``this`` in a fresh shared_ptr, it does not mutate the
    // enable_shared_from_this weak-this member; it only bumps the atomic
    // reference count, which is safe to call concurrently from host threads.
    return shared_from_this();
  }

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return "device_auto";
  }
};

_CCCL_HOST_API inline exec_place exec_place::device_auto()
{
  return make_static_instance<exec_place_device_auto_impl>();
}

UNITTEST("exec_place::host operator->*")
{
  bool witness = false;
  exec_place::host()->*[&] {
    witness = true;
  };
  EXPECT(witness);
};

/**
 * @brief Designates execution that is to run on a specific CUDA device.
 *
 * Device is modeled as a 1-element grid containing that device.
 */
class exec_place_device : public exec_place
{
public:
  class impl : public exec_place::impl
  {
  public:
    _CCCL_HOST_API explicit impl(int devid)
        : exec_place::impl(data_place::device(devid))
        , devid_(devid)
    {
      // Stream pools for this place live in an `exec_place_resources`
      // registry (typically embedded in an `async_resources_handle`) and are
      // looked up on demand by the default `exec_place::impl::get_stream_pool`
      // override; nothing extra needs to be initialized here.
    }

    // Grid interface - device is a 1-element grid
    _CCCL_HOST_API ::std::shared_ptr<exec_place::impl> get_place(size_t idx) override;

    _CCCL_HOST_API exec_place activate(size_t idx) const override
    {
      _CCCL_ASSERT(idx == 0, "Index out of bounds for device exec_place");
      auto old_dev_id = ::cuda::experimental::places::cuda_try<cudaGetDevice>();
      if (old_dev_id != devid_)
      {
        ::cuda::experimental::places::cuda_try(::cudaSetDevice(devid_));
      }
      return exec_place::device(old_dev_id);
    }

    _CCCL_HOST_API void deactivate(const exec_place& prev, size_t idx) const override
    {
      _CCCL_ASSERT(idx == 0, "Index out of bounds for device exec_place");
      auto current_dev_id  = ::cuda::experimental::places::cuda_try<cudaGetDevice>();
      auto restored_dev_id = ::cuda::experimental::places::device_ordinal(prev.affine_data_place());
      if (current_dev_id != restored_dev_id)
      {
        ::cuda::experimental::places::cuda_try(::cudaSetDevice(restored_dev_id));
      }
    }

    _CCCL_HOST_API bool is_device() const override
    {
      return true;
    }

    _CCCL_HOST_API int get_devid() const
    {
      return devid_;
    }

    _CCCL_HOST_API ::std::string to_string() const override
    {
      return "device(" + ::std::to_string(devid_) + ")";
    }

  private:
    int devid_;
  };
};

_CCCL_HOST_API inline exec_place exec_place::device(int devid)
{
  static const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  // One process-global ``shared_ptr`` per device, created exactly once in this
  // function-local static initializer (guaranteed thread-safe init by the
  // compiler). We hand out *copies* below.
  //
  // We must NOT re-create a ``shared_ptr`` from the raw object pointer on every
  // call: ``exec_place::impl`` derives from ``enable_shared_from_this``, so each
  // such construction writes the object's internal weak-this member. Because
  // this path runs on every task submission and from every user thread,
  // concurrent calls would race on that member (and on the freshly created
  // control blocks). Copying an existing ``shared_ptr`` only touches the atomic
  // reference count, which is thread-safe.
  static const ::std::shared_ptr<exec_place::impl>* impls = [] {
    auto result = new ::std::shared_ptr<exec_place::impl>[ndevices];
    for (const int i : ::cuda::experimental::places::each(ndevices))
    {
      // no-op deleter: these device places are process-global singletons
      result[i] = ::std::shared_ptr<exec_place::impl>(new exec_place_device::impl(i), [](exec_place::impl*) {});
    }
    return result;
  }();
  _CCCL_ASSERT(devid >= 0, "invalid device id");
  _CCCL_ASSERT(devid < ndevices, "invalid device id");
  return impls[devid];
}

#ifdef UNITTESTED_FILE
UNITTEST("exec_place ->* operator")
{
  const exec_place e = exec_place::device(0);
  e->*[] {
    const int current_dev = ::cuda::experimental::stf::cuda_try<cudaGetDevice>();
    EXPECT(current_dev == 0);
  };

  // Ensure the ->* operator works with a const exec place
  const exec_place ce = exec_place::device(0);
  ce->*[] {
    const int current_dev = ::cuda::experimental::stf::cuda_try<cudaGetDevice>();
    EXPECT(current_dev == 0);
  };
};

UNITTEST("exec_place assignments")
{
  // Make sure we can use exec_place by values, replace it, etc...
  exec_place e;
  const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  if (ndevices >= 1)
  {
    e = exec_place::device(0);
  }
  if (ndevices >= 2)
  {
    e = exec_place::device(1);
  }
  e = exec_place::host();
};

UNITTEST("exec_place movable")
{
  exec_place e        = exec_place::device(0);
  const exec_place e2 = ::cuda::experimental::places::mv(e);
};

UNITTEST("exec_place copyable")
{
  const exec_place e = exec_place::device(0);
  exec_place e2      = e;
  EXPECT(e2 == e);
  e2 = exec_place::host();
  EXPECT(!(e2 == e));
};

UNITTEST("exec_place_scope reset")
{
  const int original_dev = ::cuda::experimental::places::cuda_try<cudaGetDevice>();

  // Activate device 0
  {
    auto scope = exec_place::device(0).activate();
    EXPECT(scope.is_active());
    EXPECT(::cuda::experimental::places::cuda_try<cudaGetDevice>() == 0);

    // Early reset
    scope.reset();
    EXPECT(!scope.is_active());

    // Device should be restored
    EXPECT(::cuda::experimental::places::cuda_try<cudaGetDevice>() == original_dev);

    // Reset on inactive scope is safe (no-op)
    scope.reset();
    EXPECT(!scope.is_active());
  }
  // Destructor is no-op since already reset
  EXPECT(::cuda::experimental::places::cuda_try<cudaGetDevice>() == original_dev);
};
#endif // UNITTESTED_FILE

/**
 * Implementation class for multi-device execution place grids.
 * This is used internally by make_grid() and related factory functions.
 */
class exec_place_grid_impl : public exec_place::impl
{
public:
  _CCCL_HOST_API exec_place_grid_impl(::std::vector<exec_place> _places)
      : dims_(_places.size(), 1, 1, 1)
      , places_(::cuda::experimental::places::mv(_places))
  {
    _CCCL_ASSERT(!places_.empty(), "Grid must have at least one place");
    _CCCL_ASSERT(dims_.x > 0, "Grid dimensions must be positive");
  }

  _CCCL_HOST_API exec_place_grid_impl(::std::vector<exec_place> _places, const dim4& _dims)
      : dims_(_dims)
      , places_(::cuda::experimental::places::mv(_places))
  {
    if (places_.empty())
    {
      _CCCL_THROW_STD(invalid_argument, "make_grid: places must not be empty");
    }
    if (dims_.x == 0 || dims_.y == 0 || dims_.z == 0 || dims_.t == 0)
    {
      _CCCL_THROW_STD(invalid_argument, "make_grid: grid dimensions must be positive");
    }
    if (dims_.size() != places_.size())
    {
      _CCCL_THROW_STD(invalid_argument, "make_grid: grid dimensions must contain exactly one entry per place");
    }
  }

  // ===== Grid interface =====

  _CCCL_HOST_API dim4 get_dims() const override
  {
    return dims_;
  }

  _CCCL_HOST_API size_t size() const override
  {
    return dims_.size();
  }

  _CCCL_HOST_API ::std::shared_ptr<exec_place::impl> get_place(size_t idx) override
  {
    EXPECT(idx < places_.size(), "Index out of bounds");
    return places_[idx].get_impl();
  }

  _CCCL_HOST_API ::std::vector<exec_place> places() override
  {
    return places_;
  }

  // ===== Activation (delegates to sub-places) =====

  _CCCL_HOST_API exec_place activate(size_t idx) const override
  {
    EXPECT(idx < places_.size(), "Index out of bounds");
    return places_[idx].get_impl()->activate(0);
  }

  _CCCL_HOST_API void deactivate(const exec_place& prev, size_t idx) const override
  {
    EXPECT(idx < places_.size(), "Index out of bounds");
    places_[idx].get_impl()->deactivate(prev, 0);
  }

  // ===== Properties =====

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return "grid(" + ::std::to_string(dims_.x) + "x" + ::std::to_string(dims_.y) + "x" + ::std::to_string(dims_.z) + "x"
         + ::std::to_string(dims_.t) + ")";
  }

  // ===== Comparison =====

  _CCCL_HOST_API int cmp(const exec_place::impl& rhs) const override
  {
    if (typeid(*this) != typeid(rhs))
    {
      return typeid(*this).before(typeid(rhs)) ? -1 : 1;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- typeid checked just above
    const auto& other = static_cast<const exec_place_grid_impl&>(rhs);
    // Compare dims first
    auto this_dims  = ::std::tie(dims_.x, dims_.y, dims_.z, dims_.t);
    auto other_dims = ::std::tie(other.dims_.x, other.dims_.y, other.dims_.z, other.dims_.t);
    if (const int c = (other_dims < this_dims) - (this_dims < other_dims); c != 0)
    {
      return c;
    }
    // Then compare places
    return (other.places_ < places_) - (places_ < other.places_);
  }

  _CCCL_HOST_API size_t hash() const override
  {
    size_t h = ::cuda::experimental::stf::hash<dim4>{}(dims_);
    for (const auto& p : places_)
    {
      ::cuda::experimental::places::hash_combine(h, p.hash());
    }
    return h;
  }

  // ===== Stream management =====

  _CCCL_HOST_API stream_pool&
  get_stream_pool(bool for_computation, exec_place_resources& res, const exec_place&) const override
  {
    _CCCL_ASSERT(!for_computation, "Expected data transfer stream pool");
    _CCCL_ASSERT(!places_.empty(), "Grid must have at least one place");
    // Pure delegator: forward the registry to the first sub-place. The
    // sub-place looks itself up in `res` (so the same sub-place referenced
    // outside the grid shares the entry).
    return places_[0].get_stream_pool(for_computation, res);
  }

private:
  dim4 dims_;
  ::std::vector<exec_place> places_;
};

//! Creates a grid of execution places with specified dimensions
//! Returns the single element if size == 1 (no grid wrapper needed)
_CCCL_HOST_API inline exec_place make_grid(::std::vector<exec_place> places, const dim4& dims)
{
  if (places.empty())
  {
    _CCCL_THROW_STD(invalid_argument, "make_grid: places must not be empty");
  }
  if (dims.x == 0 || dims.y == 0 || dims.z == 0 || dims.t == 0)
  {
    _CCCL_THROW_STD(invalid_argument, "make_grid: grid dimensions must be positive");
  }
  if (dims.size() != places.size())
  {
    _CCCL_THROW_STD(invalid_argument, "make_grid: grid dimensions must contain exactly one entry per place");
  }
  if (places.size() == 1)
  {
    return ::cuda::experimental::places::mv(places[0]);
  }
  return exec_place(::std::make_shared<exec_place_grid_impl>(::cuda::experimental::places::mv(places), dims));
}

//! Creates a linear grid from a vector of execution places
//! Returns the single element if size == 1 (no grid wrapper needed)
_CCCL_HOST_API inline exec_place make_grid(::std::vector<exec_place> places)
{
  _CCCL_ASSERT(!places.empty(), "invalid places");
  const size_t n = places.size();
  return ::cuda::experimental::places::make_grid(::cuda::experimental::places::mv(places), dim4(n, 1, 1, 1));
}

_CCCL_HOST_API inline exec_place exec_place::reshape(const dim4& dims) const
{
  return ::cuda::experimental::places::make_grid(places(), dims);
}

_CCCL_HOST_API inline exec_place exec_place::collapse_axes(const size_t first_axis, const size_t last_axis) const
{
  if (first_axis > last_axis || last_axis > 3)
  {
    _CCCL_THROW_STD(invalid_argument, "exec_place::collapse_axes: expected 0 <= first_axis <= last_axis < 4");
  }

  const dim4 old_dims         = get_dims();
  const size_t old_extents[4] = {old_dims.x, old_dims.y, old_dims.z, old_dims.t};
  size_t new_extents[4]       = {1, 1, 1, 1};

  size_t output_axis = 0;
  for (size_t axis = 0; axis < first_axis; axis++)
  {
    new_extents[output_axis++] = old_extents[axis];
  }

  size_t collapsed_extent = 1;
  for (size_t axis = first_axis; axis <= last_axis; axis++)
  {
    collapsed_extent *= old_extents[axis];
  }
  new_extents[output_axis++] = collapsed_extent;

  for (size_t axis = last_axis + 1; axis < 4; axis++)
  {
    new_extents[output_axis++] = old_extents[axis];
  }

  return reshape(dim4(new_extents[0], new_extents[1], new_extents[2], new_extents[3]));
}

// === data_place::affine_exec_place implementation ===

_CCCL_HOST_API inline exec_place data_place::affine_exec_place() const
{
  if (is_host())
  {
    return exec_place::host();
  }

  // Managed memory uses host exec_place (debatable but follows original behavior)
  if (is_managed())
  {
    return exec_place::host();
  }

  if (is_device())
  {
    // This must be a specific device
    return exec_place::device(pimpl_->get_device_ordinal());
  }

  // Custom place types (e.g. green contexts) provide their own affine exec_place
  auto custom_impl = pimpl_->get_affine_exec_impl();
  if (custom_impl)
  {
    return exec_place(::std::static_pointer_cast<exec_place::impl>(custom_impl));
  }

  // For invalid, affine, device_auto - throw
  _CCCL_THROW(::std::logic_error,
              "affine_exec_place() not meaningful for data_place type with ordinal "
                + ::std::to_string(pimpl_->get_device_ordinal()));
}

// === Deferred implementations for get_place() ===

_CCCL_HOST_API inline ::std::shared_ptr<exec_place::impl> exec_place::impl::get_place(size_t idx)
{
  _CCCL_ASSERT(idx == 0, "Index out of bounds for scalar exec_place");
  return shared_from_this();
}

_CCCL_HOST_API inline ::std::shared_ptr<exec_place::impl> exec_place_device::impl::get_place(size_t idx)
{
  _CCCL_ASSERT(idx == 0, "Index out of bounds for device exec_place");
  // These device impls are always owned by the per-device ``shared_ptr``
  // created in ``exec_place::device()``, so ``shared_from_this()`` is valid and
  // (unlike re-wrapping ``this`` in a fresh ``shared_ptr``) does not mutate the
  // enable_shared_from_this weak-this member -- it only bumps the atomic
  // reference count, which is safe to call concurrently.
  return shared_from_this();
}

//! Creates a grid by replicating an execution place multiple times
//! Returns the original place if cnt == 1 (no grid wrapper needed)
_CCCL_HOST_API inline exec_place exec_place::repeat(const exec_place& e, size_t cnt)
{
  if (cnt == 1)
  {
    return e;
  }
  return ::cuda::experimental::places::make_grid(::std::vector<exec_place>(cnt, e));
}

/* Get the first N available devices */
//! Returns single device if n == 1 (no grid wrapper needed)
_CCCL_HOST_API inline exec_place exec_place::n_devices(size_t n, dim4 dims)
{
  const int ndevs = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();

  EXPECT(ndevs >= int(n));
  ::std::vector<exec_place> devices;
  devices.reserve(n);
  for (auto d : ::cuda::experimental::places::each(n))
  {
    // TODO (miscco): Use proper type
    devices.push_back(exec_place::device(static_cast<int>(d)));
  }

  return ::cuda::experimental::places::make_grid(::cuda::experimental::places::mv(devices), dims);
}

/* Get the first N available devices */
//! Returns single device if n == 1 (no grid wrapper needed)
_CCCL_HOST_API inline exec_place exec_place::n_devices(size_t n)
{
  return n_devices(n, dim4(n, 1, 1, 1));
}

//! Returns all available devices, or single device if only one GPU
_CCCL_HOST_API inline exec_place exec_place::all_devices()
{
  return n_devices(::cuda::experimental::places::cuda_try<cudaGetDeviceCount>());
}

//! Creates a cyclic partition of an execution place grid with specified strides
//! Returns single place if partition contains only one element
_CCCL_HOST_API inline exec_place partition_cyclic(exec_place e_place, dim4 strides, pos4 tile_id)
{
  dim4 g_dims = e_place.get_dims();

  /*
   *  Example : strides = (3, 2). tile 1 id = (1, 0)
   *   0 1 2 0 1 2 0 1 2 0 1
   *   3 4 5 3 4 5 3 4 5 3 4
   *   0 1 2 0 1 2 0 1 2 0 1
   */

  // Dimension K_x of the new grid on axis x :
  // pos_x + K_x stride_x = dim_x
  // K_x = (dim_x - pos_x)/stride_x
  dim4 size = dim4((g_dims.x - tile_id.x + strides.x - 1) / strides.x,
                   (g_dims.y - tile_id.y + strides.y - 1) / strides.y,
                   (g_dims.z - tile_id.z + strides.z - 1) / strides.z,
                   (g_dims.t - tile_id.t + strides.t - 1) / strides.t);

  ::std::vector<exec_place> places;
  places.reserve(size.x * size.y * size.z * size.t);

  for (size_t t = static_cast<size_t>(tile_id.t); t < g_dims.t; t += strides.t)
  {
    for (size_t z = static_cast<size_t>(tile_id.z); z < g_dims.z; z += strides.z)
    {
      for (size_t y = static_cast<size_t>(tile_id.y); y < g_dims.y; y += strides.y)
      {
        for (size_t x = static_cast<size_t>(tile_id.x); x < g_dims.x; x += strides.x)
        {
          places.push_back(e_place.get_place(pos4(x, y, z, t)));
        }
      }
    }
  }

  //    fprintf(stderr, "ind %d (%d,%d,%d,%d)=%d\n", ind, size.x, size.y, size.z, size.t,
  //    size.x*size.y*size.z*size.t);
  _CCCL_ASSERT(places.size() == size.x * size.y * size.z * size.t, "");

  return ::cuda::experimental::places::make_grid(::cuda::experimental::places::mv(places), size);
}

//! Creates a tiled partition of an execution place grid with specified tile sizes
//! Returns single place if partition contains only one element
//!
//! example :
//! auto sub_g = partition_tile(g, dim4(2,2), dim4(0,1))
_CCCL_HOST_API inline exec_place partition_tile(exec_place e_place, dim4 tile_sizes, pos4 tile_id)
{
  const dim4 g_dims = e_place.get_dims();

  const dim4 begin_coords(
    tile_id.x * tile_sizes.x, tile_id.y * tile_sizes.y, tile_id.z * tile_sizes.z, tile_id.t * tile_sizes.t);

  const dim4 end_coords(
    (::cuda::std::min) ((tile_id.x + 1) * tile_sizes.x, g_dims.x),
    (::cuda::std::min) ((tile_id.y + 1) * tile_sizes.y, g_dims.y),
    (::cuda::std::min) ((tile_id.z + 1) * tile_sizes.z, g_dims.z),
    (::cuda::std::min) ((tile_id.t + 1) * tile_sizes.t, g_dims.t));

  //    fprintf(stderr, "G DIM %d TILE SIZE %d ID %d\n", g_dims.x, tile_sizes.x, tile_id.x);
  //    fprintf(stderr, "G DIM %d TILE SIZE %d ID %d\n", g_dims.y, tile_sizes.y, tile_id.y);
  //    fprintf(stderr, "G DIM %d TILE SIZE %d ID %d\n", g_dims.z, tile_sizes.z, tile_id.z);
  //    fprintf(stderr, "G DIM %d TILE SIZE %d ID %d\n", g_dims.t, tile_sizes.t, tile_id.t);
  //
  //
  //    fprintf(stderr, "BEGIN %d END %d\n", begin_coords.x, end_coords.x);
  //    fprintf(stderr, "BEGIN %d END %d\n", begin_coords.y, end_coords.y);
  //    fprintf(stderr, "BEGIN %d END %d\n", begin_coords.z, end_coords.z);
  //    fprintf(stderr, "BEGIN %d END %d\n", begin_coords.t, end_coords.t);

  const dim4 size(end_coords.x - begin_coords.x,
                  end_coords.y - begin_coords.y,
                  end_coords.z - begin_coords.z,
                  end_coords.t - begin_coords.t);

  ::std::vector<exec_place> places;
  places.reserve(size.x * size.y * size.z * size.t);

  for (size_t t = static_cast<size_t>(begin_coords.t); t < end_coords.t; t++)
  {
    for (size_t z = static_cast<size_t>(begin_coords.z); z < end_coords.z; z++)
    {
      for (size_t y = static_cast<size_t>(begin_coords.y); y < end_coords.y; y++)
      {
        for (size_t x = static_cast<size_t>(begin_coords.x); x < end_coords.x; x++)
        {
          places.push_back(e_place.get_place(pos4(x, y, z, t)));
        }
      }
    }
  }

  //    fprintf(stderr, "ind %d (%d,%d,%d,%d)=%d\n", ind, size.x, size.y, size.z, size.t,
  //    size.x*size.y*size.z*size.t);
  _CCCL_ASSERT(places.size() == size.x * size.y * size.z * size.t, "");

  return ::cuda::experimental::places::make_grid(::cuda::experimental::places::mv(places), size);
}

/**
 * @brief Implementation for composite data places
 *
 * Composite places represent data distributed across multiple devices,
 * using a grid of execution places and a partitioner function.
 */
class data_place_composite final : public data_place_interface
{
public:
  _CCCL_HOST_API data_place_composite(exec_place grid, partition_mapper partitioner_func)
      : grid_(::cuda::experimental::places::mv(grid))
      , partitioner_func_(::cuda::experimental::places::mv(partitioner_func))
  {}

  _CCCL_HOST_API bool is_resolved() const override
  {
    return true;
  }

  _CCCL_HOST_API bool is_composite() const override
  {
    return true;
  }

  _CCCL_HOST_API int get_device_ordinal() const override
  {
    return data_place_interface::composite;
  }

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return "composite";
  }

  _CCCL_HOST_API size_t hash() const override
  {
    // Composite places don't support hashing
    _CCCL_THROW(::std::logic_error, "hash() not supported for composite data_place");
  }

  _CCCL_HOST_API int cmp(const data_place_interface& other) const override
  {
    if (typeid(*this) != typeid(other))
    {
      return typeid(*this).before(typeid(other)) ? -1 : 1;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- typeid checked just above
    const auto& o = static_cast<const data_place_composite&>(other);
    if (get_partitioner() != o.get_partitioner())
    {
      return (o.get_partitioner() < get_partitioner()) ? 1 : -1;
    }
    if (grid_ == o.grid_)
    {
      return 0;
    }
    // Grids differ: compare structurally (shape first, then element-by-element places)
    return (grid_ < o.grid_) ? -1 : 1;
  }

  _CCCL_HOST_API void* allocate(::std::ptrdiff_t, cudaStream_t) const override
  {
    // A byte count alone does not carry the tensor geometry the partitioner
    // needs (it maps element coordinates to places), so there is no meaningful
    // way to service this request.
    _CCCL_THROW_STD(
      runtime_error,
      "composite data_place cannot allocate from a byte count alone: use allocate_nd(data_dims, elemsize) or "
      "allocate through a logical data");
  }

  _CCCL_HOST_API void* allocate_nd(dim4 data_dims, size_t elemsize, cudaStream_t) const override
  {
    return ::cuda::experimental::places::allocate_composite_data_place(*this, data_dims, elemsize);
  }

  _CCCL_HOST_API void deallocate(void* ptr, size_t, cudaStream_t) const override
  {
    ::cuda::experimental::places::deallocate_composite_data_place(ptr);
  }

  _CCCL_HOST_API bool allocation_is_stream_ordered() const override
  {
    return false;
  }

  _CCCL_HOST_API ::std::shared_ptr<void> get_affine_exec_impl() const override
  {
    return grid_.get_impl();
  }

  _CCCL_HOST_API const partition_mapper& get_partitioner() const override
  {
    return partitioner_func_;
  }

  _CCCL_HOST_API const exec_place& get_grid() const
  {
    return grid_;
  }

private:
  exec_place grid_;
  partition_mapper partitioner_func_;
};

/**
 * @brief Replicated data place implementation
 *
 * One full copy of the data lives in each grid member's affine memory. The
 * data instance exposes replica 0; copies INTO the place fan out to the
 * other replicas, and writes at the place are rejected at task creation, so
 * a valid replicated instance is synced by construction. Each shard of a
 * grid parallel_for reads its own replica (the dispatch rebases the
 * instance per place).
 */
class data_place_replicated final : public data_place_interface
{
public:
  //! Bit a of \p axes_mask set = grid axis a is REPLICATED; unset axes are
  //! SHARED (their fibers use one common instance). The default replicates
  //! over every axis (one copy per grid member).
  _CCCL_HOST_API explicit data_place_replicated(exec_place grid, unsigned axes_mask = all_axes)
      : grid_(::cuda::experimental::places::mv(grid))
      , deferred_(false)
      , axes_mask_(axes_mask)
  {}

  //! Deferred form: the grid is bound at task acquisition
  _CCCL_HOST_API data_place_replicated()
      : deferred_(true)
      , axes_mask_(all_axes)
  {}

  _CCCL_HOST_API bool is_resolved() const override
  {
    return true;
  }

  _CCCL_HOST_API bool is_replicated() const noexcept override
  {
    return true;
  }

  _CCCL_HOST_API size_t instance_count() const override
  {
    if (deferred_)
    {
      _CCCL_THROW(::std::logic_error, "deferred replicated data_place: materialized at task acquisition");
    }
    const dim4 dims = grid_.get_dims();
    size_t n        = 1;
    for (size_t a = 0; a < 4; a++)
    {
      if (axes_mask_ & (1u << a))
      {
        n *= dims.get(a);
      }
    }
    return n;
  }

  //! Instance index of a linear grid place: mixed radix over the
  //! REPLICATED axes (dimension 0 fastest); shared-axis coordinates drop out
  _CCCL_HOST_API size_t instance_of(size_t place_index) const
  {
    if (deferred_)
    {
      _CCCL_THROW(::std::logic_error, "deferred replicated data_place: materialized at task acquisition");
    }
    const dim4 dims = grid_.get_dims();
    const pos4 pos  = dims.index_to_pos(place_index);
    size_t idx      = 0;
    size_t mult     = 1;
    for (size_t a = 0; a < 4; a++)
    {
      if (axes_mask_ & (1u << a))
      {
        idx += static_cast<size_t>(pos.get(a)) * mult;
        mult *= dims.get(a);
      }
    }
    return idx;
  }

  //! Linear grid place of the instance's representative (shared coords = 0)
  _CCCL_HOST_API size_t representative_place(size_t instance_index) const
  {
    if (deferred_)
    {
      _CCCL_THROW(::std::logic_error, "deferred replicated data_place: materialized at task acquisition");
    }
    const dim4 dims = grid_.get_dims();
    ssize_t c[4]    = {0, 0, 0, 0};
    for (size_t a = 0; a < 4; a++)
    {
      if (axes_mask_ & (1u << a))
      {
        c[a] = static_cast<ssize_t>(instance_index % dims.get(a));
        instance_index /= dims.get(a);
      }
    }
    return dims.get_index(pos4(c[0], c[1], c[2], c[3]));
  }

  //! Every fiber member of every instance must live at the SAME affine data
  //! place -- "share" only means something where a common memory exists
  _CCCL_HOST_API void validate_colocation() const
  {
    const size_t total = grid_.size();
    for (size_t p = 0; p < total; p++)
    {
      const size_t rep = representative_place(instance_of(p));
      if (p == rep)
      {
        continue;
      }
      if (!(grid_.get_place(p).affine_data_place() == grid_.get_place(rep).affine_data_place()))
      {
        _CCCL_THROW_STD(
          invalid_argument,
          "replicated data place: shared axes require co-located fiber members (equal affine data places); "
          "replicate over that axis too, or build the grid from members with coarser data affinity");
      }
    }
  }

  _CCCL_HOST_API bool is_deferred() const noexcept
  {
    return deferred_;
  }

  _CCCL_HOST_API int get_device_ordinal() const override
  {
    return data_place_interface::composite;
  }

  _CCCL_HOST_API ::std::string to_string() const override
  {
    return deferred_ ? "replicated(deferred)" : "replicated";
  }

  _CCCL_HOST_API size_t hash() const override
  {
    _CCCL_THROW(::std::logic_error, "hash() not supported for replicated data_place");
  }

  _CCCL_HOST_API int cmp(const data_place_interface& other) const override
  {
    if (typeid(*this) != typeid(other))
    {
      return typeid(*this).before(typeid(other)) ? -1 : 1;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- typeid checked just above
    const auto& o = static_cast<const data_place_replicated&>(other);
    // Deferred places carry no grid: order them before concrete ones and
    // never dereference grid_ (it has no impl in the deferred form)
    if (deferred_ || o.deferred_)
    {
      return static_cast<int>(o.deferred_) - static_cast<int>(deferred_);
    }
    if (axes_mask_ != o.axes_mask_)
    {
      return (axes_mask_ < o.axes_mask_) ? -1 : 1;
    }
    return (grid_ < o.grid_) ? -1 : (grid_ != o.grid_);
  }

  _CCCL_HOST_API void* allocate(::std::ptrdiff_t, cudaStream_t) const override
  {
    _CCCL_THROW_STD(runtime_error, "replicated data_place: allocate through a logical data");
  }

  _CCCL_HOST_API void deallocate(void*, size_t, cudaStream_t) const override
  {
    _CCCL_THROW_STD(runtime_error, "replicated data_place: instances deallocate through their member places");
  }

  _CCCL_HOST_API bool allocation_is_stream_ordered() const override
  {
    // Instances at this place are one ordinary allocation per member, so
    // teardown is stream-ordered exactly when every member's is: report
    // the members' conjunction (the place's own allocate() is never used).
    for (size_t r = 0; r < grid_.size(); r++)
    {
      if (!grid_.get_place(r).affine_data_place().allocation_is_stream_ordered())
      {
        return false;
      }
    }
    return true;
  }

  _CCCL_HOST_API ::std::shared_ptr<void> get_affine_exec_impl() const override
  {
    return grid_.get_impl();
  }

  _CCCL_HOST_API const exec_place& get_grid() const noexcept
  {
    return grid_;
  }

private:
  static constexpr unsigned all_axes = 0xFu;

  exec_place grid_;
  bool deferred_;
  unsigned axes_mask_;
};

//! Whether this replicated data place still needs its grid bound
_CCCL_HOST_API inline bool replicated_is_deferred(const data_place& dp)
{
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- the caller checked the kind
  const auto* rep = static_cast<const data_place_replicated*>(dp.get_impl().get());
  return rep->is_deferred();
}

//! Grid of a replicated data place
_CCCL_HOST_API inline const exec_place& replicated_grid(const data_place& dp)
{
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- the caller checked the kind
  const auto* rep = static_cast<const data_place_replicated*>(dp.get_impl().get());
  return rep->get_grid();
}

_CCCL_HOST_API inline bool data_place::is_composite() const
{
  return pimpl_->is_composite();
}

_CCCL_HOST_API inline bool data_place::is_replicated() const noexcept
{
  return pimpl_->is_replicated();
}

_CCCL_HOST_API inline size_t data_place::instance_count() const
{
  return pimpl_->instance_count();
}

_CCCL_HOST_API inline data_place data_place::member(size_t r) const
{
  _CCCL_ASSERT(r < instance_count(), "member index out of range");
  if (instance_count() == 1)
  {
    return *this;
  }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- the caller checked the kind
  const auto* rep = static_cast<const data_place_replicated*>(get_impl().get());
  return rep->get_grid().get_place(rep->representative_place(r)).affine_data_place();
}

_CCCL_HOST_API inline size_t data_place::instance_of(size_t place_index) const
{
  if (!is_replicated())
  {
    return 0;
  }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) -- the caller checked the kind
  const auto* rep = static_cast<const data_place_replicated*>(get_impl().get());
  return rep->instance_of(place_index);
}

_CCCL_HOST_API inline data_place data_place::composite(partition_mapper f, const exec_place& grid)
{
  return data_place(::std::make_shared<data_place_composite>(grid, ::cuda::experimental::places::mv(f)));
}

_CCCL_HOST_API inline data_place data_place::replicated(const exec_place& grid)
{
  if (!grid.get_impl())
  {
    _CCCL_THROW_STD(invalid_argument, "replicated data_place requires a valid execution place");
  }
  // A live replicated place always has >= 2 instances: everything downstream
  // (acquire, member(), shard rebase) relies on it. One instance is a plain
  // read at the member place, so degenerate to it -- the same degrade the
  // deferred form applies when it materializes on a scalar execution place.
  if (grid.size() == 1)
  {
    return grid.get_place(0).affine_data_place();
  }
  return data_place(::std::make_shared<data_place_replicated>(grid));
}

_CCCL_HOST_API inline data_place data_place::replicated()
{
  return data_place(::std::make_shared<data_place_replicated>());
}

template <size_t... axes>
_CCCL_HOST_API data_place data_place::replicated(const exec_place& grid, replicate_over_t<axes...>)
{
  static_assert(sizeof...(axes) >= 1, "replicate_over needs at least one axis");
  static_assert(((axes < 4) && ...), "grid axes are 0..3");
  if (!grid.get_impl())
  {
    _CCCL_THROW_STD(invalid_argument, "replicated data_place requires a valid execution place");
  }
  constexpr unsigned mask = ((1u << axes) | ...);
  auto impl               = ::std::make_shared<data_place_replicated>(grid, mask);
  impl->validate_colocation();
  // Same >= 2 instances invariant as the all-axes overload. Colocation was
  // just validated, so with a single instance every member shares one affine
  // data place: a plain place at member 0.
  if (impl->instance_count() == 1)
  {
    return grid.get_place(0).affine_data_place();
  }
  return data_place(::cuda::experimental::places::mv(impl));
}

// User-visible API when the same partitioner as the one of the grid
template <typename partitioner_t, typename>
_CCCL_HOST_API data_place data_place::composite(partitioner_t, const exec_place& g)
{
  return data_place::composite(partition_mapper(&partitioner_t::get_executor), g);
}

_CCCL_HOST_API inline augmented_stream data_place::getDataStream(exec_place_resources& res) const
{
  return affine_exec_place().getStream(res, false);
}

#ifdef UNITTESTED_FILE
UNITTEST("Canonical data places round trip through ordinal indices")
{
  const auto check = [](const data_place& place, size_t index) {
    EXPECT(place.is_canonical());
    EXPECT(to_index(place) == index);
    EXPECT(from_index(index) == place);
  };
  check(data_place::managed(), 0);
  check(data_place::host(), 1);
  const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  for (int d = 0; d < ndevices; ++d)
  {
    check(data_place::device(d), static_cast<size_t>(d) + 2);
  }

  EXPECT(!data_place::invalid().is_canonical());
  EXPECT(!data_place::affine().is_canonical());
  EXPECT(!data_place::device_auto().is_canonical());
};

UNITTEST("Data place equality")
{
  // Same place type should be equal
  EXPECT(data_place::managed() == data_place::managed());
  EXPECT(data_place::host() == data_place::host());
  EXPECT(data_place::device(0) == data_place::device(0));

  // Different place types should not be equal
  EXPECT(data_place::managed() != data_place::host());
  EXPECT(data_place::managed() != data_place::device(0));
  EXPECT(data_place::host() != data_place::device(0));

  // Different devices should not be equal
  const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  if (ndevices >= 2)
  {
    EXPECT(data_place::device(0) != data_place::device(1));
  }

  // Invalid places
  EXPECT(data_place::invalid() == data_place::invalid());
  EXPECT(data_place::invalid() != data_place::host());
  EXPECT(data_place::invalid() != data_place::device(0));
};

#endif // UNITTESTED_FILE

#ifdef UNITTESTED_FILE
UNITTEST("places to_symbol")
{
  EXPECT(data_place::host().to_string() == ::std::string("host"));
  EXPECT(exec_place::current_device().to_string() == ::std::string("device(0)"));
  EXPECT(exec_place::host().to_string() == ::std::string("host"));
};

UNITTEST("exec place equality")
{
  EXPECT(exec_place::current_device() == exec_place::current_device());

  auto c1 = exec_place::current_device();
  auto c2 = exec_place::current_device();
  EXPECT(c1 == c2);

  EXPECT(exec_place::host() != exec_place::current_device());

  ::cuda::experimental::places::cuda_try(::cudaSetDevice(0)); // just in case the environment was somehow messed up
  EXPECT(exec_place::device(0) == exec_place::current_device());
};

UNITTEST("grid exec place equality")
{
  auto all           = exec_place::all_devices();
  auto repeated_dev0 = exec_place::repeat(exec_place::device(0), 3);

  EXPECT(exec_place::all_devices() == exec_place::all_devices());

  EXPECT(all != repeated_dev0);
};

UNITTEST("exec_place::places flattens grids and scalars alike")
{
  // Grid: places() matches the get_place(i) enumeration
  auto grid = exec_place::repeat(exec_place::device(0), 3);
  auto flat = grid.places();
  EXPECT(flat.size() == grid.size());
  for (size_t i = 0; i < flat.size(); i++)
  {
    EXPECT(flat[i] == grid.get_place(i));
  }

  // Scalar: a single-element vector holding the place itself
  auto dev    = exec_place::device(0);
  auto single = dev.places();
  EXPECT(single.size() == 1UL);
  EXPECT(single[0] == dev);

  auto host_places = exec_place::host().places();
  EXPECT(host_places.size() == 1UL);
  EXPECT(host_places[0] == exec_place::host());
};

UNITTEST("exec place grid reshape preserves linear place order")
{
  ::std::vector<exec_place> places;
  places.reserve(24);
  for (size_t i = 0; i < 24; i++)
  {
    places.push_back(exec_place::repeat(exec_place::host(), i + 2));
  }

  const auto grid      = ::cuda::experimental::places::make_grid(places, dim4(2, 3, 4));
  const auto reshaped  = grid.reshape(dim4(6, 4));
  const auto flattened = grid.reshape(dim4(24));

  EXPECT(reshaped.get_dims() == dim4(6, 4));
  EXPECT(flattened.get_dims() == dim4(24));
  for (size_t i = 0; i < grid.size(); i++)
  {
    EXPECT(reshaped.get_place(i) == grid.get_place(i));
    EXPECT(flattened.get_place(i) == grid.get_place(i));
  }
};

UNITTEST("exec place grid collapse axes preserves linear place order")
{
  ::std::vector<exec_place> places;
  places.reserve(24);
  for (size_t i = 0; i < 24; i++)
  {
    places.push_back(exec_place::repeat(exec_place::host(), i + 2));
  }

  const auto grid         = ::cuda::experimental::places::make_grid(places, dim4(2, 3, 4));
  const auto collapse_xy  = grid.collapse_axes(0, 1);
  const auto collapse_yz  = grid.collapse_axes(1, 2);
  const auto collapse_all = grid.collapse_axes(0, 3);

  EXPECT(collapse_xy.get_dims() == dim4(6, 4));
  EXPECT(collapse_yz.get_dims() == dim4(2, 12));
  EXPECT(collapse_all.get_dims() == dim4(24));
  for (size_t i = 0; i < grid.size(); i++)
  {
    EXPECT(collapse_xy.get_place(i) == grid.get_place(i));
    EXPECT(collapse_yz.get_place(i) == grid.get_place(i));
    EXPECT(collapse_all.get_place(i) == grid.get_place(i));
  }
};

UNITTEST("exec place grid reshape rejects invalid dimensions")
{
  const auto grid = exec_place::repeat(exec_place::host(), 6);

  bool thrown = false;
  try
  {
    (void) grid.reshape(dim4(2, 2));
  }
  catch (const ::std::invalid_argument&)
  {
    thrown = true;
  }
  EXPECT(thrown);

  thrown = false;
  try
  {
    (void) grid.reshape(dim4(6, 0));
  }
  catch (const ::std::invalid_argument&)
  {
    thrown = true;
  }
  EXPECT(thrown);

  thrown = false;
  try
  {
    (void) grid.collapse_axes(2, 1);
  }
  catch (const ::std::invalid_argument&)
  {
    thrown = true;
  }
  EXPECT(thrown);

  thrown = false;
  try
  {
    (void) grid.collapse_axes(0, 4);
  }
  catch (const ::std::invalid_argument&)
  {
    thrown = true;
  }
  EXPECT(thrown);
};

UNITTEST("pos4 dim4 handle large values beyond 32bit")
{
  // Test that pos4 and dim4 can handle values > 2^32 (4,294,967,296)
  const size_t large_unsigned  = 6000000000ULL; // 6 billion
  const ssize_t large_signed   = 5000000000LL; // 5 billion
  const ssize_t negative_large = -3000000000LL; // -3 billion

  // Test dim4 with large unsigned values (all same type for template deduction)
  dim4 large_dim(large_unsigned, large_unsigned + size_t(1000));
  EXPECT(large_dim.x == large_unsigned);
  EXPECT(large_dim.y == large_unsigned + 1000);
  EXPECT(large_dim.z == 1); // default
  EXPECT(large_dim.t == 1); // default

  // Test pos4 with large signed values (positive and negative, all same type)
  pos4 large_pos(large_signed, negative_large);
  EXPECT(large_pos.x == large_signed);
  EXPECT(large_pos.y == negative_large);
  EXPECT(large_pos.z == 0); // default
  EXPECT(large_pos.t == 0); // default

  // Test get_index calculation with large coordinates
  dim4 dims(size_t(100000), size_t(100000)); // 100k x 100k = 10 billion elements
  pos4 pos(ssize_t(50000), ssize_t(50000)); // Middle position

  const size_t index = dims.get_index(pos);
  // Should be: 50000 + 100000 * 50000 = 5,000,050,000 (> 2^32)
  const size_t expected_index = 50000ULL + (100000ULL * 50000ULL);
  EXPECT(index == expected_index);
  EXPECT(expected_index > (1ULL << 32)); // Verify it exceeds 2^32
};

UNITTEST("dim4 very large total size calculation")
{
  // Test that dim4.size() can handle products > 2^40 (1TB)
  // 2000 x 2000 x 2000 x 64 = 1,024,000,000,000 elements = ~1TB of data
  dim4 huge_dims(size_t(2000), size_t(2000), size_t(2000), size_t(64));

  const size_t total_size    = huge_dims.size();
  const size_t expected_size = 2000ULL * 2000ULL * 2000ULL * 64ULL;

  EXPECT(total_size == expected_size);
};

#endif // UNITTESTED_FILE

/**
 * @brief Specialization of `places::hash` for `data_place`
 */
template <>
struct hash<data_place>
{
  _CCCL_HOST_API ::std::size_t operator()(const data_place& k) const
  {
    return k.hash();
  }
};

/**
 * @brief Specialization of `places::hash` for `exec_place`
 */
template <>
struct hash<exec_place>
{
  _CCCL_HOST_API ::std::size_t operator()(const exec_place& k) const
  {
    return k.hash();
  }
};
} // end namespace cuda::experimental::places

#ifdef UNITTESTED_FILE
namespace cuda::experimental::places
{
UNITTEST("Data place as unordered_map key")
{
  ::std::unordered_map<data_place, int, hash<data_place>> map;

  // Insert different data places
  map[data_place::host()]    = 1;
  map[data_place::managed()] = 2;
  map[data_place::device(0)] = 3;

  // Verify lookups work correctly
  EXPECT(map[data_place::host()] == 1);
  EXPECT(map[data_place::managed()] == 2);
  EXPECT(map[data_place::device(0)] == 3);

  // Verify size
  EXPECT(map.size() == 3);

  // Inserting same key should update, not add
  map[data_place::host()] = 10;
  EXPECT(map.size() == 3);
  EXPECT(map[data_place::host()] == 10);

  // Test with multiple devices
  const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  if (ndevices >= 2)
  {
    map[data_place::device(1)] = 4;
    EXPECT(map.size() == 4);
    EXPECT(map[data_place::device(0)] == 3);
    EXPECT(map[data_place::device(1)] == 4);
  }
};

UNITTEST("Exec place as unordered_map key")
{
  ::std::unordered_map<exec_place, int, hash<exec_place>> map;

  // Insert different exec places
  map[exec_place::host()]    = 1;
  map[exec_place::device(0)] = 2;

  // Verify lookups work correctly
  EXPECT(map[exec_place::host()] == 1);
  EXPECT(map[exec_place::device(0)] == 2);

  // Verify size
  EXPECT(map.size() == 2);

  // Inserting same key should update, not add
  map[exec_place::host()] = 10;
  EXPECT(map.size() == 2);
  EXPECT(map[exec_place::host()] == 10);

  // Test with multiple devices
  const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  if (ndevices >= 2)
  {
    map[exec_place::device(1)] = 3;
    EXPECT(map.size() == 3);
    EXPECT(map[exec_place::device(0)] == 2);
    EXPECT(map[exec_place::device(1)] == 3);
  }
};

UNITTEST("Data place as std::map key")
{
  ::std::map<data_place, int> map;

  // Insert different data places
  map[data_place::host()]    = 1;
  map[data_place::managed()] = 2;
  map[data_place::device(0)] = 3;

  // Verify lookups work correctly
  EXPECT(map[data_place::host()] == 1);
  EXPECT(map[data_place::managed()] == 2);
  EXPECT(map[data_place::device(0)] == 3);

  // Verify size
  EXPECT(map.size() == 3);

  // Inserting same key should update, not add
  map[data_place::host()] = 10;
  EXPECT(map.size() == 3);
  EXPECT(map[data_place::host()] == 10);

  // Test with multiple devices
  const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  if (ndevices >= 2)
  {
    map[data_place::device(1)] = 4;
    EXPECT(map.size() == 4);
    EXPECT(map[data_place::device(0)] == 3);
    EXPECT(map[data_place::device(1)] == 4);
  }
};

UNITTEST("Exec place as std::map key")
{
  ::std::map<exec_place, int> map;

  // Insert different exec places
  map[exec_place::host()]    = 1;
  map[exec_place::device(0)] = 2;

  // Verify lookups work correctly
  EXPECT(map[exec_place::host()] == 1);
  EXPECT(map[exec_place::device(0)] == 2);

  // Verify size
  EXPECT(map.size() == 2);

  // Inserting same key should update, not add
  map[exec_place::host()] = 10;
  EXPECT(map.size() == 2);
  EXPECT(map[exec_place::host()] == 10);

  // Test with multiple devices
  const int ndevices = ::cuda::experimental::places::cuda_try<cudaGetDeviceCount>();
  if (ndevices >= 2)
  {
    map[exec_place::device(1)] = 3;
    EXPECT(map.size() == 3);
    EXPECT(map[exec_place::device(0)] == 2);
    EXPECT(map[exec_place::device(1)] == 3);
  }
};
} // namespace cuda::experimental::places
#endif // UNITTESTED_FILE

#include <cuda/experimental/__places/localized_array.cuh>
