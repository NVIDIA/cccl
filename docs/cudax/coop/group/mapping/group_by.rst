.. _cudax-coop-group-mapping-group-by:

``cuda::experimental::coop::group_by``
======================================

.. code:: cuda

  namespace cuda::experimental::coop {

  template <cuda::std::size_t StaticUnitCount, bool KeepPartial = false>
  class group_by : public /*group-mapping-interface-for*/<group_by>
  {
    cuda::std::uint32_t /*unit_count_*/; // exposition-only

  public:
    __device__ explicit constexpr group_by(cuda::std::uint32_t unit_count)
      : /*unit_count_*/{unit_count}
    {}

    __device__ explicit constexpr group_by(cuda::std::uint32_t unit_count, keep_partial_t)
      requires KeepPartial;
  };

  template <typename T>
  group_by(T) -> group_by</*maybe-static-extent*/<T>>;

  template <typename T>
  group_by(T, keep_partial_t) -> group_by</*maybe-static-extent*/<T>, true>;

  } // namespace cuda::experimental::coop

Overview
--------

``cuda::experimental::coop::group_by`` is a mapping that splits every group from the previous mapping result into groups of ``unit_count`` units. The ``unit_count`` can be either static (when the type is ``/*integral_constant-like*/``) or dynamic otherwise.

Without ``keep_partial``, during exhaustive mapping, if the previous mapping result's ``unit_count`` is not divisible by ``unit_count`` without a remainder, the behaviour is undefined. During non-exhaustive mapping, all of the ranks that would not form a full group will be left without a group.

Passing ``cuda::experimental::coop::keep_partial`` opts into keeping a shorter final group in each input group.
The tile width must be positive. All members of an input group are assigned to an output group, including when the input group is smaller than the requested width.
For example, 76 units tiled by 32 produce three groups with actual unit counts 32, 32 and 12, and the last group has local ranks 0 through 11.
This applies to both exhaustive and non-exhaustive mapping; units already excluded by a previous mapping remain excluded.
The resulting group reports its actual member count and lane mask, not the requested tile width.
Existing mapping and synchronizer restrictions still apply; for example, a lane synchronizer requires each group to fit within a single physical warp.

The returned mapping result is always contiguous if the previous mapping result was contiguous.

Examples
--------

.. code:: cuda

  #include <cuda/std/utility>

  #include <cuda/experimental/coop/group>

  namespace cudax = cuda::experimental;

  __global__ void kernel()
  {
    // Creates a mapping that splits units from the previous mapping into subgroups that consist of 32 units.
    cudax::coop::group_by m1{32};

    // Creates a mapping that splits units from the previous mapping into subgroups that consist of 4 units. The unit count
    // will be statically known.
    cudax::coop::group_by m2{cuda::std::cw<4>};

    // Creates a mapping that splits units from the previous mapping into subgroups that consist of 64 units. The unit count
    // will be statically known. During non-exhaustive mapping, units that do not form a full group of 64 are excluded and
    // receive an empty optional.
    cudax::coop::group_by m3{cuda::std::cw<64>};

    // Keeps a short final group instead of excluding its members.
    cudax::coop::group_by m4{cuda::std::cw<32>, cudax::coop::keep_partial};
  }
