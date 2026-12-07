#include <thrust/detail/config.h>

#include <thrust/iterator/iterator_facade.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/iterator_traversal_tags.h>
#include <thrust/mr/memory_resource.h>
#include <thrust/mr/new.h>
#include <thrust/mr/pool.h>
#include <thrust/mr/pool_options.h>
#include <thrust/mr/sync_pool.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <new>

#include <unittest/unittest.h>

template <typename T>
struct reference
{
  using type _CCCL_NODEBUG = T&;
};

template <>
struct reference<void>
{
  using type _CCCL_NODEBUG = void;
};

struct unit
{};

template <typename T>
struct tracked_pointer
    : thrust::iterator_facade<tracked_pointer<T>,
                              T,
                              thrust::host_system_tag,
                              thrust::random_access_traversal_tag,
                              typename reference<T>::type,
                              std::ptrdiff_t>
{
  using raw_pointer = T*;

  std::size_t id{};
  std::size_t size{};
  std::size_t alignment{};
  std::size_t offset{};
  void* ptr{nullptr};

  _CCCL_HOST_DEVICE explicit tracked_pointer(T* ptr = nullptr)
      : ptr(ptr)
  {}

  ~tracked_pointer() = default;

  template <typename U>
  operator tracked_pointer<U>() const
  {
    tracked_pointer<U> ret;
    ret.id        = id;
    ret.size      = size;
    ret.alignment = alignment;
    ret.offset    = offset;
    ret.ptr       = ptr;
    return ret;
  }

  _CCCL_HOST_DEVICE std::ptrdiff_t distance_to(const tracked_pointer& other) const
  {
    return static_cast<T*>(other.ptr) - static_cast<T*>(ptr);
  }

  _CCCL_HOST_DEVICE T* get() const
  {
    return static_cast<T*>(ptr);
  }

  // globally qualified, because MSVC somehow prefers the name from the dependent base
  // of this class over the `reference` template that's visible in the global namespace of this file...
  _CCCL_HOST_DEVICE typename ::reference<T>::type dereference() const
  {
    return *get();
  }

  _CCCL_HOST_DEVICE void increment()
  {
    advance(1);
  }

  _CCCL_HOST_DEVICE void decrement()
  {
    advance(-1);
  }

  _CCCL_HOST_DEVICE void advance(std::ptrdiff_t diff)
  {
    ptr = get() + diff;
    offset += diff * sizeof(T);
  }

  _CCCL_HOST_DEVICE bool equal(const tracked_pointer& other) const
  {
    return id == other.id && size == other.size && alignment == other.alignment && offset == other.offset
        && ptr == other.ptr;
  }
};

class tracked_resource final : public thrust::mr::memory_resource<tracked_pointer<void>>
{
public:
  tracked_resource() = default;

  ~tracked_resource() override // NOLINT(bugprone-exception-escape)
  {
    REQUIRE(id_to_allocate == 0u);
    REQUIRE(id_to_deallocate == 0u);
  }

  tracked_pointer<void> do_allocate( // NOLINT(google-default-arguments)
    std::size_t n,
    std::size_t alignment = THRUST_MR_DEFAULT_ALIGNMENT) override
  {
    REQUIRE((id_to_allocate || id_to_allocate == -1u));

    void* raw = upstream.do_allocate(n, alignment);
    tracked_pointer<void> ret(raw);
    ret.id        = id_to_allocate;
    ret.size      = n;
    ret.alignment = alignment;

    if (id_to_allocate != -1u)
    {
      id_to_allocate = 0;
    }

    return ret;
  }

  void do_deallocate(tracked_pointer<void> p, // NOLINT(google-default-arguments)
                     std::size_t n,
                     std::size_t alignment = THRUST_MR_DEFAULT_ALIGNMENT) override
  {
    REQUIRE(p.size >= n);
    REQUIRE(p.alignment >= alignment);

    if (id_to_deallocate != 0)
    {
      REQUIRE(p.id == id_to_deallocate);
      id_to_deallocate = 0;
    }

    upstream.do_deallocate(p.ptr, n, alignment);
  }

  // Tests directly configure and inspect these tracking IDs.
  std::size_t id_to_allocate{}; // NOLINT(cppcoreguidelines-non-private-member-variables-in-classes)
  std::size_t id_to_deallocate{}; // NOLINT(cppcoreguidelines-non-private-member-variables-in-classes)

private:
  thrust::mr::new_delete_resource upstream;
};

template <template <typename> class PoolTemplate>
void test_pool()
{
  tracked_resource upstream;

  upstream.id_to_allocate = -1u;

  using Pool = PoolTemplate<tracked_resource>;

  thrust::mr::pool_options opts = Pool::get_default_options();
  opts.cache_oversized          = false;

  // avoid having the destructor run when an assertion failure is raised
  // (the destructor will try to release, which in turn calls do_deallocate,
  // which may fail with an assertion failure exception...)
  Pool* pool = new Pool(&upstream, opts);

  upstream.id_to_allocate = 1;

  // first allocation
  const tracked_pointer<void> a1 = pool->do_allocate(12, THRUST_MR_DEFAULT_ALIGNMENT);
  REQUIRE(a1.id == 1u);

  // due to chunking, the above allocation should be enough for the next one too
  const tracked_pointer<void> a2 = pool->do_allocate(16, THRUST_MR_DEFAULT_ALIGNMENT);
  REQUIRE(a2.id == 1u);

  // deallocating and allocating back should give the same resource back
  pool->do_deallocate(a1, 12, THRUST_MR_DEFAULT_ALIGNMENT);
  const tracked_pointer<void> a3 = pool->do_allocate(12, THRUST_MR_DEFAULT_ALIGNMENT);
  REQUIRE(a1.id == a3.id);
  REQUIRE(a1.size == a3.size);
  REQUIRE(a1.alignment == a3.alignment);
  REQUIRE(a1.offset == a3.offset);

  // allocating over-aligned memory should give non-cached results
  // unlike with the disjoint version, nothing sensible can be said about the chunk size
  upstream.id_to_allocate        = 2;
  const tracked_pointer<void> a4 = pool->do_allocate(32, THRUST_MR_DEFAULT_ALIGNMENT * 2);
  REQUIRE(a4.id == 2u);
  REQUIRE(a4.alignment == (std::size_t) THRUST_MR_DEFAULT_ALIGNMENT * 2);

  // and deallocating it should return it back to upstream
  upstream.id_to_deallocate = 2;
  pool->do_deallocate(a4, 32u, THRUST_MR_DEFAULT_ALIGNMENT * 2);
  REQUIRE(upstream.id_to_deallocate == 0u);

  // release actually returns properly sized memory to upstream
  upstream.id_to_deallocate = 1;
  pool->release();
  REQUIRE(upstream.id_to_deallocate == 0u);

  // and does the same for oversized/overaligned memory
  upstream.id_to_allocate        = 3;
  const tracked_pointer<void> a5 = pool->do_allocate(1024, THRUST_MR_DEFAULT_ALIGNMENT * 2);
  REQUIRE(upstream.id_to_allocate == 0u);
  REQUIRE(a5.id == 3u);

  upstream.id_to_deallocate = 3;
  pool->release();
  REQUIRE(upstream.id_to_deallocate == 0u);

  // and after that, the formerly cached memory isn't used anymore,
  // so new memory from upstream is returned back
  upstream.id_to_allocate        = 4;
  const tracked_pointer<void> a6 = pool->do_allocate(16, THRUST_MR_DEFAULT_ALIGNMENT);
  REQUIRE(upstream.id_to_allocate == 0u);
  REQUIRE(a6.id == 4u);

  // destruction also returns memory
  upstream.id_to_deallocate = 4;

  // actually destroy the pool; reasons why RAII is not used outlined at the beginning
  // of this function
  delete pool;
  REQUIRE(upstream.id_to_deallocate == 0u);
}

TEST_CASE("TestUnsynchronizedPool", "[mr_pool]")
{
  test_pool<thrust::mr::unsynchronized_pool_resource>();
}

TEST_CASE("TestSynchronizedPool", "[mr_pool]")
{
  test_pool<thrust::mr::synchronized_pool_resource>();
}

template <template <typename> class PoolTemplate>
void test_pool_caching_oversized()
{
  tracked_resource upstream;

  upstream.id_to_allocate = -1u;

  using Pool = PoolTemplate<tracked_resource>;

  thrust::mr::pool_options opts = Pool::get_default_options();
  opts.cache_oversized          = true;
  opts.largest_block_size       = 1024;

  Pool pool(&upstream, opts);

  upstream.id_to_allocate        = 1;
  const tracked_pointer<void> a1 = pool.do_allocate(2048, 32);
  REQUIRE(a1.id == 1u);

  upstream.id_to_allocate        = 2;
  const tracked_pointer<void> a2 = pool.do_allocate(64, 32);
  REQUIRE(a2.id == 2u);

  pool.do_deallocate(a2, 64, 32);
  pool.do_deallocate(a1, 2048, 32);

  // make sure a good fit is used from the cache
  const tracked_pointer<void> a3 = pool.do_allocate(32, 32);
  REQUIRE(a3.id == 2u);

  const tracked_pointer<void> a4 = pool.do_allocate(1024, 32);
  REQUIRE(a4.id == 1u);

  pool.do_deallocate(a4, 1024, 32);

  // make sure that a new block is allocated when there's nothing cached with
  // the required alignment
  upstream.id_to_allocate        = 3;
  const tracked_pointer<void> a5 = pool.do_allocate(32, 64);
  REQUIRE(a5.id == 3u);

  pool.release();

  // make sure that release actually clears caches
  upstream.id_to_allocate        = 4;
  const tracked_pointer<void> a6 = pool.do_allocate(32, 64);
  REQUIRE(a6.id == 4u);

  upstream.id_to_allocate        = 5;
  const tracked_pointer<void> a7 = pool.do_allocate(2048, 1024);
  REQUIRE(a7.id == 5u);

  pool.do_deallocate(a7, 2048, 1024);

  // make sure that the 'ridiculousness' factor for size (options.cached_size_cutoff_factor)
  // is respected
  upstream.id_to_allocate        = 6;
  const tracked_pointer<void> a8 = pool.do_allocate(24, 1024);
  REQUIRE(a8.id == 6u);

  // make sure that the 'ridiculousness' factor for alignment (options.cached_alignment_cutoff_factor)
  // is respected
  upstream.id_to_allocate        = 7;
  const tracked_pointer<void> a9 = pool.do_allocate(2048, 32);
  REQUIRE(a9.id == 7u);

  // make sure that reusing a larger oversized block for a smaller allocation works
  // this is NVIDIA/cccl#585
  upstream.id_to_allocate         = 8;
  const tracked_pointer<void> a10 = pool.do_allocate(2048 + 16, THRUST_MR_DEFAULT_ALIGNMENT);
  pool.do_deallocate(a10, 2048 + 16, THRUST_MR_DEFAULT_ALIGNMENT);
  const tracked_pointer<void> a11 = pool.do_allocate(2048, THRUST_MR_DEFAULT_ALIGNMENT);
  REQUIRE(a11.ptr == a10.ptr);
  pool.do_deallocate(a11, 2048, THRUST_MR_DEFAULT_ALIGNMENT);

  // make sure that a cached block can be reused for a request with a smaller alignment, and deallocated with the
  // alignment of that request
  upstream.id_to_allocate         = 9;
  const tracked_pointer<void> a12 = pool.do_allocate(2048, 4096);
  REQUIRE(a12.id == 9u);
  pool.do_deallocate(a12, 2048, 4096);
  const tracked_pointer<void> a13 = pool.do_allocate(2048, 2048);
  REQUIRE(a13.id == 9u);
  pool.do_deallocate(a13, 2048, 2048);

  // make sure that oversized blocks whose size is not a multiple of the descriptor's alignment work, the descriptor
  // stored after the block must still be aligned
  upstream.id_to_allocate         = 10;
  const tracked_pointer<void> a14 = pool.do_allocate(2048 + 1, 32);
  REQUIRE(a14.id == 10u);
  // the descriptor is at the end of the upstream allocation
  REQUIRE(a14.size % alignof(std::size_t) == 0u);
  std::memset(a14.get(), 0xff, 2048 + 1);
  pool.do_deallocate(a14, 2048 + 1, 32);

  pool.release();

  // make sure that the descriptor is also aligned when the requested alignment is smaller than the descriptor's, and
  // that such a block can be reused from the cache
  upstream.id_to_allocate         = 11;
  const tracked_pointer<void> a15 = pool.do_allocate(2048, 1);
  REQUIRE(a15.id == 11u);
  REQUIRE(a15.alignment >= alignof(std::size_t));
  pool.do_deallocate(a15, 2048, 1);
  const tracked_pointer<void> a16 = pool.do_allocate(2048, 1);
  REQUIRE(a16.id == 11u);
  pool.do_deallocate(a16, 2048, 1);

  // original minimized reproducer from NVIDIA/cccl#585:
  {
    upstream.id_to_allocate = -1u;

    auto ptr1 = pool.allocate(43920240);
    auto ptr2 = pool.allocate(2465264);
    pool.deallocate(ptr1, 43920240);
    pool.deallocate(ptr2, 2465264);
    auto ptr3 = pool.allocate(4930528);
    pool.deallocate(ptr3, 4930528);
    auto ptr4 = pool.allocate(14640080);
    std::memset(thrust::raw_pointer_cast(ptr4), 0xff, 14640080);

    auto crash = pool.allocate(4930528);

    pool.deallocate(crash, 4930528);
    pool.deallocate(ptr4, 14640080);

    upstream.id_to_allocate = 0;
  }
}

TEST_CASE("TestUnsynchronizedPoolCachingOversized", "[mr_pool]")
{
  test_pool_caching_oversized<thrust::mr::unsynchronized_pool_resource>();
}

TEST_CASE("TestSynchronizedPoolCachingOversized", "[mr_pool]")
{
  test_pool_caching_oversized<thrust::mr::synchronized_pool_resource>();
}

template <template <typename> class PoolTemplate>
void test_pool_zero_min_blocks_per_chunk()
{
  thrust::mr::new_delete_resource upstream;

  using Pool = PoolTemplate<thrust::mr::new_delete_resource>;

  thrust::mr::pool_options opts = Pool::get_default_options();
  opts.min_blocks_per_chunk     = 0;
  REQUIRE(opts.validate());

  Pool pool(&upstream, opts);

  // buckets bigger than min_bytes_per_chunk need no block for it, the first chunk must still hold one block
  for (std::size_t bytes = opts.smallest_block_size; bytes <= opts.largest_block_size; bytes *= 2)
  {
    void* const p = pool.do_allocate(bytes);
    REQUIRE(p != nullptr);
    std::memset(p, 0xff, bytes);
    pool.do_deallocate(p, bytes);
  }
}

TEST_CASE("TestUnsynchronizedPoolZeroMinBlocksPerChunk", "[mr_pool]")
{
  test_pool_zero_min_blocks_per_chunk<thrust::mr::unsynchronized_pool_resource>();
}

TEST_CASE("TestSynchronizedPoolZeroMinBlocksPerChunk", "[mr_pool]")
{
  test_pool_zero_min_blocks_per_chunk<thrust::mr::synchronized_pool_resource>();
}

template <template <typename> class PoolTemplate>
void test_pool_oversized_too_large()
{
  tracked_resource upstream;

  upstream.id_to_allocate = -1u;

  using Pool = PoolTemplate<tracked_resource>;

  Pool pool(&upstream, Pool::get_default_options());

  // the descriptor of an oversized block is stored after it in the same upstream allocation, so for sizes this close
  // to the maximum the upstream size would wrap around; make sure the pool throws without calling upstream
  upstream.id_to_allocate = 0;

  constexpr std::size_t max_size = std::numeric_limits<std::size_t>::max();
  for (const std::size_t bytes : {max_size, max_size - 7, max_size - 100})
  {
    REQUIRE_THROWS_AS(pool.do_allocate(bytes, THRUST_MR_DEFAULT_ALIGNMENT), std::bad_alloc);
    REQUIRE_THROWS_AS(pool.do_allocate(bytes, THRUST_MR_DEFAULT_ALIGNMENT * 2), std::bad_alloc);
  }
}

TEST_CASE("TestUnsynchronizedPoolOversizedTooLarge", "[mr_pool]")
{
  test_pool_oversized_too_large<thrust::mr::unsynchronized_pool_resource>();
}

TEST_CASE("TestSynchronizedPoolOversizedTooLarge", "[mr_pool]")
{
  test_pool_oversized_too_large<thrust::mr::synchronized_pool_resource>();
}

template <template <typename> class PoolTemplate>
void test_global_pool()
{
  using Pool = PoolTemplate<thrust::mr::new_delete_resource>;

  REQUIRE(thrust::mr::get_global_resource<Pool>() != nullptr);
}

TEST_CASE("TestUnsynchronizedGlobalPool", "[mr_pool]")
{
  test_global_pool<thrust::mr::unsynchronized_pool_resource>();
}

TEST_CASE("TestSynchronizedGlobalPool", "[mr_pool]")
{
  test_global_pool<thrust::mr::synchronized_pool_resource>();
}
