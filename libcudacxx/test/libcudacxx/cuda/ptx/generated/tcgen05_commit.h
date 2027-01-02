// This file was automatically generated. Do not edit.

// We use a special strategy to force the generation of the PTX. This is mainly
// a fight against dead-code-elimination in the NVVM layer.
//
// The reason we need this strategy is because certain older versions of ptxas
// segfault when a non-sensical sequence of PTX is generated. So instead, we try
// to force the instantiation and compilation to PTX of all the overloads of the
// PTX wrapping functions.
//
// We do this by writing a function pointer of each overload to the kernel
// parameter `fn_ptr`.
//
// Because `fn_ptr` is possibly visible outside this translation unit, the
// compiler must compile all the functions which are stored.

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

__global__ void test_tcgen05_commit(void** fn_ptr)
{
#if __cccl_ptx_isa >= 860
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(cuda::ptx::tcgen05_commit));));
#endif // __cccl_ptx_isa >= 860

#if __cccl_ptx_isa >= 860
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_100f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_103f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_110f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint16_t)>(
            cuda::ptx::tcgen05_commit_multicast));));
#endif // __cccl_ptx_isa >= 860

#if __cccl_ptx_isa >= 940

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster::32b.b64 [smem_bar],
        // ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_multicast_32b));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster::32b.b64 [smem_bar],
        // ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_multicast_32b));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster::32b.b64 [smem_bar],
        // ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_multicast_32b));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster::32b.b64 [smem_bar],
        // ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_multicast_32b));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.b64
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(
          cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.b64
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*)>(
          cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.b64
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(
          cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.b64
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*)>(
          cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.multicast::cluster::32b.b64
        // [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a_multicast_32b));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.multicast::cluster::32b.b64
        // [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_1_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a_multicast_32b));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.multicast::cluster::32b.b64
        // [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a_multicast_32b));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // tcgen05.commit.cta_group::2.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.multicast::cluster::32b.b64
        // [smem_bar], ctaMask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::cta_group_2_t, cuda::std::uint64_t*, cuda::std::uint32_t)>(
            cuda::ptx::tcgen05_commit_sync_restrict_shared_read_mma_a_multicast_32b));));

#endif // __cccl_ptx_isa >= 940
}

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
