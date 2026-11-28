// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "provider/runtime/runtime.h"
#include "provider/spec_identity.h"

namespace cuda::coop::tile::detail::provider
{
namespace
{
inline constexpr size_t default_seen_artifact_cache_entries = 4096;
inline constexpr size_t default_bundle_cache_entries        = 128;
inline constexpr size_t default_resource_cache_entries      = 512;

template <typename Int>
[[nodiscard]] Int integer_from_env(const char* key, Int default_value)
{
  const char* const raw = std::getenv(key);
  if (!raw || !*raw)
  {
    return default_value;
  }
  Int value{};
  const char* const end = raw + std::strlen(raw);
  const auto result     = std::from_chars(raw, end, value);
  if (result.ec != std::errc{} || result.ptr != end)
  {
    throw std::invalid_argument(std::string("[LP-CONFIG-001] invalid integer for ") + key + ": " + raw);
  }
  return value;
}
} // namespace

uint64_t fnv1a_hash(const std::string& value) noexcept
{
  uint64_t hash = 1469598103934665603ULL;
  for (unsigned char ch : value)
  {
    hash ^= static_cast<uint64_t>(ch);
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::string hex_u64(uint64_t value)
{
  std::ostringstream oss;
  oss << std::hex << value;
  return oss.str();
}

size_t seen_artifact_cache_limit()
{
  return integer_from_env("CUDA_COOP_TILE_PROVIDER_SEEN_CACHE_ENTRIES", default_seen_artifact_cache_entries);
}

size_t bundle_cache_limit()
{
  return integer_from_env("CUDA_COOP_TILE_PROVIDER_BUNDLE_CACHE_ENTRIES", default_bundle_cache_entries);
}

size_t resource_cache_limit()
{
  return integer_from_env("CUDA_COOP_TILE_PROVIDER_RESOURCE_CACHE_ENTRIES", default_resource_cache_entries);
}

uint64_t static_smem_limit_from_env()
{
  return integer_from_env("CUDA_COOP_TILE_PROVIDER_MAX_STATIC_SMEM_BYTES", uint64_t{0});
}

TargetArchitecture parse_sm_arch(TileIRStringView architecture)
{
  if (!architecture.data || architecture.len == 0)
  {
    return {};
  }

  std::string_view arch{architecture.data, architecture.len};
  constexpr std::string_view sm_prefix      = "sm_";
  constexpr std::string_view compute_prefix = "compute_";
  if (arch.rfind(sm_prefix, 0) == 0)
  {
    arch.remove_prefix(sm_prefix.size());
  }
  else if (arch.rfind(compute_prefix, 0) == 0)
  {
    arch.remove_prefix(compute_prefix.size());
  }

  if (arch.empty())
  {
    return {};
  }

  TargetArchitectureFamily family = TargetArchitectureFamily::none;
  if (arch.back() == 'a')
  {
    family = TargetArchitectureFamily::a;
    arch.remove_suffix(1);
  }
  else if (arch.back() == 'f')
  {
    family = TargetArchitectureFamily::f;
    arch.remove_suffix(1);
  }
  if (arch.empty())
  {
    return {};
  }

  int code          = 0;
  const auto parsed = std::from_chars(arch.data(), arch.data() + arch.size(), code, 10);
  if (parsed.ec != std::errc{} || parsed.ptr != arch.data() + arch.size() || code <= 0)
  {
    return {};
  }
  return TargetArchitecture{code, family};
}

int64_t parse_cache_epoch_from_env()
{
  return integer_from_env("CUDA_COOP_TILE_PROVIDER_CACHE_EPOCH", int64_t{0});
}

// Identify emitted code by selected symbol, topology, target, and static options.
// Runtime scalar operands are absent because they do not change source. This
// key is used for trace deduplication and as a component of the bundle key.
std::string make_codegen_artifact_cache_key(const CallMetadata& meta, const std::string& callable_symbol)
{
  if (!meta.request || callable_symbol.empty())
  {
    return {};
  }

  const ImplementationSpec& request    = *meta.request;
  const std::string payload            = request_payload(request.primitive());
  const std::string primitive_metadata = codegen_metadata(request);

  std::ostringstream oss;
  oss << "kind=primitive|callable=" << callable_symbol << "|sm=" << request.target().sm_arch.sm_name()
      << "|epoch=" << request.target().cache_epoch << "|threads=" << request.topology().block_threads
      << "|ipt=" << request.topology().items_per_thread;
  oss << "|payload=" << payload;
  if (!primitive_metadata.empty())
  {
    oss << "|primitive_meta_hash=" << hex_u64(fnv1a_hash(primitive_metadata));
  }
  return oss.str();
}

std::string ordered_include_paths_hash_key(const std::vector<std::string>& include_paths)
{
  std::ostringstream oss;
  for (const std::string& path : include_paths)
  {
    oss << path.size() << ":" << path;
  }
  return hex_u64(fnv1a_hash(oss.str()));
}

// Build an order-independent set-of-artifacts key with ordered include paths.
// Artifact order does not change the exported implementations; include search
// order can change which header is used. These keys do not hash header contents
// or NVRTC binaries. Development changes at the same paths need a new cache
// epoch or provider lifetime.
std::string make_bundle_cache_key(
  TargetArchitecture target_arch,
  int64_t target_epoch,
  const std::vector<std::string>& artifact_keys,
  const std::vector<std::string>& include_paths)
{
  std::vector<std::string> sorted_artifact_keys = artifact_keys;
  std::sort(sorted_artifact_keys.begin(), sorted_artifact_keys.end());
  std::ostringstream oss;
  oss << "sm=" << target_arch.sm_name() << "|epoch=" << target_epoch;
  for (const auto& key : sorted_artifact_keys)
  {
    oss << "|key=" << key;
  }
  if (!include_paths.empty())
  {
    oss << "|include_hash=" << ordered_include_paths_hash_key(include_paths);
  }
  return oss.str();
}
} // namespace cuda::coop::tile::detail::provider
