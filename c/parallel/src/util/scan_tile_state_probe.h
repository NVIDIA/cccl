// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <charconv>
#include <cstddef>
#include <optional>
#include <string_view>
#include <system_error>

namespace cccl::detail
{
struct scan_tile_sizes
{
  std::size_t description;
  std::size_t payload;
};

// Match only the Itanium encoding of our variable template with two unsigned long long literals.
// Zero payload is valid for packed descriptors. An unrecognized encoding requires the PTX fallback.
[[nodiscard]] inline std::optional<scan_tile_sizes> decode_scan_tile_probe(std::string_view name) noexcept
{
  const auto read_size = [&](std::string_view prefix, std::size_t& value) {
    if (!name.starts_with(prefix))
    {
      return false;
    }
    name.remove_prefix(prefix.size());
    const auto [end, error] = std::from_chars(name.data(), name.data() + name.size(), value);
    if (error != std::errc{} || (name.front() == '0' && end != name.data() + 1))
    {
      return false;
    }
    name.remove_prefix(end - name.data());
    return true;
  };

  scan_tile_sizes sizes{};
  if (read_size("_Z22cccl_c_scan_tile_probeILy", sizes.description) && sizes.description > 0
      && read_size("ELy", sizes.payload) && name == "EE")
  {
    return sizes;
  }
  return std::nullopt;
}
} // namespace cccl::detail
