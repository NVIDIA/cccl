//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <hostjit/compiler.hpp>
#include <hostjit/config.hpp>
#include <libnvcc/libnvcc.h>

namespace fs = std::filesystem;

static bool test_kept_artifacts(const fs::path& root)
{
  // Restrict both the search for artifacts and cleanup to this test's private directory.
#ifdef _WIN32
  if (_putenv_s("TMP", root.string().c_str()) || _putenv_s("TEMP", root.string().c_str()))
#else
  if (setenv("TMPDIR", root.c_str(), 1))
#endif
  {
    std::cerr << "Failed to set the temporary directory\n";
    return false;
  }

  auto config           = hostjit::detectDefaultConfig();
  config.keep_artifacts = true;
  std::vector<std::string> options;
  config.appendCommandLineArguments(options);
  const auto args = hostjit::detail::make_libnvcc_option_ptrs(options);

  hostjit::detail::LibnvccProgramGuard program;
  const char* source = "#include <cuda_runtime.h>\n__global__ void write_one(int* p) { *p = 1; }";
  if (libnvccCreateProgram(&program.program, source, "input.cu") != LIBNVCC_SUCCESS)
  {
    std::cerr << "Failed to create program\n";
    return false;
  }

  // Reusing the program gives both compilations the same CompilerImpl address without relying on process layout.
  for (int i = 0; i < 2; ++i)
  {
    const auto output = (root / (std::to_string(i) + ".o")).string();
    const auto result = libnvccCompileProgramToObject(
      program.program, output.c_str(), nullptr, static_cast<int>(args.size()), args.data());
    if (result != LIBNVCC_SUCCESS)
    {
      std::cerr << hostjit::detail::get_libnvcc_program_log(program.program) << '\n';
      return false;
    }
  }

  int kept = 0;
  for (const auto& entry : fs::directory_iterator(root))
  {
    if (entry.is_directory() && fs::exists(entry.path() / "device.ptx") && fs::exists(entry.path() / "device.fatbin"))
    {
      ++kept;
    }
  }
  if (kept != 2)
  {
    std::cerr << "Expected two sets of retained compilation artifacts, found " << kept << '\n';
    return false;
  }
  return true;
}

int main()
{
  const auto root = fs::temp_directory_path() / ("hostjit_test_" + std::to_string(std::random_device{}()));
  if (!fs::create_directory(root))
  {
    std::cerr << "Failed to create test directory\n";
    return 1;
  }
  const bool passed = test_kept_artifacts(root);
  fs::remove_all(root);
  return passed ? 0 : 1;
}
