//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>

#include <stdlib.h> // NOLINT(modernize-deprecated-headers)

using namespace cuda::experimental::stf;

int main()
{
  static const auto filename = "task-calibration-" + std::to_string(std::random_device{}()) + ".csv";
#if _CCCL_COMPILER(MSVC)
  EXPECT(_putenv_s("CUDASTF_CALIBRATION_FILE", filename.c_str()) == 0);
#else
  EXPECT(setenv("CUDASTF_CALIBRATION_FILE", filename.c_str(), 1) == 0);
#endif

  // Register before the first task so the statistics singleton writes the file first.
  const auto check_csv = [] {
    std::ifstream file(filename);
    std::string row;
    std::getline(file, row);
    EXPECT(row == "task,size,num_calls,mean,stddev");
    bool typed   = false;
    bool untyped = false;
    while (std::getline(file, row))
    {
      if (row.rfind("typed,2,2,", 0) == 0)
      {
        EXPECT(!typed);
        typed = true;
      }
      else
      {
        EXPECT(row.rfind("untyped,5,1,", 0) == 0);
        EXPECT(!untyped);
        untyped = true;
      }
    }
    EXPECT(typed);
    EXPECT(untyped);
    file.close();
    EXPECT(std::remove(filename.c_str()) == 0);
  };
  EXPECT(std::atexit(check_csv) == 0);

  stream_ctx ctx;
  auto a = ctx.logical_data(shape_of<slice<char>>(2));
  auto b = ctx.logical_data(shape_of<slice<char>>(3));
  for (int i = 0; i < 2; ++i)
  {
    ctx.task(a.write()).set_symbol("typed")->*[](cudaStream_t, auto) {};
  }
  auto t = ctx.task();
  t.set_symbol("untyped");
  t.add_deps(a.read(), b.write());
  t->*[](cudaStream_t) {};
  ctx.finalize();
}
