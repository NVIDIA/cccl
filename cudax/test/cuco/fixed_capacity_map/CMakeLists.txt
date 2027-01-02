#===----------------------------------------------------------------------===##
#
# Part of CUDA Experimental in CUDA C++ Core Libraries,
# under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
#===----------------------------------------------------------------------===##

cudax_add_cuco_tests(fixed_capacity_map)

# Expected-failure compile tests (_fail.cu convention)
cudax_add_cuco_fail_test(test_target cuco.fixed_capacity_map.key_size_fail
  test_key_size_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.fixed_capacity_map.slot_size_fail
  test_slot_size_fail.cu
)
