# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.insert_and_contains ${cudax_target}
  test_insert_and_contains.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.insert_and_find ${cudax_target}
  test_insert_and_find.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.insert_if ${cudax_target}
  test_insert_if.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.contains_if ${cudax_target}
  test_contains_if.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.erase ${cudax_target}
  test_erase.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.retrieve_all ${cudax_target}
  test_retrieve_all.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.for_each ${cudax_target}
  test_for_each.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.rehash ${cudax_target}
  test_rehash.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.capacity ${cudax_target}
  test_capacity.cu
)

cudax_add_catch2_test(test_target cuco.fixed_capacity_set.ref ${cudax_target}
  test_ref.cu
)
