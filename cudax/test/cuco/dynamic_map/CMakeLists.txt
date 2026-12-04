# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cudax_add_catch2_test(test_target cuco.dynamic_map.insert_and_contains ${cudax_target}
  test_insert_and_contains.cu
)

cudax_add_catch2_test(test_target cuco.dynamic_map.capacity ${cudax_target}
  test_capacity.cu
)

# Expected-failure compile tests (_fail.cu convention)
cudax_add_cuco_fail_test(test_target cuco.dynamic_map.key_size_fail
  test_key_size_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.key_type_fail
  test_key_type_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.mapped_size_fail
  test_mapped_size_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.mapped_type_fail
  test_mapped_type_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.slot_size_fail
  test_slot_size_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.slot_padding_fail
  test_slot_padding_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.cg_size_fail
  test_cg_size_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.hash_seed_fail
  test_hash_seed_fail.cu
)

cudax_add_cuco_fail_test(test_target cuco.dynamic_map.hash_result_fail
  test_hash_result_fail.cu
)
