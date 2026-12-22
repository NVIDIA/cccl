set(
  static_assert_tests
  static.cu
  task_prototype.cu
  stream_task_prototype.cu
  graph_task_prototype.cu
  cuda_try_ambiguous.cu
  es_retry_on_past.cu
  es_defer_on_status.cu
  es_shift_unknown_return.cu
  es_subst_int_for_status.cu
  es_two_substs.cu
  es_and_left_value.cu
  es_unwind_and.cu
  es_notify_or.cu
  es_type_selector_on_code.cu
  es_wrong_status_type.cu
  es_uncovered_channel.cu
  es_int_is_not_status.cu
  es_and_over_claims.cu
  es_unwind_or.cu
  es_subst_and_noop.cu
  es_notify_or_fwd.cu
)

## cudax_add_stf_static_assert_test
#
# Adds a build target for `source` that passes if the compilation output
# contains "static assertion".
#
# target_name_var: Variable name to overwrite with the name of the test
#   target. Useful for adding target information after creation.
# source: The source file for the test.
#
# Additional args are passed to cudax_stf_configure_target.
function(cudax_stf_add_static_assert_test target_name_var source)
  get_filename_component(filename ${source} NAME_WE)

  set(test_target cudax.test.stf.error.${filename})

  add_library(${test_target} OBJECT ${source})
  cccl_configure_target(${test_target})
  cudax_stf_configure_target(${test_target} ${ARGN})
  target_link_libraries(${test_target} PRIVATE cudax.compiler_interface)
  cccl_add_xfail_compile_target_test(
    ${test_target}
    ERROR_REGEX "static_assert|static assertion"
  )

  set(${target_name_var} ${test_target} PARENT_SCOPE)
endfunction()

foreach (source IN LISTS static_assert_tests)
  cudax_stf_add_static_assert_test(test_target "${source}")
endforeach()
