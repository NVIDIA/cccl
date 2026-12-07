# Passing a stream from a different device than the current one is a hard assertion failure, which aborts the process.
# This cannot be tested with Catch2, so the executable is run through expect_abort.cmake, which checks its output for
# the assertion message. The test source lives in this subdirectory so it is excluded from the GPU test auto-glob in the
# parent CMakeLists.txt.

# Keep in sync with skip_exit_code in foreign_stream_assert.cu.
set(skip_exit_code 77)

cccl_add_executable(
  cub.test.stream_device_check.foreign_stream
  SOURCES "foreign_stream_assert.cu"
)
target_link_libraries(
  cub.test.stream_device_check.foreign_stream
  PRIVATE cub.compiler_interface
)
# The check is only active with assertions enabled.
target_compile_definitions(
  cub.test.stream_device_check.foreign_stream
  PRIVATE CCCL_ENABLE_ASSERTIONS
)

# CTest treats a process killed by a signal as a failure, even if PASS_REGULAR_EXPRESSION matches. Therefore, the
# executable is run through expect_abort.cmake, which checks that it fails with the expected assertion message. The test
# is skipped if there are fewer than 2 GPUs, CUDA is older than 12.8, or the check is disabled.
add_test(
  NAME cub.test.stream_device_check.foreign_stream
  COMMAND
    "${CMAKE_COMMAND}" -D
    "TEST=$<TARGET_FILE:cub.test.stream_device_check.foreign_stream>" -D
    "EXPECTED_MESSAGE=CUB stream must belong to the current CUDA device" -D
    "SKIP_EXIT_CODE=${skip_exit_code}" -P
    "${CMAKE_CURRENT_SOURCE_DIR}/expect_abort.cmake"
)
set_tests_properties(
  cub.test.stream_device_check.foreign_stream
  PROPERTIES SKIP_REGULAR_EXPRESSION "Skipping:"
)
