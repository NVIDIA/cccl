# Runs a test executable that is expected to abort (e.g. through a failed assertion) and checks its output.
#
# CTest reports a test whose process is killed by a signal as a failure, even if PASS_REGULAR_EXPRESSION matches.
# This script therefore runs the executable itself and turns the expected abort into a regular test result.
#
# Usage:
#   cmake -D TEST=<executable> -D EXPECTED_MESSAGE=<text> [-D SKIP_EXIT_CODE=<code>] -P expect_abort.cmake
#
# - TEST: Required. The executable, which is expected to abort.
# - EXPECTED_MESSAGE: Required. Text that must appear in the output of the executable (stdout or stderr).
# - SKIP_EXIT_CODE: Optional. If the executable exits with this code, the test is not run, and the script succeeds.
#   The executable is expected to print "Skipping: <reason>" in this case, which CTest matches through
#   SKIP_REGULAR_EXPRESSION.

if (NOT DEFINED TEST OR NOT DEFINED EXPECTED_MESSAGE)
  message(FATAL_ERROR "TEST and EXPECTED_MESSAGE must be defined")
endif()

execute_process(
  COMMAND "${TEST}"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE error_output
)
set(all_output "${output}${error_output}")
message("${all_output}")
message("Exit status: ${result}")

if (DEFINED SKIP_EXIT_CODE AND result STREQUAL SKIP_EXIT_CODE)
  return() # the executable printed "Skipping: ..."
endif()

# A normal exit with code 0 means that the executable did not abort. Signals are reported as a non-numeric string.
if (result STREQUAL "0")
  message(FATAL_ERROR "Expected ${TEST} to abort, but it exited normally")
endif()

string(FIND "${all_output}" "${EXPECTED_MESSAGE}" message_pos)
if (message_pos EQUAL -1)
  message(
    FATAL_ERROR
    "${TEST} failed, but its output does not contain: ${EXPECTED_MESSAGE}"
  )
endif()
