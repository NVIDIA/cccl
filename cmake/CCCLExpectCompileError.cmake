# Compiler launcher for a source file that must not compile:
#
#   cmake -DOBJECT=<object file> -DREGEX=<regex> -P <this file> -- <compile command>
#
# Succeeds if the compiler output matches REGEX or, with an empty REGEX, if the compile fails.

# The compile command starts after "--", at argument 6.
# A quoted variable reference passes each argument unchanged; a list would split it at ";".
math(EXPR last_arg "${CMAKE_ARGC} - 1")
foreach (i RANGE 6 ${last_arg})
  string(APPEND compile_command " \"\${CMAKE_ARGV${i}}\"")
endforeach()

cmake_language(
  EVAL CODE
    "execute_process(
      COMMAND ${compile_command}
      RESULT_VARIABLE exit_code
      OUTPUT_VARIABLE output
      ERROR_VARIABLE output
    )"
)

# CMake gives a text, not a number, if it cannot start the compiler or a signal ends it.
if (NOT exit_code MATCHES "^-?[0-9]+$")
  message(
    FATAL_ERROR
    "The compiler did not exit normally: ${exit_code}\n${output}"
  )
endif()

if (REGEX)
  if (NOT output MATCHES "${REGEX}")
    message(FATAL_ERROR "Compiler output does not match '${REGEX}':\n${output}")
  endif()
elseif (exit_code EQUAL 0)
  message(FATAL_ERROR "Expected a compile error, but the compile succeeded.")
endif()

# The build system expects an object file.
file(TOUCH "${OBJECT}")
