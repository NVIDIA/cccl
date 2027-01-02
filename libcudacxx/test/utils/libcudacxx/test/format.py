# ===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ===----------------------------------------------------------------------===##

import copy
import errno
import os
import re
import time

import lit.Test  # pylint: disable=import-error
import lit.TestRunner  # pylint: disable=import-error
from lit.TestRunner import IntegratedTestKeywordParser, ParserKind

import libcudacxx.util

# pylint: disable=import-error
from libcudacxx.test.executor import LocalExecutor as LocalExecutor


class LibcxxTestFormat(object):
    """
    Custom test format handler for use with the test format use by libc++.

    Tests fall into four categories:
      FOO.pass.cpp - Executable test which should compile, run, and exit with
                     code 0.
      FOO.fail.cpp - Negative test case which is expected to fail compilation.
      FOO.runfail.cpp - Negative test case which is expected to compile, run,
                        and exit with non-zero exit code.
      FOO.sh.cpp   - A test that uses LIT's ShTest format.

      Build mode retains pass/runfail executables. Replay uses those artifacts,
      skips compile-fail tests, and runs shell tests normally.
    """

    def __init__(
        self,
        cxx,
        use_verify_for_fail,
        execute_external,
        executor,
        exec_env,
        test_executable_mode="normal",
    ):
        self.cxx = copy.deepcopy(cxx)
        self.use_verify_for_fail = use_verify_for_fail
        self.execute_external = execute_external
        self.executor = executor
        self.exec_env = dict(exec_env)
        self.test_executable_mode = test_executable_mode

    @staticmethod
    def _make_custom_parsers():
        return [
            IntegratedTestKeywordParser(
                "FLAKY_TEST.", ParserKind.TAG, initial_value=False
            ),
            IntegratedTestKeywordParser(
                "FORCE_ALL_WARNINGS.", ParserKind.TAG, initial_value=False
            ),
            IntegratedTestKeywordParser(
                "TREAT_WARNINGS_AS_ERRORS.", ParserKind.TAG, initial_value=False
            ),
            IntegratedTestKeywordParser(
                "MODULES_DEFINES:", ParserKind.LIST, initial_value=[]
            ),
            IntegratedTestKeywordParser(
                "ADDITIONAL_COMPILE_DEFINITIONS:", ParserKind.LIST, initial_value=[]
            ),
            IntegratedTestKeywordParser(
                "ADDITIONAL_COMPILE_OPTIONS_HOST:", ParserKind.LIST, initial_value=[]
            ),
            IntegratedTestKeywordParser(
                "ADDITIONAL_COMPILE_OPTIONS_CUDA:", ParserKind.LIST, initial_value=[]
            ),
            IntegratedTestKeywordParser(
                "ADDITIONAL_COMPILE_OPTIONS_PTXAS:", ParserKind.LIST, initial_value=[]
            ),
            IntegratedTestKeywordParser("CONSTEXPR_STEPS:", ParserKind.INTEGER),
        ]

    @staticmethod
    def _get_parser(key, parsers):
        for p in parsers:
            if p.keyword == key:
                return p
        assert False and "parser not found"

    # TODO: Move this into lit's FileBasedTest
    def getTestsInDirectory(self, testSuite, path_in_suite, litConfig, localConfig):
        source_path = testSuite.getSourcePath(path_in_suite)
        for filename in os.listdir(source_path):
            # Ignore dot files and excluded tests.
            if filename.startswith(".") or filename in localConfig.excludes:
                continue

            filepath = os.path.join(source_path, filename)
            if not os.path.isdir(filepath):
                if any([filename.endswith(ext) for ext in localConfig.suffixes]):
                    yield lit.Test.Test(
                        testSuite, path_in_suite + (filename,), localConfig
                    )

    def getTestsForPath(self, testSuite, path_in_suite, litConfig, localConfig):
        yield lit.Test.Test(testSuite, path_in_suite, localConfig)

    def execute(self, test, lit_config):
        while True:
            try:
                return self._execute(test, lit_config)
            except OSError as oe:
                if oe.errno != errno.ETXTBSY:
                    raise
                time.sleep(0.1)

    def _execute(self, test, lit_config):
        name = test.path_in_suite[-1]
        name_root, name_ext = os.path.splitext(name)
        is_libcxx_test = test.path_in_suite[0] == "libcxx"
        is_sh_test = name_root.endswith(".sh")
        is_pass_test = name.endswith(".pass.cpp") or name.endswith(".pass.mm")
        is_fail_test = name.endswith(".fail.cpp") or name.endswith(".fail.mm")
        is_runfail_test = name.endswith(".runfail.cpp") or name.endswith(".runfail.mm")
        is_verify_test = name.endswith(".verify.cpp") or name.endswith(".verify.mm")
        is_compile_only_test = test.path_in_suite[:2] == (
            "cuda",
            "ptx",
        ) and name.endswith(".compile.pass.cpp")
        assert is_sh_test or name_ext == ".cpp" or name_ext == ".mm", (
            "non-cpp file must be sh test"
        )

        if test.config.unsupported:
            return (lit.Test.UNSUPPORTED, "A lit.local.cfg marked this unsupported")

        parsers = self._make_custom_parsers()
        script = lit.TestRunner.parseIntegratedTestScript(
            test, additional_parsers=parsers, require_script=is_sh_test
        )
        # Check if a result for the test was returned. If so return that
        # result.
        if isinstance(script, lit.Test.Result):
            return script
        if lit_config.noExecute:
            # if we expect the test to fail at runtime, XFAIL is the proper return value if we never run the test
            if test.xfails:
                return lit.Test.Result(lit.Test.XFAIL)
            return lit.Test.Result(lit.Test.PASS)

        if self.test_executable_mode == "replay":
            if is_fail_test:
                return (
                    lit.Test.UNSUPPORTED,
                    "compile-fail test covered by build mode",
                )
            if is_compile_only_test:
                return (
                    lit.Test.UNSUPPORTED,
                    "compile-only test covered by build mode",
                )

        # Check that we don't have run lines on tests that don't support them.
        if not is_sh_test and len(script) != 0:
            lit_config.fatal("Unsupported RUN line found in test %s" % name)

        tmpDir, tmpBase = lit.TestRunner.getTempPaths(test)
        substitutions = lit.TestRunner.getDefaultSubstitutions(test, tmpDir, tmpBase)
        script = lit.TestRunner.applySubstitutions(script, substitutions)

        test_cxx = copy.deepcopy(self.cxx)
        if is_fail_test:
            test_cxx.useCCache(False)
            test_cxx.useWarnings(False)
            test_cxx.treatWarningsAsErrors(False)

        if is_verify_test and not test_cxx.isVerifySupported():
            return (
                lit.Test.UNSUPPORTED,
                ".verify.cpp tests are unsupported with this compiler",
            )

        force_all_warnings = self._get_parser("FORCE_ALL_WARNINGS.", parsers).getValue()
        if force_all_warnings:
            test_cxx.useWarnings(True)

        treat_warnings_as_errors = self._get_parser(
            "TREAT_WARNINGS_AS_ERRORS.", parsers
        ).getValue()
        if treat_warnings_as_errors:
            test_cxx.treatWarningsAsErrors()

        extra_compile_definitions = self._get_parser(
            "ADDITIONAL_COMPILE_DEFINITIONS:", parsers
        ).getValue()
        test_cxx.compile_flags += [
            ("-D%s" % mdef.strip()) for mdef in extra_compile_definitions
        ]

        # Enable RDC before checking CUDA flags. The probe compiles empty.cpp,
        # which does not define the fake_main function called by force_include.h.
        if test.path_in_suite[:2] == ("cuda", "ptx") and test_cxx.type == "nvcc":
            test_cxx.compile_flags += ["-rdc=true", "-dc"]
            test_cxx.link_flags += [
                flag
                for flag in test_cxx.compile_flags
                if flag.startswith("-gencode=") or flag.startswith("--generate-code=")
            ]

        extra_compile_options_host = self._get_parser(
            "ADDITIONAL_COMPILE_OPTIONS_HOST:", parsers
        ).getValue()
        if test_cxx.type == "nvcc":
            for flag in extra_compile_options_host:
                if test_cxx.host_cxx.addCompileFlagIfSupported(flag.strip()):
                    test_cxx.warning_flags += ["-Xcompiler", flag.strip()]

            extra_compile_options_cuda = self._get_parser(
                "ADDITIONAL_COMPILE_OPTIONS_CUDA:", parsers
            ).getValue()
            for flag in extra_compile_options_cuda:
                if test_cxx.addCompileFlagIfSupported(flag.strip()):
                    test_cxx.warning_flags += [flag.strip()]
        else:
            for flag in extra_compile_options_host:
                if test_cxx.addCompileFlagIfSupported(flag.strip()):
                    test_cxx.warning_flags += [flag.strip()]

        if test_cxx.source_lang == "cu" and test_cxx.type in ("nvcc", "clang"):
            forward_to_ptxas = "-Xptxas" if test_cxx.type == "nvcc" else "-Xcuda-ptxas"
            for flag in self._get_parser(
                "ADDITIONAL_COMPILE_OPTIONS_PTXAS:", parsers
            ).getValue():
                test_cxx.compile_flags += [forward_to_ptxas, flag.strip()]

        extra_modules_defines = self._get_parser("MODULES_DEFINES:", parsers).getValue()
        if "-fmodules" in test.config.available_features:
            test_cxx.compile_flags += [
                ("-D%s" % mdef.strip()) for mdef in extra_modules_defines
            ]
            test_cxx.addWarningFlagIfSupported("-Wno-macro-redefined")
            # FIXME: libc++ debug tests #define _CCCL_ASSERT to override it
            # If we see this we need to build the test against uniquely built
            # modules.
            if is_libcxx_test:
                with open(test.getSourcePath(), "rb") as f:
                    contents = f.read()
                if b"#define _CCCL_ASSERT" in contents:
                    test_cxx.useModules(False)

        # Handle constexpr steps if specified
        constexpr_steps = self._get_parser("CONSTEXPR_STEPS:", parsers).getValue()
        if constexpr_steps is not None:
            constexpr_steps = constexpr_steps[0]
            cxx = test_cxx.host_cxx if test_cxx.type == "nvcc" else test_cxx
            if cxx.type == "msvc":
                constexpr_steps_opt = f"/constexpr:steps{constexpr_steps}"
            elif cxx.type == "clang":
                constexpr_steps_opt = f"-fconstexpr-steps={constexpr_steps}"
            elif cxx.type == "gcc" and cxx.version[0] >= 9:
                constexpr_steps_opt = f"-fconstexpr-ops-limit={constexpr_steps}"
            elif cxx.type == "nvhpc":
                constexpr_steps_opt = f"-Wc,--max_cost_constexpr_call={constexpr_steps}"
            else:
                constexpr_steps_opt = None

            if constexpr_steps_opt is not None:
                if test_cxx.type == "nvcc":
                    # nvcc splits the value at commas unless it is quoted.
                    if "," in constexpr_steps_opt:
                        constexpr_steps_opt = f'"{constexpr_steps_opt}"'
                    test_cxx.compile_flags += ["-Xcompiler", constexpr_steps_opt]
                else:
                    test_cxx.compile_flags += [constexpr_steps_opt]

        # Dispatch the test based on its suffix.
        if is_sh_test:
            if not isinstance(self.executor, LocalExecutor):
                # We can't run ShTest tests with a executor yet.
                # For now, bail on trying to run them
                return lit.Test.UNSUPPORTED, "ShTest format not yet supported"
            test.config.environment = dict(self.exec_env)
            return lit.TestRunner._runShTest(
                test, lit_config, self.execute_external, script, tmpBase
            )
        elif is_fail_test:
            return self._evaluate_fail_test(test, test_cxx, parsers)
        elif is_pass_test:
            return self._evaluate_pass_test(
                test,
                tmpBase,
                lit_config,
                test_cxx,
                parsers,
                compile_only=is_compile_only_test,
            )
        elif is_runfail_test:
            return self._evaluate_pass_test(
                test, tmpBase, lit_config, test_cxx, parsers, run_should_pass=False
            )
        elif is_verify_test:
            return self._evaluate_verify_test(test, test_cxx, parsers)
        else:
            # No other test type is supported
            assert False

    def _clean(self, exec_path):  # pylint: disable=no-self-use
        libcudacxx.util.cleanFile(exec_path)

    def _evaluate_pass_test(
        self,
        test,
        tmpBase,
        lit_config,
        test_cxx,
        parsers,
        run_should_pass=True,
        compile_only=False,
    ):
        execDir = os.path.dirname(test.getExecPath())
        source_path = test.getSourcePath()
        exec_path = tmpBase + ".exe"
        object_path = tmpBase + ".o"
        # Create the output directory if it does not already exist.
        libcudacxx.util.mkdir_p(os.path.dirname(tmpBase))
        use_precompiled = self.test_executable_mode == "replay"
        keep_artifact = self.test_executable_mode in ("build", "replay")
        try:
            compile_cmd = None
            if use_precompiled:
                if not os.path.exists(exec_path):
                    report = "Missing precompiled executable: %s" % exec_path
                    return lit.Test.Result(lit.Test.FAIL, report)
            elif compile_only:
                cmd, out, err, rc = test_cxx.compile(
                    source_path, out=object_path, cwd=execDir
                )
                report = libcudacxx.util.makeReport(cmd, out, err, rc)
                if rc != 0:
                    report += "Compilation failed unexpectedly!"
                    return lit.Test.Result(lit.Test.FAIL, report)
                return lit.Test.Result(lit.Test.PASS, report)
            else:
                # Compile the test
                cmd, out, err, rc = test_cxx.compileLinkTwoSteps(
                    source_path, out=exec_path, object_file=object_path, cwd=execDir
                )
                compile_cmd = cmd
                if rc != 0:
                    report = libcudacxx.util.makeReport(cmd, out, err, rc)
                    report += "Compilation failed unexpectedly!"
                    return lit.Test.Result(lit.Test.FAIL, report)
            # Run the test
            local_cwd = os.path.dirname(source_path)
            env = None
            if self.exec_env:
                env = self.exec_env
            # TODO: Only list actually needed files in file_deps.
            # Right now we just mark all of the .dat files in the same
            # directory as dependencies, but it's likely less than that. We
            # should add a `// FILE-DEP: foo.dat` to each test to track this.
            data_files = [
                os.path.join(local_cwd, f)
                for f in os.listdir(local_cwd)
                if f.endswith(".dat")
            ]
            is_flaky = self._get_parser("FLAKY_TEST.", parsers).getValue()
            max_retry = 3 if is_flaky else 1
            for retry_count in range(max_retry):
                cmd, out, err, rc = self.executor.run(
                    exec_path, [exec_path], local_cwd, data_files, env
                )
                if compile_cmd is None:
                    report = "Using precompiled executable: '%s'\n" % exec_path
                else:
                    report = "Compiled With: '%s'\n" % " ".join(compile_cmd)
                report += libcudacxx.util.makeReport(cmd, out, err, rc)
                result_expected = (rc == 0) == run_should_pass
                if result_expected:
                    res = lit.Test.PASS if retry_count == 0 else lit.Test.FLAKYPASS
                    return lit.Test.Result(res, report)
                # Rarely devices are unavailable, so just restart the test to avoid false negatives.
                elif (
                    rc != 0 and "cudaErrorDevicesUnavailable" in out and max_retry <= 5
                ):
                    max_retry += 1
                elif retry_count + 1 == max_retry:
                    if run_should_pass:
                        report += "Compiled test failed unexpectedly!"
                    else:
                        report += "Compiled test succeeded unexpectedly!"
                    return lit.Test.Result(lit.Test.FAIL, report)

            assert False  # Unreachable
        finally:
            # Note that cleanup of exec_file happens in `_clean()`. If you
            # override this, cleanup is your responsibility.
            libcudacxx.util.cleanFile(object_path)
            if not keep_artifact:
                self._clean(exec_path)

    def _evaluate_fail_test(self, test, test_cxx, parsers):
        source_path = test.getSourcePath()
        # FIXME: lift this detection into LLVM/LIT.
        with open(source_path, "rb") as f:
            contents = f.read()
        verify_tags = [
            b"expected-note",
            b"expected-remark",
            b"expected-warning",
            b"expected-error",
            b"expected-no-diagnostics",
        ]
        use_verify = self.use_verify_for_fail and any(
            [tag in contents for tag in verify_tags]
        )
        # FIXME(EricWF): GCC 5 does not evaluate static assertions that
        # are dependant on a template parameter when '-fsyntax-only' is passed.
        # This is fixed in GCC 6. However for now we only pass "-fsyntax-only"
        # when using Clang.
        if test_cxx.type != "gcc" and test_cxx.type != "nvcc":
            test_cxx.flags += ["-fsyntax-only"]
        if use_verify:
            test_cxx.useVerify()
            test_cxx.useWarnings()
            if "-Wuser-defined-warnings" in test_cxx.warning_flags:
                test_cxx.warning_flags += ["-Wno-error=user-defined-warnings"]
        else:
            # We still need to enable certain warnings on .fail.cpp test when
            # -verify isn't enabled. Such as -Werror=unused-result. However,
            # we don't want it enabled too liberally, which might incorrectly
            # allow unrelated failure tests to 'pass'.
            #
            # Therefore, we check if the test was expected to fail because of
            # nodiscard before enabling it
            test_str_list = [b"ignoring return value", b"nodiscard", b"NODISCARD"]
            if any(test_str in contents for test_str in test_str_list):
                if test_cxx.type != "nvc++":
                    test_cxx.flags += [
                        "-Xcompiler",
                        "-Werror",
                        "-Xcompiler",
                        "-Wunused",
                    ]
                else:
                    test_cxx.flags += ["-Xcompiler", "-Werror=unused-result"]
        cmd, out, err, rc = test_cxx.compile(source_path, out=os.devnull)

        def check_rc(rc):
            return rc == 0 if use_verify else rc != 0

        report = libcudacxx.util.makeReport(cmd, out, err, rc)
        if check_rc(rc):
            return lit.Test.Result(lit.Test.PASS, report)
        else:
            report += (
                "Expected compilation to fail!\n"
                if not use_verify
                else "Expected compilation using verify to pass!\n"
            )
            return lit.Test.Result(lit.Test.FAIL, report)

    def _evaluate_verify_test(self, test, test_cxx, parsers):
        test_cxx.useVerify()
        test_cxx.useWarnings()
        test_cxx.treatWarningsAsErrors(False)

        # todo: add support for other compilers
        if test_cxx.type == "clang":
            test_cxx.verify_flags += ["-fsyntax-only", "-ferror-limit=0"]

        source_path = test.getSourcePath()
        source_name = os.path.basename(source_path)

        expected_lines = set()
        with open(source_path, "r") as f:
            lines = f.readlines()

        has_expected_errors = False
        # Parses expected-{error,warning,note}[-re][@location] directives
        pattern = re.compile(
            r"expected-(error|warning|note)(?:-re)?(?:@(\*:\*|[+-]?\d+))?"
        )
        for line_num, line in enumerate(lines, start=1):
            for match in pattern.finditer(line):
                directive_type = match.group(1)
                offset_str = match.group(2)

                if directive_type == "error":
                    has_expected_errors = True

                if offset_str == "*:*":
                    continue  # wildcard: any file/line, skip line matching

                if offset_str is None:
                    # error is on the current line (e.g., // expected-error)
                    expected_lines.add(line_num)
                elif offset_str.startswith(("+", "-")):
                    # error is on a nearby line (e.g., // expected-error@-1 or // expected-error@+2)
                    expected_lines.add(line_num + int(offset_str))
                else:
                    # error is on a hardcoded line index (e.g., // expected-error@7)
                    expected_lines.add(int(offset_str))

        cmd, out, err, rc = test_cxx.compile(source_path, out=os.devnull)

        report = libcudacxx.util.makeReport(cmd, out, err, rc)

        if has_expected_errors and rc == 0:
            report += "Expected compilation to fail but it succeeded!\n"
            return lit.Test.Result(lit.Test.FAIL, report)

        if not has_expected_errors and rc != 0:
            report += "Expected compilation to succeed but it failed!\n"
            return lit.Test.Result(lit.Test.FAIL, report)

        name = re.escape(source_name)

        # GCC/Clang: file.cpp:LINE:COL: error: ...
        gcc_clang_pattern = re.compile(
            name + r":(\d+):\d+:\s*(?:fatal\s+)?(?:error|warning|note)\b",
            re.IGNORECASE,
        )
        # MSVC: file.cpp(LINE): error C1234: ...
        # MSVC: file.cpp(LINE,COL): error C1234: ...
        msvc_pattern = re.compile(
            name + r"\((\d+)(?:,\d+)?\)\s*:\s*(?:fatal\s+)?(?:error|warning|note)\b",
            re.IGNORECASE,
        )
        output = out + err
        actual_lines = {
            int(m.group(1))
            for p in [gcc_clang_pattern, msvc_pattern]
            for m in p.finditer(output)
        }

        if missing_lines := expected_lines - actual_lines:
            report += f"Expected diagnostic on lines {sorted(list(missing_lines))} but none were emitted!\n"
            return lit.Test.Result(lit.Test.FAIL, report)

        return lit.Test.Result(lit.Test.PASS, report)
