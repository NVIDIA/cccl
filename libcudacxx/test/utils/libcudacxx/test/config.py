# ===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ===----------------------------------------------------------------------===##

import ctypes
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys

import libcudacxx.util
from libcudacxx.compiler import CXXCompiler
from libcudacxx.test import cmake

# The wildcard import is to support `eval(exec_str)` in
# `Configuration.configure_executor()` below.
from libcudacxx.test.executor import *  # noqa: F403
from libcudacxx.test.executor import LocalExecutor, NoopExecutor
from libcudacxx.test.target_info import make_target_info


def loadSiteConfig(lit_config, config, param_name, env_name):
    # We haven't loaded the site specific configuration (the user is
    # probably trying to run on a test file directly, and either the site
    # configuration hasn't been created by the build system, or we are in an
    # out-of-tree build situation).
    site_cfg = lit_config.params.get(param_name, os.environ.get(env_name))
    if not site_cfg:
        lit_config.warning(
            "No site specific configuration file found!"
            " Running the tests in the default configuration."
        )
    elif not os.path.isfile(site_cfg):
        lit_config.fatal(
            "Specified site configuration file does not exist: '%s'" % site_cfg
        )
    else:
        lit_config.note("using site specific configuration at %s" % site_cfg)
        ld_fn = lit_config.load_config

        # Null out the load_config function so that lit.site.cfg doesn't
        # recursively load a config even if it tries.
        # TODO: This is one hell of a hack. Fix it.
        def prevent_reload_fn(*args, **kwargs):
            pass

        lit_config.load_config = prevent_reload_fn
        ld_fn(config, site_cfg)
        lit_config.load_config = ld_fn


# Extract the value of a numeric macro such as __cplusplus or a feature-test
# macro.
def intMacroValue(token):
    return int(token.rstrip("LlUu"))


class Configuration(object):
    # pylint: disable=redefined-outer-name
    def __init__(self, lit_config, config):
        self.lit_config = lit_config
        self.config = config
        self.is_windows = platform.system() == "Windows"
        self.cxx = None
        self.cxx_is_clang_cl = None
        self.cxx_stdlib_under_test = None
        self.project_obj_root = None
        self.libcudacxx_src_root = None
        self.libcudacxx_obj_root = None
        self.cxx_library_root = None
        self.cxx_runtime_root = None
        self.exec_env = dict(os.environ)
        self.exec_env["CUDA_MODULE_LOADING"] = "EAGER"
        self.use_target = False
        self.use_clang_verify = False
        self.long_tests = None
        self.execute_external = False
        self.test_executable_mode = "normal"

    def get_lit_conf(self, name, default=None):
        val = self.lit_config.params.get(name, None)
        if val is None:
            val = getattr(self.config, name, None)
            if val is None:
                val = default
        return val

    def get_lit_bool(self, name, default=None, env_var=None):
        def check_value(value, var_name):
            if value is None:
                return default
            if isinstance(value, bool):
                return value
            if not isinstance(value, str):
                raise TypeError("expected bool or string")
            if value.lower() in ("1", "true"):
                return True
            if value.lower() in ("", "0", "false"):
                return False
            self.lit_config.fatal(
                "parameter '{}' should be true or false".format(var_name)
            )

        conf_val = self.get_lit_conf(name)
        if (
            env_var is not None
            and env_var in os.environ
            and os.environ[env_var] is not None
        ):
            val = os.environ[env_var]
            if conf_val is not None:
                self.lit_config.warning(
                    "Environment variable %s=%s is overriding explicit "
                    "--param=%s=%s" % (env_var, val, name, conf_val)
                )
            return check_value(val, env_var)
        return check_value(conf_val, name)

    def get_compute_capabilities(self):
        deduced_compute_archs = []
        libnames = ("libcuda.so", "libcuda.dylib", "nvcuda.dll", "cuda.dll")
        for libname in libnames:
            try:
                cuda = ctypes.CDLL(libname)
            except OSError:
                continue
            else:
                break
        else:
            raise OSError("could not load any of: " + " ".join(libnames))

        self.lit_config.note('compute_archs set to "native", computing available archs')
        CUDA_SUCCESS = 0
        nGpus = ctypes.c_int()
        cc_major = ctypes.c_int()
        cc_minor = ctypes.c_int()

        result = ctypes.c_int()
        device = ctypes.c_int()
        error_str = ctypes.c_char_p()

        result = cuda.cuInit(0)
        if result != CUDA_SUCCESS:
            cuda.cuGetErrorString(result, ctypes.byref(error_str))
            self.lit_config.note(
                "cuInit failed with error code %d: %s"
                % (result, error_str.value.decode())
            )
            return "native"

        result = cuda.cuDeviceGetCount(ctypes.byref(nGpus))
        if result != CUDA_SUCCESS:
            cuda.cuGetErrorString(result, ctypes.byref(error_str))
            self.lit_config.note(
                "cuDeviceGetCount failed with error code %d: %s"
                % (result, error_str.value.decode())
            )
            return "native"
        self.lit_config.note("Found %d device(s)." % nGpus.value)
        for i in range(nGpus.value):
            result = cuda.cuDeviceGet(ctypes.byref(device), i)
            if result != CUDA_SUCCESS:
                cuda.cuGetErrorString(result, ctypes.byref(error_str))
                self.lit_config.note(
                    "cuDeviceGet failed with error code %d: %s"
                    % (result, error_str.value.decode())
                )
                return "native"
            if (
                cuda.cuDeviceComputeCapability(
                    ctypes.byref(cc_major), ctypes.byref(cc_minor), device
                )
                == CUDA_SUCCESS
            ):
                self.lit_config.note(
                    "Deduced compute capability of device %d to: %d%d"
                    % (i + 1, cc_major.value, cc_minor.value)
                )
                deduced_compute_archs.append(cc_major.value * 10 + cc_minor.value)

        self.lit_config.note(
            "Deduced compute capabilities are: %s" % deduced_compute_archs
        )
        deduced_comput_archs_str = ",".join(
            [str(element) for element in deduced_compute_archs]
        )
        return deduced_comput_archs_str

    def _get_nvcc_archs(self):
        if self.cxx.type != "nvcc":
            self.lit_config.fatal(
                "Retrieving compute capabilities is only supported for nvcc compiler type"
            )
            return []

        cmd = (
            f"{self.cxx.path} --help | grep -oE 'compute_[0-9]+' | "
            "sed -E 's/compute_//g' | sort -ug"
        )
        result = subprocess.run(
            cmd,
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        archs = result.stdout.strip().splitlines()

        if not archs:
            self.lit_config.fatal(
                "Failed to retrieve compute capabilities or no capabilities found."
            )
            return []

        return sorted(set(int(arch) for arch in archs))

    def get_all_major_compute_capabilities(self):
        archs = self._get_nvcc_archs()
        if not archs:
            return ""

        # Build the same list used by --arch=all-major:

        # Handle special case where the first architecture is not a round decade (e.g., first arch is 75, not 70).
        oldest = archs[0]
        archs = sorted(set((arch // 10 * 10) for arch in archs))
        archs[0] = oldest
        last_arch = archs[-1]
        archs = [f"{arch}-real" for arch in archs]
        archs.append(f"{last_arch}-virtual")

        archs = ";".join(archs)

        self.lit_config.note("Deduced major compute capabilities are: %s" % archs)

        return archs

    def get_all_compute_capabilities(self):
        archs = self._get_nvcc_archs()
        if not archs:
            return ""
        last_arch = archs[-1]
        archs = [f"{arch}-real" for arch in archs]
        archs.append(f"{last_arch}-virtual")

        archs = ";".join(archs)

        self.lit_config.note("Deduced compute capabilities are: %s" % archs)

        return archs

    def get_modules_enabled(self):
        return self.get_lit_bool(
            "enable_modules", default=False, env_var="LIBCUDACXX_ENABLE_MODULES"
        )

    def make_static_lib_name(self, name):
        """Return the full filename for the specified library name"""
        if self.is_windows:
            # Only allow libc++ to use this function for now.
            assert name == "c++"
            return "lib" + name + ".lib"
        else:
            return "lib" + name + ".a"

    def configure(self):
        self.configure_executor()
        self.configure_test_executable_mode()
        self.configure_target_info()
        self.configure_cxx()
        self.configure_triple()
        self.configure_deployment()
        self.configure_src_root()
        self.configure_obj_root()
        self.configure_cxx_stdlib_under_test()
        self.configure_cxx_library_root()
        self.configure_use_clang_verify()
        self.configure_use_thread_safety()
        target = cmake.load_target(
            self.config.project_obj_root,
            self.config.build_mode,
            self.config.cmake_target,
            self.cxx.type,
        )
        self.cxx.cmake_compile_flags = cmake.compile_flags(target["compileGroups"][0])
        self.cxx.cmake_link_flags = cmake.link_flags(
            target["link"], self.config.project_obj_root
        )
        self.configure_cuda_architectures()
        self.configure_no_execute()
        self.configure_execute_external()
        self.configure_compile_flags()
        self.configure_link_flags()
        self.configure_env()
        self.configure_color_diagnostics()
        if self.cxx.type != "nvrtcc":
            self.configure_debug_mode()
            self.configure_warnings()
            self.configure_modules()
            self.configure_coroutines()
            self.configure_substitutions()
            self.configure_features()
        self.configure_ccache()

    def print_config_info(self):
        # Print the final compile and link flags.
        self.lit_config.note(
            "Using compiler: %s %s" % (self.cxx.path, self.cxx.first_arg)
        )
        self.lit_config.note("Using flags: %s" % self.cxx.flags)
        if self.cxx.use_modules:
            self.lit_config.note("Using modules flags: %s" % self.cxx.modules_flags)
        self.lit_config.note(
            "Using compile flags: %s"
            % (self.cxx.cmake_compile_flags + self.cxx.compile_flags)
        )
        if len(self.cxx.warning_flags):
            self.lit_config.note("Using warnings: %s" % self.cxx.warning_flags)
        self.lit_config.note(
            "Using link flags: %s" % (self.cxx.cmake_link_flags + self.cxx.link_flags)
        )
        # Print as list to prevent "set([...])" from being printed.
        self.lit_config.note(
            "Using available_features: %s" % list(self.config.available_features)
        )
        show_env_vars = {}
        for k, v in self.exec_env.items():
            if k not in os.environ or os.environ[k] != v:
                show_env_vars[k] = v
        self.lit_config.note("Adding environment variables: %r" % show_env_vars)
        sys.stderr.flush()  # Force flushing to avoid broken output on Windows

    def get_test_format(self):
        from libcudacxx.test.format import LibcxxTestFormat

        return LibcxxTestFormat(
            self.cxx,
            self.use_clang_verify,
            self.execute_external,
            self.executor,
            exec_env=self.exec_env,
            test_executable_mode=self.test_executable_mode,
        )

    def configure_test_executable_mode(self):
        mode = self.get_lit_conf("test_executable_mode", "normal")
        if mode not in ("normal", "build", "replay"):
            self.lit_config.fatal(
                "parameter 'test_executable_mode' should be normal, build, or replay"
            )
        self.test_executable_mode = mode
        if mode != "normal":
            self.lit_config.note("Using test executable mode: %s" % mode)

    def configure_executor(self):
        exec_str = self.get_lit_conf("executor", "None")
        exec_timeout = self.get_lit_conf("maxIndividualTestTime", "None")
        te = eval(exec_str)
        if te:
            self.lit_config.note("Using executor: %r" % exec_str)
            if self.lit_config.useValgrind:
                # We have no way of knowing where in the chain the
                # ValgrindExecutor is supposed to go. It is likely
                # that the user wants it at the end, but we have no
                # way of getting at that easily.
                self.lit_config.fatal(
                    "Cannot infer how to create a Valgrind  executor."
                )
        else:
            te = LocalExecutor()
            te.timeout = 0
            if exec_timeout:
                te.timeout = exec_timeout
            if self.lit_config.useValgrind:
                # te = ValgrindExecutor(self.lit_config.valgrindArgs, te)
                self.lit_config.fatal("ValgrindExecutor never existed in CCCL.")
        self.executor = te

    def configure_target_info(self):
        self.target_info = make_target_info(self)

    def configure_cxx(self):
        # Gather various compiler parameters.
        cxx = self.get_lit_conf("cxx_under_test")
        cxx_first_arg = self.get_lit_conf("cxx_first_arg")
        nvrtc = self.get_lit_bool("is_nvrtc", False)

        self.cxx_is_clang_cl = (
            cxx is not None and os.path.basename(cxx) == "clang-cl.exe"
        )

        # Build CXXCompiler manually for NVRTCC
        if nvrtc is True:
            cxx_type = "nvrtcc"
            self.cxx = CXXCompiler(
                path=cxx,
                first_arg=cxx_first_arg,
                cxx_type=cxx_type,
                cxx_version=("1", "1", "1"),
            )

            self.cxx.default_dialect = "c++11"
            self.cxx.source_lang = "cu"
            maj_v, min_v, patch_v = self.cxx.version
            self.config.available_features.add("nvrtc")
            self.config.available_features.add("%s-%s" % (self.cxx.type, maj_v))
            self.config.available_features.add(
                "%s-%s.%s" % (self.cxx.type, maj_v, min_v)
            )
            self.config.available_features.add(
                "%s-%s.%s.%s" % (self.cxx.type, maj_v, min_v, patch_v)
            )
            self.lit_config.note("detected cxx.type as: {}".format(self.cxx.type))
            self.lit_config.note("detected cxx.version as: {}".format(self.cxx.version))
            self.lit_config.note(
                "detected cxx.default_dialect as: {}".format(self.cxx.default_dialect)
            )
            self.cxx.compile_env = dict(os.environ)
        # If compiler is *not* NVRTCC
        else:
            # If no specific cxx_under_test was given, attempt to infer it as
            # clang++.
            if cxx is None or self.cxx_is_clang_cl:
                search_paths = self.config.environment["PATH"]
                if cxx is not None and os.path.isabs(cxx):
                    search_paths = os.path.dirname(cxx)
                clangxx = libcudacxx.util.which("clang++", search_paths)
                if clangxx:
                    cxx = clangxx
                    self.lit_config.note("inferred cxx_under_test as: %r" % cxx)
                elif self.cxx_is_clang_cl:
                    self.lit_config.fatal(
                        "Failed to find clang++ substitution for clang-cl"
                    )
            if not cxx:
                self.lit_config.fatal(
                    "must specify user parameter cxx_under_test "
                    "(e.g., --param=cxx_under_test=clang++)"
                )
            if self.cxx_is_clang_cl:
                self.cxx = self._configure_clang_cl(cxx)
            else:
                self.cxx = CXXCompiler(
                    cxx,
                    cxx_first_arg,
                    cuda_path=self.get_lit_conf("cuda_path"),
                )
            cxx_type = self.cxx.type
            if cxx_type is not None:
                assert self.cxx.version is not None
                maj_v, min_v, patch_v = self.cxx.version
                self.config.available_features.add(cxx_type)
                self.config.available_features.add("%s-%s" % (cxx_type, maj_v))
                self.config.available_features.add(
                    "%s-%s.%s" % (cxx_type, maj_v, min_v)
                )
                self.config.available_features.add(
                    "%s-%s.%s.%s" % (cxx_type, maj_v, min_v, patch_v)
                )
            self.lit_config.note("detected cxx.type as: {}".format(self.cxx.type))
            self.lit_config.note("detected cxx.version as: {}".format(self.cxx.version))
            self.lit_config.note(
                "detected cxx.default_dialect as: {}".format(self.cxx.default_dialect)
            )
            self.cxx.compile_env = dict(os.environ)
            # 'CCACHE_CPP2' prevents ccache from stripping comments while
            # preprocessing. This is required to prevent stripping of '-verify'
            # comments.
            self.cxx.compile_env["CCACHE_CPP2"] = "1"

            if self.cxx.type == "nvcc":
                nvcc_host_compiler = self.get_lit_conf("nvcc_host_compiler")
                if len(nvcc_host_compiler.strip()) == 0:
                    if platform.system() == "Darwin":
                        nvcc_host_compiler = "clang"
                    elif platform.system() == "Windows":
                        nvcc_host_compiler = "cl.exe"
                    else:
                        nvcc_host_compiler = "gcc"

                self.cxx.host_cxx = CXXCompiler(nvcc_host_compiler, None)
                self.host_cxx_type = self.cxx.host_cxx.type
                if self.host_cxx_type is not None:
                    assert self.cxx.host_cxx.version is not None
                    maj_v, min_v, _ = self.cxx.host_cxx.version
                    self.config.available_features.add(self.host_cxx_type)
                    self.config.available_features.add(
                        "%s-%s" % (self.host_cxx_type, maj_v)
                    )
                    self.config.available_features.add(
                        "%s-%s.%s" % (self.host_cxx_type, maj_v, min_v)
                    )
                self.lit_config.note(
                    "detected host_cxx.type as: {}".format(self.cxx.host_cxx.type)
                )
                self.lit_config.note(
                    "detected host_cxx.version as: {}".format(self.cxx.host_cxx.version)
                )
                self.lit_config.note(
                    "detected host_cxx.default_dialect as: {}".format(
                        self.cxx.host_cxx.default_dialect
                    )
                )

    def _configure_clang_cl(self, clang_path):
        def _split_env_var(var):
            return [p.strip() for p in os.environ.get(var, "").split(";") if p.strip()]

        def _prefixed_env_list(var, prefix):
            from itertools import chain

            return list(
                chain.from_iterable((prefix, path) for path in _split_env_var(var))
            )

        assert self.cxx_is_clang_cl
        flags = []
        compile_flags = _prefixed_env_list("INCLUDE", "-isystem")
        link_flags = _prefixed_env_list("LIB", "-L")
        for path in _split_env_var("LIB"):
            self.add_path(self.exec_env, path)
        return CXXCompiler(
            clang_path, flags=flags, compile_flags=compile_flags, link_flags=link_flags
        )

    def _dump_macros_verbose(self, *args, **kwargs):
        if self.cxx.type == "nvrtcc":
            return None
        macros_or_error = self.cxx.dumpMacros(*args, **kwargs)
        if isinstance(macros_or_error, tuple):
            cmd, out, err, rc = macros_or_error
            report = libcudacxx.util.makeReport(cmd, out, err, rc)
            report += "Compiler failed unexpectedly when dumping macros!"
            self.lit_config.fatal(report)
            return None
        assert isinstance(macros_or_error, dict)
        return macros_or_error

    def configure_src_root(self):
        self.libcudacxx_src_root = self.get_lit_conf(
            "libcudacxx_src_root", os.path.dirname(self.config.test_source_root)
        )

    def configure_obj_root(self):
        self.project_obj_root = self.get_lit_conf("project_obj_root")
        self.libcudacxx_obj_root = self.get_lit_conf("libcudacxx_obj_root")
        if not self.libcudacxx_obj_root and self.project_obj_root is not None:
            possible_roots = [
                os.path.join(self.project_obj_root, "libcudacxx"),
                os.path.join(self.project_obj_root, "projects", "libcudacxx"),
                os.path.join(self.project_obj_root, "runtimes", "libcudacxx"),
            ]
            for possible_root in possible_roots:
                if os.path.isdir(possible_root):
                    self.libcudacxx_obj_root = possible_root
                    break
            else:
                self.libcudacxx_obj_root = self.project_obj_root

    def configure_cxx_library_root(self):
        self.cxx_library_root = self.get_lit_conf(
            "cxx_library_root", self.libcudacxx_obj_root
        )
        self.cxx_runtime_root = self.get_lit_conf(
            "cxx_runtime_root", self.cxx_library_root
        )

    def configure_cxx_stdlib_under_test(self):
        self.cxx_stdlib_under_test = self.get_lit_conf(
            "cxx_stdlib_under_test", "libc++"
        )
        if self.cxx_stdlib_under_test not in [
            "libc++",
            "libstdc++",
            "msvc",
            "cxx_default",
        ]:
            self.lit_config.fatal(
                'unsupported value for "cxx_stdlib_under_test": %s'
                % self.cxx_stdlib_under_test
            )
        self.config.available_features.add(self.cxx_stdlib_under_test)

    def configure_use_clang_verify(self):
        if self.cxx.type == "nvrtcc":
            return
        """If set, run clang with -verify on failing tests."""
        self.use_clang_verify = self.get_lit_bool("use_clang_verify")
        if self.use_clang_verify is None:
            # NOTE: We do not test for the -verify flag directly because
            #   -verify will always exit with non-zero on an empty file.
            self.use_clang_verify = self.cxx.isVerifySupported()
            self.lit_config.note(
                "inferred use_clang_verify as: %r" % self.use_clang_verify
            )
        if self.use_clang_verify:
            self.config.available_features.add("verify-support")

    def configure_use_thread_safety(self):
        """If set, run clang with -verify on failing tests."""
        has_thread_safety = self.cxx.hasCompileFlag("-Werror=thread-safety")
        if has_thread_safety:
            self.cxx.compile_flags += ["-Werror=thread-safety"]
            self.config.available_features.add("thread-safety")
            self.lit_config.note("enabling thread-safety annotations")

    def configure_execute_external(self):
        # Choose between lit's internal shell pipeline runner and a real shell.
        # If LIT_USE_INTERNAL_SHELL is in the environment, we use that as the
        # default value. Otherwise we ask the target_info.
        use_lit_shell_default = os.environ.get("LIT_USE_INTERNAL_SHELL")
        if use_lit_shell_default is not None:
            use_lit_shell_default = use_lit_shell_default != "0"
        else:
            use_lit_shell_default = self.target_info.use_lit_shell_default()
        # Check for the command line parameter using the default value if it is
        # not present.
        use_lit_shell = self.get_lit_bool("use_lit_shell", use_lit_shell_default)
        self.execute_external = not use_lit_shell

    def configure_no_execute(self):
        # Build mode must compile runtime-only tests for the replay job.
        if (
            isinstance(self.executor, NoopExecutor)
            and self.test_executable_mode != "build"
        ):
            self.config.available_features.add("no_execute")

    def configure_ccache(self):
        use_ccache_default = os.environ.get("CMAKE_CUDA_COMPILER_LAUNCHER") is not None
        use_ccache = self.get_lit_bool("use_ccache", use_ccache_default)
        if use_ccache and not self.cxx.type == "nvrtcc":
            self.cxx.use_ccache = True
            self.lit_config.note("enabling ccache")

    def add_deployment_feature(self, feature):
        (arch, name, version) = self.config.deployment
        self.config.available_features.add("%s=%s-%s" % (feature, arch, name))
        self.config.available_features.add("%s=%s" % (feature, name))
        self.config.available_features.add("%s=%s%s" % (feature, name, version))

    def configure_features(self):
        additional_features = self.get_lit_conf("additional_features")
        if additional_features:
            for f in additional_features.split(","):
                self.config.available_features.add(f.strip())
        self.target_info.add_locale_features(self.config.available_features)

        target_platform = self.target_info.platform()

        # Configure the availability feature. Availability is only enabled
        # with libc++, because other standard libraries do not provide
        # availability markup.
        if self.use_deployment and self.cxx_stdlib_under_test == "libc++":
            self.config.available_features.add("availability")
            self.add_deployment_feature("availability")

        # Insert the platform name into the available features as a lower case.
        self.config.available_features.add(target_platform)

        # Simulator testing can take a really long time for some of these tests
        # so add a feature check so we can REQUIRES: long_tests in them
        self.long_tests = self.get_lit_bool("long_tests")
        if self.long_tests is None:
            # Default to running long tests.
            self.long_tests = True
            self.lit_config.note("inferred long_tests as: %r" % self.long_tests)

        if self.long_tests:
            self.config.available_features.add("long_tests")

        self.config.available_features.add("c++filesystem-disabled")
        self.config.available_features.add("dylib-has-no-filesystem")

        # Run a compile test for the -fsized-deallocation flag. This is needed
        # in test/std/language.support/support.dynamic/new.delete
        if self.cxx.hasCompileFlag("-fsized-deallocation"):
            self.config.available_features.add("-fsized-deallocation")

        if self.cxx.hasCompileFlag("-faligned-allocation"):
            self.config.available_features.add("-faligned-allocation")
        else:
            # FIXME remove this once more than just clang-4.0 support
            # C++17 aligned allocation.
            self.config.available_features.add("no-aligned-allocation")

        if self.cxx.hasCompileFlag("-fdelayed-template-parsing"):
            self.config.available_features.add("fdelayed-template-parsing")

        if "--enable-tile" in self.cxx.cmake_compile_flags:
            self.config.available_features.add("enable-tile")

        if "-DCCCL_FORCE_TILE_TESTS" in self.cxx.cmake_compile_flags:
            self.config.available_features.add("force-tile")

        if "msvc" not in self.config.available_features:
            macros = self._dump_macros_verbose()
            if "__cpp_if_constexpr" not in macros:
                self.config.available_features.add("libcpp-no-if-constexpr")

            if "__cpp_structured_bindings" not in macros:
                self.config.available_features.add("libcpp-no-structured-bindings")

            if (
                "__cpp_deduction_guides" not in macros
                or intMacroValue(macros["__cpp_deduction_guides"]) < 201611
            ):
                self.config.available_features.add("libcpp-no-deduction-guides")

        if self.is_windows:
            self.config.available_features.add("windows")
            if self.cxx_stdlib_under_test == "libc++":
                # LIBCXX-WINDOWS-FIXME is the feature name used to XFAIL the
                # initial Windows failures until they can be properly diagnosed
                # and fixed. This allows easier detection of new test failures
                # and regressions. Note: New failures should not be suppressed
                # using this feature. (Also see llvm.org/PR32730)
                self.config.available_features.add("LIBCUDACXX-WINDOWS-FIXME")

        if "msvc" not in self.config.available_features:
            # Attempt to detect the glibc version by querying for __GLIBC__
            # in 'features.h'.
            macros = self.cxx.dumpMacros(flags=["-include", "features.h"])
            if isinstance(macros, dict) and "__GLIBC__" in macros:
                maj_v, min_v = (macros["__GLIBC__"], macros["__GLIBC_MINOR__"])
                self.config.available_features.add("glibc")
                self.config.available_features.add("glibc-%s" % maj_v)
                self.config.available_features.add("glibc-%s.%s" % (maj_v, min_v))

        libcudacxx_gdb = self.get_lit_conf("libcudacxx_gdb")
        if libcudacxx_gdb and "NOTFOUND" not in libcudacxx_gdb:
            self.config.available_features.add("libcudacxx_gdb")
            self.cxx.libcudacxx_gdb = libcudacxx_gdb

    def configure_compile_flags(self):
        self.configure_default_compile_flags()
        # Configure extra flags
        compile_flags_str = self.get_lit_conf("compile_flags", "")
        self.cxx.compile_flags += shlex.split(compile_flags_str)

        if self.cxx.type in ("nvcc", "nvrtcc") and any(
            flag in ("--use_fast_math", "-use_fast_math")
            for flag in self.cxx.cmake_compile_flags
            + self.cxx.flags
            + self.cxx.compile_flags
        ):
            self.config.available_features.add("fast-math")
            self.cxx.compile_flags += ["-DTEST_HAS_CUDA_FAST_MATH=1"]
        if self.cxx.type == "nvrtcc":
            self.config.available_features.add("nvrtc")

        # Keep assertions enabled even when the configured flags define NDEBUG.
        for flags in (self.cxx.cmake_compile_flags, self.cxx.compile_flags):
            while "-DNDEBUG" in flags:
                flags.remove("-DNDEBUG")
            while "-UNDEBUG" in flags:
                flags.remove("-UNDEBUG")
        self.cxx.compile_flags.append("-UNDEBUG")

    def configure_cuda_architectures(self):
        compute_archs = self.get_lit_conf("compute_archs")
        versions = []
        if compute_archs and self.cxx.type in ("clang", "nvcc", "nvrtcc"):
            self.lit_config.note("Compute Archs: %s" % compute_archs)
            if compute_archs == "native":
                compute_archs = self.get_compute_capabilities()
            elif compute_archs == "all":
                compute_archs = self.get_all_compute_capabilities()
            elif compute_archs == "all-major":
                compute_archs = self.get_all_major_compute_capabilities()

            # NVRTC needs concrete output architectures for nvcc shorthands such as -arch=native.
            override = "compute_archs" in self.lit_config.params or (
                self.cxx.type == "nvrtcc"
                and not any(
                    f.startswith(("-gencode", "--generate-code"))
                    for f in self.cxx.cmake_compile_flags
                )
            )
            flags = set()
            for entry in re.split(r"[\s;,]+", compute_archs):
                arch, _, mode = entry.partition("-")
                number, suffix = re.fullmatch(r"(\d+)([a-z]?)", arch).groups()
                versions.append((int(number), suffix))
                if not override:
                    continue
                if self.cxx.type == "clang":
                    flags.add("--cuda-gpu-arch=sm_" + arch)
                    if mode == "virtual":
                        flags.add("--cuda-include-ptx=sm_" + arch)
                else:
                    code = "compute" if mode == "virtual" else "sm"
                    flags.add(f"-gencode=arch=compute_{arch},code={code}_{arch}")

            if flags:
                # GPU architecture flags accumulate across the command line.
                self.cxx.cmake_compile_flags = cmake.without_cuda_architectures(
                    self.cxx.cmake_compile_flags, self.cxx.type
                )
                self.cxx.cmake_link_flags = cmake.without_cuda_architectures(
                    self.cxx.cmake_link_flags, self.cxx.type
                )
                self.cxx.flags.extend(sorted(flags))

        lowest = min(versions, default=(0, ""))
        for number, suffix in (
            (32, ""),
            (60, ""),
            (70, ""),
            (80, ""),
            (90, ""),
            (90, "a"),
        ):
            if lowest < (number, suffix):
                self.config.available_features.add(f"pre-sm-{number}{suffix}")

    def configure_default_compile_flags(self):
        nvcc_host_compiler = self.get_lit_conf("nvcc_host_compiler")

        if nvcc_host_compiler and self.cxx.type == "nvcc":
            self.cxx.compile_flags += ["-ccbin={0}".format(nvcc_host_compiler)]

        std = self.get_lit_conf("std")
        stdflag = f"-std={std}"
        if self.cxx.type == "msvc":
            stdflag = (
                "/std:c++23preview"
                if std in ("23", "c++23", "c++2b")
                else f"/std:{std}"
            )
        if "std" in self.lit_config.params:
            dialect_options = ("-std=", "--std=", "/std:")
            self.cxx.cmake_compile_flags = [
                f
                for f in self.cxx.cmake_compile_flags
                if not f.startswith(dialect_options)
            ]
            self.cxx.cmake_link_flags = [
                f
                for f in self.cxx.cmake_link_flags
                if not f.startswith(dialect_options)
            ]
            probe = [stdflag]
            if self.cxx.type == "clang":
                probe += ["-Wno-unknown-cuda-version", "--no-cuda-version-check"]
            if not self.cxx.hasCompileFlag(probe):
                raise OSError(f"Configured compiler does not support flag {stdflag}")
            self.cxx.flags.append(stdflag)
        elif self.cxx.type == "nvrtcc" and stdflag not in self.cxx.cmake_compile_flags:
            # CMake can omit the offline compiler's default dialect. NVRTC has its own default.
            self.cxx.compile_flags.append(stdflag)
        feature = (
            std.replace("gnu++", "c++")
            .replace("1z", "17")
            .replace("2a", "20")
            .replace("2b", "23")
        )
        self.config.available_features.add(feature)
        # Configure include paths
        self.configure_compile_flags_header_includes()
        self.target_info.add_cxx_compile_flags(self.cxx.compile_flags)
        # Configure feature flags.
        if (
            self.cxx.type == "nvrtcc"
            or "-DCCCL_DISABLE_EXCEPTIONS" in self.cxx.cmake_compile_flags
        ):
            self.config.available_features.add("libcpp-no-exceptions")
        if (
            self.cxx.type == "nvrtcc"
            or "-DCCCL_DISABLE_RTTI" in self.cxx.cmake_compile_flags
        ):
            self.config.available_features.add("libcpp-no-rtti")
        self.configure_compile_flags_abi_version()
        # Use verbose output for better errors
        if not self.cxx.use_ccache or self.cxx.type == "msvc":
            self.cxx.flags += ["-v"]
        # Suppress attribute related warnings when compiling with nvcc 12.0 and gcc because they lead to warnings in
        # compute_XX.cudafe1.stub.c which are promoted to errors.
        if (
            self.cxx.type == "nvcc"
            and self.cxx.version[0] == 12
            and self.cxx.version[1] == 0
            and self.cxx.host_cxx.type == "gcc"
        ):
            self.cxx.flags += ["-Xcompiler", "-Wno-attributes"]

        if self.use_target:
            if not self.cxx.addFlagIfSupported(
                ["--target=" + self.config.target_triple]
            ):
                self.lit_config.warning(
                    "use_target is true but --target is not supported by the compiler"
                )
        if self.use_deployment:
            arch, name, version = self.config.deployment
            self.cxx.flags += ["-arch", arch]
            self.cxx.flags += ["-m" + name + "-version-min=" + version]

        # Add includes for support headers used in the tests.
        support_path = os.path.join(self.libcudacxx_src_root, "test", "support")
        self.cxx.compile_flags += ["-I" + support_path]

        # FIXME(EricWF): variant_size.pass.cpp requires a slightly larger
        # template depth with older Clang versions.
        self.cxx.addFlagIfSupported("-ftemplate-depth=270")

        # If running without execution we need to mark tests that only fail at runtime as unsupported
        if self.lit_config.noExecute:
            self.config.available_features.add("no_execute")

    def configure_compile_flags_header_includes(self):
        support_path = os.path.join(self.libcudacxx_src_root, "test", "support")
        self.configure_config_site_header()
        if self.cxx_stdlib_under_test != "libstdc++" and not self.is_windows:
            self.cxx.compile_flags += [
                "-include",
                os.path.join(support_path, "nasty_macros.h"),
            ]
        if self.cxx_stdlib_under_test == "msvc":
            self.cxx.compile_flags += [
                "-include",
                os.path.join(support_path, "msvc_stdlib_force_include.h"),
            ]
            pass

        cxx_headers = self.get_lit_conf("cxx_headers")
        if cxx_headers == "" or (
            cxx_headers is None and self.cxx_stdlib_under_test != "libc++"
        ):
            self.lit_config.note("using the system cxx headers")
            return
        if cxx_headers is not None:
            if not os.path.isdir(cxx_headers):
                self.lit_config.fatal(
                    "cxx_headers='%s' is not a directory." % cxx_headers
                )
            self.cxx.compile_flags += ["-I" + cxx_headers]
        if self.libcudacxx_obj_root is not None:
            cxxabi_headers = os.path.join(
                self.libcudacxx_obj_root, "include", "c++build"
            )
            if os.path.isdir(cxxabi_headers):
                self.cxx.compile_flags += ["-I" + cxxabi_headers]

    def configure_config_site_header(self):
        # Check for a possible __config_site in the build directory. We
        # use this if it exists.
        if self.libcudacxx_obj_root is None:
            return
        config_site_header = os.path.join(self.libcudacxx_obj_root, "__config_site")
        if not os.path.isfile(config_site_header):
            return
        contained_macros = self.parse_config_site_and_add_features(config_site_header)
        self.lit_config.note(
            "Using __config_site header %s with macros: %r"
            % (config_site_header, contained_macros)
        )
        # FIXME: This must come after the call to
        # 'parse_config_site_and_add_features(...)' in order for it to work.
        self.cxx.compile_flags += ["-include", config_site_header]

    def parse_config_site_and_add_features(self, header):
        """parse_config_site_and_add_features - Deduce and add the test
        features that that are implied by the #define's in the __config_site
        header. Return a dictionary containing the macros found in the
        '__config_site' header.
        """
        # MSVC can't dump macros, so we just give up.
        if "msvc" in self.config.available_features:
            return {}
        # Parse the macro contents of __config_site by dumping the macros
        # using 'c++ -dM -E' and filtering the predefines.
        predefines = self._dump_macros_verbose()
        macros = self._dump_macros_verbose(header)
        feature_macros_keys = set(macros.keys()) - set(predefines.keys())
        feature_macros = {}
        for k in feature_macros_keys:
            feature_macros[k] = macros[k]
        # We expect the header guard to be one of the definitions
        assert "_LIBCUDACXX_CONFIG_SITE" in feature_macros
        del feature_macros["_LIBCUDACXX_CONFIG_SITE"]
        # The __config_site header should be non-empty. Otherwise it should
        # have never been emitted by CMake.
        assert len(feature_macros) > 0
        # FIXME: This is a hack that should be fixed using module maps.
        # If modules are enabled then we have to lift all of the definitions
        # in __config_site onto the command line.
        for m in feature_macros:
            define = "-D%s" % m
            if feature_macros[m]:
                define += "=%s" % (feature_macros[m])
            self.cxx.modules_flags += [define]
        if self.cxx.hasCompileFlag("-Wno-macro-redefined"):
            self.cxx.compile_flags += ["-Wno-macro-redefined"]
        # Transform each macro name into the feature name used in the tests.
        # Ex. _LIBCUDACXX_HAS_NO_THREADS -> libcpp-has-no-threads
        for m in feature_macros:
            assert m.startswith("_LIBCUDACXX_HAS_") or m.startswith("_LIBCUDACXX_ABI_")
            m = m.lower()[1:].replace("_", "-")
            self.config.available_features.add(m)
        return feature_macros

    def configure_compile_flags_abi_version(self):
        abi_unstable = self.get_lit_bool("abi_unstable")
        if abi_unstable:
            self.config.available_features.add("libcpp-abi-unstable")
            self.cxx.compile_flags += ["-D_LIBCUDACXX_ABI_UNSTABLE"]

    def configure_link_flags(self):
        nvcc_host_compiler = self.get_lit_conf("nvcc_host_compiler")
        if nvcc_host_compiler and self.cxx.type == "nvcc":
            self.cxx.link_flags += ["-ccbin={0}".format(nvcc_host_compiler)]

        # Configure library path
        self.configure_link_flags_cxx_library_path()

        # Configure libraries
        if self.cxx_stdlib_under_test == "libc++":
            if self.config.name != "libcu++":
                if (
                    "nvhpc" not in self.config.available_features
                    or not self.cxx.is_nvrtc
                ):
                    if self.cxx.type == "nvcc":
                        self.cxx.link_flags += ["-Xcompiler"]
                    self.cxx.link_flags += ["-nodefaultlibs"]

                    # FIXME: Handle MSVCRT as part of the ABI library handling.
                    if self.is_windows and "msvc" not in self.config.available_features:
                        if self.cxx.type == "nvcc":
                            self.cxx.link_flags += ["-Xcompiler"]
                        self.cxx.link_flags += ["-nostdlib"]
                if self.is_windows:
                    self.cxx.link_flags += ["-lmsvcrtd"]
                self.target_info.add_cxx_link_flags(self.cxx.link_flags)
        elif self.cxx_stdlib_under_test == "libstdc++":
            self.config.available_features.add("c++experimental")
            self.cxx.link_flags += ["-lstdc++fs", "-lm", "-pthread"]
        elif self.cxx_stdlib_under_test == "msvc":
            # FIXME: Correctly setup debug/release flags here.
            pass
        elif self.cxx_stdlib_under_test == "cxx_default":
            self.cxx.link_flags += ["-pthread"]
        else:
            self.lit_config.fatal("invalid stdlib under test")

        link_flags_str = self.get_lit_conf("link_flags", "")
        self.cxx.link_flags += shlex.split(link_flags_str)

    def configure_link_flags_cxx_library_path(self):
        if self.cxx_library_root:
            self.cxx.link_flags += ["-L" + self.cxx_library_root]
        if self.cxx_runtime_root:
            if not self.is_windows:
                if self.cxx.type == "nvcc":
                    self.cxx.link_flags += [
                        "-Xcompiler",
                        '"-Wl,-rpath,' + self.cxx_runtime_root + '"',
                    ]
                else:
                    self.cxx.link_flags += ["-Wl,-rpath," + self.cxx_runtime_root]

    def configure_color_diagnostics(self):
        use_color = self.get_lit_conf("color_diagnostics")
        if use_color is None:
            use_color = os.environ.get("LIBCXX_COLOR_DIAGNOSTICS")
        if use_color is None:
            return
        if use_color != "":
            self.lit_config.fatal(
                'Invalid value for color_diagnostics "%s".' % use_color
            )
        color_flag = "-fdiagnostics-color=always"
        # Check if the compiler supports the color diagnostics flag. Issue a
        # warning if it does not since color diagnostics have been requested.
        if not self.cxx.hasCompileFlag(color_flag):
            self.lit_config.warning(
                "color diagnostics have been requested but are not supported "
                "by the compiler"
            )
        else:
            self.cxx.flags += [color_flag]

    def configure_debug_mode(self):
        debug_level = self.get_lit_conf("debug_level", None)
        if not debug_level:
            return
        if debug_level not in ["0", "1"]:
            self.lit_config.fatal('Invalid value for debug_level "%s".' % debug_level)

    def configure_warnings(self):
        self.cxx.useWarnings(self.get_lit_bool("enable_warnings", True))
        if self.cxx.type == "clang" and self.cxx.hasWarningFlag(
            "-Wuser-defined-warnings"
        ):
            self.config.available_features.add("diagnose-if-support")
            self.cxx.warning_flags.append("-Wuser-defined-warnings")

    def configure_coroutines(self):
        if self.cxx.hasCompileFlag("-fcoroutines-ts"):
            macros = self._dump_macros_verbose(flags=["-fcoroutines-ts"])
            if "__cpp_coroutines" not in macros:
                self.lit_config.warning(
                    "-fcoroutines-ts is supported but __cpp_coroutines is not defined"
                )
            # Consider coroutines supported only when the feature test macro
            # reflects a recent value.
            if intMacroValue(macros["__cpp_coroutines"]) >= 201703:
                self.config.available_features.add("fcoroutines-ts")

    def configure_modules(self):
        modules_flags = ["-fmodules"]
        if platform.system() != "Darwin":
            modules_flags += ["-Xclang", "-fmodules-local-submodule-visibility"]
        supports_modules = self.cxx.hasCompileFlag(modules_flags)
        enable_modules = self.get_modules_enabled()
        if enable_modules and not supports_modules:
            self.lit_config.fatal(
                "-fmodules is enabled but not supported by the compiler"
            )
        if not supports_modules:
            return
        self.config.available_features.add("modules-support")
        module_cache = os.path.join(self.config.test_exec_root, "modules.cache")
        module_cache = os.path.realpath(module_cache)
        if os.path.isdir(module_cache):
            shutil.rmtree(module_cache)
        os.makedirs(module_cache)
        self.cxx.modules_flags += modules_flags + [
            "-fmodules-cache-path=" + module_cache
        ]
        if enable_modules:
            self.config.available_features.add("-fmodules")
            self.cxx.useModules()

    def configure_substitutions(self):
        sub = self.config.substitutions
        cxx_path = shlex.quote(self.cxx.path)
        # Configure compiler substitutions
        sub.append(("%cxx", cxx_path))
        sub.append(("%libcxx_src_root", self.libcudacxx_src_root))
        # Configure flags substitutions
        compile_flags_str = shlex.join(
            self.cxx.baseFlags(self.cxx.CM_Compile) + self.cxx.compile_flags
        )
        link_flags_str = shlex.join(
            self.cxx.baseFlags(self.cxx.CM_Link) + self.cxx.link_flags
        )
        all_flags = shlex.join(
            self.cxx.baseFlags(self.cxx.CM_Default)
            + self.cxx.compile_flags
            + self.cxx.link_flags
        )
        sub.append(("%flags %compile_flags", compile_flags_str))
        sub.append(("%flags %link_flags", link_flags_str))
        sub.append(
            (
                "%compile_flags",
                shlex.join(self.cxx.cmake_compile_flags + self.cxx.compile_flags),
            )
        )
        sub.append(
            ("%link_flags", shlex.join(self.cxx.cmake_link_flags + self.cxx.link_flags))
        )
        sub.append(("%all_flags", all_flags))
        sub.append(("%flags", shlex.join(self.cxx.flags)))
        if self.cxx.isVerifySupported():
            verify_str = " " + " ".join(self.cxx.verify_flags) + " "
            sub.append(("%verify", verify_str))
        # Add compile and link shortcuts
        compile_str = cxx_path + ' -o "%t.o" "%s" -c ' + compile_flags_str
        link_str = cxx_path + ' -o "%t.exe" "%t.o" ' + link_flags_str
        build_str = cxx_path + ' -o "%t.exe" "%s" ' + all_flags
        if self.cxx.use_modules:
            sub.append(("%compile_module", compile_str))
            sub.append(("%build_module", build_str))
        elif self.cxx.modules_flags is not None:
            modules_str = shlex.join(self.cxx.modules_flags)
            sub.append(("%compile_module", compile_str + " " + modules_str))
            sub.append(("%build_module", build_str + " " + modules_str))
        sub.append(("%compile", compile_str))
        sub.append(("%link", link_str))
        sub.append(("%build", build_str))
        # Configure exec prefix substitutions.
        # Configure run env substitution.
        sub.append(("%run", '"%t.exe"'))
        # Configure not program substitutions
        not_py = os.path.join(self.libcudacxx_src_root, "test", "utils", "not.py")
        not_str = "%s %s " % (shlex.quote(sys.executable), shlex.quote(not_py))
        sub.append(("not ", not_str))
        if self.get_lit_conf("libcudacxx_gdb"):
            sub.append(("%libcxx_gdb", self.get_lit_conf("libcudacxx_gdb")))

    def can_use_deployment(self):
        # Check if the host is on an Apple platform using clang.
        if not self.target_info.platform() == "darwin":
            return False
        if not self.target_info.is_host_macosx():
            return False
        if not self.cxx.type.endswith("clang"):
            return False
        return True

    def configure_triple(self):
        # Get or infer the target triple.
        target_triple = self.get_lit_conf("target_triple")
        self.use_target = self.get_lit_bool("use_target", False)
        if self.use_target and target_triple:
            self.lit_config.warning("use_target is true but no triple is specified")

        # Use deployment if possible.
        self.use_deployment = not self.use_target and self.can_use_deployment()
        if self.use_deployment:
            return

        # Save the triple (and warn on Apple platforms).
        self.config.target_triple = target_triple

    def configure_deployment(self):
        assert self.use_deployment is not None
        assert self.use_target is not None
        if not self.use_deployment:
            # Warn about ignored parameters.
            if self.get_lit_conf("arch"):
                self.lit_config.warning("ignoring arch, using target_triple")
            if self.get_lit_conf("platform"):
                self.lit_config.warning("ignoring platform, using target_triple")
            return

        assert not self.use_target
        assert self.target_info.is_host_macosx()

        # Always specify deployment explicitly on Apple platforms, since
        # otherwise a platform is picked up from the SDK.  If the SDK version
        # doesn't match the system version, tests that use the system library
        # may fail spuriously.
        arch = self.get_lit_conf("arch")
        if not arch:
            arch = (
                (self.cxx if self.cxx.type != "nvcc" else self.cxx.host_cxx)
                .getTriple()
                .split("-", 1)[0]
            )
            self.lit_config.note("inferred arch as: %r" % arch)

        inferred_platform, name, version = self.target_info.get_platform()
        if inferred_platform:
            self.lit_config.note("inferred platform as: %r" % (name + version))
        self.config.deployment = (arch, name, version)

        # Set the target triple for use by lit.
        self.config.target_triple = arch + "-apple-" + name + version
        self.lit_config.note(
            "computed target_triple as: %r" % self.config.target_triple
        )

    def configure_env(self):
        self.target_info.configure_env(self.exec_env)

    def add_path(self, dest_env, new_path):
        if "PATH" not in dest_env:
            dest_env["PATH"] = new_path
        else:
            split_char = ";" if self.is_windows else ":"
            dest_env["PATH"] = "%s%s%s" % (new_path, split_char, dest_env["PATH"])
