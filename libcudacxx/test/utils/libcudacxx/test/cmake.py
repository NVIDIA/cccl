# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import ctypes
import json
import os
import shlex
from pathlib import Path


def load_target(build_dir, configuration, name, compiler):
    reply = Path(build_dir) / ".cmake/api/v1/reply"

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    index = read(max(reply.glob("index-*.json")))
    model = read(reply / index["reply"]["codemodel-v2"]["jsonFile"])
    cfg = next(c for c in model["configurations"] if c["name"] == configuration)
    target = next(t for t in cfg["targets"] if t["name"] == name)
    target = read(reply / target["jsonFile"])
    # CMake links with the host compiler. lit links with nvcc.
    if compiler == "nvcc":
        for item in target["link"]["commandFragments"]:
            if item["fragment"].startswith("-stdlib="):
                item["fragment"] = "-Xcompiler=" + item["fragment"]
    return target


def split_fragment(fragment):
    if os.name != "nt":
        return shlex.split(fragment)

    # CommandLineToArgvW treats argv[0] specially. Supply a program name.
    split = ctypes.windll.shell32.CommandLineToArgvW
    split.argtypes = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int))
    split.restype = ctypes.POINTER(ctypes.c_wchar_p)
    argc = ctypes.c_int()
    argv = split("cmake " + fragment, ctypes.byref(argc))
    if not argv:
        raise ctypes.WinError()
    try:
        return argv[1 : argc.value]
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(argv, ctypes.c_void_p))


def fragment_args(fragments):
    return [arg for item in fragments for arg in split_fragment(item["fragment"])]


def link_flags(link, build_dir):
    flags = []
    for item in link.get("commandFragments", []):
        args = split_fragment(item["fragment"])
        if item["role"] == "libraries":
            # lit can link from a different directory than the generated build rule.
            for i, arg in enumerate(args):
                if not arg.startswith(("-", "/")) and not os.path.isabs(arg):
                    path = os.path.join(build_dir, arg)
                    if os.path.isfile(path):
                        args[i] = path
        flags.extend(args)
    return flags


def compile_flags(group):
    flags = ["-D" + item["define"] for item in group.get("defines", [])]
    for item in group.get("includes", []):
        if item.get("isSystem"):
            flags.extend(["-isystem", item["path"]])
        else:
            flags.append("-I" + item["path"])
    flags.extend(fragment_args(group.get("compileCommandFragments", [])))
    return flags


def without_cuda_architectures(flags, compiler):
    if compiler == "clang":
        arch_options = {
            "--cuda-gpu-arch",
            "--no-cuda-gpu-arch",
            "--offload-arch",
            "--no-offload-arch",
            "--cuda-include-ptx",
            "--no-cuda-include-ptx",
        }
    else:
        arch_options = {
            "-arch",
            "--gpu-architecture",
            "-code",
            "--gpu-code",
            "-gencode",
            "--generate-code",
        }
    result = []
    args = iter(flags)
    for arg in args:
        option, equals, _ = arg.partition("=")
        if option not in arch_options:
            result.append(arg)
        elif not equals:
            next(args)
    return result
