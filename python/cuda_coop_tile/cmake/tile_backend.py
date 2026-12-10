# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Keep the source-distribution provenance check enabled for PEP 517 builds."""

import os
from email.parser import BytesHeaderParser
from pathlib import Path

from scikit_build_core import build as _backend


def __getattr__(name):
    return getattr(_backend, name)


def dynamic_metadata(settings, project):
    pkg_info = Path("PKG-INFO")
    if pkg_info.is_file():
        with pkg_info.open("rb") as metadata:
            version = BytesHeaderParser().parse(metadata).get("Version")
        if not version:
            raise ValueError(
                "Tile source distribution requires a PKG-INFO version"
            )
        return {"version": version}

    from scikit_build_core.metadata.setuptools_scm import Provider

    return Provider.dynamic_metadata(settings, project)


def _sdist_settings(config_settings):
    # scikit-build-core uses PKG-INFO to disable checkout-relative inputs.
    if Path("_tile").exists() and not Path("PKG-INFO").is_file():
        raise ValueError("Repacking vendored Tile sources requires PKG-INFO")
    settings = dict(config_settings or {})
    values = [
        os.environ.get("SKBUILD_SDIST_CMAKE"),
        settings.get("sdist.cmake"),
        settings.get("skbuild.sdist.cmake"),
    ]
    for value in values:
        if value is not None and str(value).lower() not in {
            "1",
            "true",
            "on",
            "yes",
        }:
            raise ValueError("Tile source validation requires sdist.cmake=true")
    settings["skbuild.sdist.cmake"] = "true"
    return settings


def get_requires_for_build_sdist(config_settings=None):
    return _backend.get_requires_for_build_sdist(
        _sdist_settings(config_settings)
    )


def build_sdist(sdist_directory, config_settings=None):
    return _backend.build_sdist(
        sdist_directory, _sdist_settings(config_settings)
    )
