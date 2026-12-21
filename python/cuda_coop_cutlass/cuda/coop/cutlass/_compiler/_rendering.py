# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Deduplicate C++ requests and render their combined source."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache
from importlib import import_module
from pkgutil import iter_modules
from typing import Any

from ._types import BundleRenderer, ScratchLayoutProbe

_FEATURE_DEFINE_RE = re.compile(
    r"^#define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s|\(|$)"
)
_BUNDLE_RENDERERS: dict[str, BundleRenderer] = {}
# CCCL only forward-declares these types. Wrappers that name one need its
# complete definition before any CUB header instantiates a template with it.
_EXTENDED_FLOAT_HEADERS = (
    ("cuda_fp16.h", re.compile(r"\b__half\b")),
    ("cuda_bf16.h", re.compile(r"\b__nv_bfloat16\b")),
)
# C++ passes these types by value as two-byte aggregates, CuTe as scalars, so
# extern wrappers carry them as unsigned short bit patterns (see
# _types.BIT_CARRIED_TYPES). Each entry: (to bits, from bits).
BIT_CARRIERS = {
    "__half": ("__half_as_ushort", "__ushort_as_half"),
    "__nv_bfloat16": ("__bfloat16_as_ushort", "__ushort_as_bfloat16"),
}
_SIGNATURE_RE = re.compile(
    r"^(?P<ret>[A-Za-z_][\w: ]*?)\s+(?P<name>[A-Za-z_]\w*)"
    r"\((?P<params>.*)\) \{$"
)
_PARAMETER_RE = re.compile(r"^(?P<type>.*?)\s*\b(?P<name>[A-Za-z_]\w*)$")
_EXTENDED_FLOAT_TYPE_RE = re.compile(r"\b(__half|__nv_bfloat16)\b")


def _split_parameters(text: str) -> list[tuple[str, str]]:
    """Split a rendered parameter list into (type, name) pairs."""

    parameters: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char in "<(":
            depth += 1
        elif char in ">)":
            depth -= 1
        elif char == "," and depth == 0:
            parameters.append(text[start:index])
            start = index + 1
    if text.strip():
        parameters.append(text[start:])
    pairs = []
    for parameter in parameters:
        match = _PARAMETER_RE.match(parameter.strip())
        if match is None:
            raise ValueError(f"cannot parse wrapper parameter {parameter!r}")
        pairs.append((match["type"].strip(), match["name"]))
    return pairs


def bit_carried_wrapper(lines: list[str], symbol: str) -> list[str]:
    """Give a wrapper that passes 16-bit floats by value a bit-pattern ABI.

    The rendered function keeps its body under ``<symbol>_value``, and a new
    ``extern "C"`` function named ``symbol`` converts each ``__half`` or
    ``__nv_bfloat16`` parameter and result from and to ``unsigned short``.
    Pointers and other types pass through. Other wrappers are unchanged.
    """

    for index, line in enumerate(lines):
        match = _SIGNATURE_RE.match(line)
        if match is not None and match["name"] == symbol:
            break
    else:
        if any(
            f" {symbol}(" in line and _EXTENDED_FLOAT_TYPE_RE.search(line)
            for line in lines
        ):
            raise ValueError(f"cannot parse the signature of {symbol}")
        return lines
    ret = match["ret"]
    parameters = _split_parameters(match["params"])
    if ret not in BIT_CARRIERS and not any(
        kind in BIT_CARRIERS for kind, _ in parameters
    ):
        return lines
    value_symbol = f"{symbol}_value"
    arguments = ", ".join(
        f"{BIT_CARRIERS[kind][1]}({name})" if kind in BIT_CARRIERS else name
        for kind, name in parameters
    )
    call = f"{value_symbol}({arguments})"
    if ret == "void":
        statement = f"  {call};"
    elif ret in BIT_CARRIERS:
        statement = f"  return {BIT_CARRIERS[ret][0]}({call});"
    else:
        statement = f"  return {call};"
    abi_parameters = ", ".join(
        f"{'unsigned short' if kind in BIT_CARRIERS else kind} {name}"
        for kind, name in parameters
    )
    abi_ret = "unsigned short" if ret in BIT_CARRIERS else ret
    return [
        *lines[:index],
        (
            f"static __device__ __forceinline__ {ret} "
            f"{value_symbol}({match['params']}) {{"
        ),
        *lines[index + 1 :],
        f"{abi_ret} {symbol}({abi_parameters}) {{",
        statement,
        "}",
    ]


def register_bundle_renderer(
    kind,
    *,
    render,
    include_lines=(),
    cccl_headers=(),
    scratch_layout_probe=None,
):
    """Register how one provider kind emits wrappers and describes scratch.

    ``render`` emits a request's C++ lines. ``include_lines`` and
    ``cccl_headers`` supply its preamble and header lookup requirements. The
    optional ``scratch_layout_probe`` callback returns a layout query or
    ``None`` for each request. A kind can have only one registered renderer.
    """

    if kind in _BUNDLE_RENDERERS:
        raise ValueError(f"bundle renderer {kind!r} is already registered")
    _BUNDLE_RENDERERS[kind] = BundleRenderer(
        tuple(include_lines), tuple(cccl_headers), render, scratch_layout_probe
    )


def bundle_renderer_for(request: Any) -> BundleRenderer | None:
    return _BUNDLE_RENDERERS.get(getattr(request, "kind", ""))


def canonical_bundle_requests(requests: Iterable[Any]) -> tuple[Any, ...]:
    """Return one request per symbol in deterministic symbol order.

    Repeated equivalent requests share a definition. Reject two different
    requests for the same symbol rather than emitting an ambiguous C++ bundle.
    """

    requests_by_symbol: dict[str, Any] = {}
    for request in requests:
        symbol = getattr(request, "symbol_name", None)
        if not isinstance(symbol, str) or not symbol:
            raise ValueError(
                "provider bundle requests require a non-empty symbol_name"
            )
        existing = requests_by_symbol.get(symbol)
        if existing is not None and existing != request:
            raise ValueError(
                f"provider symbol {symbol!r} maps to conflicting "
                "bundle requests"
            )
        requests_by_symbol[symbol] = request
    return tuple(
        requests_by_symbol[symbol] for symbol in sorted(requests_by_symbol)
    )


def canonical_bundle_preamble_lines(lines: Iterable[str]) -> tuple[str, ...]:
    """Deduplicate the preamble and put feature macros before includes.

    A feature macro can affect a header on first inclusion, so it must precede
    all other lines. Reject conflicting definitions of the same macro.
    """

    feature_definitions: dict[str, str] = {}
    other_lines: set[str] = set()
    for line in lines:
        if not line:
            continue
        if line.startswith("#define "):
            match = _FEATURE_DEFINE_RE.match(line)
            if match is None:
                raise ValueError(
                    f"invalid provider feature definition: {line!r}"
                )
            name = match.group(1)
            existing = feature_definitions.get(name)
            if existing is not None and existing != line:
                raise ValueError(
                    f"provider feature {name!r} has conflicting definitions"
                )
            feature_definitions[name] = line
        else:
            other_lines.add(line)
    return (
        *(feature_definitions[name] for name in sorted(feature_definitions)),
        *sorted(other_lines),
    )


def bundle_include_lines(requests: Iterable[Any]) -> list[str]:
    """Collect implementation headers and shared renderer preambles."""

    include_lines: list[str] = []
    for request in canonical_bundle_requests(requests):
        renderer = bundle_renderer_for(request)
        if renderer is not None:
            include_lines.extend(renderer.include_lines)
        implementation = getattr(request, "implementation", None)
        include_lines.extend(
            f"#include <{header}>"
            for header in getattr(implementation, "includes", ())
        )
    return list(canonical_bundle_preamble_lines(include_lines))


def registered_bundle_headers() -> dict[str, str]:
    """Merge header mappings and reject conflicting paths.

    The compiler resolves these headers before computing the bundle cache key.
    """

    headers: dict[str, str] = {}
    for kind in sorted(_BUNDLE_RENDERERS):
        renderer = _BUNDLE_RENDERERS[kind]
        for include, relative_path in sorted(renderer.cccl_headers):
            existing = headers.get(include)
            if existing is not None and existing != relative_path:
                raise ValueError(
                    f"provider include {include!r} maps to conflicting "
                    "CCCL headers"
                )
            headers[include] = relative_path
    return {include: headers[include] for include in sorted(headers)}


@cache
def common_pch_headers() -> tuple[str, ...]:
    """Collect header paths from every built-in lowering in stable order."""
    from .. import _lowering

    # Each lowering registers its renderer on first import. Waiting until a
    # common PCH is requested keeps ordinary imports and builds lazy.
    for module in iter_modules(_lowering.__path__, _lowering.__name__ + "."):
        import_module(module.name)

    headers = {
        line.removeprefix("#include <").removesuffix(">")
        for renderer in _BUNDLE_RENDERERS.values()
        for line in renderer.include_lines
        if line.startswith("#include <") and line.endswith(">")
    }
    # Some headers are selected by individual planners (e.g. Load vs. Store);
    # their shared renderer registers their paths without including them all.
    headers.update(registered_bundle_headers().values())
    return tuple(sorted(headers))


def make_scratch_layout_probe(requirement_key, cpp_type):
    return ScratchLayoutProbe(
        requirement_key, f"sizeof({cpp_type})", f"alignof({cpp_type})"
    )


def bundle_scratch_layout_probes(requests):
    """Collect one compatible layout probe per requirement key.

    Storage-free requests can omit a probe. Repeated keys must describe the
    same C++ expressions so finalization binds each call to the right layout.
    """

    probes = {}
    for request in canonical_bundle_requests(requests):
        renderer = bundle_renderer_for(request)
        if renderer is None or renderer.scratch_layout_probe is None:
            continue
        probe = renderer.scratch_layout_probe(request)
        if probe is None:
            continue
        existing = probes.get(probe.requirement_key)
        if existing is not None and existing != probe:
            raise ValueError("scratch requirement has conflicting C++ layouts")
        probes[probe.requirement_key] = probe
    return probes


def bundle_device_operators(requests):
    """Collect the prepared callbacks referenced by this trace's requests."""

    from .._device_operator import DeviceOperator

    operators = {}
    for request in canonical_bundle_requests(requests):
        operator = getattr(request, "op", None)
        if isinstance(operator, DeviceOperator):
            existing = operators.get(operator.symbol)
            if existing is not None and existing != operator:
                raise ValueError(
                    f"conflicting device operator {operator.symbol!r}"
                )
            operators[operator.symbol] = operator
    return tuple(operators[symbol] for symbol in sorted(operators))


def render_bundle_source(requests, common_pch=False):
    """Render the complete C++ bundle: preamble, shared types, wrappers.

    Visit requests in canonical symbol order, then retain the first occurrence
    of each named definition. Keep each specialization's definition order: the
    checked Merge Sort base must precede its block and warp aliases. Reject
    conflicting definitions with the same name before rendering calls.
    Canonical request order keeps the source deterministic. ``extern "C"``
    prevents C++ name mangling, so each wrapper symbol matches the name used
    by its CuTe ffi call.
    """

    requests = canonical_bundle_requests(requests)
    definitions = {}
    for request in requests:
        implementation = getattr(request, "implementation", None)
        for definition in getattr(implementation, "type_definitions", ()):
            existing = definitions.get(definition.name)
            if existing is not None and existing != definition.code:
                raise ValueError(
                    f"conflicting provider type definition {definition.name!r}"
                )
            definitions[definition.name] = definition.code
    lines = [
        *(op.cpp_definition for op in bundle_device_operators(requests)),
        *definitions.values(),
        'extern "C" {',
    ]
    for request in requests:
        renderer = bundle_renderer_for(request)
        if renderer is None:
            raise ValueError(
                f"No CUTLASS provider renderer for {request.kind!r}"
            )
        lines.extend(
            bit_carried_wrapper(renderer.render(request), request.symbol_name)
        )
    body = "\n".join([*lines, "}", ""])
    preamble = bundle_include_lines(requests)
    if common_pch:
        shared = (f"#include <{header}>" for header in common_pch_headers())
        preamble = canonical_bundle_preamble_lines((*shared, *preamble))
    defines = [line for line in preamble if line.startswith("#define ")]
    extended_floats = [
        f"#include <{header}>"
        for header, pattern in _EXTENDED_FLOAT_HEADERS
        if pattern.search(body)
    ]
    return "\n".join(
        [
            *defines,
            *extended_floats,
            *(line for line in preamble if not line.startswith("#define ")),
            body,
        ]
    )
