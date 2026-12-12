# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Embed cooperative explorers while retaining readable static content.

The directive keeps its RST fallback for non-HTML output and browsers where
JavaScript is unavailable. Page hooks load assets only where they are used.
"""

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

_EXPLORERS = {
    "load": "coop-load.js",
    "store": "coop-movement.js",
    "exchange": "coop-movement.js",
    "shuffle": "coop-shuffle.js",
    "reduce": "coop-collectives.js",
    "scan": "coop-collectives.js",
    "merge-sort": "coop-merge-sort.js",
    "bitonic-sort": "coop-bitonic-sort.js",
    "radix": "coop-radix.js",
    "topk": "coop-topk.js",
    "adjacent-difference": "coop-neighbors.js",
    "discontinuity": "coop-neighbors.js",
    "histogram": "coop-histogram.js",
    "run-length-decode": "coop-run-length-decode.js",
    "reduce-batched": "coop-reduce-batched.js",
}

_VISUALIZATION_TITLES = {
    "merge-sort": "Merge Sort",
    "bitonic-sort": "Warp Bitonic Sort",
    "radix": "Radix Sort and Rank",
    "topk": "TopK",
    "adjacent-difference": "Adjacent Difference",
    "discontinuity": "Discontinuity",
    "histogram": "Histogram",
    "run-length-decode": "Run Length Decode",
    "reduce-batched": "Batched Warp Reduction",
}

_API_VISUALIZATIONS = {
    "scan": "scan",
    "exclusive_scan": "scan",
    "inclusive_scan": "scan",
    "exclusive_sum": "scan",
    "inclusive_sum": "scan",
    "load": "load",
    "store": "store",
    "exchange": "exchange",
    "shuffle": "shuffle",
    "reduce": "reduce",
    "merge-sort": "merge-sort",
    "radix": "radix",
    "topk": "topk",
    "adjacent-difference": "adjacent-difference",
    "discontinuity": "discontinuity",
    "histogram": "histogram",
    "histogram_init": "histogram",
    "histogram_composite": "histogram",
    "run-length-decode": "run-length-decode",
    "reduce-batched": "reduce-batched",
    "sum": "reduce",
    "adjacent_difference": "adjacent-difference",
    "run_length_decode": "run-length-decode",
    "run_length_decode_into": "run-length-decode",
    "reduce_batched": "reduce-batched",
    "bitonic_sort_keys": "bitonic-sort",
    "bitonic_sort_pairs": "bitonic-sort",
    "merge_sort_keys": "merge-sort",
    "merge_sort_pairs": "merge-sort",
    "radix_sort_keys": "radix",
    "radix_sort_pairs": "radix",
    "radix_rank_keys": "radix",
    "topk_min_keys": "topk",
    "topk_max_keys": "topk",
    "topk_min_pairs": "topk",
    "topk_max_pairs": "topk",
}


def add_api_visualization_link(app, what, name, obj, options, lines):
    """Append the matching explorer link to the CUTLASS API documentation."""
    module, _, function = name.rpartition(".")
    if what != "function" or module not in {
        "cuda.coop.cutlass",
    }:
        return
    visualization = _API_VISUALIZATIONS.get(function)
    if visualization is not None:
        title = _VISUALIZATION_TITLES.get(visualization, visualization.title())
        lines.extend(
            [
                "",
                ".. seealso::",
                "",
                (
                    f"   :doc:`{title} visualization "
                    f"</python/coop_cutlass/visualizations/{visualization}>`"
                ),
                "",
            ]
        )


class CoopVisualization(SphinxDirective):
    """Pair an HTML explorer host with the directive's static RST content."""

    required_arguments = 1
    has_content = True

    def run(self):
        """Validate the name and retain the fallback in the document tree."""
        name = self.arguments[0]
        if name not in _EXPLORERS:
            raise self.error(f"Unknown cooperative visualization: {name!r}.")
        self.assert_has_content()
        container = nodes.container(classes=["coop-visualization"])
        container["coop_explorer"] = name
        attribute = (
            "data-coop-load" if name == "load" else f'data-coop-explorer="{name}"'
        )
        container += nodes.raw("", f"<div {attribute}></div>", format="html")
        fallback = nodes.container(classes=["coop-visualization-fallback"])
        self.state.nested_parse(self.content, self.content_offset, fallback)
        container += fallback
        return [container]


def add_visualization_assets(app, pagename, templatename, context, doctree):
    """Load styles and scripts for the explorers recorded on this page."""
    if pagename == "python/coop_cutlass/api":
        app.add_css_file("coop-api.css")
    if doctree is None:
        return
    explorers = {
        node["coop_explorer"]
        for node in doctree.findall(nodes.container)
        if "coop_explorer" in node
    }
    if explorers:
        # Assets are relative to Sphinx's output root, including dirhtml builds.
        app.add_css_file("coop-load.css")
        if explorers - {"load"}:
            app.add_js_file("coop-explorer.js", defer="defer")
        for script in sorted({_EXPLORERS[name] for name in explorers}):
            app.add_js_file(script, defer="defer")


def setup(app):
    app.setup_extension("sphinx.ext.autodoc")
    app.add_directive("coop-visualization", CoopVisualization)
    app.connect("autodoc-process-docstring", add_api_visualization_link)
    app.connect("html-page-context", add_visualization_assets)
    return {
        "version": "11",
        "env_version": 10,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
