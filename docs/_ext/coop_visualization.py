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


# Tile explorers draw logical positions and values. Each name maps to its
# generated case table. One helper script registers every table on the page.
_TILE_EXPLORERS = {
    "tile-adjacent-discontinuity": "coop-tile-adjacent-discontinuity.cases.js",
    "tile-exchange-shuffle": "coop-tile-exchange-shuffle.cases.js",
    "tile-histogram": "coop-tile-histogram.cases.js",
    "tile-merge-sort": "coop-tile-merge-sort.cases.js",
    "tile-radix-sort-rank": "coop-tile-radix-sort-rank.cases.js",
    "tile-reduce": "coop-tile-reduce.cases.js",
    "tile-run-length-decode": "coop-tile-run-length-decode.cases.js",
    "tile-scan": "coop-tile-scan.cases.js",
    "tile-topk": "coop-tile-topk.cases.js",
}
_TILE_HELPER = "coop-tile.js"

# The page under docs/tile/primitives that shows each cuda.coop.tile function.
_TILE_API_PAGES = {
    "scan": "scan",
    "exclusive_scan": "scan",
    "inclusive_scan": "scan",
    "exclusive_sum": "scan",
    "inclusive_sum": "scan",
    "reduce": "reduce",
    "sum": "reduce",
    "exchange_striped_to_blocked": "exchange_shuffle",
    "exchange_blocked_to_striped": "exchange_shuffle",
    "shuffle_up": "exchange_shuffle",
    "shuffle_down": "exchange_shuffle",
    "shuffle_offset": "exchange_shuffle",
    "shuffle_rotate": "exchange_shuffle",
    "adjacent_difference_subtract_left": "adjacent_discontinuity",
    "adjacent_difference_subtract_right": "adjacent_discontinuity",
    "discontinuity_flag_heads": "adjacent_discontinuity",
    "discontinuity_flag_tails": "adjacent_discontinuity",
    "discontinuity_flag_heads_and_tails": "adjacent_discontinuity",
    "histogram": "histogram",
    "histogram_256": "histogram",
    "run_length_decode": "run_length_decode",
    "run_length_decode_with_offsets": "run_length_decode",
    "merge_sort_keys": "merge_sort",
    "merge_sort_pairs": "merge_sort",
    "radix_sort_keys": "radix_sort_rank",
    "radix_sort_pairs": "radix_sort_rank",
    "radix_rank_keys": "radix_sort_rank",
    "topk_max_keys": "topk",
    "topk_min_keys": "topk",
    "topk_max_pairs": "topk",
    "topk_min_pairs": "topk",
}

_TILE_PAGE_TITLES = {
    "adjacent_discontinuity": "Adjacent difference and discontinuity",
    "exchange_shuffle": "Exchange and shuffle",
    "histogram": "Histogram",
    "merge_sort": "Merge sort",
    "radix_sort_rank": "Radix sort and rank",
    "reduce": "Reduce",
    "run_length_decode": "Run-length decode",
    "scan": "Scan",
    "topk": "TopK",
}

# One entry per package whose API reference links to explorer pages.
_PACKAGES = {
    "cuda.coop.cutlass": {
        "pages": _API_VISUALIZATIONS,
        "titles": _VISUALIZATION_TITLES,
        "link": "{title} visualization",
        "doc": "/python/coop_cutlass/visualizations/{page}",
    },
    # A Tile entry has its own See Also section, which takes the link.
    "cuda.coop.tile": {
        "pages": _TILE_API_PAGES,
        "titles": _TILE_PAGE_TITLES,
        "link": "{title}",
        "doc": "/tile/primitives/{page}",
        "about": "The explorer and a tested kernel.",
    },
}


def _join_see_also(lines, entry, about):
    """Put ``entry`` first in the See Also box napoleon wrote, if there is one."""
    for number, line in enumerate(lines):
        if line.strip() != ".. seealso::":
            continue
        for body in range(number + 1, len(lines)):
            if lines[body].strip():
                text = lines[body]
                indent = text[: len(text) - len(text.lstrip())]
                lines[body:body] = [f"{indent}{entry}", f"{indent}    {about}"]
                return True
    return False


def add_api_visualization_link(app, what, name, obj, options, lines):
    """Append the matching explorer link to an API reference entry."""
    module, _, function = name.rpartition(".")
    package = _PACKAGES.get(module)
    if what != "function" or package is None:
        return
    page = package["pages"].get(function)
    if page is not None:
        title = package["titles"].get(page, page.title())
        link = package["link"].format(title=title)
        target = package["doc"].format(page=page)
        entry = f":doc:`{link} <{target}>`"
        about = package.get("about")
        if about and _join_see_also(lines, entry, about):
            return
        box = [".. seealso::", "", f"   {entry}"]
        if about:
            box.append(f"       {about}")
        box.append("")
        # Where napoleon puts a See Also section: before the Examples.
        for number, line in enumerate(lines):
            if about and line.strip() == ".. rubric:: Examples":
                lines[number:number] = box
                return
        lines.extend(["", *box])


class CoopVisualization(SphinxDirective):
    """Pair an HTML explorer host with the directive's static RST content."""

    required_arguments = 1
    has_content = True

    def run(self):
        """Validate the name and retain the fallback in the document tree."""
        name = self.arguments[0]
        if name not in _EXPLORERS and name not in _TILE_EXPLORERS:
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
    if pagename.startswith("tile/"):
        app.add_css_file("coop-tile-pages.css")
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
        tile = explorers & _TILE_EXPLORERS.keys()
        for script in sorted({_EXPLORERS[name] for name in explorers - tile}):
            app.add_js_file(script, defer="defer")
        # Deferred scripts run in document order, so every case table is in
        # place before the helper registers the explorers.
        for script in sorted(_TILE_EXPLORERS[name] for name in tile):
            app.add_js_file(script, defer="defer")
        if tile:
            app.add_js_file(_TILE_HELPER, defer="defer")


def setup(app):
    app.setup_extension("sphinx.ext.autodoc")
    app.add_directive("coop-visualization", CoopVisualization)
    app.connect("autodoc-process-docstring", add_api_visualization_link)
    app.connect("html-page-context", add_visualization_assets)
    return {
        "version": "10",
        "env_version": 9,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
