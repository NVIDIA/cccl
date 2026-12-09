// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

(() => {
  "use strict";

  // Source order is slot 0 across the four lanes, then slot 1.
  const inputs = [7, 2, 5, 0, 3, 6, 1, 4].map((key, source) => ({ key, source }));
  const owners = Array.from({ length: 4 }, (_, lane) => ({
    start: lane * 2, count: 2, label: `Lane ${lane}`,
  }));

  function build(state) {
    const width = Number(state.width);
    const size = width * 2;
    const valid = state.valid === "all" ? size : Number(state.valid);
    const descending = state.order === "descending";
    const pairs = state.algorithm === "pairs";
    const displaySlot = (group, position) => (group * width + position % width) * 2 + Math.floor(position / width);
    const tiles = Array.from({ length: 4 / width }, (_, group) =>
      Array.from({ length: size }, (_, position) => {
        const lane = group * width + position % width;
        return inputs[lane + 4 * Math.floor(position / width)];
      })
    );

    function tokens(tiles, row) {
      return tiles.flatMap((tile, group) => tile.map((entry, position) => {
        const index = displaySlot(group, position);
        const where = `Group ${group}, striped position ${position}, lane ${Math.floor(index / 2)}, slot ${index % 2}`;
        if (!entry) return {
          id: `empty-${index}`, label: "?", row, index, muted: true,
          detail: `${where}: no valid key.`,
        };
        const { key, source } = entry;
        const badge = String.fromCharCode(65 + source);
        return {
          id: `${row}-${source}`, label: pairs ? `${key}:${badge}` : String(key),
          value: key, row, index, color: source % 4, muted: row === "input" && position >= valid,
          detail: `${where}: key ${key}${pairs ? `, value ${badge}` : ""} from lane ${source % 4}, slot ${Math.floor(source / 4)}.`,
        };
      }));
    }

    const original = tokens(tiles, "input");
    const working = tiles.map(tile => tile.map((entry, i) => i < valid ? entry : null));
    const phases = [{ label: "Input", description: "Each lane holds two items. Read slot 0 across the group, then slot 1.", tokens: original }];

    // Compare and exchange inside each independent subgroup. In the final
    // order, an empty slot follows every valid key in either direction.
    function compare(a, b) {
      if (!a || !b) return Number(!a) - Number(!b);
      return descending ? b.key - a.key : a.key - b.key;
    }

    for (let span = 2; span <= size; span *= 2) {
      for (let distance = span / 2; distance >= 1; distance /= 2) {
        for (const tile of working) {
          for (let i = 0; i < size; ++i) {
            const partner = i ^ distance;
            if (partner <= i) continue;
            const order = compare(tile[i], tile[partner]);
            if ((i & span) === 0 ? order > 0 : order < 0) {
              [tile[i], tile[partner]] = [tile[partner], tile[i]];
            }
          }
        }
      }
      const final = span === size;
      phases.push({
        label: final ? "Sorted result" : `Runs of ${span}`,
        description: final
          ? "Each group returns its sorted prefix in striped order. A question mark marks an unspecified result."
          : `Compare and exchange keys until runs of ${span} alternate in direction inside each group.`,
        tokens: original.concat(tokens(working, "sorted")),
      });
    }
    return {
      detail: `${valid} valid items per ${width}-lane group, ${state.order} order.`,
      rows: [
        { id: "input", label: "Original lane payloads", count: inputs.length, align: "start", groups: owners },
        { id: "sorted", label: "Bitonic sorting network", count: inputs.length, align: "start", groups: owners },
      ],
      phases,
      summary: working.map((tile, group) => `Group ${group}: [${tile.slice(0, valid).map(entry => entry.key).join(", ")}]`).join(". "),
      caption: "Four lanes are shown. Select an item to inspect its original lane and slot. Use the arrow keys to move between items.",
    };
  }

  window.CoopExplorer.register("bitonic-sort", {
    title: "Sort a striped warp tile", eyebrow: "Warp bitonic sort", defaultAlgorithm: "pairs",
    algorithms: [
      { id: "keys", label: "Sort keys", tag: "bitonic_sort_keys" },
      { id: "pairs", label: "Sort key/value pairs", tag: "bitonic_sort_pairs" },
    ],
    controls: [
      { id: "width", label: "Lanes per group", value: "4", choices: ["4", "2"] },
      { id: "order", label: "Key order", value: "ascending", choices: ["ascending", "descending"] },
      { id: "valid", label: "Valid items per group", value: "all", choices: state =>
        ["all", ...Array.from({ length: 2 * Number(state.width) }, (_, i) => String(i))] },
    ],
    build,
  });
})();
