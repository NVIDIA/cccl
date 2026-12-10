// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

(() => {
  "use strict";

  // Each pair of keys is the register payload of one displayed lane.
  const keys = [[7, 3], [2, 6], [5, 1], [0, 4]];
  const items = 2;

  function counts(state) {
    return Array.from({ length: Number(state.width) * items + 1 }, (_, i) => String(i));
  }

  function build(state) {
    const width = Number(state.width);
    const capacity = width * items;
    const k = Number(state.k);
    const valid = state.valid === "all" ? capacity : Number(state.valid);
    const count = Math.min(k, valid);
    const max_k = Math.max(1, Math.ceil(k / width)) * width;
    const minimum = state.algorithm.startsWith("min");
    const pairs = state.algorithm.endsWith("pairs");
    const input = [];
    const selected = [];
    const output = [];
    const links = [];
    const summaries = [];

    for (let group = 0; group < keys.length / width; ++group) {
      const tile = Array.from({ length: capacity }, (_, position) => {
        const lane = group * width + position % width;
        const slot = Math.floor(position / width);
        const key = keys[lane][slot];
        const value = String.fromCharCode(65 + slot * keys.length + lane);
        const index = lane * items + slot;
        const label = pairs ? `${key}:${value}` : String(key);
        const location = `Group ${group}, striped position ${position}, lane ${lane}, slot ${slot}`;
        return { key, label, index, lane, position, location };
      });

      // Compute the winners for the drawing independently of CUB's network.
      const winners = tile.slice(0, valid)
        .sort((a, b) => minimum ? a.key - b.key : b.key - a.key)
        .slice(0, count);
      summaries.push(`Group ${group}: [${winners.map(entry => entry.label).join(", ")}]`);
      for (const entry of tile) {
        const { index, lane, position, location } = entry;
        const token = {
          id: `in-${index}`, row: "input", index, value: entry.key,
          label: entry.label, color: lane, muted: position >= valid,
          detail: `${location} holds ${entry.label}. ${position < valid ? "Inside" : "Outside"} the valid prefix.`,
        };
        input.push(token);
        const won = winners.includes(entry);
        selected.push({
          ...token, muted: !won,
          detail: `${token.detail} ${won ? "Selected." : "Not selected."}`,
        });

        const winner = winners[position];
        if (winner) {
          const from = { row: "input", index: winner.index };
          const to = { row: "output", index };
          links.push({ from, to });
          output.push({
            ...to, id: `out-${winner.index}`, from, label: winner.label,
            value: winner.key, color: winner.lane,
            detail: `${location} receives ${winner.label} from lane ${winner.lane}, slot ${winner.index % items}.`,
          });
        } else {
          output.push({
            id: `unused-${index}`, row: "output", index, label: "?", color: lane, muted: true,
            detail: `${location} follows the selected prefix. Its value is unspecified.`,
          });
        }
      }
    }

    const groups = keys.map((_, lane) => ({
      start: lane * items, count: items, label: `G${Math.floor(lane / width)} · lane ${lane}`,
    }));
    return {
      detail: `Each ${width}-lane group has ${valid} valid items. With constant k = ${k}, the default max_k is ${max_k}.`,
      rows: [
        { id: "input", label: "Original lane payloads", count: keys.length * items, align: "start", groups },
        { id: "output", label: "Sorted winners in striped positions", count: keys.length * items, align: "start", groups },
      ],
      phases: [
        { label: "Input", description: "Read slot 0 across each group, then slot 1. Dimmed items fall outside valid_items.", tokens: input },
        { label: "Select", description: `Highlight the ${count} ${minimum ? "smallest" : "largest"} valid items in each group.`, tokens: selected },
        { label: "Place winners", description: `Each group returns its winners in ${minimum ? "ascending" : "descending"} order. A question mark marks an unspecified result.`, tokens: input.concat(output), links },
      ],
      summary: summaries.join(". "),
      caption: "These stages illustrate which items win and where each lane receives them. Select an item to inspect its position.",
    };
  }

  window.CoopExplorer.register("warp-topk", {
    title: "Select a striped warp prefix", eyebrow: "Warp TopK", defaultAlgorithm: "max_pairs",
    algorithms: [
      { id: "max_pairs", label: "Largest pairs", tag: "topk_max_pairs" },
      { id: "min_pairs", label: "Smallest pairs", tag: "topk_min_pairs" },
      { id: "max_keys", label: "Largest keys", tag: "topk_max_keys" },
      { id: "min_keys", label: "Smallest keys", tag: "topk_min_keys" },
    ],
    controls: [
      { id: "width", label: "Lanes per group", value: "2", choices: ["2", "4"] },
      { id: "k", label: "Winners requested (k)", value: "3", choices: counts },
      { id: "valid", label: "Valid items per group", value: "all", choices: state => ["all", ...counts(state).slice(0, -1)] },
    ],
    build,
  });
})();
