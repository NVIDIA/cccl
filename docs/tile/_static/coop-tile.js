// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Register one explorer for each Tile case table loaded before this script.
//
// A case table is generated from the Python reference model that the GPU
// documentation tests also check, so this file holds no arithmetic. It looks
// up the case for the current function and arguments and lays out its rows of
// positions. Do not edit a *.cases.js file by hand: regenerate it.
(() => {
  "use strict";

  const tables = window.CoopTileCases || {};

  // A control's choices follow the function, or the earlier control it names in "by".
  function selector(control, state) {
    return control.by ? state[control.by] : state.algorithm;
  }

  // The lookup reads own keys only: a function name from the URL can be "toString".
  function choices(control, state) {
    const key = selector(control, state);
    const listed = Array.isArray(control.choices) ? control.choices : Object.hasOwn(control.choices, key) ? control.choices[key] : null;
    return listed || [{ value: control.default, label: control.default }];
  }

  function shown(control, state) {
    return Array.isArray(control.choices) || Object.hasOwn(control.choices, selector(control, state));
  }

  // The key names the function, then each argument shown for it, in order.
  function case_key(table, state) {
    const settings = table.controls.filter((control) => shown(control, state)).map((control) => `${control.id}=${state[control.id]}`);
    return [state.algorithm, ...settings].join("|");
  }

  // A cell is null for a position that is not drawn, or an object with the
  // value in "v", the sentence shown when it is selected in "e", and any of:
  // "m" muted, "f" the [row, index] the value moved from, "u" the positions
  // it was computed from, and "c" a color index. The generator writes "e" for
  // every cell. A bare value is still drawn, with a sentence composed here.
  function token(row, index, cell) {
    const entry = cell !== null && typeof cell === "object" ? cell : { v: cell };
    const moved = entry.f ? { row: entry.f[0], index: entry.f[1] } : null;
    const uses = (entry.u || []).map(([source, position]) => ({ row: source, index: position }));
    const address = row.addresses ? row.addresses[index] : index;
    // Positions restart in each group, so the sentence names the group.
    const group = (row.groups || []).find((entry) => index >= entry.start && index < entry.start + entry.count);
    const where = group ? `In ${group.label}, ` : "";
    return {
      id: `${row.id}:${index}`,
      label: String(entry.v),
      value: entry.v,
      row: row.id,
      index,
      color: entry.c ?? (moved ? moved.index : index),
      muted: Boolean(entry.m),
      from: moved || undefined,
      sources: moved ? [moved] : uses,
      detail: entry.e || `${where}${row.label}[${address}] is ${entry.v}.`,
    };
  }

  function model(table, state) {
    const entry = table.cases[case_key(table, state)];
    const rows = entry.rows.map((row) => ({ ...row, count: row.count ?? row.addresses.length }));
    const phases = entry.frames.map((frame) => ({
      label: frame.label,
      description: frame.description,
      tokens: rows.flatMap((row) => (frame.cells[row.id] || [])
        .map((cell, index) => cell === null ? null : token(row, index, cell))
        .filter(Boolean)),
    }));
    return {
      rows,
      phases,
      detail: entry.detail,
      summary: entry.summary,
      notes: entry.notes || [],
      caption: entry.caption || table.caption,
      call: entry.call,
      selected: entry.selected,
    };
  }

  for (const [family, table] of Object.entries(tables)) {
    // A page names the explorer with hyphens: tile-merge-sort.
    window.CoopExplorer.register(`tile-${family.replaceAll("_", "-")}`, {
      layout: "tile",
      title: table.title,
      eyebrow: table.eyebrow,
      labels: {
        ".coop-load-options": "Function",
        ".coop-load-phases": "Steps",
        ".coop-load-scroll": "Tile diagram; scroll horizontally to see all positions",
      },
      defaultAlgorithm: table.default_function,
      algorithms: table.functions,
      controls: table.controls.map((control) => ({
        id: control.id,
        label: control.label,
        value: control.default,
        choices: (state) => choices(control, state),
        hidden: (state) => !shown(control, state),
      })),
      build: (state) => model(table, state),
    });
  }
})();
