// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Illustrative candidate filtering, following cub::detail::block_topk_air.
// Small unsigned keys and two-bit digits keep the selection visible; these
// stages are a teaching model, not a trace of the compiled CUB implementation.
(() => {
  "use strict";

  const threads = 8;
  const choice = (value, label) => ({ value, label });
  const mixed = [7, 2, 12, 5, 9, 1, 14, 4, 11, 3, 8, 6, 15, 0, 10, 13];
  const tied = [9, 4, 9, 2, 12, 9, 4, 12, 9, 1, 12, 4, 2, 9, 12, 1];

  function valid_count(state) {
    const capacity = threads * Number(state.items);
    return state.valid === "zero" ? 0 : state.valid === "one" ? 1 :
      state.valid === "half" ? capacity / 2 : state.valid === "partial" ? capacity * 3 / 4 : capacity;
  }

  function groups(items) {
    return Array.from({ length: threads }, (_, thread) => ({ start: thread * items, count: items, label: `T${thread}` }));
  }

  function bucket_groups() {
    return Array.from({ length: 4 }, (_, digit) => ({ start: digit, count: 1, label: `b${digit}` }));
  }

  function token(id, value, row, index, color, detail, muted = false, from = undefined, raw_value = undefined) {
    return { id, label: value === null ? "?" : String(value),
      value: raw_value !== undefined ? raw_value : (value === null ? "undefined" : value),
      row, index, color, detail, muted, from };
  }

  // Filtering annotates original positions; only the final output row
  // gathers the selected records into a new blocked prefix.
  function build_topk(state) {
    const items = Number(state.items);
    const capacity = threads * items;
    const valid = valid_count(state);
    const k = Number(state.k);
    const count = Math.min(k, valid);
    const pairs = state.payload === "pairs";
    const minimum = state.algorithm === "min";
    const sorted_output = state.order === "sorted";
    const lowest_index = pairs && state.tie_break === "lowest_index";
    const records = Array.from({ length: capacity }, (_, index) => ({
      index, key: state.pattern === "equal" ? 9 : (state.pattern === "ties" ? tied : mixed)[index % 16],
    }));
    const source = records.flatMap(record => {
      const { index, key } = record;
      const owner = Math.floor(index / items);
      const validity = index < valid ? "Valid input." : "Outside valid_items. TopK ignores this slot.";
      const entries = [token(`source-key-${index}`, key, "input", index, owner,
        `Input key ${key} at T${owner}, slot ${index % items} (blocked position ${index}). ${validity}`, index >= valid)];
      if (pairs) entries.push(token(`source-value-${index}`, index, "input-values", index, owner,
        `Input value ${index} is the original position paired with key ${key}. ${validity}`, index >= valid));
      return entries;
    });
    const rows = [{ id: "input", label: "Input keys · blocked layout · unchanged throughout", count: capacity, groups: groups(items) }];
    if (pairs) rows.push({ id: "input-values", label: "Input values · original positions, paired with the keys above", count: capacity, groups: groups(items) });
    rows.push(
      { id: "histogram", label: "Candidate histogram · digit buckets b0..b3 (* marks boundary bucket)", count: 4, groups: bucket_groups() },
      { id: "candidates", label: "Selection status at source positions · ✓ selected · ? boundary · faded excluded", count: capacity, groups: groups(items) },
      { id: "output", label: `Returned keys · first ${count} blocked positions ${sorted_output ? (minimum ? "sorted ascending" : "sorted descending") : "defined"} · ? is unspecified`, count: capacity, groups: groups(items) },
    );
    if (pairs) rows.push({ id: "output-values", label: "Returned values · same key/value pairing · ? is unspecified", count: capacity, groups: groups(items) });
    const phases = [{ label: "Inputs", description: `${valid} of ${capacity} input items are valid. All eight threads participate, and the input payloads remain unchanged.`, tokens: source }];
    let candidates = records.slice(0, valid);
    const accepted = [];
    let previous = "input";

    if (count > 0 && count < valid) {
      for (const shift of [2, 0]) {
        const histogram = [0, 0, 0, 0];
        for (const record of candidates) histogram[(record.key >> shift) & 3] += 1;
        const order = minimum ? [0, 1, 2, 3] : [3, 2, 1, 0];
        // Revisit only the boundary bucket. Better buckets have already
        // filled part of the requested selection.
        let needed = count - accepted.length;
        let boundary;
        for (const digit of order) {
          if (histogram[digit] >= needed) { boundary = digit; break; }
          needed -= histogram[digit];
        }
        const remaining = [];
        for (const record of candidates) {
          const digit = (record.key >> shift) & 3;
          if (minimum ? digit < boundary : digit > boundary) accepted.push(record);
          else if (digit === boundary) remaining.push(record);
        }
        candidates = remaining;
        const accepted_ids = new Set(accepted.map(record => record.index));
        const candidate_ids = new Set(candidates.map(record => record.index));
        const classification = records.slice(0, valid).map(record => {
          const is_accepted = accepted_ids.has(record.index);
          const is_boundary = candidate_ids.has(record.index);
          const status = is_accepted ? "Guaranteed selection" : is_boundary ? "Boundary candidate" : "Excluded from selection";
          const badge = is_accepted ? `${record.key}✓` : is_boundary ? `${record.key}?` : String(record.key);
          return token(`key-${record.index}`, badge, "candidates", record.index, Math.floor(record.index / items),
            `Key ${record.key} from input position ${record.index}: ${status}. This row annotates source positions in place.`,
            !is_accepted && !is_boundary, { row: previous, index: record.index }, record.key);
        });
        const buckets = histogram.map((size, digit) => token(`bucket-${digit}`, digit === boundary ? `${size}*` : size, "histogram", digit, digit,
          `Digit ${digit} from bits ${shift + 1}:${shift}: ${size} current candidates. ${digit === boundary ? "This bucket contains the selection boundary." : (minimum ? digit < boundary : digit > boundary) ? "These candidates are guaranteed selections." : "These candidates are excluded."}`,
          minimum ? digit > boundary : digit < boundary, undefined, size));
        phases.push({
          label: shift === 2 ? "High digit" : "Low digit",
          description: `Teaching pass over bits ${shift + 1}:${shift}: bucket counts [${histogram.join(", ")}]. ${minimum ? "Smallest" : "Largest"} digits are preferred. ${accepted.length} items are guaranteed selections, with ${count - accepted.length} of ${candidates.length} chosen from boundary bucket b${boundary}.`,
          tokens: [...source, ...classification, ...buckets],
        });
        previous = "candidates";
        if (accepted.length + candidates.length === count) break;
      }
    }

    // Default unordered tie selection uses reverse source order so the initial
    // diagram matches topk.svg. Lowest-index tie-breaking picks the smallest
    // paired position values, and sorted=True orders the selected prefix.
    const boundary_picks = lowest_index
      ? candidates.slice(0, count - accepted.length)
      : candidates.slice().reverse().slice(0, count - accepted.length);
    const chosen = new Set([...accepted, ...boundary_picks].map(record => record.index));
    const unordered = count === valid
      ? records.slice(0, valid)
      : records.slice(0, valid).reverse().filter(record => chosen.has(record.index));
    const selected = sorted_output
      ? unordered.slice().sort((left, right) => {
          if (left.key !== right.key) return minimum ? left.key - right.key : right.key - left.key;
          return lowest_index ? left.index - right.index : 0;
        })
      : unordered;
    const order_description = sorted_output
      ? (minimum ? "Ordered ascending by key" : "Ordered descending by key") + (lowest_index ? ", then ascending index value." : ".")
      : lowest_index
        ? "Unordered prefix with lowest-index boundary tie-breaking."
        : "This is one permitted unordered selection.";
    const output = Array.from({ length: capacity }, (_, index) => {
      const record = selected[index];
      const owner = Math.floor(index / items);
      if (!record) {
        const detail = `Output T${owner}, slot ${index % items} (blocked position ${index}) is outside min(k, valid_items) = ${count}. Its contents are unspecified. Leave this slot unread and unstored.`;
        const entries = [token(`tail-key-${index}`, null, "output", index, owner, detail, true)];
        if (pairs) entries.push(token(`tail-value-${index}`, null, "output-values", index, owner, detail, true));
        return entries;
      }
      const color = Math.floor(record.index / items);
      const detail = `Output T${owner}, slot ${index % items} receives key ${record.key} from original position ${record.index}. ${order_description}`;
      const entries = [token(`key-${record.index}`, record.key, "output", index, color, detail, false, { row: previous, index: record.index })];
      if (pairs) entries.push(token(`value-${record.index}`, record.index, "output-values", index, color,
        `Output value ${record.index} stays paired with original key ${record.key} at blocked output position ${index}.`, false, { row: "input-values", index: record.index }));
      return entries;
    }).flat();
    const gather_links = previous === "candidates"
      ? selected.map((record, index) => ({ from: { row: "candidates", index: record.index }, to: { row: "output", index } }))
      : [];
    const boundary_note = count === 0 ? "No output items are defined because k or valid_items is zero." : count === valid && !sorted_output ?
      "All valid items are selected in their original blocked positions." :
      sorted_output
        ? `The selected items fill the first ${count} blocked positions in ${minimum ? "ascending" : "descending"} key order${lowest_index ? ", breaking equal keys by smallest index value" : ""}.`
        : lowest_index
          ? "The selected items fill a blocked prefix. Equal keys at the boundary prefer the smallest index values."
          : "The selected items fill a blocked prefix in one permitted order. Equal keys at the boundary have no fixed tie order.";
    phases.push({ label: "Defined output", description: boundary_note, tokens: [...source, ...output], links: gather_links });
    return {
      rows, phases,
      detail: `Block TopK ${minimum ? "minimum" : "maximum"} ${pairs ? "pairs" : "keys"}: k = ${k}, valid_items = ${valid}, sorted = ${sorted_output ? "True" : "False"}${pairs ? `, tie_break = "${lowest_index ? "lowest_index" : "any"}"` : ""}, capacity = ${capacity}. Defined output length = min(${k}, ${valid}) = ${count}.`,
      summary: `Defined keys: [${selected.map(record => record.key).join(", ")}].${pairs ? ` Paired original positions: [${selected.map(record => record.index).join(", ")}].` : ""} ${capacity - count} output slots are unspecified.`,
      notes: [
        "Only the first min(k, valid_items) blocked output positions may be read or stored. Both counts are uniform across the block and lie between zero and capacity, inclusive.",
        "The input payloads are preserved. For pairs, each selected value remains attached to its original key.",
        sorted_output
          ? `sorted=True orders the selected prefix ${minimum ? "from smallest to largest" : "from largest to smallest"}${lowest_index ? " and orders equal keys by ascending integer value" : ""}.`
          : lowest_index
            ? 'sorted=False leaves the selected prefix unordered, while tie_break="lowest_index" selects the smallest integer values among boundary ties.'
            : "With sorted=False and tie_break=\"any\", the result is unordered and the illustrated tied-key choices are examples.",
        "The histogram passes illustrate most-significant-digit candidate filtering for small unsigned keys. CUB uses eight-bit digits and its own stopping conditions.",
      ],
      caption: "One complete one-dimensional block with eight teaching threads. Each thread owns consecutive blocked items. Select a value to inspect it, or use arrow keys to move between values.",
    };
  }

  window.CoopExplorer.register("topk", {
    title: "Follow a block TopK selection", eyebrow: "Candidates to a selected prefix", defaultAlgorithm: "max",
    algorithms: [
      { id: "max", label: "Largest keys", tag: "topk_max_keys / topk_max_pairs" },
      { id: "min", label: "Smallest keys", tag: "topk_min_keys / topk_min_pairs" },
    ],
    controls: [
      { id: "items", label: "Items per thread", value: "2", choices: ["1", "2", "4"] },
      { id: "payload", label: "Payload", value: "pairs", choices: [choice("keys", "Keys only"), choice("pairs", "Key/value pairs")] },
      { id: "pattern", label: "Input keys", value: "mixed", choices: [choice("mixed", "Mixed keys"), choice("ties", "Repeated keys"), choice("equal", "All keys equal")] },
      { id: "k", label: "Requested k", value: "4", choices: state => Array.from({ length: threads * Number(state.items) + 1 }, (_, value) => choice(value, String(value))) },
      { id: "valid", label: "Valid input prefix", value: "partial", choices: state => [
        choice("full", `Full tile (${threads * Number(state.items)})`),
        choice("partial", `Partial tile (${threads * Number(state.items) * 3 / 4})`),
        choice("half", `Half tile (${threads * Number(state.items) / 2})`),
        choice("one", "One item"), choice("zero", "Zero items"),
      ] },
      { id: "order", label: "Output order", value: "unordered", choices: [
        choice("unordered", "Unordered (sorted=False)"),
        choice("sorted", "Sorted (sorted=True)"),
      ] },
      { id: "tie_break", label: "Tie breaking", value: "any", choices: state => state.payload === "pairs"
        ? [choice("any", 'Any (tie_break="any")'), choice("lowest_index", 'Lowest index (tie_break="lowest_index")')]
        : [choice("any", "Any (pairs only)")] },
    ],
    build: build_topk,
  });
})();
