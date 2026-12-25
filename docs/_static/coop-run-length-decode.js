// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Show how input runs map to decoded windows and destination positions.
// Stable token IDs keep one SVG element across phases. A token's `from`
// cell, such as its run's table entry, sets where a new element appears.
// The phases explain table lifetime; CUB chooses the compiled instructions.
(() => {
  "use strict";

  const threads = 4;
  const values = [7, 9, 2, 5, 4, 8, 3, 6];
  const choice = (value, label) => ({ value, label });
  const run_count = state => threads * Number(state.runs);
  const lengths_for = state => Array.from({ length: run_count(state) }, (_, index) => {
    if (state.input === "empty") return 0;
    if (state.input === "full") return index % 3 + 1;
    if (state.input === "sparse") return [3, 0, 2, 0, 1, 0, 2, 0][index] || 0;
    const lengths = state.input === "long" ? [3, 17, 2] : [3, 2];
    return lengths[index] || 0;
  });
  const total_for = state => lengths_for(state).reduce((sum, length) => sum + length, 0);
  const required_capacity = state => Number(state.destination_offset) + total_for(state);
  const thread_groups = extent => Array.from({ length: threads }, (_, thread) => ({ start: thread * extent, count: extent, label: `T${thread}` }));

  // Keep the input run extent separate from the decoded window extent.
  // When decoding is needed, bulk windows share a table within the call.
  // Each window starts from an explicit decoded index, so neither view keeps
  // a hidden cursor between calls.
  function build(state) {
    const runs = Number(state.runs);
    const decoded_items = Number(state.items);
    const window_size = threads * decoded_items;
    const lengths = lengths_for(state);
    const total = total_for(state);
    const starts = [];
    let prefix = 0;
    for (const length of lengths) {
      starts.push(prefix);
      prefix += length;
    }
    const bulk = state.algorithm === "bulk";
    const offset = Number(state.offset);
    const destination_offset = Number(state.destination_offset);
    const needed = required_capacity(state);
    const capacity = state.capacity === "short" ? Math.max(0, needed - 1) : needed + (state.capacity === "padded" ? 3 : 0);
    // Keep one visible cell for a zero-capacity destination. Its label marks
    // it as outside the array so an empty destination is still visible.
    const output_count = bulk ? Math.max(1, capacity) : window_size;
    const prepared = total > 0 && (bulk ? capacity >= needed : offset < total);
    const active_runs = lengths
      .map((length, run) => ({ run, length, start: starts[run] }))
      .filter(({ length }) => length > 0);
    const has_interior_zero = active_runs.some(({ run }, slot) => run !== slot);
    const table_slot_for_run = new Map(
      active_runs.map(({ run }, slot) => [run, has_interior_zero ? slot : run])
    );
    const initial = lengths.flatMap((length, index) => [
      {
        id: `value${index}`, row: "values", index, label: String(values[index]), value: values[index],
        color: Math.floor(index / runs), muted: length === 0,
        detail: `Run ${index}: value ${values[index]}, held by T${Math.floor(index / runs)}, slot ${index % runs}. Input remains unchanged.${length === 0 ? " This run has length zero and adds no items." : ""}`,
      },
      {
        id: `length${index}`, row: "lengths", index, label: String(length), value: length,
        color: Math.floor(index / runs), muted: length === 0,
        detail: `Run ${index} has length ${length}. Zero-length runs can appear anywhere and add nothing. The block total is ${total}.`,
      },
    ]);
    const table = prepared => lengths.map((length, index) => {
      if (prepared && has_interior_zero) {
        if (index < active_runs.length) {
          const entry = active_runs[index];
          return {
            id: `table-run${entry.run}`, row: "table", index,
            label: `${values[entry.run]}@${entry.start}`, value: `${values[entry.run]}@${entry.start}`,
            color: Math.floor(entry.run / runs), muted: false,
            from: { row: "values", index: entry.run },
            detail: `Compacted slot ${index} from run ${entry.run}: exclusive start ${entry.start}, value ${values[entry.run]}, length ${entry.length}. It covers decoded indices [${entry.start}, ${entry.start + entry.length}).`,
          };
        }
        return {
          id: `table-pad${index}`, row: "table", index,
          label: `0@${total}`, value: `0@${total}`,
          color: 7, muted: true,
          detail: `Trailing compacted padding slot ${index} at offset ${total}. Positive runs were compacted ahead of zero-length runs for CUB.`,
        };
      }
      return {
        id: `table${index}`, row: "table", index,
        label: prepared ? `${values[index]}@${starts[index]}` : String(starts[index]),
        value: prepared ? `${values[index]}@${starts[index]}` : starts[index],
        color: Math.floor(index / runs), muted: length === 0,
        from: prepared ? { row: "values", index } : { row: "lengths", index },
        detail: `Run ${index}: exclusive start ${starts[index]}, value ${values[index]}, length ${length}. ${length ? `It covers decoded indices [${starts[index]}, ${starts[index] + length}).` : "Zero-length run covers no decoded indices."}${prepared ? " This prepared table stays live through every internal bulk window." : " The exclusive sum of earlier lengths gives this start."}`,
      };
    });
    // A linear lookup is enough for the small teaching model. It describes
    // interval ownership without claiming to reproduce CUB's search method.
    function find_run(index) {
      return lengths.findIndex((length, run) => length > 0 && starts[run] <= index && index < starts[run] + length);
    }
    // A missing source run marks a tail slot. A decoded value of zero is
    // still valid when it belongs to a run, so value alone cannot mark tails.
    function window_tokens(base) {
      return Array.from({ length: window_size }, (_, index) => {
        const decoded_index = base + index;
        const run = find_run(decoded_index);
        const valid = run >= 0;
        const explanation = `T${Math.floor(index / decoded_items)}, slot ${index % decoded_items}: decoded index ${decoded_index}. ${valid ? `Run ${run}, value ${values[run]}.` : "Outside the stream: run_length_decode writes value zero."}`;
        const output = {
          id: `decoded${index}`, row: "output", index,
          label: valid ? String(values[run]) : "0", value: valid ? values[run] : 0,
          color: valid ? Math.floor(run / runs) : 7, muted: !valid, detail: explanation,
        };
        if (valid) output.from = { row: "table", index: table_slot_for_run.get(run) };
        return output;
      });
    }
    // Retain untouched prefix and tail cells between bulk windows. Only cells
    // written by the newest window start at their table entry. A jump to a
    // later window shows earlier writes in place without moving them again.
    function destination_tokens(written, previous) {
      return Array.from({ length: output_count }, (_, index) => {
        const decoded_index = index - destination_offset;
        const valid = decoded_index >= 0 && decoded_index < written;
        const run = valid ? find_run(decoded_index) : -1;
        const absent = capacity === 0;
        const detail = absent ? "The destination has capacity zero; this outlined teaching cell is outside the array and is never written."
          : valid ? `Destination index ${index}: decoded item ${decoded_index}, run ${run}, value ${values[run]}, within-run offset ${decoded_index - starts[run]}.`
            : `Destination index ${index} keeps its initial value -1; this call has not written it.`;
        const output = {
          id: `${valid ? "written" : "untouched"}${index}`, row: "output", index,
          label: absent ? "X" : valid ? String(values[run]) : "-1", value: valid ? values[run] : -1,
          color: valid ? Math.floor(run / runs) : 7, muted: !valid, detail,
        };
        if (valid && decoded_index >= previous) output.from = { row: "table", index: table_slot_for_run.get(run) };
        return output;
      });
    }
    const original_destination = bulk ? destination_tokens(0, 0) : [];
    const phases = [
      { label: "Run inputs", description: `One block owns ${lengths.length} runs in blocked order. Zero-length runs add no items; the decoded total is ${total}.`, tokens: initial.concat(original_destination) },
      { label: "Exclusive starts", description: `Check lengths and sum them without overflow. Exclusive starts are [${starts.join(", ")}]; the aggregate total is ${total}.`, tokens: initial.concat(table(false), original_destination) },
      { label: prepared ? "Prepare table" : "Skip decoder", description: prepared ? `${has_interior_zero ? "Compact positive runs ahead of zero-length runs and copy" : "Copy"} run values and starts into CUB's shared table. A cell shows value@start. The input payloads remain unchanged.` : "This call needs no CUB run table: the stream is empty or the window is out of range. Keep the validated exclusive starts visible.", tokens: initial.concat(table(prepared), original_destination) },
    ];
    const capacity_error = bulk && capacity < needed;
    if (bulk) {
      phases.push({
        label: "Check capacity",
        description: capacity_error ? `Need ${needed} destination slots but have ${capacity}. The call traps before the destination is written.` : `Capacity ${capacity} covers offset ${destination_offset} plus ${total} decoded items. The destination is checked before any write.`,
        tokens: initial.concat(table(false), original_destination),
      });
      // The real provider validates capacity before preparing the CUB table.
      // Keep the scan and capacity stages ahead of the preparation stage as well.
      [phases[2], phases[3]] = [phases[3], phases[2]];
      if (capacity_error) phases.pop();
      else if (total === 0) phases.push({
        label: "Return zero", description: "Return total zero to every block member. The destination remains unchanged.", tokens: initial.concat(table(false), original_destination),
      });
      else for (let base = 0; base < total; base += window_size) {
        const end = Math.min(total, base + window_size);
        phases.push({
          label: `Window ${base}`, description: `Reuse the same prepared table for decoded indices [${base}, ${end}). Threads own ${decoded_items} blocked items each; write only ${end - base} valid items at destination offset ${destination_offset + base}.`,
          tokens: initial.concat(table(true), destination_tokens(end, base)),
        });
      }
    } else phases.push({
      label: "Decode window", description: `Decode from explicit stream offset ${offset}. Each thread receives ${decoded_items} item${decoded_items === 1 ? "" : "s"}. ${offset >= total ? "Skip CUB for this out-of-range window." : "Mask the final window after CUB decoding."} Every out-of-stream value is zero.`,
      tokens: initial.concat(table(prepared), window_tokens(offset)),
    });
    const result_tokens = phases[phases.length - 1].tokens.filter(token => token.row === "output");
    return {
      detail: `${bulk ? "run_length_decode_into" : "run_length_decode"}: ${threads} teaching threads, ${runs} run${runs === 1 ? "" : "s"} per thread, decoded window size ${window_size}, total decoded size ${total}.`,
      rows: [
        { id: "values", label: "Run values · inputs remain unchanged", count: lengths.length, groups: thread_groups(runs) },
        { id: "lengths", label: "Run lengths · zero lengths add no items", count: lengths.length, groups: thread_groups(runs) },
        { id: "table", label: "Exclusive starts, then prepared table · value @ start", count: lengths.length },
        { id: "output", label: bulk ? `Destination · ${capacity} slots · initial contents -1` : "Returned values · blocked order · invalid slots are zero", count: output_count, groups: bulk ? [] : thread_groups(decoded_items) },
      ].map(row => ({ ...row, align: "start" })),
      phases,
      notes: [
        "The input run tile and output window can have different per-thread extents. All block members participate, including those holding only zero-length runs.",
        bulk ? "With a nonempty stream and enough destination capacity, the call prepares one table and reuses it across all windows. Afterward, scratch can be reused with the normal TempStorage synchronization." : "A window call prepares its own table only when decoded_window_offset is inside the stream. Each call starts at the offset you pass.",
        "The bulk operation returns a Uint32 total to every block member. The window operation returns decoded values.",
        bulk ? "destination_offset shifts where the full stream is written. A partial final window writes only valid items, and other destination cells keep their original contents." : "An empty stream or a window starting at or beyond the total returns zero values in every slot.",
        "Negative lengths and total-size overflow are rejected before CUB decoding. Zero-length runs anywhere add no decoded items. Uniform group controls are a caller precondition.",
      ],
      summary: capacity_error ? "Insufficient capacity: trap before writes; the destination stays untouched."
        : `${bulk ? "Destination" : "Window values"}: [${result_tokens.map(token => token.label).join(", ")}]. Total ${total}${bulk ? ", returned to every member" : ", shown here from the input run lengths"}.`,
      caption: "Four threads illustrate one complete block. CUB selects the actual scan and decode implementation; these stages show data ownership and prepared-table lifetime, not its compiled instruction sequence. Executable kernels use complete hardware blocks.",
    };
  }

  window.CoopExplorer.register("run-length-decode", {
    title: "Follow Run Length Decode", eyebrow: "Runs, decoded windows, and prepared tables", defaultAlgorithm: "window",
    algorithms: [
      { id: "window", label: "Decode one window", tag: "run_length_decode" },
      { id: "bulk", label: "Decode full stream", tag: "run_length_decode_into" },
    ],
    controls: [
      { id: "runs", label: "Runs per thread", value: "1", choices: ["1", "2"] },
      { id: "items", label: "Decoded items per thread", value: "1", choices: ["1", "2", "4"] },
      { id: "input", label: "Run lengths", value: "short", choices: [choice("short", "3, 2, then zeros"), choice("sparse", "3, 0, 2, 0 (interior zeros)"), choice("long", "3, 17, 2, then zeros"), choice("full", "All runs positive"), choice("empty", "All zero (empty)")] },
      { id: "offset", label: "Decoded window offset", value: "2", hidden: state => state.algorithm === "bulk", choices: state => Array.from({ length: total_for(state) + 3 }, (_, index) => String(index)) },
      { id: "destination_offset", label: "Destination offset", value: "3", hidden: state => state.algorithm === "window", choices: ["0", "3"] },
      { id: "capacity", label: "Destination capacity", value: "padded", hidden: state => state.algorithm === "window", choices: state => [choice("padded", "Enough, with spare slots"), choice("exact", "Exactly enough"), ...(required_capacity(state) ? [choice("short", "One slot too small")] : [])] },
    ],
    build,
  });
})();
