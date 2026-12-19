// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Build the one-tile and shared-counter Histogram models for the explorer.
// Atomic rounds and sort/run counts explain how sample indices become bin
// counts. The stages show values and ownership, not GPU scheduling or timing.
(() => {
  "use strict";

  const threads = 8;
  const choice = (value, label) => ({ value, label });
  const groups = width => Array.from({ length: threads }, (_, thread) => ({
    start: thread * width, count: width, label: `T${thread}`,
  }));
  const token = (id, value, row, index, color, detail, muted = false, from = undefined) =>
    ({ id, label: String(value), value, row, index, color, detail, muted, from });

  function sample_value(index, bins, pattern) {
    if (pattern === "zero") return 0;
    if (pattern === "hot") return index % 4 === 0 ? index % bins : bins - 1;
    if (pattern === "oob") {
      if (index % 5 === 1) return -1;
      if (index % 5 === 3) return bins;
      return (index * 3) % bins;
    }
    return (index * 5 + Math.floor(index / 3)) % bins;
  }

  function build_composite(state) {
    const items = Number(state.items);
    const bins = Number(state.bins);
    const capacity = threads * items;
    const ignore_oob = state.pattern === "oob";
    const in_range = sample => sample >= 0 && sample < bins;
    const rows = [
      { id: "input", align: "start", label: "Current tile · samples by thread", count: capacity, groups: groups(items) },
      { id: "delta", align: "start", label: "Samples contributed by this tile · in bin order", count: bins },
      { id: "bins", align: "start", label: "Running totals · the same shared counters at every step", count: bins },
    ];
    const counts = Array(bins).fill(0);
    const counter_tokens = () => counts.map((count, bin) =>
      token("bin-" + bin, count, "bins", bin, bin % threads, `counters[${bin}] = ${count} across all tiles counted so far.`));
    const phases = [{
      label: "Initialize", description: "histogram_init zeros the shared counters once, before the first tile.", tokens: counter_tokens(),
    }];
    for (let tile = 0; tile < 2; tile += 1) {
      const added = Array(bins).fill(0);
      const source = Array.from({ length: capacity }, (_, index) => {
        const sample = sample_value(tile * capacity + index, bins, state.pattern);
        const valid = in_range(sample);
        if (valid) added[sample] += 1;
        return token("sample-" + index, sample, "input", index, Math.floor(index / items),
          valid ? `Tile ${tile + 1}, thread ${Math.floor(index / items)}, slot ${index % items}: add one to bin ${sample}.`
            : `Tile ${tile + 1}, thread ${Math.floor(index / items)}, slot ${index % items}: sample ${sample} is outside [0, ${bins}) and skipped by ignore_oob=True.`,
          !valid);
      });
      const delta = added.map((count, bin) => {
        const before = counts[bin];
        counts[bin] += count;
        return token("delta-" + bin, count, "delta", bin, bin % threads,
          `Tile ${tile + 1} contributes ${count} to bin ${bin}: ${before} + ${count} = ${counts[bin]}.`);
      });
      const action = state.algorithm === "sort" ? "The sort algorithm adds the length of each in-range run to its bin." :
        "The atomic algorithm increments the bin for each in-range sample.";
      phases.push({ label: `Composite tile ${tile + 1}`, description: action, tokens: [...source, ...delta, ...counter_tokens()] });
    }
    const counted = counts.reduce((sum, count) => sum + count, 0);
    return {
      rows, phases,
      detail: `Two tiles of ${capacity} samples counted into ${bins} shared bins on one block of ${threads} threads${ignore_oob ? " with ignore_oob=True" : ""}.`,
      summary: `Final counts in bin order: [${counts.join(", ")}]. Sum = ${counted}${ignore_oob ? ` (${2 * capacity - counted} out-of-bounds skipped)` : ""}.`,
      caption: "The middle row shows each tile's contribution. histogram_composite updates the shared tensor in place.",
    };
  }

  // Build one display phase per teaching step. Every phase repeats the input
  // sample tokens, so the preserved input row stays visible. Input size and
  // counters per thread are separate controls; the counter choices always
  // give enough output slots for every requested bin.
  function build_histogram(state) {
    const items = Number(state.items);
    const bins = Number(state.bins);
    const bins_per_thread = Number(state.bins_per_thread);
    const capacity = threads * items;
    const ignore_oob = state.pattern === "oob";
    const in_range = sample => sample >= 0 && sample < bins;
    const records = Array.from({ length: capacity }, (_, index) => ({
      index, sample: sample_value(index, bins, state.pattern),
    }));
    const source = records.map(({ index, sample }) => {
      const valid = in_range(sample);
      return token(`source-${index}`, sample, "input", index,
        Math.floor(index / items),
        valid ? `T${Math.floor(index / items)}, local slot ${index % items}: sample ${sample} contributes one count to bin ${sample}. This input is preserved.`
          : `T${Math.floor(index / items)}, local slot ${index % items}: sample ${sample} is outside [0, ${bins}) and skipped by ignore_oob=True. This input is preserved.`,
        !valid);
    });
    const rows = [
      { id: "input", label: "Input samples · blocked payloads · preserved throughout", count: capacity, groups: groups(items) },
      { id: "working", label: state.algorithm === "sort" ? "Private working copy · samples may be sorted here" : "Contributions · one sample from each thread in a teaching round", count: capacity },
    ];
    if (state.algorithm === "sort") rows.push({ id: "runs", label: "Equal-sample run lengths · shown at each run head", count: capacity });
    rows.push(
      { id: "bins", label: "Shared bin counts · positions are bin numbers", count: bins },
      { id: "owners", label: "Bin assigned to each returned local slot · · means padding", count: threads * bins_per_thread, groups: groups(bins_per_thread) },
      { id: "output", label: "Returned counts · striped bin ownership · padding is zero", count: threads * bins_per_thread, groups: groups(bins_per_thread) },
    );
    const histogram = Array(bins).fill(0);
    // Create new counter tokens at each stage. Later updates to histogram
    // must not change the counts already displayed in an earlier phase.
    const bin_tokens = () => histogram.map((count, bin) => token(`bin-${bin}`, count, "bins", bin, bin % threads,
      `Bin ${bin} currently contains ${count} sample${count === 1 ? "" : "s"}.`));
    const phases = [
      { label: "Inputs", description: ignore_oob ? `Input slots hold bin indices in [0, ${bins}) and out-of-bounds sentinels (-1 and ${bins}), which ignore_oob=True skips.` : `All ${capacity} input slots contain valid bin indices in [0, ${bins}).`, tokens: source },
      { label: "Initialize", description: `This call starts all ${bins} bin counters at zero. Reusing scratch does not retain counts from an earlier call.`, tokens: [...source, ...bin_tokens()] },
    ];
    let working = [];
    if (state.algorithm === "atomic") {
      for (let item = 0; item < items; item += 1) {
        for (let thread = 0; thread < threads; thread += 1) {
          const sample = records[thread * items + item].sample;
          if (in_range(sample)) histogram[sample] += 1;
        }
        working = records.map(({ index, sample }) => token(`work-${index}`, sample, "working", index, Math.floor(index / items),
          !in_range(sample) ? `Input position ${index}, sample ${sample}: outside [0, ${bins}), skipped by ignore_oob=True.`
            : `Input position ${index}, sample ${sample}: ${index % items <= item ? "its count has been added" : "its count is still pending"}. Atomic increments to the same bin must not lose updates.`,
          !in_range(sample) || index % items > item, { row: "input", index }));
        phases.push({ label: `Add slot ${item}`, description: `Teaching round ${item + 1}: each thread checks its local slot ${item}${ignore_oob ? " and skips out-of-bounds values" : ""}. Actual atomic updates may occur in a different order.`, tokens: [...source, ...working, ...bin_tokens()] });
      }
    } else {
      working = records.map(({ index, sample }) => token(`work-${index}`, sample, "working", index, Math.floor(index / items),
        `Private copy of input position ${index}; sorting this copy preserves the caller's sample.`, !in_range(sample), { row: "input", index }));
      phases.push({ label: "Private copy", description: "The input-preserving wrapper copies samples before sorting its working items.", tokens: [...source, ...working, ...bin_tokens()] });
      const sorted = records.slice().sort((left, right) => left.sample - right.sample || left.index - right.index);
      working = sorted.map(({ index, sample }, position) => token(`work-${index}`, sample, "working", position, Math.floor(index / items),
        `Working position ${position} holds sample ${sample}, copied from input position ${index}. Equal samples are consecutive; their internal order does not affect counts.`, !in_range(sample), { row: "input", index }));
      phases.push({ label: "Private sort", description: "The sort algorithm groups equal sample values in a private working copy. The input row is unchanged.", tokens: [...source, ...working, ...bin_tokens()] });
      const run_tokens = [];
      for (let begin = 0; begin < sorted.length;) {
        let end = begin + 1;
        while (end < sorted.length && sorted[end].sample === sorted[begin].sample) end += 1;
        const sample = sorted[begin].sample;
        const valid = in_range(sample);
        if (valid) histogram[sample] = end - begin;
        run_tokens.push(token(`run-${begin}`, end - begin, "runs", begin, valid ? sample % threads : 7,
          valid ? `The run of sample ${sample} spans working positions ${begin} through ${end - 1}; its length ${end - begin} is that bin's count.`
            : `The run of out-of-bounds sample ${sample} spans working positions ${begin} through ${end - 1} and is skipped by ignore_oob=True.`,
          !valid, { row: "working", index: begin }));
        begin = end;
      }
      phases.push({ label: "Count runs", description: "Each in-range consecutive run's length gives the count for its bin. Bins with no samples remain zero.", tokens: [...source, ...working, ...run_tokens, ...bin_tokens()] });
    }
    // The renderer groups local slots by thread. Map each striped bin index
    // to its display position. Output slots beyond `bins` are defined zeros;
    // unlike padded input samples, they add no counts.
    const owners = [];
    const output = [];
    for (let thread = 0; thread < threads; thread += 1) {
      for (let item = 0; item < bins_per_thread; item += 1) {
        const bin = thread + item * threads;
        const position = thread * bins_per_thread + item;
        const padding = bin >= bins;
        const count = padding ? 0 : histogram[bin];
        const detail = padding ? `T${thread}, slot ${item}: projected bin ${bin} is beyond bins = ${bins}; this output slot is a defined zero.` :
          `T${thread}, slot ${item} owns bin ${thread} + ${item} * ${threads} = ${bin}, whose count is ${count}. Use striped Store to write it at destination[${bin}].`;
        owners.push(token(`owner-${position}`, padding ? "·" : bin, "owners", position, thread, detail, padding));
        output.push(token(`output-${position}`, count, "output", position, thread, detail, padding,
          padding ? undefined : { row: "bins", index: bin }));
      }
    }
    phases.push({ label: "Striped result", description: `Member t receives bin t + i * ${threads} in local slot i. ${threads * bins_per_thread - bins} output slots beyond bins are defined zeros. Input samples remain unchanged.`, tokens: [...source, ...bin_tokens(), ...owners, ...output] });
    const counted = histogram.reduce((sum, count) => sum + count, 0);
    return {
      rows, phases,
      detail: `${capacity} samples across ${threads} threads; ${bins} bins; ${bins_per_thread} returned counters per thread. Algorithm: ${state.algorithm}${ignore_oob ? "; ignore_oob=True" : ""}.`,
      summary: `Counts in bin order: [${histogram.join(", ")}]. ${ignore_oob ? `${counted} in-range samples counted; ${capacity - counted} out-of-bounds skipped.` : `Sum = ${capacity}, one contribution per input sample.`}`,
      notes: [
        "The bin count and counters per thread are compile-time controls. Eight times counters per thread must cover every bin in this teaching block.",
        "Returned counters use striped ownership: bin = thread rank + local slot * block size. Output padding is zero; it is safe to read but is outside the requested bin range.",
        "With ignore_oob=False, every input slot must be in [0, bins), and padding with zero adds to bin zero. Pass ignore_oob=True to skip samples below zero or at least bins.",
        "histogram returns fresh counts. Switch to Shared bins across two tiles to see histogram_composite add directly to running totals.",
        "Atomic rounds and sort/run stages explain the algorithms. They are not a trace of GPU scheduling, exact CUB instructions, or relative performance.",
      ],
      caption: "One complete one-dimensional block with eight teaching threads. Inputs may be ThreadData or supported CuTe register payloads. All return fresh counter payloads. Select a value to inspect it; arrow keys move between values.",
    };
  }

  window.CoopExplorer.register("histogram", {
    title: "Count samples into bins", eyebrow: "One-tile counts and running totals", defaultAlgorithm: "atomic",
    algorithms: [
      { id: "atomic", label: "Atomic increments", tag: "algorithm=atomic" },
      { id: "sort", label: "Sort and count runs", tag: "algorithm=sort" },
    ],
    controls: [
      { id: "mode", label: "Counting mode", value: "one", choices: [choice("one", "One tile, striped result"), choice("composite", "Shared bins across two tiles")] },
      { id: "items", label: "Samples per thread", value: "2", choices: ["1", "2", "4"] },
      { id: "bins", label: "Bins", value: "13", choices: ["1", "5", "8", "13", "16"] },
      { id: "bins_per_thread", label: "Counters per thread", value: "2", hidden: state => state.mode === "composite", choices: state => Array.from({ length: 4 - Math.ceil(Number(state.bins) / threads) }, (_, index) => String(index + Math.ceil(Number(state.bins) / threads))) },
      { id: "pattern", label: "Samples", value: "mixed", choices: [choice("mixed", "Mixed bins"), choice("oob", "With sentinels (ignore_oob=True)"), choice("hot", "Mostly one bin"), choice("zero", "All in bin zero")] },
    ],
    build: state => state.mode === "composite" ? build_composite(state) : build_histogram(state),
  });
})();
