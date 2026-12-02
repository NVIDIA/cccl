# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Decode 128 runs in windows of 256 values, one window in each block, decode
one window two other ways, and decode a tile of 32 runs."""

from __future__ import annotations

# tile-run_length_decode-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

RUNS = 128


@ct.kernel
def decode_kernel(values, lengths, decoded):
    run_values = ct.load(values, index=(0,), shape=(RUNS,))
    run_lengths = ct.load(lengths, index=(0,), shape=(RUNS,))
    window = ct.bid(0)
    piece = coop.run_length_decode(
        run_values,
        run_lengths,
        decoded_items=256,
        decoded_window_offset=window * 256,
    )
    ct.store(decoded, index=(window,), tile=piece)
    # tile-run_length_decode-kernel-end


@ct.kernel
def variants_kernel(values, lengths, start, first_out, tail_out, offsets_out):
    run_values = ct.load(values, index=(0,), shape=(RUNS,))
    run_lengths = ct.load(lengths, index=(0,), shape=(RUNS,))
    # tile-run_length_decode-calls-begin
    first = coop.run_length_decode(run_values, run_lengths, decoded_items=256)
    tail, offsets = coop.run_length_decode_with_offsets(
        run_values, run_lengths, decoded_items=256, decoded_window_offset=start
    )
    # tile-run_length_decode-calls-end
    ct.store(first_out, index=(0,), tile=first)
    ct.store(tail_out, index=(0,), tile=tail)
    ct.store(offsets_out, index=(0,), tile=offsets)


# tile-run_length_decode-small-begin
@ct.kernel(num_worker_warps=1)
def small_kernel(values, lengths, decoded):
    run_values = ct.load(values, index=(0,), shape=(32,))
    run_lengths = ct.load(lengths, index=(0,), shape=(32,))
    piece = coop.run_length_decode(run_values, run_lengths, decoded_items=64)
    ct.store(decoded, index=(0,), tile=piece)
    # tile-run_length_decode-small-end


def main():
    import torch

    stream = torch.cuda.current_stream()
    # Run i holds the value i + 1. The first 120 runs have 1 to 9 items and
    # the last 8 have none, so the runs stand for 591 values.
    run_values = [i + 1 for i in range(RUNS)]
    run_lengths = [i % 9 + 1 if i < 120 else 0 for i in range(RUNS)]
    sequence = [
        value
        for value, count in zip(run_values, run_lengths)
        for _ in range(count)
    ]
    # Where each value is in its own run, counted from 0.
    within = [place for count in run_lengths for place in range(count)]
    values = torch.tensor(run_values, device="cuda", dtype=torch.int32)
    lengths = torch.tensor(run_lengths, device="cuda", dtype=torch.uint32)

    # Three blocks decode 768 positions: the 591 values, then zeros.
    decoded = torch.empty(3 * 256, device="cuda", dtype=torch.int32)
    ct.launch(stream, (3, 1, 1), decode_kernel, (values, lengths, decoded))
    assert decoded.tolist() == sequence + [0] * (768 - len(sequence))

    start = 500
    first = torch.empty(256, device="cuda", dtype=torch.int32)
    tail = torch.empty_like(first)
    offsets = torch.empty(256, device="cuda", dtype=torch.uint32)
    ct.launch(
        stream,
        (1, 1, 1),
        variants_kernel,
        (values, lengths, start, first, tail, offsets),
    )
    assert first.tolist() == sequence[:256]
    # 91 values are left from position 500 on. The other 165 positions hold
    # 0, with the largest uint32 as their offset.
    padding = 256 - len(sequence[start:])
    assert tail.tolist() == sequence[start:] + [0] * padding
    assert offsets.tolist() == within[start:] + [2**32 - 1] * padding

    small_values = values[:32].clone()
    small_lengths = lengths[:32].clone()
    small = torch.empty(64, device="cuda", dtype=torch.int32)
    ct.launch(
        stream, (1, 1, 1), small_kernel, (small_values, small_lengths, small)
    )
    assert small.tolist() == sequence[:64]
    print(decoded[:6].tolist(), tail[:6].tolist(), offsets[:6].tolist())


if __name__ == "__main__":
    main()
