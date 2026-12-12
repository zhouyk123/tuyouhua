"""Fused validation loss for the model's copy-sink mixture over the real GPT-2 vocabulary."""

import torch
import triton
import triton.language as tl


@triton.jit
def _softcap(raw):
    return 23.46 * tl.sigmoid((raw.to(tl.float32) + 5.0) / 7.5)


@triton.jit
def copy_sink_nll(raw, targets, copy_target, sink_mass, gate_scale, output,
                  previous, pair_bits, canonical: tl.constexpr, columns: tl.constexpr, copy_column: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    row_start = row.to(tl.int64) * columns
    lanes = tl.arange(0, tile)
    mass = tl.full((tile,), 0.0, tl.float32)
    if canonical:
        pair_row = pair_bits + tl.load(previous + row).to(tl.int64) * (columns // 8)
    # The copy column follows the real GPT-2 IDs and is normalized separately.
    for start in range(0, copy_column, tile):
        index = start + lanes
        valid = index < copy_column
        values = tl.load(raw + row_start + index, mask=valid, other=0)
        weights = tl.exp(_softcap(values) - 23.0)
        if canonical:
            bits = tl.load(pair_row + index // 8, mask=valid, other=0)
            weights *= tl.where(((bits >> (index % 8)) & 1) != 0, 0.0625, 1.0)
        mass += tl.where(valid, weights, 0.0)
    log_partition = 23.0 + tl.log(tl.sum(mass, axis=0))
    target = tl.load(targets + row)
    target_logit = _softcap(tl.load(raw + row_start + target))
    if canonical:
        bits = tl.load(pair_row + target // 8)
        target_logit -= tl.where(((bits >> (target % 8)) & 1) != 0, 2.772588722239781, 0.0)
    copy_logit = _softcap(tl.load(raw + row_start + copy_column))
    alpha = tl.load(gate_scale) * tl.sigmoid(copy_logit - log_partition)
    language_mass = tl.exp(target_logit - log_partition)
    probability = language_mass * (1.0 - alpha * (1.0 - tl.load(sink_mass + row)))
    probability += alpha * tl.load(copy_target + row)
    tl.store(output + row, -tl.log(tl.maximum(probability, 1.0e-30)))


def fused_copy_sink_nll(raw, targets, copy_target, sink_mass, gate_scale, copy_column, previous=None, pair_bits=None):
    output = torch.empty(raw.shape[0], device=raw.device, dtype=torch.float32)
    copy_sink_nll[(raw.shape[0],)](raw.contiguous(), targets.contiguous(), copy_target.contiguous(),
                                  sink_mass.contiguous(), gate_scale, output,
                                  previous, pair_bits, pair_bits is not None, raw.shape[1], copy_column, 4096, num_warps=4)
    return output
