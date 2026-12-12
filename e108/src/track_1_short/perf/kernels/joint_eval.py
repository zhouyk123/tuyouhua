"""Reduce the validation mixture without materializing the expert features."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _multiply(left, right):
    return left * right


@triton.jit
def _mixture_nll(neural, experts, conditional, groups, ages, correction, output,
                 rows: tl.constexpr, expert_count: tl.constexpr, corpus_experts: tl.constexpr,
                 bins: tl.constexpr, group_count: tl.constexpr, age_scale: tl.constexpr, document_experts: tl.constexpr,
                 row_tile: tl.constexpr, expert_tile: tl.constexpr):
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    col = tl.arange(0, expert_tile)
    valid_row = row < rows
    valid_col = col < expert_count
    valid = valid_row[:, None] & valid_col[None, :]
    offset = row[:, None] * expert_count + col[None, :]
    group = tl.load(groups + offset, valid, other=group_count)
    previous = tl.load(groups + offset - 1, valid & (col[None, :] > 0), other=group_count)
    available = group < group_count
    corpus = col[None, :] < corpus_experts
    corpus_live = available & corpus
    age = tl.load(ages + row, valid_row, other=0).to(tl.float32)
    age = tl.log(1.0 + tl.minimum(age, 1024.0)) * age_scale - 0.5
    group_bin = (group % bins).to(tl.float32)
    previous_bin = (previous % bins).to(tl.float32)
    has_corpus_support = available & (group < corpus_experts * bins)
    support = tl.where(has_corpus_support, group_bin / (bins - 1) - 0.5, 0.0)
    retention = tl.where(corpus_live & (col[None, :] > 0) & (previous < group_count),
                         1.0 - tl.minimum(tl.maximum(previous_bin - group_bin, 0.0), 8.0) / 8.0,
                         0.0)
    longest = tl.max(tl.where(corpus_live, col[None, :] + 1, 0), axis=1)
    longer = longest[:, None] - tl.where(corpus, col[None, :] + 1, 0)
    longer_support = tl.maximum(longer, 0).to(tl.float32) / corpus_experts
    coverage = tl.sum((available & (col[None, :] > corpus_experts)).to(tl.float32), axis=1)
    coverage /= document_experts

    feature_base = correction + col * 7
    adjustment = tl.load(feature_base, valid_col, other=0)[None, :]
    adjustment = adjustment + age[:, None] * tl.load(feature_base + 1, valid_col, other=0)[None, :]
    adjustment = adjustment + support * tl.load(feature_base + 2, valid_col, other=0)[None, :]
    adjustment = adjustment + age[:, None] * support * tl.load(feature_base + 3, valid_col, other=0)[None, :]
    adjustment = adjustment + retention * tl.load(feature_base + 4, valid_col, other=0)[None, :]
    adjustment = adjustment + longer_support * tl.load(feature_base + 5, valid_col, other=0)[None, :]
    adjustment = adjustment + coverage[:, None] * tl.load(feature_base + 6, valid_col, other=0)[None, :]

    gate = tl.load(conditional + offset, valid, other=0).to(tl.float32)
    next_gate = tl.load(conditional + offset + 1,
                        valid_row[:, None] & (col[None, :] + 1 < expert_count), other=0).to(tl.float32)
    after = tl.associative_scan(1.0 - next_gate, 1, _multiply, reverse=True)
    expert_weight = gate * after * tl.exp(adjustment)
    neural_weight = tl.sum(tl.where(col[None, :] == 0, (1.0 - gate) * after, 0.0), axis=1)
    expert_probability = tl.load(experts + offset, valid, other=0).to(tl.float32)
    expert_mass = tl.sum(expert_weight * expert_probability, axis=1)
    neural_mass = neural_weight * tl.load(neural + row, valid_row, other=0)
    normalizer = neural_weight + tl.sum(expert_weight, axis=1)
    probability = (neural_mass + expert_mass) / normalizer
    tl.store(output + row, -tl.log(tl.maximum(probability, 1.0e-30)), valid_row)


def joint_nll(neural, experts, conditional, groups, ages, correction, corpus_experts, bins, group_count):
    """Apply the same fitted mixture as the reference checkpoint evaluator."""
    rows, expert_count = experts.shape
    nll = torch.empty_like(neural, dtype=torch.float32)
    row_tile = 32
    _mixture_nll[(triton.cdiv(rows, row_tile),)](
        neural.contiguous(), experts.contiguous(), conditional.contiguous(), groups.contiguous(),
        ages.contiguous(), correction.contiguous(), nll, rows, expert_count, corpus_experts,
        bins, group_count, 1.0 / math.log1p(1024), max(1, expert_count - corpus_experts - 1),
        row_tile, triton.next_power_of_2(expert_count),
        enable_fp_fusion=False,
    )
    return nll
