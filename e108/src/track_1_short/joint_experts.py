"""Train bounded corrections to the effective weights of a probability chain."""

import math

import torch
import torch.distributed as dist

JOINT_SELECTOR = "suffix-support-competition-v1"
SCALES = (0.0, 0.5, 1.0)
FEATURE_COUNT = 7


def document_age(tokens, segment_size):
    idx = torch.arange(tokens.numel(), device=tokens.device)
    starts = (idx % segment_size == 0) | (tokens == 50_256)
    return idx - torch.where(starts, idx, 0).cummax(0).values


def _features(age, groups, corpus_experts, bins, group_count):
    age = age.float().clamp_max(1024).log1p() / math.log1p(1024) - 0.5
    age = age[:, None].expand_as(groups)
    available = groups < group_count
    support = torch.where(
        available & (groups < corpus_experts * bins),
        groups.remainder(bins).float() / (bins - 1) - 0.5,
        0.0,
    )
    corpus_live = available[:, :corpus_experts]
    corpus_bins = groups[:, :corpus_experts].remainder(bins).float()
    adjacent_live = corpus_live[:, 1:] & corpus_live[:, :-1]
    bin_drop = (corpus_bins[:, :-1] - corpus_bins[:, 1:]).clamp(0, 8) / 8
    retention = torch.zeros_like(support)
    retention[:, 1:corpus_experts] = torch.where(adjacent_live, 1 - bin_drop, 0.0)

    orders = torch.arange(1, corpus_experts + 1, device=groups.device)
    longest_order = torch.where(corpus_live, orders, 0).amax(dim=-1, keepdim=True)
    alternatives = longest_order.expand_as(groups).clone()
    alternatives[:, :corpus_experts] -= orders
    longer_support = alternatives.clamp_min(0).float() / corpus_experts
    document_coverage = available[:, corpus_experts + 1:].sum(dim=-1, keepdim=True).float()
    document_coverage /= max(1, groups.shape[1] - corpus_experts - 1)
    return torch.stack((torch.ones_like(support), age, support, age * support, retention,
                        longer_support, document_coverage.expand_as(groups)), dim=-1)


def chain_weights(conditional):
    """Return the neural weight and each expert's effective chain weight."""
    survival = (1 - conditional).flip(-1).cumprod(-1).flip(-1)
    after = torch.cat((survival[:, 1:], torch.ones_like(survival[:, :1])), dim=-1)
    return torch.cat((survival[:, :1], conditional * after), dim=-1)


def _corrected_weights(prior, offset):
    neural = prior[:, :1]
    experts = prior[:, 1:] * offset.exp()
    weights = torch.cat((neural, experts), dim=-1)
    return weights / weights.sum(dim=-1, keepdim=True)


def joint_weights(conditional, groups, age, correction, corpus_experts, bins, group_count):
    features = _features(age, groups, corpus_experts, bins, group_count)
    offset = (features * correction).sum(dim=-1)
    return _corrected_weights(chain_weights(conditional), offset)


def joint_probability(neural, experts, conditional, groups, age, correction, corpus_experts, bins, group_count):
    weights = joint_weights(conditional, groups, age, correction, corpus_experts, bins, group_count)
    return weights[:, 0] * neural.double() + (weights[:, 1:] * experts).sum(dim=-1)


@torch.no_grad()
def fit_joint_experts(training_neural, training_experts, training_conditional, training_groups,
                      training_age, tokens_per_step, corpus_experts, bins, group_count, rank=0, steps=32):
    """Fit on training steps and select shrinkage on disjoint training steps."""
    rows, expert_count = training_experts.shape
    step_count, extra = divmod(rows, tokens_per_step)
    if extra or step_count < 4:
        raise ValueError("The selector requires at least four complete training steps")
    device = training_neural.device
    train_steps = torch.tensor([step for step in range(step_count) if step % 4 != 3], device=device)
    select_steps = torch.tensor(list(range(3, step_count, 4)), device=device)


    prior = chain_weights(training_conditional)
    correction = torch.zeros((expert_count, FEATURE_COUNT), device=device)
    moments = torch.zeros_like(correction)
    squares = torch.zeros_like(correction)

    def paired_rows(indices):
        feature = _features(training_age[indices], training_groups[indices], corpus_experts, bins, group_count)
        likelihood = torch.cat((training_neural[indices, None], training_experts[indices]), dim=-1)
        return feature, likelihood, prior[indices]

    distributed = dist.is_initialized()
    world = dist.get_world_size() if distributed else 1
    groups = 4 // world
    group_size = tokens_per_step // groups
    generators = [torch.Generator(device=device).manual_seed(740_011 + rank * groups + i)
                  for i in range(groups)]
    for step in range(1, steps + 1):
        indices = []
        for i, generator in enumerate(generators):
            sample = torch.randint(train_steps.numel() * group_size, (8192,), device=device, generator=generator)
            indices.append(train_steps[sample // group_size] * tokens_per_step + i * group_size + sample % group_size)
        idx = torch.cat(indices)
        feature, likelihood, initial = paired_rows(idx)
        weights = _corrected_weights(initial, (feature * correction).sum(dim=-1))
        mixture = (weights * likelihood).sum(dim=-1, keepdim=True).clamp_min(1e-30)
        grad = (weights[:, 1:] * (1 - likelihood[:, 1:] / mixture)).float()
        grad = (grad[:, :, None] * feature).mean(dim=0)
        if distributed:
            dist.all_reduce(grad)
            grad /= world
        grad.add_(correction, alpha=0.01)
        moments.lerp_(grad, 0.1)
        squares.mul_(0.99).addcmul_(grad, grad, value=0.01)
        denom = squares.sqrt() / math.sqrt(1 - 0.99 ** step) + 1e-8
        correction.addcdiv_(moments, denom, value=-0.04 / (1 - 0.9 ** step)).clamp_(-1.5, 1.5)

    select_rows = (select_steps[:, None] * tokens_per_step
                   + torch.arange(tokens_per_step, device=device)).flatten()
    held_training_loss = torch.zeros(len(SCALES), device=device, dtype=torch.float64)
    for idx in select_rows.split(32_768):
        feature, likelihood, initial = paired_rows(idx)
        offset = (feature * correction).sum(dim=-1)
        for i, scale in enumerate(SCALES):
            weights = _corrected_weights(initial, scale * offset)
            p = (weights * likelihood).sum(dim=-1)
            held_training_loss[i] -= p.clamp_min(1e-30).log().sum()
    if distributed:
        dist.all_reduce(held_training_loss)
    held_training_loss /= world * select_rows.numel()
    losses = held_training_loss.tolist()
    chosen = min(range(len(SCALES)), key=losses.__getitem__)
    evidence = dict(
        method=JOINT_SELECTOR,
        selector_train_rows=world * train_steps.numel() * tokens_per_step,
        training_holdout_rows=world * select_rows.numel(),
        training_holdout_nll=losses,
        shrinkage_grid=SCALES,
        selected_scale=SCALES[chosen],
        adam_steps=steps,
    )
    return correction * SCALES[chosen], evidence
