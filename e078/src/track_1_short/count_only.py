"""Bypass candidate indices when only complete corpus counts and document experts are used."""
import numpy as np
import torch
import torch.distributed as dist


class CountOnlyTraining:
    def __init__(self, files, schedule, rank, world, device, lookahead):
        size = max(n for n, _ in schedule)
        self.empty = torch.zeros((size, 3), dtype=torch.int32, device=device)
        self.host = np.zeros((size, 9), dtype=np.int32)
        self.index = self

    def planned_shards(self):
        return 0

    def start(self):
        pass

    def submit(self, step, batch):
        if step in self.mix.steps:
            self.mix.put(step, self.host[:batch.inputs.numel()])

    def rows(self, step, n):
        return self.empty[:n]


class CountOnlyEvaluation:
    def __init__(self, train_files, val_files, chunk, total, group, build_cpus, lookup_cpus, **_):
        self.chunk = chunk
        self.offsets = range(dist.get_rank(group) * chunk, total, dist.get_world_size(group) * chunk)
        self.empty = np.zeros((chunk, 9), dtype=np.int32)
        self.built = None

    def start(self, after):
        pass

    def lookup(self, lower, prefix):
        pass

    def rows(self):
        return [self.empty] * len(self.offsets)
