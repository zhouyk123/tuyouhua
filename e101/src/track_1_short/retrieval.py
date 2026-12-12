"""Exact-match retrieval: each position sees the next tokens that followed its context before.

Training rows come from a StreamIndex, strictly causal in the token stream: at the start of training it plans every
step's documents and resolves each step's rows, from the documents of earlier steps, in phases ahead of training.
Validation rows come from a SlotIndex over the configured training shards, built on the clock by rank 0 while training runs.
The validation thread looks up each rank's chunks for the final evaluation.

A row is a cell (the match length bucket, and bins of the matches' total count and of the top token's share of it)
and the top two next tokens with their counts (token | count << 16, 0 if none); all zero where nothing matched.
"""
import glob
import os
import shutil
import subprocess
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import numpy as np
import torch
import torch.distributed as dist
from exact_match import CELLS as RET_CELLS, SlotIndex, StreamIndex
from track_1_short.course import course_train_shards

VAL_BUILD_THREADS = int(os.environ.get("AI_BUILD_THREADS", "24"))  # rank 0's validation index build, on cores every rank sets aside

@dataclass(frozen=True)
class CpuPlan:
    main: set[int]          # the main thread's core, its own from step 1
    rest: set[int]          # every other thread of this rank from step 1 (NCCL, gloo, loaders, the online index)
    val_build: list[int]    # this rank's share of the cores rank 0's validation index build runs on
    val_lookup: list[int]   # this rank's validation lookups, after training


def pin_cpus(local_rank: int, world_size: int) -> CpuPlan:
    """Each rank gets an equal share of the physical cores local to its GPU (within the allowed set: Slurm hands out
    arbitrary CPU ids), and is pinned to it before the process group starts, so every thread inherits it. Its last
    cores run rank 0's validation index build, one thread per core; after training both hyperthreads of every core but
    the first run this rank's validation lookups. From step 1 the main thread has the first core to itself."""
    cpulist = lambda path: {c for r in open(path).read().split(",") for a, _, b in [r.partition("-")] for c in range(int(a), int(b or a) + 1)}
    allowed = os.sched_getaffinity(0)
    cores = lambda cpus: sorted({frozenset(cpulist(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")) & allowed
                                 for c in cpus}, key=min)
    try:
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"], text=True,
        ).splitlines()
        device_buses = dict(tuple(part.strip().lower() for part in entry.split(",")) for entry in devices)
        local = []
        for index in range(torch.cuda.device_count()):
            uuid = str(torch.cuda.get_device_properties(index).uuid).lower().removeprefix("gpu-")
            domain, bus, device = device_buses["gpu-" + uuid].split(":")
            address = f"{int(domain, 16):04x}:{bus}:{device}"
            local.append(frozenset(cpulist(f"/sys/bus/pci/devices/{address}/local_cpulist")) & allowed)
    except (AttributeError, FileNotFoundError, KeyError, ValueError, subprocess.CalledProcessError):
        local = [frozenset(allowed)] * torch.cuda.device_count()
    if min(len(cores(cpus)) / local.count(cpus) for cpus in local) < 2:  # too few allowed cores near some GPU: ignore locality
        local = [frozenset(allowed)] * len(local)
    near = cores(local[local_rank])
    k, n = local[:local_rank].count(local[local_rank]), local.count(local[local_rank])
    mine = near[k * len(near) // n:(k + 1) * len(near) // n]
    building_hints = any(int(os.environ.get(k, "1")) for k in ("AI_FULL_SHARDS", "AI_LOW_SHARDS"))
    spare = -(-VAL_BUILD_THREADS // world_size) if building_hints else 0
    outside = cores(allowed.difference(*local))
    if spare and len(outside) >= world_size * spare:
        start = local_rank * spare
        val_build = [min(core) for core in outside[start:start + spare]]
    else:
        val_build = [min(core) for core in mine[-spare:]] if spare and len(mine) - spare >= 2 else []
        mine = mine[:len(mine) - len(val_build)]
    val_lookup = sorted(set().union(*mine[1:])) or sorted(mine[0])
    os.sched_setaffinity(0, set().union(*mine))
    return CpuPlan(main=set(mine[0]), rest=set().union(*mine[1:]) or set(mine[0]), val_build=val_build, val_lookup=val_lookup)


def pin_threads(plan: CpuPlan, child: int | None):
    """At step 1: the main thread to its own core, every other thread but the validation index's pools (pinned
    already) and the forked `child` process, if any, to the rest."""
    for tid in map(int, os.listdir("/proc/self/task")):
        try:
            if not open(f"/proc/self/task/{tid}/comm").read().startswith("slotindex-"):
                os.sched_setaffinity(tid, plan.main if tid == threading.get_native_id() else plan.rest)
        except (ProcessLookupError, FileNotFoundError):
            pass
    if child:
        try:
            os.sched_setaffinity(child, plan.rest)
        except ProcessLookupError:
            pass


class OnlineCache:
    """Training rows, resolved on the clock ahead of training into a pinned ring allocated before the clock (a
    cudaHostAlloc on the clock holds the driver lock). A step's job is submitted when the loader fetches its batch, at
    most `lookahead` steps before the step trains, so a ring deeper than that never rewrites a slot whose step is still
    to train; a slot is rewritten only after its previous H2D retired (one event per slot)."""
    def __init__(self, files, schedule, rank, world, device, lookahead):
        self.groups = 4 // world
        self.logical_ranks = range(rank * self.groups, (rank + 1) * self.groups)
        self.index_args = (sorted(glob.glob(files)), schedule)
        self.rank = rank
        self.index = None
        self.opened = None
        self.builder = ThreadPoolExecutor(max_workers=1)
        self.worker = ThreadPoolExecutor(max_workers=1, initializer=torch.cuda.set_device, initargs=(device,))
        self.ring = torch.zeros((lookahead + 2, max(n for n, _ in schedule) * self.groups, 3), dtype=torch.int32, pin_memory=True)
        self.uploaded = [torch.cuda.Event() for _ in range(len(self.ring))]
        self.device = device
        self.jobs = {}  # step -> its rows' future, from fetch until the step trains
        self.step0 = None
        # Ordered as key lengths 2, 6, 3. A pending index blocks on the formal clock.
        self.hint_from = dict(zip((2, 6, 3), map(int, os.environ["HINT_STEPS"].split(",")), strict=True))
        if not 0 < self.hint_from[2] <= self.hint_from[6] <= self.hint_from[3] <= len(schedule):
            raise ValueError("HINT_STEPS must be ordered 2-, 6-, 3-token activation steps within the run")
        self.waits = {}
        self.digests = [dict(inputs=0, targets=0, hints=0) for _ in self.logical_ranks]
        self.worker_build = ThreadPoolExecutor(max_workers=self.groups)

    def start(self):
        self.opened = [self.worker_build.submit(StreamIndex, *self.index_args, r, 4)
                       for r in self.logical_ranks]
        self.ready = self.builder.submit(self._build)

    def _build(self):
        streams = [job.result() for job in self.opened]
        self.index = streams[0]
        jobs = [self.worker_build.submit(index.build) for index in streams]
        for job in jobs:
            job.result()

    def active(self, cache, step):
        if step < self.hint_from[cache.key]:
            return False
        if cache.key not in self.waits:
            started = time.perf_counter()
            cache.built.result()
            wait = time.perf_counter() - started
            self.waits[cache.key] = dict(first_step=step, wait_seconds=wait)
            print(f"rank={self.rank} index={cache.key} first_step={step} wait={wait:.4f}s", flush=True)
        return True

    def submit(self, step, batch):
        """ScheduledBatches' fetch hook: `batch.docs` is the loader's (shard tokens, every rank's document starts, ends)."""
        for digest, part in zip(self.digests, batch.targets_cpu.chunk(self.groups)):
            digest["targets"] = zlib.crc32(part.numpy(), digest["targets"])
        self.jobs[step] = self.worker.submit(self._rows, step, *batch.docs, batch.inputs_cpu)

    def _rows(self, step, tokens, starts, ends, inputs):
        x = inputs.astype(np.uint16)  # per position the longest match of the 6-, 3- and 2-token indexes
        lower = [(source, cache) for source, cache in self.lower if self.active(cache, step)]
        if self.active(self.full, step):
            rows = np.zeros((len(x), 9), dtype=np.int32)
            self.full.index.query_into(x, len(x) // self.groups, rows, 0)
        else:
            rows = np.concatenate([job.result().rows(step, len(tokens), starts, ends) for job in self.opened])
        for source, cache in lower:
            cache.index.query_into(x, len(x) // self.groups, rows, RET_CELLS * source)
        for group, digest in enumerate(self.digests):
            width = len(x) // self.groups
            part = slice(group * width, (group + 1) * width)
            digest["inputs"] = zlib.crc32(x[part], digest["inputs"])
            digest["hints"] = zlib.crc32(rows[part], digest["hints"])
        if self.mix is not None:
            self.mix.put(step, rows)
        i = step % len(self.ring)
        self.uploaded[i].synchronize()
        slot = self.ring[i, :len(rows)]
        slot.numpy()[:] = rows[:, :3]
        return slot

    def rows(self, step, n):
        """This step's rows on the device. Zero during warmup (no jobs) and at step 0: nothing was trained before it, so
        its rows are only checked to be empty, once step 1's are taken."""
        job = self.jobs.pop(step, None)
        if job is None or step == 0:
            self.step0 = job
            return torch.zeros((n, 3), dtype=torch.int32, device=self.device)
        if step == 1:
            assert not self.step0.result().any(), "step 0 has retrieval matches"
        rows = job.result().to(self.device, non_blocking=True)  # the job also checks the loader's documents against the plan
        self.uploaded[step % len(self.ring)].record()
        return rows

class ValidationCache:
    """Validation rows from one SlotIndex over the configured training shards, a table in /dev/shm shared by the ranks.

    On the clock rank 0 creates the table and faults in its build memory, and the other ranks open it.
    While training runs, rank 0 builds it on threads pinned to the `build_cpus` every rank sets aside. After
    the prefix read each rank looks up just the `chunk`-token validation chunks it evaluates, on its `lookup_cpus`.
    """
    def __init__(self, train_files, val_files, chunk, total, group, build_cpus, lookup_cpus, exclude=0, key=6, shards=None):
        files = course_train_shards(train_files)[exclude:][:shards]
        self.key = key
        self.chunk, self.group = chunk, group
        self.rank, world = dist.get_rank(group), dist.get_world_size(group)
        self.offsets = range(self.rank * chunk, total, world * chunk)
        path = [f"/dev/shm/exact-match-{uuid.uuid4().hex}"]
        dist.broadcast_object_list(path, src=0, group=group)
        cpus = [None] * world
        dist.all_gather_object(cpus, sorted(build_cpus), group=group)
        self.plan = (path, files, sum(cpus, [])[:VAL_BUILD_THREADS], lookup_cpus, key)
        self.worker = ThreadPoolExecutor(max_workers=1)

    def _allocate(self):
        path, files, cpus, lookup_cpus, key = self.plan
        group = self.group
        if self.rank == 0:
            self.index = SlotIndex.create(path[0], files, VAL_BUILD_THREADS, cpus, lookup_cpus, key)
        dist.barrier(group)
        if self.rank != 0:
            self.index = SlotIndex.attach(path[0], lookup_cpus, key)
        dist.barrier(group)
        if self.rank == 0 and not os.environ.get("VAL_INDEX_PERSIST"):
            os.unlink(path[0])
        self.persist_source = path[0] if self.rank == 0 and os.environ.get("VAL_INDEX_PERSIST") else None


    def start(self, after):
        """During training, once `after` (a future) is done: rank 0 builds the table."""
        self.built = self.worker.submit(self._build, after)

    def _build(self, after):
        if after is not None:
            after.result()
        self._allocate()
        if self.rank == 0:
            t = time.perf_counter()
            self.index.build()
            print(f"validation index built in {time.perf_counter() - t:.2f} s", flush=True)
            if self.persist_source:
                target = os.environ["VAL_INDEX_PERSIST"]
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(self.persist_source, target)
                os.unlink(self.persist_source)
                print(f"validation index persisted to {target}", flush=True)
        dist.barrier(self.group)
        self.ready_at = time.perf_counter()
        if self.rank == 0:
            self.index.release()

    def lookup(self, lower, prefix):
        """Use the timed prefix read for this rank's evaluation-only lookups."""
        def rows():
            inputs = prefix.result()[:-1]
            chunks = np.zeros((len(self.offsets), self.chunk), dtype=np.uint16)
            for chunk, off in zip(chunks, self.offsets, strict=True):
                valid = inputs[off:off + self.chunk]
                chunk[:len(valid)] = valid
            tokens = chunks.reshape(-1)
            out = np.zeros((len(tokens), 9), dtype=np.int32)
            self.index.query_into(tokens, self.chunk, out, 0)
            for source, cache in lower:  # then the 3- and 2-token indexes, into the rows still empty
                cache.built.result()
                cache.index.query_into(tokens, self.chunk, out, RET_CELLS * source)
            return np.split(out, len(self.offsets))
        self.looked_up = self.worker.submit(rows)

    def rows(self):
        """Wait for the build and the lookup: the rows of each of this rank's validation chunks."""
        self.built.result()
        return self.looked_up.result()


def mix_q(rows, targets):  # the target's share of the row's candidate counts
    tok, cnt = rows[:, 1:] & 0xFFFF, (rows[:, 1:] >> 16).float()
    return (cnt * (tok == targets[:, None]).float()).sum(1) / cnt.sum(1).clamp_min(1.0)


def rows_part(cell, q):  # the hint rows' link of the chain: q, weighted by the row's tagged cell
    return [(q, torch.where(cell % RET_CELLS > 0, cell, torch.full_like(cell, -1)), 4 * RET_CELLS)]


class FitRows:  # the kept fit steps' rows (pinned as they are looked up), then their cells and target shares
    def __init__(self, steps, max_tokens, device):
        self.steps, self.device, self.n, self.jobs = steps, device, 0, {}
        self.cell = torch.zeros(len(steps) * max_tokens, dtype=torch.int64, device=device)
        self.q = torch.zeros(len(steps) * max_tokens, device=device)
        self.pinned = torch.zeros((len(steps), max_tokens, 9), dtype=torch.int32, pin_memory=True)

    def put(self, step, rows):
        if step in self.steps:
            slot = self.pinned[self.steps.index(step), :len(rows)]
            slot.numpy()[:] = rows
            self.jobs[step] = slot

    def collect(self, step, targets):
        rows = self.jobs.pop(step).to(self.device, non_blocking=True)
        n = len(rows)
        self.cell[self.n:self.n + n] = rows[:, 0].long()
        self.q[self.n:self.n + n] = mix_q(rows, targets)
        self.n += n
