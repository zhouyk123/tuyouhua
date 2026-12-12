#!/usr/bin/env python3
"""Offline single-Hopper inference and ordered 10M verification for the trained retrieval model.

Both generation and verification use the saved neural weights and chain gate. They rebuild
the three indexes exclusively from the specified FineWeb training shards.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = Path("/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B")
CHUNK = 208_384
TARGETS = 10_000_000
VAL_SHA = "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640"


def activate_runtime(model_dir):
    source = next((p for p in (ROOT, model_dir.parent / "source")
                   if (p / "track_1_short").is_dir()), None)
    if source is None:
        raise FileNotFoundError("Missing packaged training modules")
    sys.path.insert(0, str(source))
    if "torch" in sys.modules:
        return
    runtime = next((p for p in (model_dir.parent / "runtime", source.parent / "assets/runtime",
                                model_dir.parents[2] / "assets/runtime")
                    if (p / "py/torch").is_dir()), None)
    if runtime:
        from runtime import activate
        if (runtime / "cuda13").is_dir():
            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
                [str(runtime / "cuda13"), os.environ.get("LD_LIBRARY_PATH", "")])
        activate(runtime)


def build_indexes(files, cfg, fit, temp):
    from exact_match import SlotIndex
    from track_1_short.retrieval import RET_CELLS
    cpus = sorted(os.sched_getaffinity(0))
    threads = int(cfg["build_threads"])
    exclude = int(fit["exclude"])
    widths = [int(cfg["full_shards"]), int(cfg["lower_shards"]), int(cfg["lower_shards"])]
    # The order of candidate backoff below is 6, 3, 2. Training builds in the
    # reverse order, but each index is a deterministic function of its own inputs.
    result = []
    for key, width, tag in zip((6, 3, 2), widths, (0, 2 * RET_CELLS, 3 * RET_CELLS)):
        if not width:
            continue
        path = Path(temp) / f"index-{key}"
        chosen = files[exclude:][:width]
        if len(chosen) != width:
            raise ValueError(f"Invalid index recipe: requested {width} shards after {exclude}")
        index = SlotIndex.create(str(path), chosen, threads, cpus, cpus, key)
        path.unlink()
        index.build()
        index.release()
        result.append((index, tag))
    return result


def hint_rows(indexes, sequence, chunk):
    import numpy as np
    x = np.ascontiguousarray(sequence, dtype=np.uint16)
    out = np.zeros((len(x), 9), dtype=np.int32)
    for index, tag in indexes:
        index.query_into(x, chunk, out, tag)
    return out


def boundaries(inputs):
    import torch
    from track_1_short.data import cu_seqlens_rows
    starts = torch.nonzero(inputs == 50256)[:, 0]
    cu = torch.full((max(int(starts.numel()) + 2, cu_seqlens_rows(len(inputs))),),
                    len(inputs), dtype=torch.int32)
    cu[0] = 0
    cu[1:len(starts) + 1] = starts
    return cu


class Checkpoint:
    def __init__(self, directory, cfg):
        import torch
        from track_1_short.model.gpt import GPT
        self.model = GPT(50257, cfg["num_layers"], cfg["num_heads"], cfg["head_dim"], cfg["model_dim"],
                         CHUNK, ngram_dim=cfg["parameters"]["ngram_dim"], world_size=cfg["world_size"], device=torch.device("cuda", 0)).cuda()
        self.model.cast_matrix_weights_bf16()
        dense = torch.load(directory / "dense.pt", map_location="cuda", weights_only=False)
        self.model.load_state_dict(dense["state_dict"], strict=True)
        self.forward_args = dense["forward_args"]
        for name, yarn in dense["yarn"].items():
            setattr(self.model, name, yarn.to("cuda"))
        self.model.complete_yarn_tables()
        if cfg.get("canonical_pair_prior", False):
            from track_1_short.canonical_mask import build_canonical_mask
            self.model.canon_mask.copy_(torch.from_numpy(build_canonical_mask(self.model.vocab_size)))
        self.model.eval()
        self.forward = self.model
        rows, dim = cfg["parameters"]["ngram_rows"], cfg["parameters"]["ngram_dim"]
        self.table = torch.empty((rows, dim), dtype=torch.bfloat16, device="cuda")
        for i in range(cfg["world_size"]):
            shard = torch.load(directory / f"ngram-{i:02d}.pt", map_location="cpu", mmap=True, weights_only=True)
            first, end = rows * i // cfg["world_size"], rows * (i + 1) // cfg["world_size"]
            if shard["first_row"] != first or tuple(shard["rows"].shape) != (end-first, dim):
                raise ValueError(f"Wrong row range for shard {i}")
            self.table[first:end].copy_(shard["rows"])

    def apply(self, x, y, cu, rows):
        import torch
        from track_1_short.ngram_table import ngram_row_ids
        keys, slots = ngram_row_ids(x).cuda().unique(sorted=True, return_inverse=True)
        self.model.ngram_cache[:len(keys)].copy_(self.table[keys.long()])
        return self.forward(x.cuda(), y.cuda(), cu.cuda(), slots.int(), self.forward_args,
                          ret=torch.as_tensor(rows[:, :3].copy(), device="cuda"))


def future_perturbation_check(net, inputs, targets, rows, original_loss):
    """Change every later token, target and retrieval hint while retaining document geometry."""
    import torch

    fixed_targets = 32
    # x[32] is the 32nd target. Keeping it also preserves the correct
    # next-token shift of all fixed targets after the suffix is replaced.
    first_changed_input = fixed_targets + 1
    expected_hidden = net.model.val_hidden[:fixed_targets].clone()
    expected_loss = original_loss[:fixed_targets].clone()
    altered_x = inputs.clone()
    suffix = altered_x[first_changed_input:]
    end_of_text = 50256
    suffix.copy_(torch.where(suffix == end_of_text, suffix, (suffix + 137) % end_of_text))
    changed = int((altered_x != inputs).sum().item())
    if not changed:
        raise ValueError("Causality check needs at least one changed input")
    altered_y = targets.clone()
    altered_y[fixed_targets:-1] = altered_x[first_changed_input:].to(altered_y)
    altered_y[-1] = (targets[-1] + 137) % end_of_text
    altered_rows = rows.copy()
    altered_rows[first_changed_input:] = 0
    alternate_loss = net.apply(altered_x, altered_y, boundaries(altered_x), altered_rows)
    hidden_error = (net.model.val_hidden[:fixed_targets].float() - expected_hidden.float()).abs().max().item()
    loss_error = (alternate_loss[:fixed_targets].float() - expected_loss.float()).abs().max().item()
    if hidden_error != 0 or loss_error > 2e-5:
        raise ValueError(f"Future inputs changed past predictions: hidden={hidden_error}, loss={loss_error}")
    return dict(fixed_targets=fixed_targets, changed_future_inputs=changed, document_boundaries_preserved=True,
                max_hidden_difference=hidden_error, max_neural_nll_difference=loss_error)


def target_replay(net, indexes, files, cfg, fit, val_file, gate, counter):
    import numpy as np
    import torch
    from track_1_short.neighbor_cache import neighbors, prefix_votes
    from track_1_short.doc_cache import doc_components, EDGES
    from track_1_short.exact_counts import ExactCounts, ORDERS, NBINS, components, context_counts, gate_L, chain_prob
    from track_1_short.joint_experts import document_age, joint_probability
    from track_1_short.retrieval import mix_q, rows_part
    with val_file.open("rb") as stream:
        magic, version, n = struct.unpack("<iii", stream.read(12))
        stream.seek(0)
        if val_file.name != "fineweb_val_000000.bin" or (magic, version) != (20240520, 1) or n <= TARGETS:
            raise ValueError("Wrong validation file or FineWeb header")
        if hashlib.file_digest(stream, "sha256").hexdigest() != VAL_SHA:
            raise ValueError("Wrong official validation file digest")
    # Only the official prefix is read as model input. Each rank in the training job
    # scores disjoint contiguous 208384-token chunks. Recover that exact chunk geometry.
    padded = cfg["validation_tokens"]
    if padded < TARGETS or padded % (cfg["world_size"] * CHUNK):
        raise ValueError("Invalid saved validation geometry")
    host = np.zeros(padded + 1, dtype=np.uint16)
    host[:TARGETS + 1] = np.fromfile(val_file, dtype="<u2", offset=1024, count=TARGETS + 1)
    xall = torch.from_numpy(host.astype(np.int32)).cuda()
    rows = hint_rows(indexes, host[:-1], CHUNK)
    starts = torch.arange(padded, device="cuda") // CHUNK * CHUNK
    counts = torch.zeros((padded, 3 * len(ORDERS)), dtype=torch.int32, device="cuda")
    exclude = int(fit["exclude"])
    corpus = files[:exclude + int(cfg.get("count_shards", 103))]
    for rank in range(cfg["world_size"]):
        part = ExactCounts(corpus, exclude, rank, cfg["world_size"], torch.device("cuda", 0), starts)
        part.q_tok.copy_(xall[:-1])
        part.q_tgt.copy_(xall[1:])
        part.load_corpus()
        part.launch()
        counts.add_(part.out)
        del part
    first = torch.zeros(CHUNK, dtype=torch.bool, device="cuda")
    first[0] = True
    edges = torch.tensor(EDGES, device="cuda")
    nll = torch.zeros((), dtype=torch.float64, device="cuda")
    scored = 0
    probe = {}
    correction = fit.get("joint_correction")
    for start in range(0, TARGETS, CHUNK):
        end = start + CHUNK
        valid = min(TARGETS - start, CHUNK)
        x = torch.from_numpy(host[start:end].astype(np.int32))
        y = xall[start+1:end+1].long()
        r = rows[start:end]
        base = net.apply(x, y, boundaries(x), r)
        r = torch.as_tensor(r, device="cuda")
        hints = rows_part(r[:, 0].long(), mix_q(r, y))
        docs = doc_components(xall[start:end], y, first, edges, net.model.ngram_norm_map)
        docs += neighbors(net.model.val_hidden[:CHUNK], xall[start:end], y)
        Q, G, groups = components(*context_counts(counts, slice(start, end)), hints + docs)
        L = gate_L(net.model.val_hidden[:CHUNK], G, *gate, groups)
        age = document_age(xall[start:end], CHUNK) if correction is not None else None
        if correction is None:
            probability = chain_prob(torch.exp(-base.float()), Q, L)
        else:
            probability = joint_probability(torch.exp(-base.float()), Q, L, G, age, correction,
                                           len(ORDERS), NBINS, groups)
        loss = -probability.clamp_min(1e-30).log().float()
        nll += loss[:valid].double().sum()
        if start == 0:
            pos = 31
            prefix = x[:pos+1].numpy()
            target = int(y[pos])
            N, C = counter.corpus_distribution(prefix)
            raw = counts[pos].cpu().numpy()
            from track_1_short.exact_counts import histogram_sketch
            n_gpu, c_gpu, sketch_gpu = np.split(raw, 3)
            if not np.array_equal(histogram_sketch(C), sketch_gpu):
                raise ValueError("Continuation sketch differs from full histogram")
            if not (np.array_equal(N, n_gpu) and np.array_equal(C[:, target], c_gpu)):
                raise ValueError("Corpus conditional counts differ between prefix-only and target-directed code")
            d_full = document_histograms(prefix, cfg["padded_vocab_size"])
            d_full += prefix_votes(net.model.val_hidden[:pos+1], prefix, cfg["padded_vocab_size"])
            if any(abs(q[target]-float(gold[pos])) > 1e-6 or group!=int(groups0[pos])
                   for (q,group,_),(gold,groups0,_) in zip(d_full,docs)):
                raise ValueError("Document probabilities differ from the prefix-only implementation")
            p = neural_distribution(net.model, net.model.val_hidden[:pos+1], x[:pos+1].cuda(), pos)
            pmass = p.sum().item()
            nloss = float(-p[target].log())
            if abs(pmass-1)>2e-5 or abs(nloss-float(base[pos]))>0.075:
                raise ValueError(f"CPLM distribution check failed: mass {pmass} prefix {nloss} batch {base[pos].item()}")
            combined = mixture_distribution(p, net.model.val_hidden[pos:pos+1], N, C, rows[pos],
                                            d_full, gate, correction=correction,
                                            age=None if age is None else age[pos:pos + 1])
            mixed_loss = float(-combined[target].log())
            if abs(mixed_loss - float(loss[pos])) > 0.075:
                raise ValueError(f"Prefix mixture loss {mixed_loss} differs from batch {float(loss[pos])}")
            probe = dict(position=pos, corpus_counts_match=True, document_probabilities_match=True,
                         neural_prefix_mass=pmass, neural_target_loss=nloss,
                         neural_batched_target_loss=float(base[pos]), mixture_prefix_mass=combined.sum().item(),
                         mixture_target_loss=mixed_loss, mixture_batched_target_loss=float(loss[pos]))
            probe["future_perturbation"] = future_perturbation_check(net, x, y, rows[start:end], base)
        scored += valid
        print(f"[replay] {scored}/{TARGETS}", flush=True)
    assert scored == TARGETS
    return nll.item() / scored, probe


def document_histograms(prefix, vocab):
    import numpy as np
    from track_1_short.doc_cache import BOS, EDGES, ORDERS, P, B
    # Match the rolling hash used by the batched document-cache kernel. The following
    # token is observed for every earlier context; the final context is the query.
    prefix = np.asarray(prefix, dtype=np.int64)
    resets = np.flatnonzero(prefix == BOS)
    s = prefix[resets[-1]:] if len(resets) else prefix
    h = np.zeros_like(s)
    links = []
    for k in range(max(ORDERS) + 1):
        if k in ORDERS:
            valid = np.arange(len(s)-1) >= k - 1
            match = valid & (h[:-1] == h[-1]) if len(s) >= k else np.zeros_like(valid)
            c = np.bincount(s[1:][match], minlength=vocab)
            n = int(c.sum())
            group = int(np.searchsorted(EDGES, n, side="right")) if n else -1
            links.append((c / max(n, 1), group, len(EDGES)+1))
        h = (h * B + np.roll(s, k) + 1) % P
    from track_1_short.token_norm import NORM_MAP
    a = NORM_MAP.numpy()[s].astype(np.int64)
    b, c = np.roll(a,1), np.roll(a,2)
    for k, sig in ((1,a), (2,a*B+b), (3,(a*B%P+b)*B+c), (3,c*B+a)):
        sig %= P
        hit = (sig[:-1] == sig[-1]) & (np.arange(len(s)-1) >= k-1)
        counts = np.bincount(s[1:][hit], minlength=vocab)
        total = int(counts.sum())
        tag = int(np.searchsorted(EDGES,total,side="right")) if total else -1
        links.append((counts/max(1,total), tag, len(EDGES)+1))
    return links


def neural_distribution(model, hidden, seq, pos):
    import torch
    import torch.nn.functional as F
    from track_1_short.perf.kernels.cplm_cross_entropy import COPY_TOKEN_ID
    hidden = hidden.reshape(-1, hidden.shape[-1])
    raw = model.lm_head(hidden[pos:pos+1])[0]
    logits = 23.46 * torch.sigmoid((raw.float() + 5) / 7.5)
    real = logits[:COPY_TOKEN_ID]
    if os.environ.get("CANON_MASK") == "1":
        bits = model.canon_mask[seq[pos].long()]
        ids = torch.arange(COPY_TOKEN_ID, device=bits.device)
        real = real - 2.772588722239781 * ((bits[ids // 8] >> (ids % 8)) & 1)
    alpha = model.copy_gate_lambda * torch.sigmoid(logits[COPY_TOKEN_ID] - real.logsumexp(0))
    mass = torch.zeros_like(logits)
    mass[:COPY_TOKEN_ID] = real.softmax(0)
    bank = model.copy_qk_bank.to(hidden.dtype)
    q, k = F.linear(hidden, bank[:2].flatten(0, 1)).chunk(2, dim=-1)
    k = k + F.linear(torch.cat((torch.zeros_like(hidden[:1]), hidden[:-1])), bank[2])
    q = (F.rms_norm(q[pos].float(), (q.shape[-1],)) * model.copy_qk_gain).to(q.dtype)
    k = F.rms_norm(k.float(), (k.shape[-1],)).to(k.dtype)
    starts = (seq[:pos+1] == 50256).nonzero().flatten()
    first = max(int(starts[-1]) if len(starts) else 0,
                (pos // model.copy_eval_block - 1) * model.copy_eval_block, 0)
    scores = torch.cat((k[first:pos].float() @ q.float(), (q.float() @ model.copy_k_sink.float()).reshape(1)))
    attn = (scores * (q.shape[-1] ** -0.5)).softmax(0)
    mass *= 1 - alpha * (1 - attn[-1])
    mass.scatter_add_(0, seq[first:pos].long(), alpha * attn[:-1])
    return mass


def mixture_distribution(neural, hidden, totals, counts, row, documents, gate, *, correction=None, age=None):
    """Apply every trained gate to a full probability vector using only the known prefix."""
    import numpy as np
    import torch
    from track_1_short.exact_counts import ORDERS, NBINS, chain_prob, gate_L
    from track_1_short.joint_experts import joint_weights
    from track_1_short.retrieval import RET_CELLS

    if len(totals) != len(ORDERS) or counts.shape != (len(ORDERS), len(neural)):
        raise ValueError("Unexpected corpus histogram dimensions")
    if not np.array_equal(counts.sum(axis=1), totals):
        raise ValueError("Corpus totals must equal the sum of all possible continuations")
    links = []
    # Preserve the float32 bucket boundary convention of the batched evaluation.
    denominators = torch.as_tensor(totals, device=neural.device, dtype=torch.float32)
    from track_1_short.exact_counts import histogram_sketch, support_bins
    bitmap = torch.as_tensor(histogram_sketch(counts), device=neural.device)
    bins = support_bins(denominators, bitmap).tolist()
    for order_index, (total, count, bucket) in enumerate(zip(totals, counts, bins)):
        group = bucket + order_index * NBINS if total else -1
        links.append((count / max(int(total), 1), group))

    row = np.asarray(row, dtype=np.int64)
    hint = np.bincount(row[1:] & 65535, weights=row[1:] >> 16, minlength=len(neural))
    groups = len(ORDERS) * NBINS
    hint_group = groups + int(row[0]) if row[0] % RET_CELLS > 0 else -1
    links.append((hint / max(hint.sum(), 1), hint_group))
    groups += 4 * RET_CELLS
    for probability, group, bins in documents:
        links.append((probability, groups + group if group >= 0 else -1))
        groups += bins

    Q = torch.from_numpy(np.stack([q for q, _ in links], axis=1)).to(neural.device)
    G = torch.tensor([[g if g >= 0 else groups for _, g in links]], device=neural.device)
    conditional = gate_L(hidden, G, *gate, groups)
    if correction is None:
        p = chain_prob(neural, Q, conditional.expand(len(neural), -1))
    else:
        weights = joint_weights(conditional, G, age, correction, len(ORDERS), NBINS, groups)[0]
        p = weights[0] * neural.double() + (weights[1:] * Q).sum(dim=-1)
    if not torch.isfinite(p).all() or (p < 0).any() or abs(p.sum().item() - 1) > 2e-5:
        raise ValueError(f"Invalid predictive distribution: sum={p.sum().item()}")
    return p


def prompt_generate(net, indexes, gate, args, counter, *, correction=None):
    import numpy as np
    import torch
    import tiktoken
    from track_1_short.joint_experts import document_age
    enc = tiktoken.get_encoding("gpt2")
    words = [50256] + enc.encode_ordinary(args.prompt)
    model = net.model
    emitted = []
    for _ in range(args.max_new_tokens):
        prefix = np.asarray(words[-CHUNK:], dtype=np.int32)
        pos = len(prefix) - 1
        n = (len(prefix) + 127) // 128 * 128
        seq = torch.zeros(n, dtype=torch.int32)
        seq[:len(prefix)] = torch.from_numpy(prefix)
        rows = hint_rows(indexes, seq.numpy(), CHUNK)
        original = model._loss
        try:
            model._loss = lambda h, *_: h
            h = net.apply(seq, torch.zeros(n, dtype=torch.long), boundaries(seq), rows)
        finally:
            model._loss = original
        p = neural_distribution(model, h, seq.cuda(), pos).double()
        totals, counts = counter.corpus_distribution(prefix)
        from track_1_short.neighbor_cache import prefix_votes
        docs = document_histograms(prefix, len(p)) + prefix_votes(h.reshape(-1,h.shape[-1])[:pos+1], prefix, len(p))
        age = document_age(seq[:pos + 1].cuda(), CHUNK)[-1:] if correction is not None else None
        p = mixture_distribution(p, h.reshape(-1,h.shape[-1])[pos:pos+1], totals, counts,
                                 rows[pos], docs, gate, correction=correction, age=age)
        tok = int(p[:50257].argmax())
        if tok == 50256:
            break
        words.append(tok)
        emitted.append(tok)
    return args.prompt + enc.decode(emitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    parser.add_argument("--val-file", type=Path)
    parser.add_argument("--val-tokens", type=int, choices=[TARGETS], default=TARGETS)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.prompt is None and args.val_file is None:
        parser.error("Supply --prompt, --val-file, or both")
    directory = args.model_dir.resolve()
    cfg = json.loads((directory / "config.json").read_text())
    activate_runtime(directory)
    if "mlp_hidden_dim" in cfg:
        os.environ["MLP_HIDDEN_DIM"] = str(cfg["mlp_hidden_dim"])
    row_layout = cfg.get("ngram_row_layout", "contiguous")
    if row_layout not in ("contiguous", "striped-four"):
        raise ValueError(f"Unrecognized n-gram row layout: {row_layout}")
    max_corpus_order = int(cfg.get("corpus_max_order", 8))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", LOCAL_WORLD_SIZE="1",
                      MODEL_DIM=str(cfg["model_dim"]), NGRAM_ROWS=str(cfg["parameters"]["ngram_rows"]),
                      NGRAM_DIM=str(cfg["parameters"]["ngram_dim"]), CPLM="1", CANON_MASK=str(int(cfg.get("canonical_pair_prior", False))), STAGE_SHIFT="0",
                      COURSE_NGRAM_STRIPED=str(int(row_layout == "striped-four")), AI_MAX_CORPUS_ORDER=str(max_corpus_order),
                      NUM_SCHEDULED_ITERATIONS=str(cfg["total_steps"] - 10),
                      TIKTOKEN_CACHE_DIR=os.environ.get("TIKTOKEN_CACHE_DIR", str(directory / "tokenizer")))
    import torch
    from track_1_short.course import course_train_shards
    files = course_train_shards(str(args.data / "fineweb_train_*.bin"))
    for i, f in enumerate(files, 1):
        if Path(f).name != f"fineweb_train_{i:06d}.bin":
            raise ValueError("Unexpected training shard set")
    os.environ.update(TRAIN_FILES=str(args.data / "fineweb_train_*.bin"))
    fit_file = next((p for p in (directory / "fit-state.pt",directory.parent / "fit-state.pt") if p.is_file()), None)
    if fit_file is None:
        raise FileNotFoundError("Checkpoint needs its training-fitted chain state")
    fit = torch.load(fit_file, map_location="cuda", weights_only=True)
    if int(fit["total_steps"]) != int(cfg["total_steps"]):
        raise ValueError("Fit state from different schedule")
    result = dict(step=cfg["step"])
    device = torch.cuda.get_device_properties(0)
    # The training job used bf16 evaluation with Inductor fusion. Its slab sizes
    # and operation rounding are reproduced when scoring the stored checkpoint.
    os.environ.setdefault("EVAL_CE_SLAB_ROWS", "8192" if "H100" in device.name else "32768")
    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="exact-infer-", dir="/dev/shm") as tmp:
        from prompt_counts import PromptCounts
        counter = PromptCounts(files, int(fit["exclude"]), world_size=cfg["world_size"],
                               corpus_shards=int(cfg.get("count_shards", 103)), max_order=max_corpus_order)
        net = Checkpoint(directory,cfg)
        indexes = build_indexes(files,cfg,fit,tmp)
        if args.val_file:
            net.forward = torch.compile(net.model, fullgraph=True, dynamic=False)
            loss, probe = target_replay(net,indexes,files,cfg,fit,args.val_file,fit["gate"],counter)
            result.update(val_loss=loss, probability_probe=probe, targets=TARGETS, delta=loss - cfg["val_loss"], shard_sha256=VAL_SHA)
            print(f"val_loss:{loss:.12f} tokens:{TARGETS}", flush=True)
        if args.prompt is not None:
            net.forward = net.model
            result["generation"] = prompt_generate(net,indexes,fit["gate"],args,counter,
                                                   correction=fit.get("joint_correction"))
            print(result["generation"], flush=True)
    result["gpu"] = device.name
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    if args.val_file and abs(result["delta"]) > 2e-5:
        raise ValueError(f"Reloaded checkpoint differs from formal validation: {result['delta']}")


if __name__ == "__main__":
    main()
