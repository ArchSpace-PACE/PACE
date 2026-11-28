"""Numerical checkpoint verification for static prefill and CUDA graph replay."""

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import math
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from scripts import evaluate_benchmarks as evaluate
from pace.infer import engine as infer_engine

CODE = Path(__file__).resolve().parent


def _chunks(a, b):
    """Corresponding views for bounded transfers and CPU error reductions."""
    limit = 1 << 20
    if a.numel() <= limit:
        yield a, b
        return
    axis = next(i for i, size in enumerate(a.shape) if size > 1)
    size = max(1, limit // (a.numel() // a.size(axis)))
    for left, right in zip(a.split(size, axis), b.split(size, axis)):
        yield from _chunks(left, right)


def _cpu_tensor(t):
    t = t.detach()
    if t.is_contiguous() or t.device.type == "cpu":
        return t.to("cpu", copy=True, memory_format=torch.contiguous_format)
    cpu = torch.empty(t.shape, device="cpu", dtype=t.dtype)
    for dst, src in _chunks(cpu, t):
        dst.copy_(src)
    return cpu


def _snapshot(cache, scores):
    return {name: _cpu_tensor(t) for name, t in dict(cache.active_tensors(), scores=scores).items()}


def _eager_snapshot(model, cache, scores):
    # Read the eager tensors directly. Constructing a static cache here would
    # resize the reference's RoPE/FoPE tables and test the importer against itself.
    p = cache["position"]
    observed = {"position": torch.tensor([p], dtype=torch.int32, device="cpu"), "scores": _cpu_tensor(scores)}
    for i, layer in enumerate(model.layers):
        entry = cache["layers"][i]
        for name, value in entry["mixer"].items():
            if name == "pos":
                continue
            if name in ("k", "v", "latent"):
                value = value[:, :p]
            elif name == "index_k":
                value = value[:, :p // layer.mixer.pool]
            elif name == "qkv_conv":
                value = value["conv"]
            observed[f"layers/{i}/mixer/{name}"] = _cpu_tensor(value)
        if layer.has_memory:
            mem = layer.memory
            traj = entry["trajectory"]
            for j, (name, value) in enumerate(zip(("d1", "d2", "m1", "m2"), traj["carry"])):
                prior = mem.w1 if j % 2 == 0 else mem.w2
                carry = (_cpu_tensor(value) if value.numel() else
                         torch.zeros((scores.size(0), *prior.shape), device="cpu", dtype=torch.float32))
                observed[f"layers/{i}/trajectory/{name}"] = carry
                if j < 2:
                    dt = torch.bfloat16 if scores.is_cuda else model.embed.weight.dtype
                    merged = torch.empty_like(carry, dtype=dt)
                    torch.add(prior.detach().cpu(), carry, out=merged)
                    observed[f"layers/{i}/trajectory/w{j + 1}_cur"] = merged
            for key in ("tail_k", "tail_v"):
                observed[f"layers/{i}/trajectory/{key}"] = _cpu_tensor(traj[key])
    for name in ("ngram", "engram", "copy"):
        for key, value in cache.get(name, {}).items():
            if key != "length":
                observed[f"{name}/{key}"] = _cpu_tensor(value[:, :p] if name == "copy" else value)
    return observed


def _eager_trace(model, ids, prime_chunk, steps, check_state, *, endpoints_only=False):
    length = ids.size(1)
    state = {}
    for chunk in ids.split(prime_chunk if steps else length, dim=1):
        scores, _ = model(chunk, cache=state, last_only=True)
    tokens, trace = [], []
    for step in range(steps + 1):
        state_here = check_state and (not endpoints_only or step in (0, steps))
        trace.append(_eager_snapshot(model, state, scores) if state_here else {"scores": _cpu_tensor(scores)})
        token = scores[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.tolist())
        if step < steps:
            scores, _ = model(token, cache=state, last_only=True)
    return dict(trace=trace, tokens=tokens)


def _isolated(checkpoint, device, request, ids=None):
    # CUDA extensions sharing the flash_attn_3 namespace cannot be unloaded.
    # A fresh interpreter resolves the original runtime from the launcher's environment.
    with tempfile.TemporaryDirectory(prefix=".pace-verify-") as tmp:
        directory = Path(tmp)
        if ids is not None:
            torch.save(ids.cpu(), directory / "ids.pt")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        request = {**request, "checkpoint": str(Path(checkpoint).resolve()), "device": str(device)}
        (directory / "request.json").write_text(json.dumps(request))
        subprocess.run([sys.executable, "-B", str(CODE / "verify_equivalence.py"), "--_reference", tmp], check=True)
        result = json.loads((directory / "result.json").read_bytes())
        if "trace_file" in result:
            result["trace"] = torch.load(directory / result.pop("trace_file"), map_location="cpu",
                                         weights_only=True, mmap=True)
        return result


class _AbsDiff:
    """Global FP64 vector statistics. Equal signed infinities carry zero error and no energy."""

    def __init__(self):
        self.finite = True
        self.maximum = 0.
        self.total = 0.
        self.count = 0
        self.diff_sq = 0.
        self.ref_sq = 0.
        self.actual_sq = 0.
        self.dot = 0.

    def add(self, reference, actual):
        for ref, value in _chunks(reference, actual):
            if not ref.numel():
                continue
            ref = ref.double().reshape(-1)
            value = value.cpu().double().reshape(-1)
            diff = value - ref
            bad = ~torch.isfinite(diff)
            invalid = 0
            if bad.any():
                invalid = (bad & ~((ref == value) & torch.isinf(ref))).sum().item()
                self.finite &= invalid == 0
                ref = ref.masked_fill(bad, 0.)
                value = value.masked_fill(bad, 0.)
                diff.masked_fill_(bad, 0.)
            self.count += diff.numel() - invalid
            self.diff_sq += torch.dot(diff, diff).item()
            self.ref_sq += torch.dot(ref, ref).item()
            self.actual_sq += torch.dot(value, value).item()
            self.dot += torch.dot(ref, value).item()
            diff.abs_()
            self.maximum = max(self.maximum, diff.max().item())
            self.total += diff.sum().item()

    @property
    def mean(self):
        return self.total / self.count if self.count else 0.

    @property
    def rel_l2(self):
        return math.sqrt(self.diff_sq / max(self.ref_sq, 1e-12))

    @property
    def cos_sim(self):
        if not self.ref_sq or not self.actual_sq:
            return float(self.ref_sq == self.actual_sq)
        cosine = self.dot / (math.sqrt(self.ref_sq) * math.sqrt(self.actual_sq))
        return max(-1., min(cosine, 1.))


def _probabilities(scores):
    logits = scores.float()
    if torch.isfinite(logits).all():
        return logits.softmax(-1)
    if torch.isnan(logits).any():
        return None
    # Softmax assigns all probability to positive-infinity ties. An all-masked
    # row carries no token preference, so tied entries share the mass uniformly.
    positive = logits.isposinf()
    if positive.any():
        tied = torch.where(positive, 0., -math.inf)
        logits = torch.where(positive.any(-1, keepdim=True), tied, logits)
    logits = logits.masked_fill(logits.isneginf().all(-1, keepdim=True), 0.)
    return logits.softmax(-1)


def _prob_l1_sum(reference, actual):
    width = reference.size(-1)
    chunk_rows = max(1, (1 << 20) // width)
    total = 0.
    for ref, value in zip(reference.reshape(-1, width).split(chunk_rows), actual.reshape(-1, width).split(chunk_rows)):
        p, q = _probabilities(ref), _probabilities(value)
        if p is None or q is None:
            return math.nan
        total += (p - q).abs_().sum(-1, dtype=torch.float64).sum().item()
    return total


def _compare_trace(cache, decoder, expected, ids, mode, prime_chunk, steps, check_state, *,
                   endpoints_only=False, trained=False, has_moe=False):
    for chunk in ids.split(prime_chunk if steps else ids.size(1), dim=1):
        scores, _ = cache.prefill_(chunk, mode=mode, last_only=True)
    generated = scores[:, -1].argmax(-1, keepdim=True)
    if decoder is not None:
        decoder.start_(generated)
    score_error, state_error = _AbsDiff(), _AbsDiff()
    layout_errors, discrete_errors = set(), set()
    score_layout_exact = True
    prob_total, prob_rows = 0., 0
    greedy_mismatches, comparisons, state_snapshots = 0, 0, 0
    max_gap = 0.
    for step, reference in enumerate(expected["trace"]):
        ref = reference["scores"]
        if scores.shape != ref.shape or scores.dtype != ref.dtype:
            score_layout_exact = False
        else:
            actual_scores = scores.detach().cpu()
            score_error.add(ref, actual_scores)
            prob_total += _prob_l1_sum(ref, actual_scores)
            prob_rows += ref.numel() // ref.size(-1)

        if check_state and (not endpoints_only or step in (0, steps)):
            state_snapshots += 1
            active = cache.active_tensors()
            names = reference.keys() - {"scores"}
            for name in active.keys() ^ names:
                layout_errors.add(name)
                value = active[name] if name in active else reference[name]
                if not value.is_floating_point():
                    discrete_errors.add(name)
            for name in active.keys() & names:
                tensor, value = reference[name], active[name].detach()
                if tensor.shape != value.shape or tensor.dtype != value.dtype:
                    layout_errors.add(name)
                    if not (tensor.is_floating_point() and value.is_floating_point()):
                        discrete_errors.add(name)
                elif tensor.is_floating_point():
                    state_error.add(tensor, value)
                elif not all(torch.equal(a, b.cpu()) for a, b in _chunks(tensor, value)):
                    discrete_errors.add(name)

        token_cpu = torch.as_tensor(expected["tokens"][step], dtype=torch.long, device="cpu")
        actual_cpu = generated.detach().cpu()
        wrong = actual_cpu != token_cpu
        num_wrong = wrong.sum().item()
        greedy_mismatches += num_wrong
        comparisons += token_cpu.numel()
        if num_wrong:
            logits = ref[:, -1]
            rows = wrong.flatten().nonzero().flatten()
            pred = actual_cpu.flatten()[rows]
            if not score_layout_exact or ((pred < 0) | (pred >= logits.size(-1))).any():
                score_layout_exact = False
                max_gap = math.inf
            else:
                best = logits[rows, token_cpu.flatten()[rows]].double()
                other = logits[rows, pred].double()
                gaps = torch.where(best == other, 0., (best - other).clamp_min_(0.))
                max_gap = max(max_gap, gaps.max().item()) if torch.isfinite(gaps).all() else math.inf
        if step < steps:
            if decoder is None:
                scores, _ = cache.prefill_(token_cpu.to(ids.device), mode=mode, last_only=True)
                generated = scores[:, -1].argmax(-1, keepdim=True)
            else:
                scores, generated = decoder.replay(token_cpu.to(ids.device) if num_wrong else None)

    match_rate = 1. - greedy_mismatches / comparisons
    prob_l1 = prob_total / prob_rows if prob_rows else math.nan
    if not trained:
        mean_limit, max_limit, top1_limit, gap_limit = ((.03, .50, .98, .20) if steps else (.02, .35, .99, .15))
        score_pass = (score_error.mean <= mean_limit and score_error.maximum <= max_limit
                      and (match_rate >= top1_limit or max_gap <= gap_limit))
        state_pass = state_error.mean <= .005 and state_error.maximum <= .25
    elif has_moe:
        score_pass = (score_error.cos_sim >= .995 and score_error.rel_l2 <= .08
                      and prob_l1 <= .06 and match_rate >= .95)
        state_pass = state_error.cos_sim >= .999 and state_error.rel_l2 <= .03 and state_error.mean <= .015
    else:
        top1_ok = (steps == 0 and comparisons < 100) or match_rate >= .98 or max_gap <= .20
        score_pass = score_error.cos_sim >= .9999 and prob_l1 <= .02 and score_error.mean <= .03 and top1_ok
        state_pass = state_error.cos_sim >= .9995 and state_error.rel_l2 <= .02 and state_error.mean <= .015
    passed = score_layout_exact and score_error.finite and score_pass
    report = dict(finite=score_error.finite, score_layout_exact=score_layout_exact, comparisons=comparisons,
                  cos_sim=score_error.cos_sim, rel_l2=score_error.rel_l2,
                  prob_l1=prob_l1 if math.isfinite(prob_l1) else None,
                  max_abs_diff=score_error.maximum, mean_abs_diff=score_error.mean,
                  top1_match_rate=match_rate, greedy_mismatches=greedy_mismatches,
                  max_top1_logit_gap=max_gap if math.isfinite(max_gap) else None,
                  snapshots=steps + 1, state_snapshots=state_snapshots)
    if check_state:
        passed = passed and not layout_errors and not discrete_errors and state_error.finite and state_pass
        report.update(state_layout_exact=not layout_errors, discrete_state_exact=not discrete_errors,
                      state_finite=state_error.finite, state_mean_abs_diff=state_error.mean,
                      state_cos_sim=state_error.cos_sim, state_rel_l2=state_error.rel_l2,
                      state_max_abs_diff=state_error.maximum, state_layout_errors=sorted(layout_errors),
                      discrete_state_errors=sorted(discrete_errors))
    return dict(report, passed=passed, all_equal=passed)


@torch.inference_mode()
def verify_workload(model, ids, *, mode, prime_chunk, steps=0, checkpoint=None, check_state=True, decoder=None):
    """Compare full last-position logits and optionally every visible state, on identical input tokens."""
    if steps < 0 or prime_chunk < 1 or not ids.size(1):
        raise ValueError("verification requires a nonempty prompt, positive prime chunk, and nonnegative steps")
    if decoder is not None and (not steps or decoder.model is not model or decoder.mode != mode):
        raise ValueError("verification requires the prepared decode graph for this model and mode")
    result = dict(batch=ids.size(0), context=ids.size(1), steps=steps, mode=mode, check_state=check_state)
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda):
        def reference_trace():
            if checkpoint is None:
                return _eager_trace(model, ids, prime_chunk, steps, check_state)
            req = dict(prime_chunk=prime_chunk, steps=steps, check_state=check_state)
            return _isolated(checkpoint, ids.device, req, ids)

        expected = reference_trace()
        cache = (decoder.cache.reset_() if decoder is not None else
                 infer_engine.StaticInferenceCache(model, ids.size(0), ids.size(1) + steps, ids.device))
        try:
            if steps and ids.is_cuda and decoder is None:
                decoder = infer_engine.GraphedDecoder(model, cache, mode=mode)
                decoder.capture(prompt=ids, prime_chunk=prime_chunk)
            result.update(_compare_trace(cache, decoder, expected, ids, mode, prime_chunk, steps, check_state,
                                         endpoints_only=checkpoint is not None and steps > 0,
                                         trained=checkpoint is not None,
                                         has_moe=any(getattr(layer, "moe", False) for layer in model.layers)))
        except infer_engine.InferenceQualificationError as error:
            result.update(passed=False, all_equal=False, status="unqualified", reason=str(error))
        finally:
            cache.reset_()

    return result


def _json_metrics(stats):
    return {k: v if not isinstance(v, float) or math.isfinite(v) else None for k, v in stats.items()}


def _dolma_result(model, mode, info, device, batch, width, eos):
    def score(ids, *, labels, reduction):
        args = dict(labels=labels, reduction=reduction)
        return model(ids, **args) if mode == "eager" else model.forward_infer(ids, mode=mode, **args)

    return evaluate.packed_score(info, score, device, 0, 1, batch, width, eos)[""]


def _reference_worker(directory):
    req = json.loads((directory / "request.json").read_bytes())
    device = torch.device(req["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if "microbench" in req:
        from scripts.train_backbone import load_model_for_eval

        model = load_model_for_eval(req["checkpoint"], device, qualify_dense=False)
    else:
        model = evaluate.get_model(req["checkpoint"], device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if "microbench" in req:
            result = microbench(model, req["microbench"], device, req["fa3_dir"])
        elif "dolma" in req:
            result = _json_metrics(_dolma_result(model, "eager", req["dolma"], device,
                                                 req["batch"], req["width"], req["eos"]))
        else:
            ids = torch.load(directory / "ids.pt", map_location=device, weights_only=True)
            result = _eager_trace(model, ids, req["prime_chunk"], req["steps"], req["check_state"],
                                  endpoints_only=req["steps"] > 0)
            torch.save(result.pop("trace"), directory / "trace.pt")
            result["trace_file"] = "trace.pt"
    evaluate.atomic_json(directory / "result.json", result)


def verify_dolma(model, checkpoint, mode, path, manifest, device, batch, width):
    from tokenizers import Tokenizer

    tokenizer_path = Path(manifest["tokenizer_dir"]) / "tokenizer.json"
    digest = evaluate.file_sha256(tokenizer_path)
    if digest != manifest["tokenizer_sha256"] or digest != model.cfg["tokenizer_sha256"]:
        raise ValueError("checkpoint, manifest and tokenizer must have the same tokenizer SHA-256")
    tok = Tokenizer.from_file(str(tokenizer_path))
    eos = tok.token_to_id("<eos>")
    if eos is None or tok.get_vocab_size() != model.cfg["vocab_size"]:
        raise ValueError("invalid evaluation tokenizer")
    with tempfile.TemporaryDirectory(prefix=".dolma-") as tmp:
        info = evaluate.packed_files(path, "dolma3_holdout", tok, eos, Path(tmp))
        reference = _isolated(checkpoint, device, dict(dolma=info, batch=batch, width=width, eos=eos))
        actual = _dolma_result(model, mode, info, device, batch, width, eos)
    actual = _json_metrics(actual)
    diff = (abs(actual["bpb"] - reference["bpb"])
            if actual["bpb"] is not None and reference["bpb"] is not None else None)
    passed = (diff is not None and diff <= .0005 and actual["tokens"] == reference["tokens"]
              and actual["bytes"] == reference["bytes"])
    return dict(path=str(path), dataset_sha256=evaluate.file_sha256(path), tokenizer_sha256=digest,
                batch=batch, sequence_length=width, world_size=1, bpb_diff=diff if diff is not None and math.isfinite(diff) else None,
                passed=passed, all_equal=passed, eager=reference, fast=actual)


def microbench(model, lengths, device, fa3_dir):
    if __package__:
        from pace.core.attention import CausalAttention, load_infer_fa3, qualify_cached_prefill
    else:
        from pace.core.attention import CausalAttention, load_infer_fa3, qualify_cached_prefill
    import torch.nn.functional as F

    fa3, reason = load_infer_fa3(device, fa3_dir)
    rows = []
    seen = set()
    rng = torch.Generator(device=device).manual_seed(17)
    for layer in model.modules():
        if not isinstance(layer, CausalAttention) or layer.kind != "gqa":
            continue
        geometry = layer.heads, layer.kv_heads, layer.dim
        if geometry in seen:
            continue
        seen.add(geometry)
        for length in lengths:
            q, k, v = [torch.randn(1, length, heads, layer.dim, device=device, dtype=torch.bfloat16,
                                    generator=rng) for heads in (layer.heads, layer.kv_heads, layer.kv_heads)]
            reference = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                       is_causal=True, enable_gqa=layer.heads != layer.kv_heads)
            _, _, report = qualify_cached_prefill(layer, q, k, v, offset=0,
                                                   reference=reference.transpose(1, 2), fa3=fa3)
            rows.append(dict(geometry=geometry, length=length, comparison=report))
    return dict(fa3=reason, reference="SDPA auto", shapes=rows)


def main(argv=None):
    if argv is None and len(sys.argv) == 3 and sys.argv[1] == "--_reference":
        _reference_worker(Path(sys.argv[2]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path, action="extend", nargs="+")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--mode", choices=("graph", "optimized"), default="optimized")
    p.add_argument("--prefill-lengths", type=int, nargs="+", default=[2048, 8192, 32768])
    p.add_argument("--decode-batches", type=int, nargs="+", default=[1, 64])
    p.add_argument("--decode-context", type=int, default=2048)
    p.add_argument("--prime-chunk", type=int, default=128)
    p.add_argument("--decode-steps", type=int, default=17)
    p.add_argument("--fa3-dir", type=Path)
    p.add_argument("--microbench", action="store_true")
    p.add_argument("--config", type=Path, default=evaluate.CONFIG)
    p.add_argument("--dolma-holdout", nargs="?", const="manifest", help="score all Dolma3 holdout records (default manifest path)")
    p.add_argument("--sequence-length", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=2)
    args = p.parse_args(argv)
    if min(*args.prefill_lengths, *args.decode_batches, args.decode_context, args.prime_chunk,
           args.decode_steps, args.batch_size) < 1 or args.sequence_length < 2:
        p.error("invalid verification dimensions")
    if not torch.cuda.is_available():
        p.error("GPU verification requires an available CUDA device")
    if __package__:
        from scripts.bench_h800_decode import load_benchmark_model
    else:
        from scripts.bench_h800_decode import load_benchmark_model

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    result = dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
                  mode=args.mode, checkpoints=[], passed=True, all_equal=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for checkpoint in args.checkpoint:
            model, backend = load_benchmark_model(checkpoint, device, args.mode, args.fa3_dir)
            row = dict(checkpoint=str(checkpoint.resolve()), workloads=[], attn_backend=backend)
            rng = torch.Generator(device=device).manual_seed(17)
            for length, batch, steps in [
                *((length, 1, 0) for length in args.prefill_lengths),
                *((args.decode_context, batch, args.decode_steps) for batch in args.decode_batches),
            ]:
                ids = torch.randint(model.cfg["vocab_size"], (batch, length), device=device, generator=rng)
                row["workloads"].append(verify_workload(model, ids, mode=args.mode, prime_chunk=args.prime_chunk,
                                                        steps=steps, checkpoint=checkpoint))
            if args.microbench:
                if args.mode == "optimized":
                    row["microbench"] = microbench(model, args.prefill_lengths, device, args.fa3_dir)
                else:
                    # Graph mode may already have imported a different native extension.
                    row["microbench"] = _isolated(checkpoint, device, dict(
                        microbench=args.prefill_lengths, fa3_dir=str(args.fa3_dir) if args.fa3_dir else None
                    ))
            if args.dolma_holdout:
                manifest = json.loads(args.config.read_bytes())
                corpus = Path(manifest["dolma3_holdout"] if args.dolma_holdout == "manifest" else args.dolma_holdout)
                row["dolma3_holdout"] = verify_dolma(model, checkpoint, args.mode, corpus, manifest, device,
                                                     args.batch_size, args.sequence_length)
            row["passed"] = all(v["passed"] for v in row["workloads"]) and row.get("dolma3_holdout", {}).get("passed", True)
            row["all_equal"] = row["passed"]
            result["passed"] &= row["passed"]
            result["all_equal"] = result["passed"]
            result["checkpoints"].append(row)
            evaluate.atomic_json(args.output, result)
            del model
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
