"""Single-GPU BF16 cached prefill and decode benchmark across five open-source backbones."""

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import statistics
import time

if __package__:
    from scripts.evaluate_benchmarks import atomic_json, get_model
else:
    from scripts.evaluate_benchmarks import atomic_json, get_model


def weight_bytes(model):
    import torch

    groups = defaultdict(int)
    seen = set()
    for name, weight in [*model.named_parameters(), *model.named_buffers()]:
        storage = weight.untyped_storage()
        key = (str(weight.device), storage.data_ptr())
        if key in seen:
            continue
        seen.add(key)
        module = model.get_submodule(name.rpartition(".")[0])
        if isinstance(module, torch.nn.Embedding) and ("ngram" in name or "engram" in name):
            kind = "hash_engram_tables"
        elif isinstance(module, torch.nn.Embedding) and ("value" in name or "lexical" in name):
            kind = "token_value_tables"
        elif isinstance(module, torch.nn.Embedding) or name.startswith("head."):
            kind = "vocabulary_weights"
        else:
            kind = "other_weights_and_buffers"
        groups[kind] += storage.nbytes()
    return dict(groups)


def cache_bytes(cache):
    import torch

    groups = defaultdict(int)
    seen = set()

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, (*path, str(key)))
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child, path)
        elif isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            if key in seen:
                return
            seen.add(key)
            name = "/".join(path).lower()
            if "traj" in name:
                kind = "trajectory"
            elif "copy" in name:
                kind = "context_copy"
            elif "index" in name:
                kind = "sparse_index"
            elif "conv" in name:
                kind = "short_conv"
            elif "state" in name:
                kind = "linear_state"
            elif "engram" in name or "ngram" in name:
                kind = "lexical_history"
            elif path[-1] in ("k", "v", "latent"):
                kind = "kv_or_mla_latent"
            else:
                kind = "other_cache"
            groups[kind] += storage.nbytes()

    visit(cache, ())
    return dict(groups)


def memory(cache, weights, *, cache_sizes=None):
    import torch

    allocated = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    cached = cache_bytes(cache) if cache_sizes is None else cache_sizes
    return dict(
        weights=weights,
        cache=cached,
        other_live_bytes=allocated - sum(weights.values()) - sum(cached.values()),
        allocated_bytes=allocated,
        peak_bytes=peak,
        transient_above_final_bytes=peak - allocated,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )


def trajectory_workspace(model, operation):
    """Measure fast-memory allocation in a separate untimed call, including an update boundary."""
    import torch

    memories = [layer.memory for layer in model.layers if layer.has_memory]
    if not memories:
        return 0
    entry = peak = 0

    def before(module, inputs):
        nonlocal entry
        entry = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    def after(module, inputs, result):
        nonlocal peak
        live = max(entry, torch.cuda.memory_allocated())
        peak = max(peak, torch.cuda.max_memory_allocated() - live)

    with ExitStack() as hooks:
        for module in memories:
            hooks.callback(module.register_forward_pre_hook(before).remove)
            hooks.callback(module.register_forward_hook(after).remove)
        operation()
    return peak


def summarize(milliseconds, tokens):
    ordered = sorted(milliseconds)

    def percentile(fraction):
        idx = (len(ordered) - 1) * fraction
        low = int(idx)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (idx - low) * (ordered[high] - ordered[low])

    return dict(
        samples=len(ordered),
        p50_ms=percentile(0.5),
        p95_ms=percentile(0.95),
        mean_ms=statistics.fmean(ordered),
        tokens_per_second=1000 * tokens / statistics.fmean(ordered),
    )


def prefill(model, ids, warmup, repeats, weights):
    import torch

    for _ in range(warmup):
        model(ids, cache={}, last_only=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        cache = {}
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        scores, _ = model(ids, cache=cache, last_only=True)
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        footprint = memory(cache, weights)
        del scores, cache
    footprint["trajectory_temp_above_entry_exit_bytes"] = trajectory_workspace(
        model, lambda: model(ids, cache={}, last_only=True)
    )
    return dict(batch=ids.size(0), context=ids.size(1), **summarize(samples, ids.numel()), memory=footprint)


def decode(model, ids, prime_chunk, warmup, steps, weights):
    import torch

    cache = {}
    for start in range(0, ids.size(1), prime_chunk):
        scores, _ = model(ids[:, start : start + prime_chunk], cache=cache, last_only=True)
    next_id = scores[:, -1].argmax(-1, keepdim=True)
    del scores
    for _ in range(warmup):
        scores, _ = model(next_id, cache=cache, last_only=True)
        next_id = scores[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(steps)]
    for begin, end in pairs:
        begin.record()
        scores, _ = model(next_id, cache=cache, last_only=True)
        next_id = scores[:, -1].argmax(-1, keepdim=True)
        end.record()
    torch.cuda.synchronize()
    samples = [begin.elapsed_time(end) for begin, end in pairs]
    footprint = memory(cache, weights)

    def profile_memory_update():
        continuation = next_id
        # A fast-memory chunk completes every 16 tokens.
        for _ in range(16):
            score, _ = model(continuation, cache=cache, last_only=True)
            continuation = score[:, -1].argmax(-1, keepdim=True)

    footprint["trajectory_temp_above_entry_exit_bytes"] = trajectory_workspace(model, profile_memory_update)
    return dict(
        batch=ids.size(0),
        context=ids.size(1),
        first_timed_context=ids.size(1) + warmup,
        **summarize(samples, ids.size(0)),
        memory=footprint,
    )


def load_benchmark_model(checkpoint, device, mode, fa3_dir=None):
    from pace.core.attention import CausalAttention, configure_attention_backends, configure_infer_attention, load_infer_fa3
    from scripts.train_backbone import load_model_for_eval

    model = (get_model(checkpoint, device) if mode != "optimized" else
             load_model_for_eval(checkpoint, device, qualify_dense=False))
    dense = [m for m in model.modules() if isinstance(m, CausalAttention) and m.kind == "gqa"]
    fa3 = None
    source = None
    if mode == "optimized" and dense:
        fa3, source = load_infer_fa3(device, fa3_dir)
        if fa3 is None:
            configure_attention_backends(model, device, training=False)
    plans = configure_infer_attention(model, fa3) if mode != "eager" else {}
    cached = sorted({"FA3" if m.fa3 is not None else "SDPA:auto" for m in dense})
    return model, {"eager_cached_gqa": cached, "fa3_source": source, "plans": plans}


def eager_prime_ms(model, ids, prime_chunk):
    """Time a separate copy of the eager primer so the eager decode samples stay intact."""
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    cache = {}
    for chunk in ids.split(prime_chunk, 1):
        scores, _ = model(chunk, cache=cache, last_only=True)
    scores[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start)


def workload_attention(model, b, t, mode, *, decode=False):
    result = {}
    for block in model.layers:
        m = block.mixer
        if not hasattr(m, "kind") or m.kind not in ("gqa", "mla", "qsa"):
            continue
        if m.kind == "gqa":
            selected = "FA3" if m.fa3 is not None else "SDPA:auto"
        else:
            selected = "indexed_decode" if decode and mode != "eager" else "indexed"
        if mode != "eager":
            for key in m._infer_plans:
                if not decode and key[2][:2] == (b, t) and key[3][1] == t:
                    if key[0] == "indexed_mha" or (key[0] == "gqa" and key[8]):
                        selected = m._infer_report[str(key)]["selected"]
        result[m.kind] = selected
    return result


def _trajectory_windows(model):
    return [window for layer in model.layers if layer.has_memory
            for window in layer.memory._trajectory_workspaces.values()]


def _fast_memory(model, cache, decoder=None):
    import torch

    footprint = memory(cache, weight_bytes(model), cache_sizes=cache.memory_bytes())
    footprint["valid_cache_bytes"] = sum(t.numel() * t.element_size() for t in cache.active_tensors().values())
    trajectory = dict(staging_bytes=0, workspace_bytes=0, graph_pool_reserved_bytes=0)
    for layer in model.layers:
        if layer.has_memory:
            for key, value in layer.memory.trajectory_workspace_bytes().items():
                trajectory[key] += value
    trajectory["retained_graphs"] = len(_trajectory_windows(model))
    footprint["trajectory_prefill_graph"] = trajectory
    footprint["other_live_bytes"] -= trajectory["staging_bytes"] + trajectory["workspace_bytes"]
    footprint["graph_pool_reserved_bytes"] = trajectory["graph_pool_reserved_bytes"]
    if decoder is not None:
        for graph, _ in decoder.graphs.values():
            footprint["graph_pool_reserved_bytes"] += sum(
                seg["total_size"] for seg in torch.cuda.memory_snapshot(graph.pool())
            )
    return footprint


def _trajectory_fast_workspace(model, operation):
    """Measure transient allocations separately from the retained trajectory windows."""
    import torch
    from unittest.mock import patch

    peak = 0

    def measure(fn):
        def run(*args, **kwargs):
            nonlocal peak
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            result = fn(*args, **kwargs)
            peak = max(peak, torch.cuda.max_memory_allocated() - max(before, torch.cuda.memory_allocated()))
            return result
        return run

    with ExitStack() as stack:
        for layer in model.layers:
            if layer.has_memory:
                m = layer.memory
                stack.enter_context(patch.object(m, "forward_infer", measure(m.forward_infer)))
        if any(layer.has_memory for layer in model.layers):
            operation()
    return peak


def _require_finite(scores, phase):
    if not scores.isfinite().all().item():
        if __package__:
            from pace.infer.engine import InferenceQualificationError
        else:
            from pace.infer.engine import InferenceQualificationError
        raise InferenceQualificationError(f"non-finite logits during {phase}")


def prefill_fast(model, ids, warmup, repeats, mode):
    import torch
    if __package__:
        from pace.infer.engine import StaticInferenceCache
    else:
        from pace.infer.engine import StaticInferenceCache

    def run():
        cache = StaticInferenceCache(model, *ids.shape, ids.device)
        scores, _ = cache.prefill_(ids, mode=mode)
        return scores, cache

    prior_windows = set(_trajectory_windows(model))
    # A zero-warmup run still qualifies its selected kernels outside the event pair.
    for _ in range(max(1, warmup)):
        warm_scores, warm_cache = run()
        del warm_cache
    _require_finite(warm_scores, "prefill warmup")
    del warm_scores
    torch.cuda.synchronize()
    windows = _trajectory_windows(model)
    capture_ms = sum(w.capture_ms for w in windows if w not in prior_windows)
    replays_before = {w: w.replays for w in windows}
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        scores, cache = run()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        footprint = _fast_memory(model, cache)
        del scores, cache
    graphs_used = sum(w.replays > replays_before[w] for w in windows)
    footprint["trajectory_temp_above_entry_exit_bytes"] = _trajectory_fast_workspace(model, run)
    return dict(batch=ids.size(0), context=ids.size(1), mode=mode, cuda_graph_count=graphs_used, capture_ms=capture_ms,
                prime_ms=0.0, **summarize(samples, ids.numel()), memory=footprint)


def decode_fast(model, ids, prime_chunk, warmup, steps, mode, check=None):
    import torch
    if __package__:
        from pace.infer.engine import GraphedDecoder, StaticInferenceCache
    else:
        from pace.infer.engine import GraphedDecoder, StaticInferenceCache

    b, context = ids.shape
    cache = StaticInferenceCache(model, b, context + warmup + steps, ids.device)
    decoder = GraphedDecoder(model, cache, mode=mode)
    torch.cuda.synchronize()
    start = time.perf_counter()
    decoder.capture(prompt=ids, prime_chunk=prime_chunk)
    torch.cuda.synchronize()
    capture_ms = (time.perf_counter() - start) * 1000

    def prime():
        for chunk in ids.split(prime_chunk, 1):
            scores, _ = cache.prefill_(chunk, mode=mode)
        decoder.start_(scores[:, -1].argmax(-1, keepdim=True))
        return scores

    verification = {}
    if check is None:
        _require_finite(prime(), "decode prime warmup")
        cache.reset_()
    else:
        verified = check(ids, warmup + steps, decoder)
        verification["verification"] = verified
        if not verified["passed"]:
            return dict(**verification, capture_ms=capture_ms, cuda_graph_count=len(decoder.graphs))

    # Both paths have now exercised the prime shapes and reset the cache.
    torch.cuda.synchronize()
    start = time.perf_counter()
    prime()
    torch.cuda.synchronize()
    prime_ms = (time.perf_counter() - start) * 1000
    for _ in range(warmup):
        decoder.replay()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(steps)]
    for begin, end in pairs:
        begin.record()
        last_scores, _ = decoder.replay()
        end.record()
    torch.cuda.synchronize()
    samples = [a.elapsed_time(z) for a, z in pairs]
    footprint = _fast_memory(model, cache, decoder)
    _require_finite(last_scores, "timed decode")
    # Measure only the trajectory launchers. Their scratch depends on B and the
    # closing phase, not on growing the entire model's context another 16 steps.
    def boundary_step():
        sample = model.embed(ids[:, :1]).to(cache.dtype)
        for layer, entry in zip(model.layers, cache.layers):
            if layer.has_memory:
                traj = dict(entry["trajectory"])
                traj["pos_gpu"] = torch.full_like(cache.pos_gpu, cache.chunk - 1)
                q, k, v, _ = layer._memory_inputs(sample)
                layer.memory.forward_infer(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), traj,
                                           start=None, traj_boundary=True, mode=mode)

    footprint["trajectory_temp_above_entry_exit_bytes"] = _trajectory_fast_workspace(model, boundary_step)
    attention = workload_attention(model, b, 1, mode, decode=True)
    for _, plan in cache._decode_plans.values():
        attention["gqa"] = plan["selected"]
    return dict(batch=b, context=context, first_timed_context=context + warmup, mode=mode, attn_backend=attention,
                cuda_graph_count=len(decoder.graphs), capture_ms=capture_ms, prime_ms=prime_ms,
                grouped_fallback=decoder.grouped_fallback, **verification, **summarize(samples, b), memory=footprint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefill-lengths", type=int, nargs="+", default=[2048, 8192, 32768])
    parser.add_argument("--decode-batches", type=int, nargs="+", default=[1, 64])
    parser.add_argument("--decode-context", type=int, default=2048)
    parser.add_argument("--prime-chunk", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--prefill-repeats", type=int, default=5)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--mode", choices=("eager", "graph", "optimized"), default="eager")
    parser.add_argument("--verify-eager", action="store_true", help="Compare logits and cache state against the independent eager reference")
    parser.add_argument("--fa3-dir", type=Path, help="Optional verified SM90 FA3 build directory for optimized prefill")
    args = parser.parse_args(argv)
    if args.fa3_dir and args.mode != "optimized":
        parser.error("--fa3-dir applies to optimized mode")
    if (
        min(
            *args.prefill_lengths,
            *args.decode_batches,
            args.decode_context,
            args.prime_chunk,
            args.prefill_repeats,
            args.decode_steps,
        )
        < 1
        or args.warmup < 0
    ):
        parser.error("lengths, batch sizes, repeats and steps must be positive; warmup may be zero")
    import torch

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, backends = load_benchmark_model(args.checkpoint, device, args.mode, args.fa3_dir)
    weights = weight_bytes(model)
    rng = torch.Generator(device=device).manual_seed(17)
    vocab = model.cfg["vocab_size"]
    result = dict(
        checkpoint=str(args.checkpoint.resolve()),
        gpu=torch.cuda.get_device_name(device),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        compute_dtype="bfloat16",
        mode=args.mode,
        attn_backend=backends,
        warmup=args.warmup,
        prefill=[],
        decode=[],
    )
    if __package__:
        from pace.infer.engine import InferenceQualificationError
    else:
        from pace.infer.engine import InferenceQualificationError

    check = None
    if args.verify_eager and args.mode != "eager":
        from scripts.verify_equivalence import verify_workload

        def check(ids, steps, decoder=None):
            return verify_workload(model, ids, mode=args.mode, prime_chunk=args.prime_chunk, steps=steps,
                                   checkpoint=args.checkpoint, check_state=True, decoder=decoder)

    failure = None
    workloads = [("prefill", 1, length) for length in args.prefill_lengths]
    workloads.extend(("decode", b, args.decode_context) for b in args.decode_batches)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for kind, batch, length in workloads:
            ids = torch.randint(vocab, (batch, length), device=device, generator=rng)
            if args.mode == "eager":
                if kind == "prefill":
                    row = prefill(model, ids, args.warmup, args.prefill_repeats, weights)
                else:
                    row = decode(model, ids, args.prime_chunk, args.warmup, args.decode_steps, weights)
                row.update(mode="eager", equivalence="reference", cuda_graph_count=0, capture_ms=0.0, prime_ms=None)
            else:
                try:
                    if kind == "prefill":
                        row = {}
                        if check is not None:
                            row["verification"] = check(ids, 0)
                        if check is None or row["verification"]["passed"]:
                            row.update(prefill_fast(model, ids, args.warmup, args.prefill_repeats, args.mode))
                    else:
                        row = decode_fast(model, ids, args.prime_chunk, args.warmup, args.decode_steps, args.mode, check)
                except InferenceQualificationError as error:
                    row = {"verification": {"passed": False, "all_equal": False, "reason": str(error)}}
                row.update(mode=args.mode, batch=batch, context=length)
                verification = row.get("verification")
                if verification is None:
                    row["equivalence"] = "unverified"
                elif verification["passed"]:
                    row["equivalence"] = "numerically_verified"
                else:
                    row["equivalence"] = "failed"
                    failure = verification.get("reason") or "numerical comparison with eager failed"
                    row["error"] = failure
            if "attn_backend" not in row:
                row["attn_backend"] = workload_attention(model, batch, length, row["mode"], decode=kind == "decode")
            if kind == "decode" and args.mode == "eager":
                row["prime_ms"] = eager_prime_ms(model, ids, args.prime_chunk)
            result[kind].append(row)
            if failure is not None:
                break
    result["kernel_plans"] = {}
    for name, m in model.named_modules():
        entries = {}
        for field in ("trajectory_plans", "direct_plans", "infer_math_plans", "_infer_delta_plans", "copy_plans"):
            plans = getattr(m, field, None)
            if plans:
                entries[field.lstrip("_")] = {str(k): v for k, v in plans.items()}
        if getattr(m, "_infer_report", None):
            entries["infer_reports"] = m._infer_report
        if entries:
            result["kernel_plans"][name] = entries
    atomic_json(args.output, result)
    if failure is not None:
        raise SystemExit(f"{args.mode} benchmark failed: {failure}; see {args.output}")


if __name__ == "__main__":
    main()
