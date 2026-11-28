"""Offline, data-parallel evaluation across five open-source backbone architectures."""

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "backbones.json"
CORPORA = ("dolma3_holdout", "code_holdout", "paloma_pes2o", "paloma_arxiv", "paloma_m2d2")
CHOICES = ("arc_easy", "arc_challenge", "hellaswag_val")
SOLUTIONS = ("gsm8k_test", "humaneval", "mbpp_test")
TASKS = CORPORA + CHOICES + SOLUTIONS
ARC_SCHEMA = dict(id=str, question=str, choices=list, labels=list, answerKey=str)
TEXT_SCHEMA = dict(id=str, text=str, subdomain=str)
SCHEMAS = {
    **dict.fromkeys(CORPORA, TEXT_SCHEMA),
    "dolma3_holdout": dict(id=str, text=str),
    **dict.fromkeys(CHOICES[:2], ARC_SCHEMA),
    "gsm8k_test": dict(id=str, question=str, answer=str),
    "humaneval": dict(task_id=str, prompt=str, canonical_solution=str),
    "mbpp_test": dict(task_id=(int, str), prompt=str, code=str),
    "hellaswag_val": dict(ind=int, activity_label=str, ctx=str, endings=list, label=int),
}


def atomic_json(path, data):
    """Publish only a complete result; the temporary and destination share a filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.chmod(out.name, 0o644)
    os.replace(out.name, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path, task, rank=0, world=1):
    schema = {name: kind if isinstance(kind, tuple) else (kind,) for name, kind in SCHEMAS[task].items()}
    with path.open(encoding="utf8") as f:
        for index, line in enumerate(f):
            if index % world != rank or not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{index + 1}: expected a JSON object")
            for name, kinds in schema.items():
                if type(row.get(name)) not in kinds:
                    raise ValueError(f"{path}:{index + 1}: invalid or missing {name}")
            if task in CHOICES:
                options = row["endings"] if task == "hellaswag_val" else row["choices"]
                if len(options) < 2 or not all(isinstance(v, str) and v.strip() for v in options):
                    raise ValueError(f"{path}:{index + 1}: invalid choices")
                if task == "hellaswag_val":
                    valid = 0 <= row["label"] < len(options)
                else:
                    labels = row["labels"]
                    valid = (
                        len(labels) == len(options)
                        and all(isinstance(v, str) for v in labels)
                        and len(set(labels)) == len(labels)
                        and row["answerKey"] in labels
                    )
                if not valid:
                    raise ValueError(f"{path}:{index + 1}: invalid gold choice")
            yield row


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def packed_files(path, task, tok, eos, directory):
    """Negative ones-complement IDs mark inserted EOS. Source text EOS stays scorable."""
    import numpy as np

    groups, starts, run_domains = {}, [], []
    from itertools import islice

    dest = directory / f"{task}.i32"
    offset = 0
    with dest.open("wb") as out:
        stream = rows(path, task)
        while records := list(islice(stream, 128)):
            encoded = tok.encode_batch([r["text"] for r in records], add_special_tokens=False)
            for row, seq in zip(records, encoded):
                name = "" if task == "dolma3_holdout" else row["subdomain"]
                if name not in groups:
                    groups[name] = dict(index=len(groups), records=0, tokens=0, bytes=0)
                info = groups[name]
                if not run_domains or run_domains[-1] != info["index"]:
                    starts.append(offset)
                    run_domains.append(info["index"])
                ids = seq.ids
                if row["text"] and not ids:
                    raise ValueError(f"{path}: tokenizer omitted {row['id']}")
                out.write(np.asarray([~eos, *ids], dtype="<i4").tobytes())
                info["records"] += 1
                info["tokens"] += len(ids)
                info["bytes"] += len(row["text"].encode("utf8"))
                offset += len(ids) + 1
    if not groups:
        raise ValueError(f"{path} contains no records")
    return dict(path=str(dest), groups=groups, starts=starts, run_domains=run_domains)


def packed_score(info, model, device, rank, world, batch, width, eos):
    import numpy as np
    import torch
    import torch.distributed as dist

    stream = np.memmap(info["path"], dtype="<i4", mode="r")
    starts, run_domains = np.asarray(info["starts"]), np.asarray(info["run_domains"])
    n_windows = math.ceil((len(stream) - 1) / width)
    groups = info["groups"]
    stats = torch.zeros((len(groups), 2), device=device, dtype=torch.float64)
    for window in range(rank * batch, n_windows, world * batch):
        count = min(batch, n_windows - window)
        offset = window * width
        raw = stream[offset : offset + count * width + 1]
        if len(raw) < count * width + 1:
            raw = np.pad(raw, (0, count * width + 1 - len(raw)), constant_values=~eos)
        x = torch.from_numpy(np.where(raw[:-1] < 0, ~raw[:-1], raw[:-1]).reshape(count, width)).to(
            device, torch.long
        )
        y = torch.from_numpy(np.where(raw[1:] < 0, -100, raw[1:]).reshape(count, width)).to(device, torch.long)
        nll, _ = model(x, labels=y, reduction="none")
        if len(groups) == 1:
            stats[0, 0] += nll.sum(dtype=torch.float64)
            stats[0, 1] += (y != -100).sum()
        else:
            # Assign each shifted target to its originating document. The file
            # and subdomain reports use exactly the same global packed context.
            positions = np.arange(offset + 1, offset + 1 + count * width)
            group = run_domains[np.searchsorted(starts, positions, side="right") - 1]
            group = torch.from_numpy(group).to(device)
            stats[:, 0].index_add_(0, group, nll.flatten().double())
            stats[:, 1].index_add_(0, group, (y.flatten() != -100).double())
    if world > 1:
        dist.all_reduce(stats)
    output = {}
    values = stats.tolist()
    for name, meta in groups.items():
        nll, scored = values[meta["index"]]
        if int(scored) != meta["tokens"]:
            raise RuntimeError(f"Packed target count {scored} differs from {meta['tokens']} in {info['path']}")
        output[name] = with_bpb(dict(nll=nll, tokens=int(scored), bytes=meta["bytes"], records=meta["records"]))
    return output


def with_bpb(stats):
    if stats["bytes"] == 0:
        raise ValueError("Cannot score a corpus with zero target bytes")
    return {**stats, "bpb": stats["nll"] / (math.log(2) * stats["bytes"])}


def conditional_scores(model, tok, device, eos, prefix, targets, width, batch):
    """A hard BPE boundary preserves the exact target bytes (including code indentation).

    Each label is scored once. Long continuations use overlapping windows with
    half a window of left context when available.
    """
    import torch

    context = [eos, *encode(tok, prefix)]
    requests = []
    token_counts = []
    for item, target in enumerate(targets):
        continuation = encode(tok, target)
        if not continuation:
            raise ValueError(f"Conditional likelihood requires a nonempty encoded target: {target!r}")
        token_counts.append(len(continuation))
        ids = context + continuation
        start = len(context)
        while start < len(ids):
            # If it fits, use the whole available context rather than slicing an answer in half.
            stop = (
                len(ids) if len(ids) - start <= width // 2 or len(ids) <= width + 1 else start + max(1, width // 2)
            )
            left = max(0, stop - 1 - width)
            requests.append((item, ids[left : stop - 1], [-100] * (start - left - 1) + ids[start:stop]))
            start = stop
    nll = torch.zeros(len(targets), device=device, dtype=torch.float64)
    requests.sort(key=lambda req: len(req[1]))
    for start in range(0, len(requests), batch):
        chunk = requests[start : start + batch]
        length = len(chunk[-1][1])
        x = torch.tensor([a + [eos] * (length - len(a)) for _, a, _ in chunk], device=device)
        y = torch.tensor([b + [-100] * (length - len(b)) for _, _, b in chunk], device=device)
        losses, _ = model(x, labels=y, reduction="none")
        dest = torch.tensor([i for i, _, _ in chunk], device=device)
        nll.index_add_(0, dest, losses.sum(dim=1, dtype=torch.float64))
    return nll.tolist(), token_counts


def clean_hellaswag(text):
    text = re.sub(r"\.? \[title\]", ". ", text.strip())
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def normalized_prefix(prediction, target):
    def normalize(s):
        return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

    pred, answer = normalize(prediction), normalize(target)
    return pred.startswith(answer)


def greedy(model, tok, device, eos, prompt, answer):
    import torch

    cache = {}
    prefix = [eos, *encode(tok, prompt)]
    ids = torch.tensor([prefix], device=device)
    generated = []
    limit = len(encode(tok, answer)) + 8
    for _ in range(limit):
        scores, _ = model(ids, cache=cache, last_only=True)
        ids = scores[:, -1].argmax(-1, keepdim=True)
        token = ids.item()
        if token == eos:
            break
        generated.append(token)
    return tok.decode(generated, skip_special_tokens=False), len(prefix)


def evaluate_rows(path, task, model, tok, device, eos, rank, world, width, batch):
    import torch.distributed as dist

    # nll, token count, bytes, items, exact/choice correct, prefix correct, prompt length
    totals = defaultdict(lambda: [0.0] * 7)
    for row in rows(path, task, rank, world):
        bucket = totals[""]
        bucket[3] += 1
        if task in CHOICES:
            if task == "hellaswag_val":
                prompt = clean_hellaswag(row["activity_label"] + ": " + row["ctx"])
                options = [clean_hellaswag(o) for o in row["endings"]]
                gold = row["label"]
            else:
                prompt = "Question: " + row["question"] + "\nAnswer:"
                options = row["choices"]
                gold = row["labels"].index(row["answerKey"])
            targets = [" " + option for option in options]
            loss, _ = conditional_scores(model, tok, device, eos, prompt, targets, width, batch)
            # OLMES acc_per_char counts Unicode characters in the actual continuation.
            pred = min(range(len(targets)), key=lambda i: loss[i] / len(targets[i]))
            bucket[4] += pred == gold
        elif task in SOLUTIONS:
            if task == "gsm8k_test":
                prompt, target = "Question: " + row["question"] + "\nAnswer: ", row["answer"]
            elif task == "mbpp_test":
                prompt, target = row["prompt"] + "\n", row["code"]
            else:
                prompt, target = row["prompt"], row["canonical_solution"]
            loss, counts = conditional_scores(model, tok, device, eos, prompt, [target], width, batch)
            bucket[0] += loss[0]
            bucket[1] += counts[0]
            bucket[2] += len(target.encode("utf8"))
    shards = [None] * world
    if world > 1:
        dist.all_gather_object(shards, dict(totals))
    else:
        shards[0] = totals
    merged = defaultdict(lambda: [0.0] * 7)
    for shard in shards:
        for key, value in shard.items():
            merged[key] = [a + b for a, b in zip(merged[key], value)]
    if not merged:
        raise ValueError(f"{path} contains no records")

    def result(v):
        nll, tokens, nbytes, items, correct, prefix, length = v
        if task in CHOICES:
            return dict(records=int(items), acc_per_char=correct / items)
        if task in SOLUTIONS:
            return with_bpb(dict(records=int(items), nll=nll, tokens=int(tokens), bytes=int(nbytes)))

    return result(merged[""])


def get_model(path, device):
    from scripts.train_backbone import load_model_for_eval
    return load_model_for_eval(path, device).eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--dolma-holdout", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--sequence-length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sequence_length < 2 or args.batch_size < 1:
        parser.error("sequence length must be at least 2 and batch size positive")
    import torch
    import torch.distributed as dist
    from tokenizers import Tokenizer

    manifest = json.loads(args.config.read_text())
    dataset_dir = args.dataset_dir or Path(manifest["dataset_dir"])
    tokenizer_path = (args.tokenizer_dir or Path(manifest["tokenizer_dir"])) / "tokenizer.json"
    dolma = args.dolma_holdout or Path(manifest["dolma3_holdout"])
    paths = {t: dolma if t == "dolma3_holdout" else dataset_dir / (t + ".jsonl") for t in args.tasks}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        parser.error("missing offline datasets: " + ", ".join(missing))
    tokenizer_digest = file_sha256(tokenizer_path)
    if tokenizer_digest != manifest["tokenizer_sha256"]:
        raise ValueError(f"{tokenizer_path} does not match the training tokenizer digest")
    tok = Tokenizer.from_file(str(tokenizer_path))
    eos = tok.token_to_id("<eos>")
    if eos is None:
        raise ValueError(f"{tokenizer_path} has no <eos> token")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    model = get_model(args.checkpoint, device)
    if model.cfg["tokenizer_sha256"] != tokenizer_digest or model.cfg["vocab_size"] != tok.get_vocab_size():
        raise ValueError("checkpoint and evaluation tokenizer differ")
    results = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ExitStack() as cleanup,
    ):
        if rank == 0:
            tmp = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=args.output.parent)))
        for task, path in paths.items():
            if task in CORPORA:
                groups = [packed_files(path, task, tok, eos, tmp) if rank == 0 else None]
                if world > 1:
                    dist.broadcast_object_list(groups, src=0)
                domains = packed_score(
                    groups[0], model, device, rank, world, args.batch_size, args.sequence_length, eos
                )
                stats = {k: sum(d[k] for d in domains.values()) for k in ("nll", "bytes", "tokens", "records")}
                result = with_bpb(stats)
                if task != "dolma3_holdout":
                    result["by_subdomain"] = domains
            else:
                result = evaluate_rows(
                    path, task, model, tok, device, eos, rank, world, args.sequence_length, args.batch_size
                )
            if rank == 0:
                results[task] = {**result, "path": str(path), "sha256": file_sha256(path)}
                print(task, json.dumps(result, ensure_ascii=False), flush=True)
        if rank == 0:
            atomic_json(
                args.output,
                dict(
                    checkpoint=str(args.checkpoint.resolve()),
                    tasks=results,
                    tokenizer_sha256=tokenizer_digest,
                    world_size=world,
                    sequence_length=args.sequence_length,
                    choice_metric="zero-shot OLMES acc_per_char",
                    solution_tokenization="separately encoded prefix and exact UTF-8 target",
                ),
            )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
