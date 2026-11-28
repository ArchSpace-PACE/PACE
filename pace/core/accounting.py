"""Exact integer FLOPs and parameter ledger (forward + backward VJP).

MAC=2, reductions charge n-rows adds, scalar adjoints accumulate. The ledger
describes useful arithmetic and prescribed rematerialization, not hardware
instructions, optimizer work, padding inside Tensor Cores or collectives.
"""

import json
from collections import Counter
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[2] / "configs/backbones.json"

HYBRID_MOE_BACKBONES = frozenset({"glm-5.3-flash", "qwen3.8-flash-next"})
LINEAR_HYBRID_BACKBONES = frozenset({"qwen3.5-0.8b", "glm-5.3-flash", "qwen3.8-flash-next"})
MOE_BACKBONES = frozenset({"intern-s1-pro", "glm-5.3-flash", "qwen3.8-flash-next"})


def resolve_config(backbone, variant, residual_mode=None, engram_enabled=False, *, manifest=None):
    if manifest is None:
        manifest = json.loads(MANIFEST.read_bytes())
    if backbone not in manifest["backbones"]:
        raise ValueError(f"unknown backbone {backbone}")
    hybrid = backbone in HYBRID_MOE_BACKBONES
    linear = backbone in LINEAR_HYBRID_BACKBONES
    is_moe = backbone in MOE_BACKBONES
    allowed = {"baseline", "core", "full"}
    if is_moe:
        allowed.add("core_moe")
    if linear:
        allowed.add("lite")
    if variant not in allowed or (engram_enabled and backbone != "qwen3.8-flash-next"):
        raise ValueError(f"unsupported configuration {backbone}/{variant}, engram={engram_enabled}")
    if residual_mode is None:
        if variant == "baseline":
            residual_mode = "native"
        else:
            residual_mode = "native+depth_attn" if hybrid else "depth_attn_replace"
    if (
        residual_mode not in {"native", "native+depth_attn", "depth_attn_replace"}
        or (variant == "baseline" and residual_mode != "native")
        or (not hybrid and ((variant != "baseline") != (residual_mode == "depth_attn_replace")))
        or (engram_enabled and residual_mode == "depth_attn_replace")
    ):
        raise ValueError(f"invalid residual/engram control {backbone}/{variant}/{residual_mode}/{engram_enabled}")
    cfg = manifest["common"].copy()
    cfg.update(manifest["backbones"][backbone])
    cfg.update(
        backbone=backbone,
        variant=variant,
        residual_mode=residual_mode,
        engram_enabled=engram_enabled,
        word_order=manifest["word_order"],
        tokenizer_sha256=manifest["tokenizer_sha256"],
    )
    if is_moe and variant in ("core_moe", "full"):
        cfg.update(shared=True, shared_gate=True)
    return cfg


def account(cfg, batch, length, histogram, *, k=None):
    """Count one rank's executed input shape. Histogram excludes ignored labels."""
    backbone = cfg["backbone"]
    variant = cfg["variant"]
    core = variant != "baseline"
    depth = core and cfg["residual_mode"] != "native"
    hc = backbone in HYBRID_MOE_BACKBONES and cfg["residual_mode"] != "depth_attn_replace"
    outer_rms = True
    h = cfg["h"]
    n = batch * length
    vocab = cfg["vocab_size"]
    valid = sum(histogram)
    top_k = cfg["top_k"] if k is None else k
    causal = batch * length * (length + 1) // 2
    strict = causal - n
    params = [0, 0, 0]  # active, all non-lexical, lexical tables
    parts, operations = Counter(), Counter()
    value_widths = set()
    section = "embed"

    def charge(op, count):
        parts[section] += count
        operations[op] += count

    def parameter(active, total=None):
        params[0] += active
        params[1] += active if total is None else total

    def mm(products, left=1, right=1, replay=0):
        charge("contract", 2 * products * (1 + left + right))
        if replay:
            charge("contract_replay", 2 * products * replay)

    def add(size, a=1, b=1):
        charge("add", size * (1 + a + b))

    def mul(size, a=1, b=1):
        charge("multiply", size * (1 + 2 * a + 2 * b))

    def div(size, a=1, b=1):
        charge("divide", size * (1 + 2 * a + 3 * b))

    def square(size, grad=1):
        charge("square", size * (1 + 3 * grad))

    def reduce(size, rows, grad=1):
        charge("reduce", size - rows + grad * size)

    def sigmoid(size, grad=1):
        charge("sigmoid", size * (4 + 4 * grad))

    def exp(size, grad=1):
        charge("exp", size * (1 + 2 * grad))

    def rsqrt(size, grad=1):
        charge("rsqrt", size * (1 + 5 * grad))

    def silu(size):
        sigmoid(size)
        mul(size)

    def softmax(size, rows):
        charge("softmax", 9 * size - 2 * rows)

    def norm(rows, width, learned=True, mean=True):
        size = rows * width
        square(size)
        reduce(size, rows)
        if mean:
            mul(rows, 1, 0)
        add(rows, 1, 0)
        rsqrt(rows)
        mul(size)
        if learned:
            mul(size)

    def rms(rows, width):
        parameter(width)
        norm(rows, width)

    def project(i, o):
        parameter(i * o)
        mm(n * i * o)

    def embedding(rows, width, read_width):
        params[2] += rows * width
        charge("embedding_scatter", n * read_width)

    def conv(width, taps, identity=False):
        parameter(width * taps)
        mm(n * width * taps)
        if identity:
            add(n * width)

    def gate(size, heads):
        sigmoid(heads)
        mul(size)

    def ffn(width, copies=1, selected=1):
        weights = 3 * h * width
        parameter(weights * selected, weights * copies)
        mm(n * selected * weights)
        entries = n * selected * width
        if core:
            entries = 3 * entries // 2
            charge("relu_vjp", entries)
            square(entries)
        else:
            if backbone == "glm-5.3-flash":
                charge("clip_vjp", 2 * entries)
            silu(entries)
            mul(entries)

    def attention_scores(edges, heads, dim):
        rows = n * heads
        scores = edges * heads
        mul(rows * dim, 1, 0)
        mm(scores * dim, replay=1)
        mm(scores * dim)
        softmax(scores, rows)
        charge("attention_lse_and_replay", 2 * rows + 2 * scores)

    def indexed(heads, dim, mla):
        pool, cap = cfg["pool_size"], cfg["index_budget"] // cfg["pool_size"]
        full, tail = divmod(length, pool)

        # sum floor(t/pool) and sum min(cap,floor(t/pool)), t=1..length.
        def complete_prefix(blocks, rem):
            return pool * blocks * (blocks - 1) // 2 + blocks * (rem + 1)

        all_pools = batch * complete_prefix(full, tail)
        selected = all_pools
        if full > cap:
            selected -= batch * complete_prefix(full - cap, tail)
        tail_edges = batch * (full * pool * (pool - 1) // 2 + tail * (tail + 1) // 2)
        edges = pool * selected + tail_edges
        rows = batch * max(0, length - pool + 1)
        ih, ix = cfg["index_heads"], cfg["index_dim"]
        candidates, winners = all_pools * ih, selected * ih
        pool_rows = batch * full
        if mla:
            project(cfg["q_rank"], ih * ix)
            project(h, ix)
            parameter(2 * ix)
            reduce(n * ix, n)
            mul(n, 1, 0)
            add(n * ix)
            norm(n, ix)
            add(n * ix)
            project(h, ix)
            parameter(pool * ix)
            add(n * ix)
            softmax(n * ix, pool_rows * ix)
            mm(n * ix)
            project(h, ih)
            mul(n * ih, 1, 0)
        else:
            project(h, (ih + 1) * ix)
            reduce(n * ix, pool_rows * ix)
            mul(pool_rows * ix, 1, 0)
            rms(pool_rows, ix)
            rms(n * ih, ix)
            charge("rotate", 7 * (pool_rows + n * ih) * ix // 4)
        charge("index_scores", 2 * candidates * ix + 4 * winners * ix)
        charge("index_scaling", (candidates + 2 * winners) if mla else (all_pools + 2 * selected))
        charge("relu_vjp", winners)
        charge("index_head_reduce", (2 * candidates + 4 * winners) if mla else (candidates - all_pools + winners))
        attention_scores(edges, heads, dim)
        reduce(pool * selected * heads, selected, 0)
        reduce(selected, rows, 0)
        div(selected, 0, 0)
        charge("index_teacher_ce", 10 * selected + 2 * rows)
        reduce(rows, 1)
        mul(1, 1, 0)
        add(1)

    def full_attention():
        heads, kv, dim = cfg["q_heads"], cfg["kv_heads"], cfg["head_dim"]
        q, v = heads * dim, kv * dim
        mla = backbone == "glm-5.3-flash"
        gated = backbone in ("qwen3.5-0.8b", "qwen3.8-flash-next")
        if mla:
            qr, kr = cfg["q_rank"], cfg["kv_rank"]
            project(h, qr)
            rms(n, qr)
            project(qr, q)
            project(h, kr)
            rms(n, kr)
            project(kr, 2 * v)
        else:
            project(h, q * (1 + gated))
            project(h, v)
            project(h, v)
        project(q, h)
        if core:
            conv(q + 2 * v, 3, True)
        if core or backbone not in ("internlm3", "glm-5.3-flash"):
            rms(n * heads, dim)
            rms(n * kv, dim)
        if not mla:
            charge("rotate", 7 * n * (heads + kv) * (dim // 4 if gated else dim))
        if core:
            value_widths.add(v)
            project(h, kv)
            gate(n * v, n * kv)
            add(n * v)
        if backbone in HYBRID_MOE_BACKBONES:
            indexed(heads, dim, mla)
        else:
            attention_scores(causal, heads, dim)
        if gated:
            gate(n * q, n * q)
        elif core:
            project(h, heads)
            gate(n * q, n * heads)

    def linear_attention():
        kh, vh, d = cfg["linear_k_heads"], cfg["linear_v_heads"], cfg["linear_dim"]
        kda = backbone == "glm-5.3-flash"
        keys, values = kh * d, vh * d
        project(h, 2 * keys + values)
        conv(2 * keys + values, 4)
        silu(n * (2 * keys + values))
        if kda:
            for _ in range(2):
                project(h, d)
                project(d, values)
            project(h, vh)
            parameter(vh + values)
            add(n * values)
            exp(vh)
            mul(n * values)
            sigmoid(n * values)
            mul(n * values, 1, 0)
        else:
            project(h, values)
            project(h, 2 * vh)
            parameter(2 * vh)
            add(n * vh)
            charge("softplus", 8 * n * vh)
            exp(vh)
            mul(n * vh)
            mul(n * vh, 1, 0)
        sigmoid(n * vh)
        for _ in range(2):
            norm(n * kh, d, False, False)
        mul(n * keys, 1, 0)
        if core:
            value_widths.add(values)
            project(h, vh)
            gate(n * values, n * vh)
            add(n * values)
        c = 64
        blocks = batch * ((length + c - 1) // c) * vh
        rows = blocks * c
        lower = blocks * c * (c - 1) // 2
        incl = lower + rows
        gd = d if kda else 1
        charge("wy_prefix", 2 * blocks * (c - 1) * gd)
        if kda:
            diagonal = blocks * 4 * 16 * 15 // 2
            off = blocks * 6
            add(diagonal * d)
            exp(diagonal * d)
            mul(diagonal * d)
            mm(diagonal * d)
            mm((diagonal + rows) * d)
            add(2 * off * 16 * d)
            exp(2 * off * 16 * d)
            mul(3 * off * 16 * d)
            mm(2 * off * 16 * 16 * d)
        else:
            add(lower)
            exp(lower)
            mm(lower * d)
            mm(incl * d)
            mul(lower)
            mul(lower)
        mul(lower)
        exp(rows * gd)
        mul(2 * rows * d)
        mul(2 * rows * d)
        mm(lower * 2 * d)
        mm(rows * d * d)
        add(rows * d)
        mm(rows * d * d)
        mm(incl * d)
        add(rows * d)
        add(rows * gd)
        exp(rows * gd)
        mul(rows * d)
        mul(blocks * d * d)
        mm(rows * d * d)
        add(blocks * d * d)
        rms(n * vh, d)
        if kda:
            sigmoid(n * values)
        else:
            silu(n * values)
        mul(n * values)
        project(values, h)

    def trajectory():
        d, heads = cfg["trajectory_dim"], cfg["trajectory_heads"]
        inner = 2 * d
        blocks = batch * ((length + 15) // 16)
        updated = (blocks - batch) * heads
        qt, ut = n * heads, updated * 16
        project(h, heads * 3 * d)
        rms(qt, d)
        rms(qt, d)
        project(heads * d, h)
        project(h, heads)
        parameter(2 * heads * d * inner)

        def features(tokens, grad):
            size = tokens * inner
            sigmoid(size, grad)
            mul(size, grad, grad)
            square(size, grad)
            reduce(size, tokens, grad)
            charge("clip_vjp", tokens * grad)
            rsqrt(tokens, grad)
            mul(size, grad, grad)

        for grad in (0, 1):  # detached numerical trajectory; differentiable local replay
            size = ut * inner
            mm(5 * ut * inner * d, grad, grad)
            features(ut, grad)
            add(ut * d, grad, grad)
            mul(2 * updated * inner * d, grad, 0)
            mul(size, grad, grad)
            reduce(size, ut, grad)
            mul(size, grad, grad)
            square(ut, grad)
            mul(ut, grad, grad)
            mul(size, grad, grad)
            mul(size, grad, grad)
            add(size, grad, grad)
            add(size, 0, grad)
            mul(size, grad, grad)
            mul(size, grad, grad)
            add(size, grad, grad)
            mul(size, grad, grad)
        mm(2 * qt * d * inner)
        features(qt, 1)
        elems = 2 * updated * d * inner
        states = 2 * blocks * heads * d * inner
        charge("trajectory_filter_and_adjoint", 3 * states + 15 * elems)
        gate(qt * d, qt)
        add(n * h)

    def depth_attention(sub):
        sources = 1 + (sub + 3) // 4
        rank = cfg["depth_rank"]
        parameter(2 * rank)
        norm(n * sources, rank)
        mm(n * sources * rank)
        softmax(n * sources, n)
        mm(n * sources * h)
        if hc:
            add(n * h)

    def hyper(final=False):
        if backbone == "glm-5.3-flash":
            if final:
                reduce(n * 4 * h, n * h)
                mul(n * h, 1, 0)
                return
            norm(n, 4 * h, False)
            project(4 * h, 24)
            parameter(27)
            mul(n * 24)
            add(n * 24)
            sigmoid(n * 8)
            add(n * 4, 1, 0)
            mul(n * 4, 1, 0)
            softmax(n * 16, n * 4)
            add(n * 16, 1, 0)
            # Nineteen row/column rounds follow the first column normalization.
            charge("sinkhorn_normalize", 39 * ((16 + 12) * n + 8 * n + 96 * n))
            mm(n * 4 * h)
            mm(n * 16 * h)
            mul(n * 4 * h)
            add(n * 4 * h)
        else:
            rank = cfg["hc_rank"]
            parameter(4 * h)
            norm(n * 4, h)
            project(4 * h, rank)
            mul(n * rank, 1, 0)
            silu(n * rank)
            project(rank, 4 * h)
            sigmoid(n * 4 * h)
            mm(n * 4 * h)
            mul(n * h, 1, 0)
            if not final:
                project(4 * h, 4)
                mul(n * 4, 1, 0)
                sigmoid(n * 4)
                mul(n * 4, 1, 0)
                mul(n * 4 * h)
                add(n * 4 * h)

    def moe():
        e, width = cfg["experts"], cfg["expert_width"]
        project(h, e)
        if backbone == "glm-5.3-flash":
            sigmoid(n * e)
            charge("choice_bias", n * e)
            reduce(n * top_k, n)
            add(n, 1, 0)
            div(n * top_k)
            mul(n * top_k, 1, 0)
        elif backbone == "intern-s1-pro":
            softmax(n * e, n)
            reduce(n * top_k, n, 0)
            div(n * top_k, 0, 0)
        else:
            softmax(n * e, n)
            reduce(n * top_k, n)
            div(n * top_k)
            reduce(n * e, e)
            mul(e, 1, 0)
            mul(e, 0, 0)
            mm(e, 1, 0)
            mul(1, 1, 0)
            add(1)
        ffn(width, e, top_k)
        mm(n * top_k * h)
        if cfg["shared"]:
            ffn(width)
            if cfg["shared_gate"]:
                project(h, 1)
                gate(n * h, n)
            add(n * h)

    def engram():
        streams, dim = 4, cfg["engram_dim"]
        embedding(cfg["engram_rows"], dim // cfg["engram_heads"], dim)
        project(dim, streams * h)
        project(dim, h)
        for _ in range(3):
            parameter(streams * h)
            norm(n * streams, h)
        mm(n * streams * h)
        mul(n * streams, 1, 0)
        charge("signed_sqrt", 4 * n * streams)
        sigmoid(n * streams)
        mul(n * streams * h)
        conv(streams * h, 4)
        silu(n * streams * h)
        add(n * streams * h)
        add(n * streams * h)

    def selected_ce(rows, classes):
        scores = rows * classes
        mm(scores * h, replay=1)
        charge("selected_ce", 8 * scores + 2 * rows)

    def copy_head():
        d = cfg["pointer_dim"]
        for _ in range(4):
            project(h, d)
            rms(n, d)
        project(h, 3)
        parameter(3)
        add(3 * n)
        charge("copy_gate_log_softmax", 9 * (3 * n - batch) - n)
        for edges, rows in ((causal, n), (strict, n - batch)):
            mul(n * d, 1, 0)
            mm(edges * d, replay=1)
            softmax(edges, rows)
            charge("copy_lse_and_replay", 2 * rows + 2 * edges)
            mm(edges, 1, 0)
        charge("copy_mass_log", 6 * valid)
        add(3 * valid)
        charge("three_way_logsumexp", 22 * valid)

    embedding(vocab, h, h)
    if hc:
        charge("stream_broadcast_vjp", 3 * n * h)
    if variant == "full" and not cfg["engram_enabled"]:
        section = "hash"
        width = cfg["hash_dim"]
        for _ in range(2):
            embedding(cfg["hash_slots"], width, width)
        project(2 * width, h)
        rms(n, h)
        project(h, h)
        gate(n * h, n * h)
        add(n * h)

    for layer in range(cfg["L"]):
        if cfg["engram_enabled"] and layer == 1:
            section = "engram"
            engram()
        section = "residual"
        if hc:
            hyper()
        if depth:
            depth_attention(2 * layer)
        if outer_rms:
            rms(n, h)
        section = "mix"
        if backbone in ("internlm3", "intern-s1-pro") or (layer + 1) % 4 == 0:
            full_attention()
        else:
            linear_attention()
        if core and variant != "lite" and (layer + 1) % 3 == 0:
            section = "trajectory"
            trajectory()
        section = "residual"
        if not hc and (not depth or (2 * layer) % 4):
            add(n * h)
        if hc:
            hyper()
        if depth:
            depth_attention(2 * layer + 1)
        if outer_rms:
            rms(n, h)
        section = "ffn"
        if not cfg["experts"] or (backbone == "glm-5.3-flash" and layer == 0):
            ffn(cfg["ff"])
        else:
            moe()
        section = "residual"
        if not hc or depth:
            add(n * h)
        if hc and depth and (2 * layer) % 4:
            add(n * h)

    if hc:
        hyper(final=True)
    if depth:
        depth_attention(2 * cfg["L"])
    if outer_rms:
        rms(n, h)
    section = "value"
    for width in value_widths:
        embedding(vocab, width, width)
    section = "head"
    if variant == "full":
        cuts = cfg["word_cutoffs"]
        params[2] += (vocab + len(cuts)) * h
        selected_ce(valid, cuts[0] + len(cuts))
        for rows, low, high in zip(histogram[1:], cuts, [*cuts[1:], vocab]):
            selected_ce(rows, high - low)
        add(sum(histogram[1:]))
        copy_head()
    else:
        params[2] += vocab * h
        selected_ce(valid, vocab)
    reduce(valid, 1)
    mul(1, 1, 0)
    return dict(
        N_active=params[0],
        N_total=params[1],
        N_phys=params[1] + params[2],
        flops=sum(parts.values()),
        components=dict(parts),
        operators=dict(operations),
    )


class BatchCost:
    """Compile the ledger's affine target-histogram terms once per shape/k."""

    def __init__(self, cfg, batch, length, k):
        empty = [0] * (1 + len(cfg["word_cutoffs"]))
        base = account(cfg, batch, length, empty, k=k)
        self.fixed = base["flops"]
        self.replay_fixed = base["operators"]["contract_replay"]
        self.replay_per_label = []
        self.per_label = []
        for i in range(len(empty)):
            one = empty.copy()
            one[i] = 1
            row = account(cfg, batch, length, one, k=k)
            self.per_label.append(row["flops"] - self.fixed)
            self.replay_per_label.append(row["operators"]["contract_replay"] - self.replay_fixed)

    def replay(self, histogram):
        return self.replay_fixed + sum(int(n) * c for n, c in zip(histogram, self.replay_per_label))

    def __call__(self, histogram):
        return self.fixed + sum(int(n) * cost for n, cost in zip(histogram, self.per_label))
