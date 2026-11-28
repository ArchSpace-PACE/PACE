"""Inference-owned storage, with one device clock shared by all decoder layers."""

from collections import defaultdict

import torch

from pace.core.attention import CausalAttention


class InferenceQualificationError(RuntimeError):
    """The installed backend has no graph-safe, bitwise-equivalent implementation."""


class StaticInferenceCache:
    """A single batch of equal-length sequences. All tensor addresses survive reset."""

    @torch.inference_mode()
    def __init__(self, model, batch_size, max_seq_len, device, dtype=torch.bfloat16, *, moe_direct_cutoff=1):
        if min(batch_size, max_seq_len) < 1:
            raise ValueError("batch and capacity must be positive")
        if not 0 <= moe_direct_cutoff <= 8:
            raise ValueError("direct MoE cutoff must be between 0 and 8")
        self.model = model
        self.device = torch.device(device)
        if self.device.type == "cuda" and dtype != torch.bfloat16:
            raise ValueError("CUDA static inference requires BF16 cache storage")
        self.dtype = dtype if self.device.type == "cuda" else model.embed.weight.dtype
        self.batch_size, self.max_seq_len = b, c = batch_size, max_seq_len
        self._bytes = defaultdict(int)
        self._recording = False

        def allocate(kind, shape, dt=None):
            tensor = torch.empty(shape, device=self.device, dtype=dt or self.dtype)
            self._bytes[kind] += tensor.numel() * tensor.element_size()
            return tensor

        self.pos_gpu = allocate("position", (1,), torch.int32)
        self.layers = []
        self._decode_plans = {}
        self.pool = None
        self.chunk = None
        for idx, layer in enumerate(model.layers):
            m = layer.mixer
            mix = {"pos_gpu": self.pos_gpu}
            entry = {"mixer": mix, "moe_cutoff": moe_direct_cutoff, "depth_slot": 1 + idx // 2}
            self.layers.append(entry)
            if isinstance(m, CausalAttention):
                if m.kind == "gqa":
                    mix["_decode_plans"] = self._decode_plans
                if m.kind == "mla" and not m.core:
                    mix["latent"] = allocate("kv_or_mla_latent", (b, c, 1, m.kv_a.out_features))
                else:
                    for key in ("k", "v"):
                        mix[key] = allocate("kv_or_mla_latent", (b, c, m.kv_heads, m.dim))
                if m.core:
                    mix["qkv_conv"] = {"conv": allocate("short_conv", (b, m.conv.weight.size(0), 2))}
                if m.kind != "gqa":
                    self.pool = m.pool
                    mix["index_k"] = allocate("sparse_index", (b, max(1, c // m.pool), m.index_dim))
                    raw_dtype = torch.float32 if m.kind == "mla" else self.dtype
                    mix["index_tail"] = allocate("sparse_index", (b, m.pool, m.index_dim), raw_dtype)
                    if m.kind == "mla":
                        mix["index_gate_tail"] = allocate("sparse_index", (b, m.pool, m.index_dim))
            else:
                mix["state"] = allocate("linear_state", (b, m.value_heads, m.head_dim, m.head_dim), torch.float32)
                mix["conv"] = allocate("short_conv", (b, m.conv.in_channels, 3))
            if layer.has_memory:
                mem = layer.memory
                h, d, inner = mem.w1.shape
                self.chunk = mem.chunk
                traj = {"pos_gpu": self.pos_gpu}
                for names, shape in ((("d1", "m1", "w1_cur"), (b, h, d, inner)),
                                     (("d2", "m2", "w2_cur"), (b, h, inner, d))):
                    for key in names:
                        traj[key] = allocate("trajectory", shape, self.dtype if key.startswith("w") else torch.float32)
                for key in ("tail_k", "tail_v"):
                    traj[key] = allocate("trajectory", (b, h, self.chunk, d))
                entry["trajectory"] = traj

        self.ngram = self.engram = self.copy = self.depth_blocks = None
        if model.ngram is not None:
            self.ngram = {"ids": allocate("lexical_history", (b, 2), torch.long)}
        if model.engram is not None:
            self.engram = {"ids": allocate("lexical_history", (b, 2), torch.long),
                           "conv": allocate("short_conv", (b, 4 * model.engram.h, 9), model.engram.table.weight.dtype)}
        if model.use_lexical_heads:
            self.copy = {"pos_gpu": self.pos_gpu, "keys": allocate("context_copy", (b, c, 2 * model.copy.width)),
                         "ids": allocate("context_copy", (b, c), torch.long).zero_()}
        if model.depth:
            slots = 1 + (len(model.layers) + 1) // 2
            self.depth_blocks = allocate("depth_workspace", (slots, b, 1, model.cfg["h"]))

        if model.rotations and c > model.rope_capacity:
            for rotary in model.rotations:
                rotary.prepare(c)
            model.rope_capacity = c
        # Another cache may subsequently grow the model's rotary tables.
        self._rotary_tables = tuple((r.cos_table, r.sin_table) for r in model.rotations)
        self.reset_()

    def memory_bytes(self):
        sizes = dict(self._bytes)
        sizes["decode_workspace"] = sum(
            t.numel() * t.element_size() for aux, _ in self._decode_plans.values() for t in aux
        )
        return sizes

    @torch.inference_mode()
    def reset_(self):
        self.position = 0
        self.pos_gpu.zero_()
        if self.copy is not None:
            # The padded ATen candidate reads the entire capacity, including after cache reuse.
            self.copy["keys"].zero_()
        for layer, entry in zip(self.model.layers, self.layers):
            mix = entry["mixer"]
            for key in ("state", "conv", "index_tail", "index_gate_tail"):
                if key in mix:
                    mix[key].zero_()
            if "qkv_conv" in mix:
                mix["qkv_conv"]["conv"].zero_()
            if layer.has_memory:
                traj = entry["trajectory"]
                for key in ("d1", "d2", "m1", "m2", "tail_k", "tail_v"):
                    traj[key].zero_()
                traj["w1_cur"].copy_(layer.memory.w1)
                traj["w2_cur"].copy_(layer.memory.w2)
        if self.ngram is not None:
            self.ngram["ids"].fill_(self.model.ngram.boundary)
        if self.engram is not None:
            self.engram["ids"].fill_(self.model.engram.eos)
            self.engram["conv"].zero_()
        return self

    def active_tensors(self):
        """Logical prefixes only, including exact state used for the next token."""
        p = self.position
        tensors = {"position": self.pos_gpu}
        for i, entry in enumerate(self.layers):
            prefix = f"layers/{i}/"
            for name, buf in entry["mixer"].items():
                if name == "pos_gpu" or name.startswith("_"):
                    continue
                if name in ("k", "v", "latent"):
                    buf = buf[:, :p]
                elif name == "index_k":
                    buf = buf[:, :p // self.pool]
                elif name in ("index_tail", "index_gate_tail"):
                    buf = buf[:, :p % self.pool]
                elif name == "qkv_conv":
                    buf = buf["conv"]
                tensors[prefix + "mixer/" + name] = buf
            for name, buf in entry.get("trajectory", {}).items():
                if name != "pos_gpu":
                    tensors[prefix + "trajectory/" + name] = (
                        buf[:, :, :p % self.chunk] if name.startswith("tail_") else buf
                    )
        for name in ("ngram", "engram", "copy"):
            for key, buf in (getattr(self, name) or {}).items():
                if key != "pos_gpu" and not key.startswith("_"):
                    tensors[name + "/" + key] = buf[:, :p] if name == "copy" else buf
        return tensors

    @torch.inference_mode()
    def load_eager_cache_(self, src, *, length):
        if length != src.get("position", 0) or not 0 <= length <= self.max_seq_len:
            raise ValueError("eager cache position differs from requested prefix or exceeds capacity")
        if not length:
            return self.reset_()
        copies = []

        def assign(dst, value):
            if dst.shape != value.shape or dst.dtype != value.dtype:
                raise ValueError(f"eager cache state has {value.shape}/{value.dtype}, expected {dst.shape}/{dst.dtype}")
            copies.append((dst, value))

        for i, (layer, entry) in enumerate(zip(self.model.layers, self.layers)):
            old = src["layers"][i]["mixer"]
            if old.get("pos", length) != length:
                raise ValueError(f"eager attention position disagrees in layer {i}")
            for name, dst in entry["mixer"].items():
                if name == "pos_gpu" or name.startswith("_"):
                    continue
                if name in ("k", "v", "latent"):
                    assign(dst[:, :length], old[name][:, :length])
                elif name == "index_k":
                    n = length // self.pool
                    if n:
                        assign(dst[:, :n], old[name][:, :n])
                elif name in ("index_tail", "index_gate_tail"):
                    assign(dst[:, :length % self.pool], old[name])
                elif name == "qkv_conv":
                    assign(dst["conv"], old[name]["conv"])
                else:
                    assign(dst, old[name])
            if layer.has_memory:
                old = src["layers"][i]["trajectory"]
                dst = entry["trajectory"]
                for name, carry in zip(("d1", "d2", "m1", "m2"), old["carry"], strict=True):
                    if carry.numel():
                        assign(dst[name], carry)
                    elif length >= self.chunk:
                        raise ValueError("missing trajectory carry after a complete chunk")
                for name in ("tail_k", "tail_v"):
                    assign(dst[name][:, :, :length % self.chunk], old[name])
        for name in ("ngram", "engram", "copy"):
            entry = getattr(self, name)
            if entry is None:
                continue
            old = src[name]
            if name == "copy" and old["length"] != length:
                raise ValueError("eager pointer history has a different length")
            for key, dst in entry.items():
                if key != "pos_gpu" and not key.startswith("_"):
                    if name == "copy":
                        assign(dst[:, :length], old[key][:, :length])
                    else:
                        assign(dst, old[key])

        self.reset_()
        for dst, value in copies:
            dst.copy_(value)
        for layer, entry in zip(self.model.layers, self.layers):
            if layer.has_memory:
                dst = entry["trajectory"]
                dst["w1_cur"].copy_(layer.memory.w1 + dst["d1"])
                dst["w2_cur"].copy_(layer.memory.w2 + dst["d2"])
        self.position = length
        self.pos_gpu.fill_(length)
        return self

    def boundary(self, pos):
        return (self.pool is not None and (pos + 1) % self.pool == 0,
                self.chunk is not None and (pos + 1) % self.chunk == 0)

    def prefill_(self, input_ids, *, mode="graph", last_only=True):
        return self.model.forward_infer(input_ids, cache=self, start=self.position, mode=mode, last_only=last_only)


class GraphedDecoder:
    """Single-stream, constant-address generation. Returned score/ID buffers are borrowed."""

    def __init__(self, model, cache, *, mode="graph"):
        if cache.model is not model or cache.device.type != "cuda" or mode not in ("graph", "optimized"):
            raise ValueError("decoder needs a CUDA cache belonging to the inference model and a supported mode")
        self.model, self.cache, self.mode = model, cache, mode
        self.ids = torch.zeros((cache.batch_size, 1), device=cache.device, dtype=torch.long)
        self.graphs = {}
        self.schedule = [cache.boundary(p) for p in range(cache.chunk or cache.pool or 1)]
        self.started = False
        self.grouped_fallback = None

    def _step(self, boundary):
        scores, _ = self.model.forward_infer(self.ids, cache=self.cache, start=None, boundary=boundary,
                                             mode=self.mode, last_only=True)
        torch.argmax(scores[:, -1], dim=-1, keepdim=True, out=self.ids)
        return scores

    def _capture(self, prompt, prime_chunk):
        cache = self.cache
        current = torch.cuda.current_stream(cache.device)
        stream = torch.cuda.Stream(device=cache.device)
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                cache.reset_()
                n = min(cache.max_seq_len, len(self.schedule))
                prefix = min(prompt.size(1), cache.max_seq_len - n) if prompt is not None else 0
                if prefix:
                    for chunk in prompt[:, :prefix].split(prime_chunk, 1):
                        scores, _ = cache.prefill_(chunk, mode=self.mode)
                    self.ids.copy_(scores[:, -1].argmax(-1, keepdim=True))
                else:
                    self.ids.zero_()
                for p in range(prefix, prefix + n):
                    self._step(cache.boundary(p))
                stream.synchronize()
                cache._recording = True
                for boundary in dict.fromkeys(self.schedule[:n]):
                    cache.pos_gpu.fill_(self.schedule.index(boundary))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        scores = self._step(boundary)
                    self.graphs[boundary] = graph, scores
        finally:
            cache._recording = False
            current.wait_stream(stream)

    @torch.inference_mode()
    def capture(self, *, prompt=None, prime_chunk=128):
        if prime_chunk < 1 or (prompt is not None and
                               (prompt.ndim != 2 or prompt.size(0) != self.cache.batch_size or
                                prompt.device != self.ids.device)):
            raise ValueError("capture warmup needs a [batch, length] prompt on the decoder device")
        if self.cache.position or self.graphs:
            raise ValueError("capture once on an empty cache before priming")
        has_grouped = any(layer.moe and self.cache.batch_size > (
            entry["moe_cutoff"] if self.mode == "optimized" else 0
        ) for layer, entry in zip(self.model.layers, self.cache.layers))
        with torch.cuda.device(self.cache.device), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            try:
                for attempt in range(2):
                    try:
                        self._capture(prompt, prime_chunk)
                        break
                    except (InferenceQualificationError, torch.OutOfMemoryError):
                        raise
                    except RuntimeError as error:
                        detail = str(error).lower()
                        unsupported = any(msg in detail for msg in (
                            "stream is capturing", "capture is underway", "capture was invalidated",
                            "operation not permitted when stream", "grouped_mm is only supported",
                            "cutlass cannot implement",
                        ))
                        if not unsupported:
                            raise
                        self.graphs.clear()
                        if attempt or not has_grouped:
                            raise InferenceQualificationError(f"CUDA graph unavailable: {error}") from error
                        self.grouped_fallback = str(error)
                        for entry in self.cache.layers:
                            entry["force_direct"] = True
            except Exception:
                self.graphs.clear()
                raise
            finally:
                self.cache.reset_()
        return self

    @torch.inference_mode()
    def start_(self, next_ids):
        if (not self.graphs or next_ids.shape != self.ids.shape or next_ids.device != self.ids.device
                or next_ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("capture the graph and supply one device token per batch row")
        self.ids.copy_(next_ids)
        self.started = True

    @torch.inference_mode()
    def replay(self, input_ids=None):
        p = self.cache.position
        if not self.started or p >= self.cache.max_seq_len:
            raise ValueError("decoder is unprimed or has reached cache capacity")
        if input_ids is not None:
            if (input_ids.shape != self.ids.shape or input_ids.device != self.ids.device
                    or input_ids.dtype not in (torch.int32, torch.int64)):
                raise ValueError("forced decode input must have shape [batch,1] on the decoder device")
            self.ids.copy_(input_ids)
        graph, scores = self.graphs[self.schedule[p % len(self.schedule)]]
        graph.replay()
        self.cache.position = p + 1
        return scores, self.ids
