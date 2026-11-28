"""Five open-source decoder architectures with modular PACE plug-ins."""

import torch
from torch import nn

from pace.core.accounting import HYBRID_MOE_BACKBONES, LINEAR_HYBRID_BACKBONES
from pace.core.attention import CausalAttention
from pace.core.linear_attn import DeltaAttention
from pace.core.modules import (
    CausalNgramMemory,
    ChunkMLPMemory,
    ContextCopyHead,
    DepthAttention,
    EngramTable,
    FastGroupedMoE,
    HierarchicalWordHead,
    HyperConnection4,
    RMSNorm,
    SquaredReLUFFN,
    SwiGLU,
    TokenValueEmbedding,
    selected_word,
)


class DecoderLayer(nn.Module):
    def __init__(self, c, idx):
        super().__init__()
        backbone = c["backbone"]
        h, eps = c["h"], c["norm_eps"]
        core = c["variant"] != "baseline"
        hybrid = backbone in LINEAR_HYBRID_BACKBONES
        linear = hybrid and (idx + 1) % 4 != 0
        self.four = backbone in HYBRID_MOE_BACKBONES and c["residual_mode"] != "depth_attn_replace"
        self.depth = core and c["residual_mode"] != "native"
        self.moe = bool(c["experts"]) and not (backbone == "glm-5.3-flash" and idx == 0)
        self.value_width = 0
        if linear:
            self.mixer = DeltaAttention(
                h,
                c["linear_k_heads"],
                c["linear_v_heads"],
                c["linear_dim"],
                kind="kda" if backbone == "glm-5.3-flash" else "gdn",
                core=core,
                eps=eps,
            )
            if core:
                self.value_width = c["linear_v_heads"] * c["linear_dim"]
        else:
            kind = {"glm-5.3-flash": "mla", "qwen3.8-flash-next": "qsa"}.get(backbone, "gqa")
            self.mixer = CausalAttention(
                h,
                c["q_heads"],
                c["kv_heads"],
                c["head_dim"],
                kind=kind,
                qk_norm=backbone in ("qwen3.5-0.8b", "intern-s1-pro", "qwen3.8-flash-next"),
                output_gate=backbone in ("qwen3.5-0.8b", "qwen3.8-flash-next"),
                rotary_fraction=0.25 if backbone in ("qwen3.5-0.8b", "qwen3.8-flash-next") else 1.0,
                rope_theta=c["rope_theta"],
                fope=backbone == "intern-s1-pro",
                core=core,
                q_rank=c["q_rank"],
                kv_rank=c["kv_rank"],
                index_heads=c["index_heads"],
                index_dim=c["index_dim"],
                index_budget=c["index_budget"],
                pool_size=c["pool_size"],
                eps=eps,
            )
            if core:
                self.value_width = c["kv_heads"] * c["head_dim"]
        limit = 10.0 if backbone == "glm-5.3-flash" else None
        if self.moe:
            self.ffn = FastGroupedMoE(
                h,
                c["experts"],
                c["expert_width"],
                c["top_k"],
                router={"intern-s1-pro": "ste", "glm-5.3-flash": "noaux_tc", "qwen3.8-flash-next": "softmax"}[backbone],
                squared=core,
                shared=c["shared"],
                shared_gate=c["shared_gate"],
                limit=limit,
            )
        else:
            self.ffn = SquaredReLUFFN(h, 3 * c["ff"] // 2) if core else SwiGLU(h, c["ff"], limit)
        self.norms = nn.ModuleList(
            [RMSNorm(h, eps)
             for _ in range(2)]
        )
        if self.four:
            self.hc = nn.ModuleList(
                [HyperConnection4(h, "mhc" if backbone == "glm-5.3-flash" else "hc", c["hc_rank"], eps) for _ in range(2)]
            )
        if self.depth:
            self.readers = nn.ModuleList([DepthAttention(c["depth_rank"], eps) for _ in range(2)])
        self.has_memory = core and c["variant"] != "lite" and (idx + 1) % 3 == 0
        if self.has_memory:
            heads, d = c["trajectory_heads"], c["trajectory_dim"]
            self.memory_qkv = nn.Linear(h, 3 * heads * d, bias=False)
            self.memory_out = nn.Linear(heads * d, h, bias=False)
            self.memory_gate = nn.Linear(h, heads, bias=False)
            self.memory = ChunkMLPMemory(heads, d, 2 * d)
            self.memory_norm = nn.ModuleList([RMSNorm(d, eps), RMSNorm(d, eps)])

    def _read(self, i, x, blocks, partial):
        state = None
        if self.four:
            read, state = self.hc[i](x)
        else:
            read = x
        if self.depth:
            sources = blocks if partial is None else (*blocks, partial)
            depth = self.readers[i](sources)
            read = read + depth if self.four else depth
        return self.norms[i](read), state

    def _memory_inputs(self, x):
        heads = self.memory_gate.out_features
        q, k, v = self.memory_qkv(x).reshape(*x.shape[:2], 3, heads, -1).unbind(2)
        return self.memory_norm[0](q), self.memory_norm[1](k), v, self.memory_gate(x).sigmoid().unsqueeze(-1)

    def _memory_readout(self, m, gate, delta):
        return delta + self.memory_out((m.transpose(1, 2) * gate).flatten(-2))

    def forward(self, x, blocks, partial, lexical, cache):
        attn_input, s = self._read(0, x, blocks, partial)
        mixer_cache = cache.setdefault("mixer", {}) if cache is not None else None
        delta, aux = self.mixer(attn_input, lexical, mixer_cache)
        if self.has_memory:
            q, k, v, gate = self._memory_inputs(attn_input)
            mem_cache = cache.setdefault("trajectory", {}) if cache is not None else None
            m = self.memory(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mem_cache)
            delta = self._memory_readout(m, gate, delta)
        if self.four:
            x = self.hc[0].write(x, delta, s)
        elif not self.depth:
            x = x + delta
        if self.depth:
            partial = delta if partial is None else partial + delta
        ffn_input, s = self._read(1, x, blocks, partial)
        if self.moe:
            delta, ffn_aux = self.ffn(ffn_input)
        else:
            delta, ffn_aux = self.ffn(ffn_input), x.new_zeros(())
        if self.four:
            x = self.hc[1].write(x, delta, s)
        elif not self.depth:
            x = x + delta
        if self.depth:
            partial = partial + delta
        return x, partial, aux, ffn_aux


    def forward_infer(self, x, blocks, partial, lexical, cache, *, start, boundary, mode):
        optimized = mode == "optimized"
        stacked = self.depth and start is None
        slot = cache["depth_slot"] if stacked else 0

        def read(i):
            if self.four:
                hc = self.hc[i]
                value, state = hc.read_infer(x) if optimized else hc(x)
            else:
                value, state = x, None
            if self.depth:
                if stacked:
                    depth = self.readers[i].decode_infer(blocks, slot + int(partial is not None))
                else:
                    depth = self.readers[i](blocks if partial is None else (*blocks, partial))
                value = value + depth if self.four else depth
            norm = self.norms[i]
            value = norm.forward_infer(value) if optimized and isinstance(norm, RMSNorm) else norm(value)
            return value, state

        def write(i, delta, state):
            nonlocal x, partial
            if self.four:
                hc = self.hc[i]
                x = hc.write_infer(x, delta, state) if optimized else hc.write(x, delta, state)
            elif not self.depth:
                x = x + delta
            if self.depth:
                if stacked:
                    if partial is None:
                        partial = blocks[slot]
                        partial.copy_(delta)
                    else:
                        partial.add_(delta)
                else:
                    partial = delta if partial is None else partial + delta

        inp, state = read(0)
        mix = cache["mixer"] if cache is not None else None
        if isinstance(self.mixer, CausalAttention):
            delta, aux = self.mixer.forward_infer(inp, lexical, mix, start=start, pool_boundary=boundary[0], mode=mode)
        else:
            delta, aux = self.mixer.forward_infer(inp, lexical, mix, start=start, mode=mode)
        if self.has_memory:
            q, k, v, gate = self._memory_inputs(inp)
            args = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            traj = cache["trajectory"] if cache is not None else None
            m = self.memory.forward_infer(*args, traj, start=start, traj_boundary=boundary[1], mode=mode)
            delta = self._memory_readout(m, gate, delta)
        write(0, delta, state)
        inp, state = read(1)
        if self.moe:
            cutoff = (cache["moe_cutoff"] if cache is not None else 1) if optimized else 0
            if cache is not None and cache.get("force_direct") and start is None:
                cutoff = -1
            delta, route = self.ffn.forward_infer(inp, dispatch=cutoff)
        else:
            delta = self.ffn.forward_infer(inp) if optimized else self.ffn(inp)
            route = inp.new_zeros(())
        write(1, delta, state)
        return x, partial, aux, route


class PaceBackboneModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._train_calls = []
        c = cfg
        h, v, eps = c["h"], c["vocab_size"], c["norm_eps"]
        self.backbone = c["backbone"]
        self.embed = nn.Embedding(v, h)
        self.layers = nn.ModuleList(DecoderLayer(c, i) for i in range(c["L"]))
        self.four, self.depth = self.layers[0].four, self.layers[0].depth
        self.value = TokenValueEmbedding(v, (layer.value_width for layer in self.layers))
        # FoPE coefficients are one model-level basis. Differently sized native
        # and indexer rotary transforms keep separate caches.
        rotations = {}
        for layer in self.layers:
            m = layer.mixer
            if isinstance(m, CausalAttention) and m.kind != "mla":
                for name in ("rope", "index_rope") if m.kind == "qsa" else ("rope",):
                    rotary = getattr(m, name)
                    key = (rotary.width, rotary.fope_heads)
                    setattr(m, name, rotations.setdefault(key, rotary))
        self.rotations = tuple(rotations.values())
        self.rope_capacity = 0
        self.register_load_state_dict_post_hook(self._reset_rope)
        self.norm = RMSNorm(h, eps)
        if self.depth:
            self.final_reader = DepthAttention(c["depth_rank"], eps)
        if self.four:
            self.final_hc = HyperConnection4(
                h, "mhc" if self.backbone == "glm-5.3-flash" else "hc", c["hc_rank"], eps, final=True
            )
        self.use_lexical_heads = c["variant"] == "full"
        self.ngram = (
            CausalNgramMemory(h, v, c["hash_slots"], c["hash_dim"], eps)
            if self.use_lexical_heads and not c["engram_enabled"]
            else None
        )
        self.engram = (
            EngramTable(h, v, c["engram_dim"], c["engram_heads"], c["engram_rows"], c["engram_base"], eps, c["eos_id"])
            if c["engram_enabled"]
            else None
        )
        if self.use_lexical_heads:
            self.head = HierarchicalWordHead(h, c["word_order"], c["word_cutoffs"])
            self.copy = ContextCopyHead(h, c["pointer_dim"], eps)
        else:
            self.head = nn.Linear(h, v, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, DepthAttention):
                nn.init.zeros_(m.query.weight)

    @staticmethod
    def _reset_rope(model, incompatible_keys):
        # A checkpoint can replace precomputed FoPE coefficient buffers.
        model.rope_capacity = 0

    def set_top_k(self, k):
        for layer in self.layers:
            if layer.moe:
                layer.ffn.k = k

    def reset_expert_usage(self):
        for layer in self.layers:
            if layer.moe:
                layer.ffn.used.zero_()

    def refresh_expert_weights(self):
        for layer in self.layers:
            if layer.moe and layer.ffn.up.is_cuda:
                layer.ffn.refresh_expert_weights()

    def compile_blocks(self, backend="inductor"):
        """Compile only fixed-shape training. Eager eval accepts arbitrary B/T."""
        # Compile shared, fixed-shape math. Expert assignment counts, selected
        # vocabulary tails, sparse top-k and all inference caches stay outside.
        methods = []
        for layer in self.layers:
            methods.extend((norm, "forward") for norm in layer.norms if isinstance(norm, RMSNorm))
        if isinstance(self.norm, RMSNorm):
            methods.append((self.norm, "forward"))
        for block in self.modules():
            if isinstance(block, (SquaredReLUFFN, SwiGLU, HyperConnection4, CausalNgramMemory, EngramTable)):
                methods.append((block, "forward"))
                if isinstance(block, HyperConnection4) and not block.final:
                    methods.append((block, "write"))
            elif isinstance(block, TokenValueEmbedding) and len(block):
                methods.append((block, "forward"))
            elif isinstance(block, CausalAttention):
                methods.extend(((block, "_project"), (block, "_output")))
            elif isinstance(block, DeltaAttention):
                methods.extend(((block, "_rates"), (block, "_output")))
            elif isinstance(block, HierarchicalWordHead):
                methods.append((block, "_target_routes"))
            elif isinstance(block, ContextCopyHead):
                methods.extend(((block, "_keys"), (block, "_queries"), (block, "_mix")))
            elif isinstance(block, DecoderLayer) and block.has_memory:
                methods.extend(((block, "_memory_inputs"), (block, "_memory_readout")))
        methods.extend((rotary, "_rotate_pair") for rotary in self.rotations)
        implementations = {}
        self._train_calls = []
        for block, name in methods:
            eager = getattr(type(block), name)
            if eager not in implementations:
                implementations[eager] = torch.compile(eager, backend=backend, dynamic=False)
            self._train_calls.append((block, name, eager.__get__(block), implementations[eager].__get__(block)))
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for block, name, eager, compiled in self._train_calls:
            setattr(block, name, compiled if mode else eager)
        return self

    def parameter_counts(self, k=None):
        tables = {
            id(self.embed.weight),
            *(id(v.weight) for v in self.value.values()),
            *(id(p) for p in self.head.parameters()),
        }
        if self.ngram is not None:
            tables.update(id(t.weight) for t in self.ngram.tables)
        if self.engram is not None:
            tables.add(id(self.engram.table.weight))
        phys = sum(p.numel() for p in self.parameters())
        total = sum(p.numel() for p in self.parameters() if id(p) not in tables)
        inactive = 0
        for layer in self.layers:
            if layer.moe:
                ffn = layer.ffn
                n = ffn.up[0].numel() + ffn.down[0].numel()
                inactive += (ffn.experts - (ffn.k if k is None else k)) * n
        return {"N_active": total - inactive, "N_total": total, "N_phys": phys}

    def forward(self, input_ids, labels=None, *, cache=None, last_only=False, reduction="sum", word_counts=None):
        length = input_ids.shape[1]
        if cache is not None:
            length += cache.get("position", 0)
            cache["position"] = length
        if self.rotations and length > self.rope_capacity:
            self.rope_capacity = max(length, 2 * self.rope_capacity, 16)
            for rotary in self.rotations:
                rotary.prepare(self.rope_capacity)
        e = self.embed(input_ids)
        if input_ids.is_cuda:
            e = e.to(torch.bfloat16)
        if self.ngram is not None:
            e = e + self.ngram(input_ids, e, cache.setdefault("ngram", {}) if cache is not None else None)
        x = e.unsqueeze(-2).expand(-1, -1, 4, -1) if self.four else e
        blocks, partial = (e,), None
        lexical = self.value(input_ids, e.dtype)
        route_aux, index_aux = e.new_zeros((), dtype=torch.float32), e.new_zeros((), dtype=torch.float32)
        layer_caches = cache.setdefault("layers", {}) if cache is not None else None
        for idx, layer in enumerate(self.layers):
            if idx == 1 and self.engram is not None:
                x = x + self.engram(input_ids, x, cache.setdefault("engram", {}) if cache is not None else None)
            if self.depth and idx and idx % 2 == 0:
                blocks = (*blocks, partial)
                partial = None
            lc = layer_caches.setdefault(idx, {}) if layer_caches is not None else None
            x, partial, a, r = layer(
                x, blocks, partial, lexical[str(layer.value_width)] if layer.value_width else None, lc
            )
            index_aux = index_aux + a
            route_aux = route_aux + r
        if self.four:
            x = self.final_hc(x)
        if self.depth:
            read = self.final_reader((*blocks, partial))
            x = x + read if self.four else read
        x = self.norm(x)
        # Indexers return unscaled per-layer cross-entropy; dense linear hybrids and full GQA return zero.
        aux = 0.001 * route_aux / len(self.layers) + 0.01 * index_aux / max(1, len(self.layers) // 4)
        if labels is None:
            hx = x[:, -1:] if last_only else x
            scores = self.head(hx)
            if self.use_lexical_heads:
                scores = self.copy(
                    x,
                    input_ids,
                    scores,
                    cache=cache.setdefault("copy", {}) if cache is not None else None,
                    last_only=last_only,
                )
            return scores, aux
        return self._selected_loss(x, input_ids, labels, reduction, word_counts), aux

    def _selected_loss(self, x, input_ids, labels, reduction, word_counts):
        valid = labels != -100
        mask = valid.reshape(-1)
        # The prefetcher already counted the valid targets. The static CUDA
        # compaction avoids separate host synchronizations for labels and states.
        if word_counts is None:
            rows = mask.nonzero().flatten()
        else:
            rows = torch.nonzero_static(mask, size=int(sum(word_counts))).flatten()
        h = x.reshape(-1, x.size(-1)).index_select(0, rows)
        if self.use_lexical_heads:
            routes = self.head._target_routes(labels.reshape(-1))
            lp = self.head._selected_routes(h, routes.index_select(0, rows), word_counts)
        else:
            indices = labels.reshape(-1).index_select(0, rows).long()
            lp = selected_word(h, self.head.weight, indices)
        likelihood = lp.new_zeros(mask.numel()).index_copy_(0, rows, lp).view_as(labels)
        if self.use_lexical_heads:
            likelihood = self.copy(x, input_ids, likelihood, target=labels)
            likelihood = torch.where(valid, likelihood, 0.0)
        return -likelihood if reduction == "none" else -likelihood.sum()

    @torch.inference_mode()
    def forward_infer(self, input_ids, labels=None, *, cache=None, start=0, boundary=(False, False),
                      mode, last_only=False, reduction="sum", word_counts=None):
        if self.training or mode not in ("graph", "optimized"):
            raise ValueError("forward_infer requires eval() and graph or optimized mode")
        b, t = input_ids.shape
        if labels is not None and cache is not None:
            raise ValueError("selected-label inference uses full uncached windows")
        if t == 0 or (start is None and (cache is None or t != 1)):
            raise ValueError("decode needs a static cache and one token per batch row")
        if cache is not None:
            if cache.model is not self or cache.batch_size != b or cache.pos_gpu.device != input_ids.device:
                raise ValueError("inference cache does not match the model, batch or device")
            if not cache._recording and (cache.position + t > cache.max_seq_len or
                                         (start is not None and start != cache.position)):
                raise ValueError("invalid cache position or capacity exceeded")
            if start is None and not cache._recording and boundary != cache.boundary(cache.position):
                raise ValueError("decode boundary differs from the current position")
        elif start != 0:
            raise ValueError("uncached prefill must start at zero")
        if self.rotations and cache is None and t > self.rope_capacity:
            self.rope_capacity = max(t, 2 * self.rope_capacity, 16)
            for rotary in self.rotations:
                rotary.prepare(self.rope_capacity)

        e = self.embed(input_ids)
        if input_ids.is_cuda:
            e = e.to(torch.bfloat16)
        if self.ngram is not None:
            e = e + (self.ngram(input_ids, e) if cache is None else self.ngram.forward_infer(input_ids, e, cache.ngram))
        x = e.unsqueeze(-2).expand(-1, -1, 4, -1) if self.four else e
        stacked = self.depth and start is None
        blocks, partial = (e,), None
        if stacked:
            blocks = cache.depth_blocks
            blocks[0].copy_(e)
        lexical = self.value(input_ids, e.dtype)
        route_aux = e.new_zeros((), dtype=torch.float32)
        index_aux = e.new_zeros((), dtype=torch.float32)
        for idx, layer in enumerate(self.layers):
            if idx == 1 and self.engram is not None:
                x = x + (self.engram(input_ids, x) if cache is None else self.engram.forward_infer(input_ids, x, cache.engram))
            if self.depth and idx and idx % 2 == 0:
                if not stacked:
                    blocks = (*blocks, partial)
                partial = None
            value = lexical[str(layer.value_width)] if layer.value_width else None
            lc = cache.layers[idx] if cache is not None else None
            if start is None and isinstance(layer.mixer, CausalAttention):
                # Only the uncaptured call has a known host position for reference qualification.
                if not cache._recording and input_ids.is_cuda:
                    lc["mixer"]["_warm_pos"] = cache.position
                else:
                    lc["mixer"].pop("_warm_pos", None)
            x, partial, a, r = layer.forward_infer(
                x, blocks, partial, value, lc, start=start, boundary=boundary, mode=mode
            )
            route_aux = route_aux + r
            index_aux = index_aux + a
        if self.four:
            x = self.final_hc.read_infer(x) if mode == "optimized" else self.final_hc(x)
        if self.depth:
            depth = (self.final_reader.decode_infer(blocks, blocks.size(0)) if stacked
                     else self.final_reader((*blocks, partial)))
            x = x + depth if self.four else depth
        x = self.norm.forward_infer(x) if mode == "optimized" and isinstance(self.norm, RMSNorm) else self.norm(x)
        aux = 0.001 * route_aux / len(self.layers) + 0.01 * index_aux / max(1, len(self.layers) // 4)
        if labels is not None:
            result = self._selected_loss(x, input_ids, labels, reduction, word_counts)
        else:
            result = self.head(x[:, -1:] if last_only else x)
            if self.use_lexical_heads:
                if cache is None:
                    result = self.copy(x, input_ids, result, last_only=last_only)
                else:
                    if start is None and input_ids.is_cuda and not cache._recording:
                        cache.copy["_warm_pos"] = cache.position
                    else:
                        cache.copy.pop("_warm_pos", None)
                    result = self.copy.forward_infer(x, input_ids, result, cache.copy, start=start, last_only=last_only)
        if cache is not None:
            cache.pos_gpu.add_(t)
            if not cache._recording:
                cache.position += t
        return result, aux
