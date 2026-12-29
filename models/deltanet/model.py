# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

import copy
import torch
from fla.models.delta_net import DeltaNetConfig, DeltaNetForCausalLM
from benchmarks.models.model import Model


_CACHE_MODULE_PREFIXES = ('fla.', 'transformers.cache_utils')


def copy_cache_structure(obj, _memo=None):
    """Structural copy of an fla/transformers cache object: every container (the
    Cache object itself, its per-layer objects/dicts, lists, tuples) is new, while
    the tensors inside are shared, not copied (so no extra memory, and autograd
    still links them to the graph that produced them).

    Why: fla's Cache.update() mutates the per-layer state dict *in place*
    (state['recurrent_state'] = new_state, same for conv_state), and
    DeltaNetForCausalLM returns the very cache object it was given. When
    Trainer._forward_checkpointed passes a chunk's cache into
    torch.utils.checkpoint, the next chunk's forward therefore overwrote that
    object, and the backward-time recomputation of every chunk after the first
    re-ran from the *final* state of that chunk instead of its initial state --
    silently wrong activations (same shapes, so checkpoint's metadata check does
    not catch it). Copying the structure at the start of forward() makes
    forward() side-effect-free on its `state` argument.

    Only fla / transformers.cache_utils objects and builtin containers are
    recursed into; anything else (tensors, devices, streams, configs, classes) is
    returned as is.
    """
    if _memo is None:
        _memo = {}
    if obj is None or isinstance(obj, (torch.Tensor, int, float, str, bool, type)):
        return obj
    key = id(obj)
    if key in _memo:
        return _memo[key]
    if isinstance(obj, dict):
        new = type(obj)()
        _memo[key] = new
        for k, v in obj.items():
            new[k] = copy_cache_structure(v, _memo)
        return new
    if isinstance(obj, list):
        new = []
        _memo[key] = new
        new.extend(copy_cache_structure(v, _memo) for v in obj)
        return new
    if isinstance(obj, tuple):
        new = tuple(copy_cache_structure(v, _memo) for v in obj)
        _memo[key] = new
        return new
    if type(obj).__module__.startswith(_CACHE_MODULE_PREFIXES) and hasattr(obj, '__dict__'):
        new = copy.copy(obj)
        _memo[key] = new
        for k, v in vars(obj).items():
            new.__dict__[k] = copy_cache_structure(v, _memo)
        return new
    return obj


class DeltaNet_LM(Model):
    """
    Benchmark wrapper around fla.models.delta_net.DeltaNetForCausalLM, from the
    flash-linear-attention library (https://github.com/fla-org/flash-linear-attention),
    implementing "Parallelizing Linear Transformers with the Delta Rule over Sequence
    Length" (https://arxiv.org/abs/2406.06484).

    Requires a CUDA GPU with Triton: the chunked / fused-recurrent delta-rule kernels
    (fla.ops.delta_rule) have no CPU fallback, so this model cannot be constructed or
    run on CPU-only machines (e.g. it will fail to import on a Mac dev box). Use a
    CUDA machine.

    Those kernels also require bf16 (no float32 support), so forward() always runs
    under torch.autocast(dtype=torch.bfloat16) internally -- parameters stay fp32
    (bf16 needs no loss scaling, unlike fp16), and the returned logits are upcast
    back to fp32.

    Constructor kwargs (all passed from the meta YAML):
        n_layers          – number of DeltaNet blocks
        d_model            – residual-stream width (hidden_size)
        num_heads          – number of delta-rule heads; d_model must be divisible
                              by num_heads * expand_k / expand_v
        expand_k           – key-dim expansion ratio relative to d_model (default 1.0)
        expand_v           – value-dim expansion ratio relative to d_model (default 1.0)
        use_gate           – SiLU-gated RMSNorm on the delta-rule output (default False,
                              matching fla's own default and the original DeltaNet paper;
                              output gating is characteristic of the separate "Gated
                              DeltaNet" architecture)
        use_short_conv     – short causal conv1d on q/k/v before the delta rule; the
                              authors note this is important for performance (default True)
        conv_size          – kernel size of the short conv (default 4)
        allow_neg_eigval    – allow negative eigenvalues in the delta rule, a
                              state-tracking extension (default False)
        hidden_ratio       – SwiGLU FFN expansion ratio (default 4)
        tie_weights        – tie LM-head <-> embedding weights (default True)
        **backbone_kwargs  – any other DeltaNetConfig field
    """

    def __init__(
        self,
        name:             str,
        iosize:           int,
        n_layers:         int,
        d_model:          int,
        num_heads:        int   = 4,
        expand_k:         float = 1.0,
        expand_v:         float = 1.0,
        use_gate:         bool  = False,
        use_short_conv:   bool  = True,
        conv_size:        int   = 4,
        allow_neg_eigval: bool  = False,
        hidden_ratio:     int   = 4,
        tie_weights:      bool  = True,
        **backbone_kwargs,
    ):
        super().__init__(name)
        self._iosize = iosize

        self._config = DeltaNetConfig(
            vocab_size          = iosize,
            hidden_size         = d_model,
            num_hidden_layers   = n_layers,
            num_heads           = num_heads,
            expand_k            = expand_k,
            expand_v            = expand_v,
            use_gate            = use_gate,
            use_short_conv      = use_short_conv,
            conv_size           = conv_size,
            allow_neg_eigval    = allow_neg_eigval,
            hidden_ratio        = hidden_ratio,
            tie_word_embeddings = tie_weights,
            use_cache           = True,
            **backbone_kwargs,
        )
        self._lm = DeltaNetForCausalLM(self._config)

    def forward(
        self,
        x: torch.Tensor,
        state=None,
        unroll_steps: int = -1,
        return_state: bool = False,
    ) -> torch.Tensor:
        chunks = (x,) if unroll_steps is None or unroll_steps <= 0 else x.split(unroll_steps, dim=1)

        # Never mutate the caller's state in place (see copy_cache_structure).
        past_key_values = copy_cache_structure(state) if state is not None else None
        logits_chunks = []
        # fla's chunk_delta_rule / fused_recurrent_delta_rule kernels require bf16
        # inputs (no float32 support). autocast keeps the fp32 master weights (bf16
        # needs no loss scaling, unlike fp16) and casts the outputs of autocast-eligible
        # ops (Linear, Conv1d -- i.e. the q/k/v/beta projections and the short conv)
        # to bf16, which is what the kernel actually receives; norms/embeddings are
        # left at their own precision by autocast, matching fla's own fp32-pinned
        # output RMSNorm for the non-gated case.
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            for chunk in chunks:
                out = self._lm(
                    input_ids       = chunk,
                    past_key_values = past_key_values,
                    use_cache       = True,
                    return_dict     = True,
                )
                logits_chunks.append(out.logits)
                past_key_values = out.past_key_values

        logits = logits_chunks[0] if len(logits_chunks) == 1 else torch.cat(logits_chunks, dim=1)
        logits = logits.float()
        if return_state:
            return logits, past_key_values
        return logits

    def supports_unroll_steps(self) -> bool:
        return True

    def extract_state_features(self, state) -> torch.Tensor | None:
        """Flatten and concatenate each layer's delta-rule recurrent_state (shape
        (batch, ..., key_dim, value_dim), exact layout is layer-dependent — see
        fla.models.utils.FLACache) into a single (batch, features) tensor.
        """
        if state is None or len(state) == 0:
            return None

        feats = []
        for layer_idx in range(len(state)):
            layer_state = state[layer_idx]
            recurrent_state = layer_state.get('recurrent_state') if isinstance(layer_state, dict) else None
            if recurrent_state is None:
                continue
            feats.append(recurrent_state.reshape(recurrent_state.shape[0], -1))

        if not feats:
            return None
        return torch.cat(feats, dim=-1)

    def extract_layer_state_features(self, state) -> dict | None:
        """Per-layer version of extract_state_features(): {layer_idx: (batch, features)}
        instead of concatenating all layers into one tensor.
        """
        if state is None or len(state) == 0:
            return None

        feats = {}
        for layer_idx in range(len(state)):
            layer_state = state[layer_idx]
            recurrent_state = layer_state.get('recurrent_state') if isinstance(layer_state, dict) else None
            if recurrent_state is None:
                continue
            feats[layer_idx] = recurrent_state.reshape(recurrent_state.shape[0], -1)

        return feats or None

    def reset(self):
        self._lm = DeltaNetForCausalLM(self._config)
