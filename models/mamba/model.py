# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

import math
import torch
import torch.nn as nn
from typing import Literal

from benchmarks.models.model import Model

try:
    from mamba_ssm import Mamba as MambaBlock
except ImportError:
    MambaBlock = None

NormalisationType = Literal['none', 'layernorm', 'rmsnorm']

# Sentinel returned as the "state" half of forward()'s output whenever the parallel
# fast path below was used (see forward()'s docstring) -- distinct from None (which
# means "start fresh") so that a caller mistakenly trying to resume from it fails
# loudly (see the RuntimeError in forward()) instead of silently being treated as a
# fresh, zeroed-out start.
_NO_CONTINUATION_STATE = object()


class Mamba_LM(Model):
    """
    Benchmark wrapper around mamba_ssm.Mamba (https://github.com/state-spaces/mamba):
    token embedding, n_layers pre-norm residual Mamba blocks, and an LM head tied to
    the embedding.

    Requires a CUDA GPU: mamba_ssm's selective-scan kernel has no CPU fallback (as
    DeltaNet_LM's fla kernels, see models/deltanet/model.py).

    forward() has two paths with the same outputs:

      - a parallel path (mamba_ssm's fused kernel, `block.forward()`), taken for a
        self-contained call: no state passed in, the whole sequence in one chunk,
        and no state needed back for a later call. This is how training and
        validation run when the trainer's max_unroll_steps covers the whole
        sequence (trainer_mamba_longseq). The kernel exposes no final state, so
        the state returned by this path is a sentinel (_NO_CONTINUATION_STATE):
        resuming from it raises a RuntimeError instead of silently restarting
        from zeros. Training must therefore not chunk the sequence: the
        out-of-memory retry grows grad_accum_steps first, and only shrinks
        unroll_steps (which would raise that error) once the micro-batch is a
        single sequence.
      - a per-token path (`block.step()`, _stream_forward), which carries the
        convolution and SSM states across calls. It runs whenever a state is
        passed in, the sequence is split into chunks, or a no-grad call asks for
        its state back (the evaluator's chunk-by-chunk pattern). It is much
        slower.

    Constructor kwargs (all passed from the meta YAML):
        n_layers      – number of Mamba blocks
        d_model       – residual-stream width
        normalisation – 'none', 'layernorm', or 'rmsnorm' (default 'rmsnorm')
        d_state       – SSM state dimension per channel (default 16)
        d_conv        – local conv1d kernel width (default 4)
        expand        – inner-dimension expansion factor (default 2)
        tie_weights   – tie LM-head <-> embedding weights (default True)
    """

    def __init__(
        self,
        name:          str,
        iosize:        int,
        n_layers:      int,
        d_model:       int,
        normalisation: NormalisationType = 'rmsnorm',
        d_state:       int  = 16,
        d_conv:        int  = 4,
        expand:        int  = 2,
        tie_weights:   bool = True,
    ):
        super().__init__(name)

        if MambaBlock is None:
            raise ImportError(
                "mamba_ssm is not installed (or failed to import). Mamba_LM requires "
                "a CUDA GPU -- mamba_ssm's selective-scan kernel has no CPU fallback, "
                "like DeltaNet_LM's fla Triton kernels. Install with "
                "`pip install mamba-ssm causal-conv1d` on a CUDA machine."
            )

        self._iosize       = iosize
        self._n_layers      = n_layers
        self._d_model       = d_model
        self._normalisation = normalisation
        self._d_state       = d_state
        self._d_conv        = d_conv
        self._expand        = expand
        self._tie_weights   = tie_weights
        self._d_inner       = d_model * expand

        self._build()

    def _build(self):
        self.token_emb = nn.Embedding(self._iosize, self._d_model)
        self.lm_head   = nn.Linear(self._d_model, self._iosize, bias=False)
        if self._tie_weights:
            self.lm_head.weight = self.token_emb.weight

        blocks, norms = [], []
        for layer_idx in range(self._n_layers):
            blocks.append(MambaBlock(
                layer_idx = layer_idx,
                d_model   = self._d_model,
                d_state   = self._d_state,
                d_conv    = self._d_conv,
                expand    = self._expand,
            ))
            if self._normalisation == 'layernorm':
                norms.append(nn.LayerNorm(self._d_model))
            elif self._normalisation == 'rmsnorm':
                norms.append(nn.RMSNorm(self._d_model))
            else:
                norms.append(nn.Identity())
        self.blocks = nn.ModuleList(blocks)
        self.norms  = nn.ModuleList(norms)

        # GPT-2-style residual rescaling of out_proj, as in Mamba's
        # _init_weights (https://github.com/huggingface/transformers/blob/c28d04e/
        # src/transformers/models/gpt2/modeling_gpt2.py#L454): zero all Linear
        # biases, embed at std=0.02, and shrink out_proj by 1/sqrt(n_layers) to
        # account for the residual-stream accumulation across blocks.
        for module in self.modules():
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        for param_name, p in self.named_parameters():
            if param_name.endswith('out_proj.weight'):
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(self._n_layers)

    def forward(
        self,
        x: torch.Tensor,
        state=None,
        unroll_steps: int = -1,
        return_state: bool = False,
    ) -> torch.Tensor:
        u = self.token_emb(x)  # (B,T,D)

        chunks = (u,) if unroll_steps is None or unroll_steps <= 0 else u.split(unroll_steps, dim=1)

        # A no-grad call that asks for its state back is the evaluator's
        # chunk-by-chunk, state-carrying pattern (training's checkpointed calls
        # run with gradients; validation never asks for the state). It takes the
        # per-token path from its first chunk, so that the state it returns can
        # be resumed from. Same outputs, only slower.
        streaming_eval = return_state and not torch.is_grad_enabled()

        if state is None and len(chunks) == 1 and not streaming_eval:
            # Self-contained call: nothing carried in, and nothing left to split
            # internally, so nothing needs to be carried out either -- see the class
            # docstring for why this is safe here but not in general.
            y = self._oneoff_forward(chunks[0])
            logits = self.lm_head(y)
            if return_state:
                return logits, _NO_CONTINUATION_STATE
            return logits

        if state is _NO_CONTINUATION_STATE:
            raise RuntimeError(
                "Mamba_LM.forward() was asked to resume from a state produced by "
                "its parallel fast path (see the class docstring), but that path "
                "never tracks SSM/conv state -- there is nothing to resume from. "
                "This means more than one forward() call is being made for what the "
                "fast path assumed was a single, complete, non-resumed sequence "
                "(e.g. unroll_steps shrank between calls, or the caller is doing "
                "genuine multi-chunk evaluation). The fast path is only safe when "
                "exactly one forward() call covers the whole sequence."
            )

        ys = []
        for chunk in chunks:
            y_chunk, state = self._stream_forward(chunk, state)
            ys.append(y_chunk)

        y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
        logits = self.lm_head(y)

        if return_state:
            return logits, state
        return logits

    def _oneoff_forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (B,T,D) -> (B,T,D), via mamba_ssm's parallel selective-scan kernel
        (block.forward(), no inference_params/state). Same outputs as
        _stream_forward started from a zero state and run to completion, much
        faster, but the final state is not exposed (see forward()).
        """
        y = u
        residual = None
        for layer_idx, block in enumerate(self.blocks):
            residual = (y + residual) if residual is not None else y
            y = self.norms[layer_idx](residual)
            y = block(y)
        return y

    def _stream_forward(self, u: torch.Tensor, state):
        """u: (B,T,D) -> (B,T,D), stepping mamba_ssm's per-token block.step() one
        token at a time, from state (zeros when None); returns the outputs and
        the final state.
        """
        B = u.size(0)

        if state is None:
            state = []
            for block in self.blocks:
                conv_state = torch.zeros(
                    B, self._d_inner, self._d_conv,
                    device=block.out_proj.weight.device,
                    dtype=block.conv1d.weight.dtype,
                )
                ssm_state = torch.zeros(
                    B, self._d_inner, self._d_state,
                    device=block.out_proj.weight.device,
                    dtype=block.dt_proj.weight.dtype,
                )
                state.append((conv_state, ssm_state))

        ys = []
        for u_t in u.split(1, dim=1):
            new_state  = []
            z_t        = u_t
            residual_t = None
            for layer_idx, (block, state_i) in enumerate(zip(self.blocks, state)):
                conv_state_i, ssm_state_i = state_i
                residual_t = (z_t + residual_t) if residual_t is not None else z_t
                z_t = self.norms[layer_idx](residual_t)
                z_t, new_conv_state_i, new_ssm_state_i = block.step(z_t, conv_state_i, ssm_state_i)
                new_state.append((new_conv_state_i, new_ssm_state_i))
            state = new_state
            ys.append(z_t)

        y = torch.cat(ys, dim=1)
        return y, state

    def supports_unroll_steps(self) -> bool:
        return True

    def reset(self):
        self._build()
