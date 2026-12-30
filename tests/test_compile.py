# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

"""benchmarks.utils.compile: clean Dynamo cache and recompile limit per compiled model."""

import torch
import torch._dynamo

from benchmarks.utils import compile as bcompile


class _Model(torch.nn.Module):
    def __init__(self, overrides=None):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)
        self._overrides = overrides

    def inductor_config(self):
        return self._overrides

    def forward(self, x):
        return self.lin(x)


def test_compile_model_resets_dynamo_and_raises_the_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(torch._dynamo, 'reset', lambda: calls.append('reset'))
    monkeypatch.setattr(torch, 'compile', lambda m: calls.append('compile') or m)
    for name in ('recompile_limit', 'cache_size_limit'):
        if hasattr(torch._dynamo.config, name):
            monkeypatch.setattr(torch._dynamo.config, name, 8)
    model = _Model()
    assert bcompile.compile_model(model) is model
    assert calls == ['reset', 'compile']
    for name in ('recompile_limit', 'cache_size_limit'):
        if hasattr(torch._dynamo.config, name):
            assert getattr(torch._dynamo.config, name) == bcompile.RECOMPILE_LIMIT


def test_compile_model_keeps_a_higher_limit(monkeypatch):
    monkeypatch.setattr(torch, 'compile', lambda m: m)
    for name in ('recompile_limit', 'cache_size_limit'):
        if hasattr(torch._dynamo.config, name):
            monkeypatch.setattr(torch._dynamo.config, name, 1000)
    bcompile.compile_model(_Model())
    for name in ('recompile_limit', 'cache_size_limit'):
        if hasattr(torch._dynamo.config, name):
            assert getattr(torch._dynamo.config, name) == 1000


def test_compile_model_applies_the_model_inductor_config(monkeypatch):
    applied = []
    monkeypatch.setattr(bcompile, 'apply_inductor_config', lambda o: applied.append(o))
    monkeypatch.setattr(torch, 'compile', lambda m: m)
    bcompile.compile_model(_Model({'triton.coalesce_tiling_analysis': False}))
    assert applied == [{'triton.coalesce_tiling_analysis': False}]
