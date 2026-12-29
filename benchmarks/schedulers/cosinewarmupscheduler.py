# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

import math

from .scheduler import Scheduler


class CosineWarmupLR(Scheduler):
    """Cosine decay with linear warmup — the LM-pretraining recipe used by the
    DeltaNet paper (and the GLA/Mamba-style papers it follows): linear warmup over
    warmup_fraction of training, then cosine decay down to min_lr_ratio * base_lr.

    Args:
        epochs          – total number of training epochs (injected by trainer)
        warmup_fraction – fraction of total epochs used for warmup (default 0.1)
        min_lr_ratio    – lr floor at the end of decay, as a fraction of base_lr
                           (default 0.1, matching common practice in this family
                           of papers)
    """

    def __init__(
        self,
        name:             str,
        optimizer,
        epochs:           int,
        warmup_fraction:  float = 0.1,
        min_lr_ratio:     float = 0.1,
    ):
        self._warmup_steps = max(1, round(warmup_fraction * epochs))
        self._total_steps  = max(self._warmup_steps + 1, epochs)
        self._min_lr_ratio = min_lr_ratio
        super().__init__(name, optimizer=optimizer)

    def get_lr(self) -> list[float]:
        e = self.last_epoch
        if e < self._warmup_steps:
            scale = (e + 1) / self._warmup_steps
        else:
            progress = (e - self._warmup_steps) / (self._total_steps - self._warmup_steps)
            progress = min(progress, 1.0)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            scale = self._min_lr_ratio + (1 - self._min_lr_ratio) * cosine
        return [base_lr * scale for base_lr in self.base_lrs]

    @staticmethod
    def get_required_kwargs() -> list[str]:
        return ['epochs']

    @staticmethod
    def get_properties() -> dict:
        return {'step': 'epoch'}
