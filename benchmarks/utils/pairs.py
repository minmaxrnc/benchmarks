# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

"""Selection of model-trainer pairs (`reproduce --pairs`, the `pairs` key of a
runtime config).

A pair is given as MODEL or MODEL:TRAINER, with the names of
meta/meta.models.yaml and meta/meta.trainers.yaml (e.g.
`minmax_groups__l_(1)__d_(4)` or `minmax_groups__l_(1)__d_(4):trainer_groups_bs8`).
MODEL alone selects the model with every trainer it is paired with. Pairs that
are not selected are skipped: they are neither trained nor evaluated. This lets
the pairs of one experiment be split across several machines or sessions that
write to the same output folder (each pair has its own folder).
"""

from typing import Dict, Iterable, List, Optional, Tuple


def parse(specs: Optional[Iterable[str]]) -> List[Tuple[str, Optional[str]]]:
    """[(model, trainer or None)] from MODEL / MODEL:TRAINER strings."""
    parsed = []
    for spec in specs or []:
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError(f"A pair must be MODEL or MODEL:TRAINER, got {spec!r}")
        spec = spec.strip()
        if ':' in spec:
            model, _, trainer = spec.rpartition(':')
            if not model or not trainer:
                raise ValueError(f"A pair must be MODEL or MODEL:TRAINER, got {spec!r}")
        else:
            model, trainer = spec, None
        parsed.append((model, trainer))
    return parsed


def _matches(mt: Dict[str, str], spec: Tuple[str, Optional[str]]) -> bool:
    model, trainer = spec
    return mt['model'] == model and (trainer is None or mt['trainer'] == trainer)


def select(models_trainers: List[Dict[str, str]], specs) -> List[Dict[str, str]]:
    """The pairs of models_trainers selected by specs, in their original order.
    No specs (None or empty): all of them."""
    parsed = parse(specs)
    if not parsed:
        return list(models_trainers)
    return [mt for mt in models_trainers if any(_matches(mt, s) for s in parsed)]


def unmatched(specs, models_trainers_lists: Iterable[List[Dict[str, str]]]) -> List[str]:
    """The specs that select no pair in any of the given lists (typos)."""
    lists = list(models_trainers_lists)
    return [raw for raw, s in zip(specs or [], parse(specs))
            if not any(_matches(mt, s) for mts in lists for mt in mts)]
