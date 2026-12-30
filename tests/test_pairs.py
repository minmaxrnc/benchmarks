# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

"""Selection of model-trainer pairs: benchmarks/utils/pairs.py and
`reproduce --pairs`."""

import pytest

from benchmarks.utils import pairs
from benchmarks.runnables import reproduce, train, evaluate
from benchmarks.experiments.experiments import experiments

M1, M2 = 'minmax_groups__l_(1)__d_(4)', 'minmax_groups__l_(1)__d_(5)'
MTS = [
    {'model': M1, 'trainer': 'trainer_groups'},
    {'model': M1, 'trainer': 'trainer_groups_bs8'},
    {'model': M2, 'trainer': 'trainer_groups'},
]


class TestSelect:

    def test_model_alone_selects_all_its_trainers(self):
        assert pairs.select(MTS, [M1]) == MTS[:2]

    def test_model_and_trainer(self):
        assert pairs.select(MTS, [f'{M1}:trainer_groups_bs8']) == [MTS[1]]

    def test_keeps_the_original_order(self):
        assert pairs.select(MTS, [M2, f'{M1}:trainer_groups']) == [MTS[0], MTS[2]]

    @pytest.mark.parametrize('specs', [None, []])
    def test_no_specs_selects_everything(self, specs):
        assert pairs.select(MTS, specs) == MTS

    @pytest.mark.parametrize('spec', ['', ':trainer_groups', f'{M1}:'])
    def test_malformed(self, spec):
        with pytest.raises(ValueError):
            pairs.parse([spec])

    def test_unmatched(self):
        assert pairs.unmatched([M1, 'minmax_groups__l_(9)__d_(4)', f'{M2}:trainer_groups_bs8'], [MTS]) == \
            ['minmax_groups__l_(9)__d_(4)', f'{M2}:trainer_groups_bs8']


class TestReproducePairs:

    def test_unknown_pair_fails_before_running(self, monkeypatch):
        ran = []
        for module in (reproduce.generate, reproduce.train, reproduce.evaluate):
            monkeypatch.setattr(module, 'run', lambda **kw: ran.append(kw))
        with pytest.raises(SystemExit, match='no such pair'):
            reproduce.run('groups', '--select', 'groups_s4', '--pairs', 'minmax_groups__l_(2)__d_(4)')
        assert ran == []

    def test_pairs_reach_train_and_evaluate(self, monkeypatch, tmp_path):
        seen = {}
        for step, module in (('generate', reproduce.generate), ('train', reproduce.train),
                             ('evaluate', reproduce.evaluate)):
            monkeypatch.setattr(module, 'run', lambda step=step, **kw: seen.setdefault(step, kw['config']))
        monkeypatch.setattr(reproduce, 'OUTPUT_DIR', str(tmp_path))
        reproduce.run('groups', '--select', 'groups_s4', '--pairs', M1)
        for step in ('generate', 'train', 'evaluate'):
            assert seen[step]['experiments'] == ['groups_s4']
            assert seen[step]['pairs'] == [M1]


class _Recorder:
    def __init__(self, models_trainers):
        self.models_trainers = models_trainers
        self.ran_with = None

    def run(self):
        self.ran_with = list(self.models_trainers)


class TestRunnables:

    def test_train_runs_only_the_selected_pairs(self, monkeypatch):
        made = []
        def instantiate(name):
            made.append(_Recorder(experiments.get_models_trainers(name)))
            return made[-1]
        monkeypatch.setattr(train.experiments, 'instantiate', instantiate)
        train.run(config={'experiments': ['groups_s3'], 'pairs': [f'{M1}:trainer_groups_bs8_compiled']})
        assert made[0].ran_with == [{'model': M1, 'trainer': 'trainer_groups_bs8_compiled'}]

    def test_evaluate_runs_only_the_selected_pairs(self, monkeypatch):
        made = []
        def instantiate(name):
            made.append(_Recorder(experiments.get_models_trainers('groups_s4')))
            return made[-1]
        monkeypatch.setattr(evaluate.evaluations, 'instantiate', instantiate)
        evaluate.run(config={'evaluations': ['groups_s4'], 'pairs': [M2]})
        assert made[0].ran_with == [{'model': M2, 'trainer': 'trainer_groups_compiled'}]

    def test_without_pairs_everything_runs(self, monkeypatch):
        made = []
        def instantiate(name):
            made.append(_Recorder(experiments.get_models_trainers(name)))
            return made[-1]
        monkeypatch.setattr(train.experiments, 'instantiate', instantiate)
        train.run(config={'experiments': ['groups_s4']})
        assert made[0].ran_with == experiments.get_models_trainers('groups_s4')
