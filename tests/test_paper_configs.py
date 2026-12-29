# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

"""Every experiment of the paper (configs/paper/*.yaml) resolves to the
intended models, trainers, datasets and protocol, and its models build.
No datasets on disk needed."""
import warnings
from pathlib import Path

import pytest
import yaml

from benchmarks.definitions import PAPER_CONFIGS_DIR
from benchmarks.experiments.experiments import experiments
from benchmarks.evaluations.evaluations import evaluations
from benchmarks.models.models import models
from benchmarks.trainers.trainers import trainers
from benchmarks.datasets.datasets import datasets
from benchmarks.optimizers.optimizers import optimizers
from benchmarks.schedulers.schedulers import schedulers
from benchmarks.runnables import reproduce
from benchmarks.utils import config

pytestmark = pytest.mark.group('paper')

S_L2 = 'minmax_s__l_(2)'

LONGRANGE_PROTOCOL = {
    'ci_max_n': 5,
    'stopper__patience': 3,
    'max_train_runtime': 86400,
    'max_train_runtime__per_params': 86400,
    'max_train_runtime__per_seed': 86400,
    'eval_max_batch_size': 256,
}


def _groups_pairs(layers, ds, trainer_names):
    return [(f'minmax_groups__l_({l})__d_({d})', t) for l in layers for d in ds for t in trainer_names]


# experiment -> (model/trainer pairs, train dataset, val dataset, epochs, protocol)
EXPECTED = {}
for n in range(1, 9):
    EXPECTED[f'main_latching_({n})'] = (
        [(S_L2, 'trainer_minmax')], f'latching_train_({n})', f'latching_val_({n})', 30, {})
    EXPECTED[f'throughput_latching_({n})'] = (
        [('minmax_s__l_(2)__amp_bf16', 'trainer_minmax_compiled_amp')],
        f'latching_train_({n})', f'latching_val_({n})', 30, {})
for n in range(1, 6):
    EXPECTED[f'main_sequences_({n})'] = (
        [(f'minmax_s__l_({n + 1})', 'trainer_minmax')], f'sequences_train_({n})', f'sequences_val_({n})', 30, {})
    EXPECTED[f'throughput_sequences_({n})'] = (
        [(f'minmax_s__l_({n + 1})__amp_bf16', 'trainer_minmax_compiled_amp')],
        f'sequences_train_({n})', f'sequences_val_({n})', 30, {})
for n in (0, 1):
    EXPECTED[f'main_inductionheads_({n})'] = (
        [(S_L2, 'trainer_minmax'), (S_L2, 'trainer_minmax_bs8'),
         ('minmax_m__l_(2)', 'trainer_minmax'), ('minmax_s__l_(3)', 'trainer_minmax')],
        f'inductionheads_train_({n})', f'inductionheads_val_({n})', 30, {})
    EXPECTED[f'throughput_inductionheads_({n})'] = (
        [('minmax_s__l_(2)__amp_bf16', 'trainer_minmax_compiled_amp'),
         ('minmax_m__l_(2)__amp_bf16', 'trainer_minmax_compiled_amp')],
        f'inductionheads_train_({n})', f'inductionheads_val_({n})', 30, {})
EXPECTED['groups_s3'] = (
    _groups_pairs((1, 2), (3, 4, 5), ('trainer_groups', 'trainer_groups_bs8')),
    'groupstatetracking_s3_train', 'groupstatetracking_s3_val', 30,
    {'stopper__patience': 3, 'val_acc_giveup_threshold': 0.5, 'ci_max_n': 3})
EXPECTED['groups_s4'] = (
    _groups_pairs((1,), (4, 5), ('trainer_groups',)),
    'groupstatetracking_s4_train__large', 'groupstatetracking_s4_val', 100,
    {'stopper__enabled': False, 'val_acc_giveup_threshold': 0.5, 'ci_max_n': 3})
EXPECTED['longrange_sequences_(1)'] = (
    [('minmax_s__l_(2)__amp_bf16__rec_fp32', 'trainer_minmax_longseq')],
    'sequences_grad_train_(1)', 'sequences_grad_val_(1)', 30, LONGRANGE_PROTOCOL)
EXPECTED['longrange_full_sequences_(1)'] = (
    [('minmax_s__l_(2)__amp_bf16__rec_fp32', 'trainer_minmax_longseq'),
     ('minmax_s__l_(2)', 'trainer_minmax_longseq'),
     ('minmax_s__l_(2)__amp_bf16__rec_fp32', 'trainer_minmax_longseq_deltanet_recipe'),
     ('deltanet_small__l_(2)', 'trainer_deltanet_longseq'),
     ('mamba_small__l_(2)', 'trainer_mamba_longseq')],
    'sequences_grad_train_(1)', 'sequences_grad_val_(1)', 30, LONGRANGE_PROTOCOL)

EXPECTED['longrange_long_sequences_(1)'] = (
    [('minmax_s__l_(2)__amp_bf16__rec_fp32', 'trainer_minmax_longseq_deltanet_recipe_bs16'),
     ('deltanet_small__l_(2)', 'trainer_deltanet_longseq_bs16')],
    'sequences_grad_train_long_(1)', 'sequences_grad_val_long_(1)', 30, LONGRANGE_PROTOCOL | {'ci_max_n': 3})
EXPECTED['longrange_smalldata_sequences_(1)'] = (
    [('minmax_s__l_(2)__amp_bf16__rec_fp32', 'trainer_minmax_longseq_deltanet_recipe'),
     ('deltanet_small__l_(2)', 'trainer_deltanet_longseq')],
    'sequences_grad_train_small_(1)', 'sequences_grad_val_(1)', 30, LONGRANGE_PROTOCOL)

# Comparison models: their classes register only where their packages
# (fla, mamba-ssm) import, so they are not built here.
COMPARISON_CLASSES = {'DeltaNet_LM', 'Mamba_LM'}

EVALUATION_DATASET = {
    'main_latching': 'latching_evaluation_({})',
    'main_sequences': 'sequences_evaluation_({})',
    'main_inductionheads': 'inductionheads_evaluation_({})',
    'throughput_latching': 'latching_evaluation_({})',
    'throughput_sequences': 'sequences_evaluation_({})',
    'throughput_inductionheads': 'inductionheads_evaluation_({})',
    'groups_s3': 'groupstatetracking_s3_evaluation',
    'groups_s4': 'groupstatetracking_s4_evaluation',
    'longrange_sequences': 'sequences_grad_evaluation_({})',
    'longrange_full_sequences': 'sequences_grad_evaluation_({})',
    'longrange_long_sequences': 'sequences_grad_evaluation_long_({})',
    'longrange_smalldata_sequences': 'sequences_grad_evaluation_({})',
}
EVALUATION_LENGTH = {'longrange_long_sequences': 2_097_152}


def _paper_configs():
    configs = {}
    for path in sorted(Path(PAPER_CONFIGS_DIR).glob('*.yaml')):
        with open(path) as f:
            configs[path.stem] = yaml.safe_load(f)
    return configs


CONFIGS = _paper_configs()
ALL_EXPERIMENTS = [e for cfg in CONFIGS.values() for e in cfg['experiments']]
ALL_EVALUATIONS = [e for cfg in CONFIGS.values() for e in cfg['evaluations']]


def _pairs(experiment):
    return [(mt['model'], mt['trainer']) for mt in experiments.get_models_trainers(experiment)]


class TestPaperConfigFiles:

    def test_families(self):
        assert sorted(CONFIGS) == ['groups', 'longrange', 'longrange_full', 'longrange_variants', 'main', 'throughput']
        assert reproduce.families() == ['groups', 'longrange', 'longrange_full', 'longrange_variants', 'main', 'throughput']

    def test_every_paper_experiment_is_listed_once(self):
        assert sorted(ALL_EXPERIMENTS) == sorted(EXPECTED)
        assert len(ALL_EXPERIMENTS) == len(set(ALL_EXPERIMENTS))

    @pytest.mark.parametrize('family', sorted(CONFIGS))
    def test_each_experiment_has_its_evaluation(self, family):
        assert CONFIGS[family]['evaluations'] == CONFIGS[family]['experiments']

    def test_select_by_prefix(self):
        cfg = reproduce.select(reproduce.load_family('main'), 'main_sequences')
        assert cfg['experiments'] == [f'main_sequences_({n})' for n in range(1, 6)]
        assert cfg['evaluations'] == cfg['experiments']

    def test_paper_experiments_are_the_default(self):
        from benchmarks.utils import meta
        for kind in ('experiments', 'evaluations'):
            enabled = set(meta.load(kind, only_enabled=True).keys())
            assert enabled == set(ALL_EXPERIMENTS)


class TestExperimentResolution:

    @pytest.mark.parametrize('name', sorted(EXPECTED))
    def test_resolves_as_intended(self, name):
        pairs, train_ds, val_ds, epochs, protocol = EXPECTED[name]
        args = experiments.get_meta(name)['args']
        assert _pairs(name) == pairs
        assert args['train_dataset'] == train_ds
        assert args['val_dataset'] == val_ds
        assert args['epochs'] == epochs
        assert experiments.get_protocol(name) == protocol
        # protocol keys are valid config keys
        with config.overrides(protocol):
            pass

    def test_sequences_5_has_six_layers(self):
        (model, _), = _pairs('main_sequences_(5)')
        assert model == 'minmax_s__l_(6)'
        assert models.get_meta(model)['args']['n_layers'] == 6

    @pytest.mark.parametrize('name', sorted(EXPECTED))
    def test_datasets_trainers_and_models_resolve(self, name):
        args = experiments.get_meta(name)['args']
        for ds in (args['train_dataset'], args['val_dataset']):
            assert datasets.get_meta(ds)['class']
        for model, trainer in _pairs(name):
            cls = models.get_meta(model)['class']
            assert cls in {'MinMaxRNC_LM'} | COMPARISON_CLASSES
            comparison_allowed = name.startswith('longrange_') and name != 'longrange_sequences_(1)'
            assert (cls != 'MinMaxRNC_LM') <= comparison_allowed
            targs = trainers.get_meta(trainer)['args']
            assert optimizers.get_meta(targs['optimizer'])
            assert schedulers.get_meta(targs['scheduler'])

    @pytest.mark.parametrize('name', sorted(ALL_EVALUATIONS))
    def test_evaluation_resolves(self, name):
        args = evaluations.get_meta(name)['args']
        assert args['experiment'] == name
        family = name.split('_(')[0]
        n = name[len(family) + 2:-1] if '_(' in name else None
        assert args['dataset'] == EVALUATION_DATASET[family].format(n)
        assert datasets.get_length(args['dataset']) == EVALUATION_LENGTH.get(family, 1_024_000)


class TestModelRecipes:

    def test_main_battery_recipe(self):
        for name in ('minmax_s__l_(2)', 'minmax_m__l_(2)'):
            a = models.get_meta(name)['args']
            assert (a['output_gate'], a['conv_type'], a['s_r_init']) == (False, 'basic', 'asymmetric')
            assert a['d_model'] == 90
        assert models.get_meta('minmax_s__l_(2)')['args']['scalar_neurons'] == 40
        assert models.get_meta('minmax_m__l_(2)')['args']['scalar_neurons'] == 90

    def test_amp_variants_differ_only_in_precision(self):
        base = models.get_meta('minmax_s__l_(3)')['args']
        amp = models.get_meta('minmax_s__l_(3)__amp_bf16')['args']
        rec16 = models.get_meta('minmax_s__l_(3)__amp_bf16__rec_fp16')['args']
        rec32 = models.get_meta('minmax_s__l_(3)__amp_bf16__rec_fp32')['args']
        assert amp == base | {'amp_dtype': 'bf16'}
        assert rec16 == base | {'amp_dtype': 'bf16', 'recurrence_dtype': 'fp16'}
        assert rec32 == base | {'amp_dtype': 'bf16', 'recurrence_dtype': 'fp32'}

    def test_trainers(self):
        get = lambda t: trainers.get_meta(t)['args']
        assert get('trainer_minmax')['train_batch_size'] == 64
        assert get('trainer_minmax_bs8')['train_batch_size'] == 8
        assert get('trainer_minmax_compiled_amp')['compile_model'] is True
        assert get('trainer_groups')['scheduler'] == 'cosine'
        assert get('trainer_groups_bs8')['train_batch_size'] == 8
        longseq = get('trainer_minmax_longseq')
        assert (longseq['train_batch_size'], longseq['grad_accum_steps'], longseq['max_unroll_steps'],
                longseq['compile_model'], longseq['n_seeds']) == (64, 4, 65536, True, 5)
        for t in ('trainer_minmax', 'trainer_groups', 'trainer_minmax_longseq'):
            assert get(t)['optimizer'] == 'adam'
            assert get(t)['lr'] == 0.001
        assert optimizers.get_meta('adam')['args']['weight_decay'] == 1e-4
        assert longseq['resume_seeds'] is True

    def test_longrange_variant_datasets(self):
        get = lambda d: datasets.get_meta(d)['args']
        base, long_, small = (get('sequences_grad_train_(1)'), get('sequences_grad_train_long_(1)'),
                              get('sequences_grad_train_small_(1)'))
        same = ('n_ordered_seq', 'n_distinct_seqs', 'multiplicity', 'n_other_tokens', 'p_reset')
        for d in (long_, small, get('sequences_grad_val_long_(1)')):
            assert {k: d[k] for k in same} == {k: base[k] for k in same}
        # longer ranges: 4 times longer, two relevant tokens per sequence, as many tokens
        assert long_['length'] == [4 * base['length'][0]] * 2
        assert abs(long_['p_set'] * long_['length'][0] - base['p_set'] * base['length'][0]) < 1e-3
        assert long_['size'] * long_['length'][0] == base['size'] * base['length'][0]
        val, val_long = get('sequences_grad_val_(1)'), get('sequences_grad_val_long_(1)')
        assert val_long['size'] * val_long['length'][0] == val['size'] * val['length'][0]
        ev, ev_long = get('sequences_grad_evaluation_(1)'), get('sequences_grad_evaluation_long_(1)')
        assert ev_long['size'] * ev_long['length'] == ev['size'] * ev['length'] * 2_097_152 // 2_048_000
        assert ev_long['p_set'] == ev['p_set'] / 4
        # less data: a quarter of the sequences, the same distribution
        assert small == base | {'size': base['size'] // 4}

    def test_longrange_variant_trainers(self):
        get = lambda t: trainers.get_meta(t)['args']
        for t, base in (('trainer_minmax_longseq_deltanet_recipe_bs16', 'trainer_minmax_longseq_deltanet_recipe'),
                        ('trainer_deltanet_longseq_bs16', 'trainer_deltanet_longseq')):
            a, b = get(t), get(base)
            # a quarter of the sequences per batch, 4 times longer: the same tokens per step
            assert a['train_batch_size'] * 4 == b['train_batch_size']
            assert (a['n_seeds'], a['grad_accum_steps']) == (3, 1)
            for k in ('optimizer', 'scheduler', 'lr', 'max_unroll_steps', 'early_stopping', 'resume_seeds'):
                assert a.get(k) == b.get(k), (t, k)

    def test_longrange_full_trainers(self):
        get = lambda t: trainers.get_meta(t)['args']
        recipe, deltanet, mamba = (get('trainer_minmax_longseq_deltanet_recipe'),
                                   get('trainer_deltanet_longseq'), get('trainer_mamba_longseq'))
        # MinMax with DeltaNet's recipe: DeltaNet's optimiser, schedule and
        # protocol, with MinMax's memory and compilation settings
        for k in ('optimizer', 'scheduler', 'lr', 'train_batch_size', 'early_stopping'):
            assert recipe[k] == deltanet[k]
        assert (recipe['optimizer'], recipe['scheduler'], recipe['lr'], recipe['early_stopping']) == \
            ('adamW', 'cosine_warmup', 0.0003, False)
        longseq = get('trainer_minmax_longseq')
        for k in ('grad_accum_steps', 'max_unroll_steps', 'compile_model'):
            assert recipe[k] == longseq[k]
        assert (mamba['optimizer'], mamba['scheduler'], mamba['lr'], mamba['grad_clip']) == \
            ('adam_nodecay', 'none', 0.001, 1.0)
        assert 'early_stopping' not in mamba and 'early_stopping' not in longseq
        for t in (recipe, deltanet, mamba):
            assert (t['n_seeds'], t['resume_seeds'], t['save_checkpoint_epochs']) == (5, True, [0, 1, 2])
        assert optimizers.get_meta('adam_nodecay')['args'] == {}
        assert schedulers.get_meta('cosine_warmup')['args'] == {'warmup_fraction': 0.1, 'min_lr_ratio': 0.1}


def _n_params(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class TestModelsBuild:
    """Build every model of every paper experiment at its benchmark's
    vocabulary size, without warnings."""

    @pytest.mark.parametrize('name', sorted(EXPECTED))
    def test_builds_without_warnings(self, name):
        iosize = datasets.get_iosize(experiments.get_meta(name)['args']['train_dataset'])
        for model, _ in _pairs(name):
            if models.get_meta(model)['class'] in COMPARISON_CLASSES:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('error', UserWarning)
                models.instantiate(model, iosize)

    @pytest.mark.parametrize('model, dataset, trainable', [
        # Appendix tab:groups_models (one layer): 76k, 91k, 108k on S_3; 92k, 110k on S_4
        ('minmax_groups__l_(1)__d_(3)', 'groupstatetracking_s3_train', 76_166),
        ('minmax_groups__l_(1)__d_(4)', 'groupstatetracking_s3_train', 90_710),
        ('minmax_groups__l_(1)__d_(5)', 'groupstatetracking_s3_train', 108_166),
        ('minmax_groups__l_(1)__d_(4)', 'groupstatetracking_s4_train__large', 92_330),
        ('minmax_groups__l_(1)__d_(5)', 'groupstatetracking_s4_train__large', 109_786),
        # Appendix app:experiments-longrange: 122,582 trainable parameters
        ('minmax_s__l_(2)__amp_bf16__rec_fp32', 'sequences_grad_train_(1)', 122_582),
    ])
    def test_parameter_counts(self, model, dataset, trainable):
        assert _n_params(models.instantiate(model, datasets.get_iosize(dataset))) == trainable

    def test_groups_vocabulary(self):
        assert datasets.get_iosize('groupstatetracking_s3_train') == 8
        assert datasets.get_iosize('groupstatetracking_s4_train__large') == 26

    def test_inductor_workaround_only_for_neuron_arrays(self):
        assert models.instantiate('minmax_groups__l_(1)__d_(3)', 8).inductor_config() == \
            {'triton.coalesce_tiling_analysis': False}
        assert models.instantiate('minmax_s__l_(2)', 20).inductor_config() == {}

    def test_compile_applies_the_workaround(self, monkeypatch):
        import torch
        import torch._inductor.config as inductor_config
        from benchmarks.utils import compile as compile_module
        monkeypatch.setattr(inductor_config.triton, 'coalesce_tiling_analysis', True)
        monkeypatch.setattr(torch, 'compile', lambda m: ('compiled', m))
        scalar = models.instantiate('minmax_s__l_(2)', 20)
        assert compile_module.compile_model(scalar) == ('compiled', scalar)
        assert inductor_config.triton.coalesce_tiling_analysis is True
        arrays = models.instantiate('minmax_groups__l_(1)__d_(3)', 8)
        assert compile_module.compile_model(arrays) == ('compiled', arrays)
        assert inductor_config.triton.coalesce_tiling_analysis is False

    def test_unknown_inductor_entries_are_skipped(self):
        from benchmarks.utils.compile import apply_inductor_config
        assert apply_inductor_config({'triton.no_such_flag_in_any_version': False}) == {}
