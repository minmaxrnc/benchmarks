# Copyright (C) 2026 Alessandro Ronca
#
# This file is part of minmaxrnc-benchmarks.
#
# minmaxrnc-benchmarks is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# at your option any later version.

from typing import List, Optional, Dict
import time

from ..trainers.trainers import trainers
from ..models.models import models

from .utils import (
        create_output_dir,
        get_output_dir,
        get_best_model_path,
        write_completed,
        get_completed_path,
        has_already_been_completed
        )

from ..utils.seed import seed_everything
from ..utils.timer import Timer
from ..utils import config


class Experiment:

    def __init__(
            self,
            name: str,
            models_trainers: List[Dict[str, str]],
            metric: str,
            loss: str,
            train_dataset: str,
            val_dataset: str,
            epochs: int,
            protocol: Optional[Dict] = None
            ):
        """protocol: keys of meta/meta.config.yaml overridden for this
        experiment only (e.g. stopper__enabled, stopper__patience, ci_max_n,
        max_train_runtime*, val_acc_giveup_threshold). The number of epochs is
        the `epochs` argument itself. Evaluations of this experiment inherit
        the same overrides (see benchmarks/evaluations/evaluation.py)."""

        self.name            = name
        self.models_trainers = models_trainers
        self.loss            = loss
        self.metric          = metric
        self.train_dataset   = train_dataset
        self.val_dataset     = val_dataset
        self.epochs          = epochs
        self.protocol        = dict(protocol or {})


    def run_model(self, model_name, trainer_name):

        timer = Timer()
        timer.start()

        model_str   = models.str(model_name)
        trainer_str = trainers.str(trainer_name)

        if has_already_been_completed(self.name, model_name, trainer_name):
            print(f"Experiment for model-trainer {model_str}-{trainer_str} has already been completed.")
            print(f"Checkfile: {get_completed_path(self.name, model_name, trainer_name)}")
            return

        create_output_dir(self.name, model_name, trainer_name)
        best_model_path = get_best_model_path(self.name, model_name, trainer_name)
        train_log_path = get_output_dir(self.name, model_name, trainer_name)

        print('')
        print(f"Model: {model_str}")
        print(f"Trainer: {trainer_str}")

        if self.protocol:
            print(f"Protocol overrides: {self.protocol}")

        with config.overrides(self.protocol):
            trainer = trainers.instantiate(
                trainer_name,
                model           = model_name,
                loss            = self.loss,
                metric          = self.metric,
                train_dataset   = self.train_dataset,
                val_dataset     = self.val_dataset,
                epochs          = self.epochs,
                csv_log_path    = train_log_path,
                best_model_path = best_model_path
            )

            finished = trainer.fit()

        timer.stop()
        if finished is False:
            # Not every seed is done yet (the trainer's resume_seeds): leave the
            # pair unmarked, so that the next run continues it.
            return
        write_completed(self.name, model_name, trainer_name, timer.get_elapsed())


    def run(self):
        seed_everything()

        if len(self.models_trainers) == 0:
            print('No model-trainer pairs to be considered.')
            return

        print("Model-trainer pairs in this experiment:")
        for mt in self.models_trainers:
            model_str   = models.str(mt['model'])
            trainer_str = trainers.str(mt['trainer'])
            print(f"  {model_str}[{trainer_str}]")

        if all([
            has_already_been_completed(self.name, mt['model'], mt['trainer'])
            for mt in self.models_trainers
        ]):
            print(f'Experiment for all models-trainers has already been completed.')
            return

        for mt in self.models_trainers:
            self.run_model(
                mt['model'],
                mt['trainer']
            )


