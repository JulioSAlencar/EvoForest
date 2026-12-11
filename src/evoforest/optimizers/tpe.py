"""Model-based baseline: Tree-structured Parzen Estimator (TPE, via Optuna).

Adds a Bayesian-optimization reference to the ablation table:

    method                    joint?   adaptive?   engine
    -----------------------   ------   ---------   ----------------
    tpe                       no       yes         TPE (Optuna)
    tpe_joint                 YES      yes         TPE (Optuna)

`tpe` fills the cell "adaptive search without joint treatment" that the
original design lacked; `tpe_joint` is a model-based competitor of ga_pso on
exactly the same space. As with RandomSearch, the two are ONE class bound by
the flag `optimize_features`, so the two rows differ in exactly one factor.

Comparability with the other methods:
  - the search space is the same CASH space: the algorithm is a categorical
    choice and each ACTIVE hyperparameter of the chosen algorithm is a float in
    [0, 1] that the shared decoder maps to its native range. Because the
    decoder is monotone (linear or logarithmic), TPE over u in [0, 1] is TPE
    over the native linear or log scale;
  - the first trial is the same starting configuration that every other
    search evaluates first (all features, RF band centre, parameters at 0.5);
  - every evaluation goes through the same FitnessFunction, budget and cache;
  - all randomness comes from the run seed (TPESampler(seed=seed)).

TPE settings are Optuna's defaults (10 random start-up trials, independent
univariate Parzen estimators), the configuration most users would run.
"""

from __future__ import annotations

import numpy as np

from .base import Optimizer


class TPESearch(Optimizer):
    name = "tpe"

    def __init__(self, fitness, seed, optimize_features: bool = False,
                 n_startup_trials: int = 10, multivariate: bool = False):
        super().__init__(fitness, seed)
        self.optimize_features = optimize_features
        self.n_startup_trials = int(n_startup_trials)
        self.multivariate = bool(multivariate)
        self.n_failed_trials = 0
        if optimize_features:
            self.name = "tpe_joint"

    # -- mapping between Optuna trials and (mask, h) ------------------------
    def _models(self):
        space = self.fitness.space
        if getattr(space, "is_hierarchical", False):
            return list(space.models)
        return [space.model_name]

    def _sub_space(self, model_name):
        space = self.fitness.space
        if getattr(space, "is_hierarchical", False):
            return space.spaces[model_name]
        return space

    def _suggest(self, trial):
        space = self.fitness.space
        models = self._models()
        model_name = (trial.suggest_categorical("model", models)
                      if len(models) > 1 else models[0])
        sub = self._sub_space(model_name)

        h = np.full(len(space), 0.5)
        offset = 1 if getattr(space, "is_hierarchical", False) else 0
        if offset:
            h[0] = space.gene_for_model(model_name)
        for i, p in enumerate(sub.params):
            # parameter names are prefixed by the model: TPE keeps a separate
            # density for each conditional parameter
            h[offset + i] = trial.suggest_float(f"{model_name}__{p.name}", 0.0, 1.0)

        if self.optimize_features:
            mask = np.array(
                [trial.suggest_categorical(f"f{j}", [False, True])
                 for j in range(self.fitness.n_features)],
                dtype=bool,
            )
        else:
            mask = self.all_features()
        return mask, h

    def _start_params(self) -> dict:
        models = self._models()
        first = models[0]
        params = {}
        if len(models) > 1:
            params["model"] = first
        for p in self._sub_space(first).params:
            params[f"{first}__{p.name}"] = 0.5
        if self.optimize_features:
            params.update({f"f{j}": True for j in range(self.fitness.n_features)})
        return params

    # -- search --------------------------------------------------------------
    def _search(self) -> None:
        import optuna
        from optuna.trial import TrialState

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(
            seed=self.seed,
            n_startup_trials=self.n_startup_trials,
            multivariate=self.multivariate,
        )
        self.study = optuna.create_study(direction="maximize", sampler=sampler)
        self.study.enqueue_trial(self._start_params())

        while not self.fitness.budget.exhausted:
            trial = self.study.ask()
            mask, h = self._suggest(trial)
            if not mask.any():
                # An empty mask is not a solution. It costs no budget in the
                # fitness function either; it is reported to TPE as a failed
                # trial, which the sampler ignores.
                self.n_failed_trials += 1
                self.study.tell(trial, state=TrialState.FAIL)
                continue
            # BudgetExhausted propagates to Optimizer.run(), which stops here.
            value = self.fitness(mask, h)
            self.study.tell(trial, value)

    def _result(self):
        result = super()._result()
        result.extra["tpe"] = {
            "n_startup_trials": self.n_startup_trials,
            "multivariate": self.multivariate,
            "optimize_features": self.optimize_features,
            "trials": len(getattr(self, "study", None).trials)
            if getattr(self, "study", None) is not None else 0,
            "failed_trials_empty_mask": self.n_failed_trials,
        }
        return result
