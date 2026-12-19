"""Shadow testing: run a challenger model/agent alongside the current
production one on live inputs with zero user impact, then diff outputs
over a validation window before ever promoting the challenger.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class ShadowTestResult:
    n_samples: int
    agreement_rate: float
    mean_absolute_diff: float | None
    production_better_rate: float | None
    recommendation: str


class ShadowTester:
    def __init__(self, production_fn: Callable, challenger_fn: Callable):
        self.production_fn = production_fn
        self.challenger_fn = challenger_fn
        self.log: list[dict] = []

    def run(self, inputs: list, ground_truth: list[float] | None = None) -> ShadowTestResult:
        prod_outputs, chal_outputs = [], []
        for x in inputs:
            prod_out = self.production_fn(x)
            chal_out = self.challenger_fn(x)
            prod_outputs.append(prod_out)
            chal_outputs.append(chal_out)
            self.log.append({"input": x, "production": prod_out, "challenger": chal_out})

        prod_arr, chal_arr = np.array(prod_outputs, dtype=float), np.array(chal_outputs, dtype=float)
        agreement_rate = float(np.mean(np.isclose(prod_arr, chal_arr, atol=0.5)))
        mean_abs_diff = float(np.mean(np.abs(prod_arr - chal_arr)))

        production_better_rate = None
        if ground_truth is not None:
            gt = np.array(ground_truth, dtype=float)
            prod_err = np.abs(prod_arr - gt)
            chal_err = np.abs(chal_arr - gt)
            production_better_rate = float(np.mean(prod_err <= chal_err))

        if production_better_rate is not None:
            recommendation = "promote_challenger" if production_better_rate < 0.5 else "keep_production"
        else:
            recommendation = "insufficient_ground_truth_extend_shadow_window"

        return ShadowTestResult(
            n_samples=len(inputs),
            agreement_rate=agreement_rate,
            mean_absolute_diff=mean_abs_diff,
            production_better_rate=production_better_rate,
            recommendation=recommendation,
        )

    def log_as_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.log)
