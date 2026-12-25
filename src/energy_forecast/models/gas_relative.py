"""Price model relative to gas: a tree model cannot forecast above the prices it was trained on in similar hours,
so let it learn the price against the running cost of a gas plant and turn the result back into EUR/MWh.

The cost is `ccgt_srmc` of the delivery hour's row: gas and carbon closes already carry their publication lag,
so it is known at the issue time (D-1 11:00). Two forms:
  ratio   target = price / cost, and every price column of X is divided by the same cost
  spread  target = price - cost, and every price level of X is reduced by the same cost
The other columns, gas and carbon included, are left as they are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

COST = "ccgt_srmc"
FORMS = ("ratio", "spread")


class GasRelativeRegressor(RegressorMixin, BaseEstimator):
    """Fits `regressor` on the price relative to the gas-plant cost; predicts in EUR/MWh.

    `n_jobs` overrides the one of the inner regressor (None = keep it).
    """

    def __init__(self, regressor, form: str = "ratio", n_jobs: int | None = None):
        self.regressor = regressor
        self.form = form
        self.n_jobs = n_jobs

    def _cost(self, X: pd.DataFrame) -> pd.Series:
        cost = X[COST]
        if not (cost > 0).all():   # also catches NaN: never issue a price from a missing gas quote
            raise ValueError(f"{COST} must be known and positive in every row ({int((~(cost > 0)).sum())} are not)")
        return cost

    def _relative_x(self, X: pd.DataFrame, cost: pd.Series) -> pd.DataFrame:
        cols = [c for c in X.columns if c.startswith("price_da")]
        if self.form == "ratio":
            return X.assign(**{c: X[c] / cost for c in cols})
        return X.assign(**{c: X[c] - cost for c in cols if not c.endswith("_std")})   # a spread has no level to shift

    def fit(self, X: pd.DataFrame, y: pd.Series):
        if self.form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}, not {self.form!r}")
        cost = self._cost(X)
        self.regressor_ = clone(self.regressor)
        if self.n_jobs is not None:
            self.regressor_.set_params(n_jobs=self.n_jobs)
        self.regressor_.fit(self._relative_x(X, cost), y / cost if self.form == "ratio" else y - cost)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cost = self._cost(X)
        p = self.regressor_.predict(self._relative_x(X, cost))
        return p * cost.to_numpy() if self.form == "ratio" else p + cost.to_numpy()
