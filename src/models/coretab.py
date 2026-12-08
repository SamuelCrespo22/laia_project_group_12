"""Native multiclass leaf grouping using the official CoreTab XGB selector."""

import random

import numpy as np
import xgboost as xgb
from coretab.coreset_algorithms import CoreTabXGB, FilteredGroup

CORETAB_REVISION = "74edad5129e0ada98d9f04150ab9ffdb6773c5fc"


class MulticlassCoreTab(CoreTabXGB):
    def __init__(self, classes, device="cpu", **kwargs):
        params = {"objective": "binary:logistic"}
        if classes > 2:
            params = {"objective": "multi:softprob", "num_class": classes}
        if device == "cuda":
            params["device"] = device
        super().__init__(params=params, **kwargs)

    def fit_groups(self, X, y):
        """Build homogeneous leaf prefixes from this training block only."""
        if not X.index.equals(y.index) or not X.index.is_unique:
            raise ValueError("Training features and labels must have aligned unique indices")
        matrix = self.get_dmatrix(X, y)
        self.model = xgb.train(self.params, matrix, num_boost_round=self.trees_number)
        leaves = self.model.predict(matrix, pred_leaf=True).reshape(len(y), -1)
        labels = y.to_numpy()
        indices = X.index.to_numpy()
        self.hom_groups_candidates = []
        mixed = [("", np.arange(len(y)))]
        for tree, column in enumerate(leaves.T):
            next_mixed = []
            for prefix, rows in mixed:
                # Stable sorting preserves original row order inside each leaf.
                permutation = np.argsort(column[rows], kind="stable")
                rows = rows[permutation]
                values = column[rows]
                cuts = np.flatnonzero(values[1:] != values[:-1]) + 1
                groups = np.split(rows, cuts)
                if tree:
                    # Upstream visits child leaves in first-encounter order.
                    starts = np.r_[0, cuts]
                    order = np.argsort(permutation[starts])
                    groups = [groups[i] for i in order]
                for group in groups:
                    if len(group) <= self.threshold:
                        continue
                    leaf = str(column[group[0]])
                    key = f"{prefix}_{leaf}" if prefix else leaf
                    label = labels[group[0]]
                    if (labels[group] == label).all():
                        members = np.column_stack((indices[group], labels[group]))
                        self.hom_groups_candidates.append(
                            FilteredGroup(key=key, label=label, size=len(group), group=members)
                        )
                    else:
                        next_mixed.append((key, group))
            mixed = next_mixed
            if not mixed:
                break
        return self

    def select_indices(self, y, sample_percent, seed):
        """Delegate group ranking, class floor and within-group sampling upstream."""
        self.sample_percent = sample_percent
        self.hom_groups = {}
        state = random.getstate()
        try:
            random.seed(seed)
            dropped = self.choose_groups(y)
        finally:
            random.setstate(state)
        return y.index[~y.index.isin(dropped)].to_numpy()
