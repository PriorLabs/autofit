"""The small-gain warning applies only to a selected ROC AUC model."""

import pytest

from autofit.records import small_single_fold_gain_warning


@pytest.mark.parametrize(
    ("single_fold", "metric", "final_score", "final_kind"),
    [
        (False, "roc_auc", 0.835366, "ensemble"),
        (True, "rmse", 0.835366, "ensemble"),
        (True, "roc_auc", 0.835252, "ensemble"),
        (True, "roc_auc", 0.834, "ensemble"),
        (True, "roc_auc", 0.836252, "ensemble"),
        (True, "roc_auc", 0.835366, "experiment"),
        (True, "roc_auc", 0.835366, None),
    ],
)
def test__small_single_fold_gain_warning__only_unconfirmed_auc_gain(
    single_fold: bool,
    metric: str,
    final_score: float,
    final_kind: str | None,
) -> None:
    assert (
        small_single_fold_gain_warning(
            single_fold=single_fold,
            metric=metric,
            baseline=0.835252,
            final_score=final_score,
            final_kind=final_kind,
        )
        is None
    )
