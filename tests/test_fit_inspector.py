"""Focused compatibility tests for the interactive fit inspector."""

import numpy as np

from fit_inspector import _model_weighted_diagnostics


def test_model_weighted_diagnostics_backfills_legacy_fit():
    model = np.ones((4, 4))
    residual = np.full((4, 4), 2.0)
    fit = {'models': [model], 'residuals': [residual]}

    chisq, corr = _model_weighted_diagnostics(fit, 1)

    assert chisq == [4.0]
    assert corr == [2.0]
    assert fit['chisq_model_by_wav'] == chisq
    assert fit['resid_model_corr_by_wav'] == corr


def test_model_weighted_diagnostics_keeps_existing_values():
    fit = {
        'chisq_model_by_wav': [1.25],
        'resid_model_corr_by_wav': [-0.5],
    }

    chisq, corr = _model_weighted_diagnostics(fit, 1)

    assert chisq == [1.25]
    assert corr == [-0.5]
