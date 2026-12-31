"""Prediction errors and distances for functional outcomes."""

import numpy as np
from sklearn.metrics import mean_squared_error

from KernelRidgeRegressionCausalEstimator import KernelRidgeRegressionCausalEstimator
from benchmarks.geometry import l2_distance


def fisher_rao_distance(q1, q2, t):
    """L2 distance at the supplied alignment. Use geometry.quotient_distance to optimize it."""
    if len(q1) != len(t) or len(q2) != len(t):
        raise ValueError("The length of q1, q2, and t must be the same.")
    return l2_distance(q1, q2, t)


def _prediction_error(model, X_train, V_train, D_train, Y_train, X_test, V_test, D_test, theta1):
    model.fit(X_train, V_train, D_train, Y_train)
    means = model.predict(X_test, V_test, D_test)
    return mean_squared_error(np.ravel(theta1), np.ravel(means))


def evaluate_kernel_causal_effects(
    X_train, V_train, D_train, Y_train, X_test, V_test, D_test, theta1,
    kernel__lambd1, kernel__lambd2, kernel__lambd3, kernel_sigma,
    apply_srfv_Y=False, srfv_Y_groups=None, apply_srfv_X=False,
):
    """Mean squared prediction error with the identity output operator."""
    model = KernelRidgeRegressionCausalEstimator(
        kernel__lambd1, kernel__lambd2, kernel__lambd3, kernel_sigma,
        apply_srfv_Y=apply_srfv_Y, srfv_Y_groups=srfv_Y_groups, apply_srfv_X=apply_srfv_X,
    )
    return _prediction_error(model, X_train, V_train, D_train, Y_train, X_test, V_test, D_test, theta1)


def evaluate_func_kernel_causal_effects(
    X_train, V_train, D_train, Y_train, X_test, V_test, D_test, theta1,
    kernel__lambd1, kernel__lambd2, kernel__lambd3, kernel_sigma,
    apply_srfv_Y=False, srfv_Y_groups=None, apply_srfv_X=False, srfv_X_groups=None,
):
    """Mean squared prediction error with a covariance output operator."""
    model = KernelRidgeRegressionCausalEstimator(
        kernel__lambd1, kernel__lambd2, kernel__lambd3, kernel_sigma,
        use_operator_valued_kernel=True, apply_srfv_Y=apply_srfv_Y, srfv_Y_groups=srfv_Y_groups,
        apply_srfv_X=apply_srfv_X, srfv_X_groups=srfv_X_groups,
    )
    return _prediction_error(model, X_train, V_train, D_train, Y_train, X_test, V_test, D_test, theta1)
