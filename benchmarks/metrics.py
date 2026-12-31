"""Metrics whose sampling unit is the Monte Carlo replication."""

from __future__ import annotations

import numpy as np

from .geometry import l2_distance, quotient_distance


def integrated_surface_error(
    estimate: np.ndarray,
    truth: np.ndarray,
    doses: np.ndarray,
    time: np.ndarray,
) -> float:
    squared = (np.asarray(estimate) - np.asarray(truth)) ** 2
    curve_errors = np.trapezoid(squared, time, axis=1)
    return float(np.trapezoid(curve_errors, doses) / (doses[-1] - doses[0]))


def sup_dose_l2_error(
    estimate: np.ndarray, truth: np.ndarray, time: np.ndarray
) -> float:
    errors = dosewise_curve_l2_error(estimate, truth, time)
    return float(np.max(errors))


def dosewise_curve_l2_error(
    estimate: np.ndarray, truth: np.ndarray, time: np.ndarray
) -> np.ndarray:
    """L2 trajectory error at every treatment dose."""
    return np.asarray(
        [
            l2_distance(estimated_curve, true_curve, time)
            for estimated_curve, true_curve in zip(estimate, truth)
        ],
        dtype=float,
    )


def contrast_error(
    estimate: np.ndarray,
    truth: np.ndarray,
    time: np.ndarray,
    left: int = 0,
    right: int = -1,
) -> float:
    estimated_contrast = l2_distance(estimate[left], estimate[right], time)
    true_contrast = l2_distance(truth[left], truth[right], time)
    return abs(estimated_contrast - true_contrast)


def hilbert_endpoint_metrics(
    estimate: np.ndarray, truth: np.ndarray, time: np.ndarray
) -> dict[str, float]:
    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    endpoint_errors = np.asarray(
        [
            l2_distance(estimated_curve, true_curve, time)
            for estimated_curve, true_curve in zip(estimate, truth)
        ]
    )
    estimated_contrast = l2_distance(estimate[0], estimate[1], time)
    true_contrast = l2_distance(truth[0], truth[1], time)
    estimated_effect = estimate[1] - estimate[0]
    true_effect = truth[1] - truth[0]
    effect_difference = estimated_effect - true_effect
    return {
        "endpoint_error": float(np.mean(endpoint_errors)),
        "max_endpoint_error": float(np.max(endpoint_errors)),
        "effect_curve_l2_error": l2_distance(
            estimated_effect, true_effect, time
        ),
        "max_pointwise_effect_error": float(
            np.max(np.abs(effect_difference))
        ),
        # In the common Hilbert geometry this is the error in the dynamic ATE
        # norm and, equivalently, in the length of the endpoint GATE.
        "gate_length_error": float(
            abs(estimated_contrast - true_contrast)
        ),
        "contrast_error": float(abs(estimated_contrast - true_contrast)),
        "estimated_contrast": float(estimated_contrast),
        "true_contrast": float(true_contrast),
    }


def quotient_endpoint_metrics(
    estimate: np.ndarray,
    truth: np.ndarray,
    time: np.ndarray,
    *,
    alignment_options: dict | None = None,
) -> dict[str, float]:
    options = {} if alignment_options is None else alignment_options
    endpoint_errors = np.asarray(
        [
            quotient_distance(target, fitted, time, **options)
            for target, fitted in zip(truth, estimate)
        ]
    )
    quotient_estimated_contrast = quotient_distance(
        estimate[0], estimate[1], time, **options
    )
    quotient_true_contrast = quotient_distance(
        truth[0], truth[1], time, **options
    )
    ambient_estimated_contrast = l2_distance(
        estimate[0], estimate[1], time
    )
    ambient_true_contrast = l2_distance(truth[0], truth[1], time)
    return {
        "endpoint_error": float(np.mean(endpoint_errors)),
        "max_endpoint_error": float(np.max(endpoint_errors)),
        "contrast_error": float(
            abs(quotient_estimated_contrast - quotient_true_contrast)
        ),
        "estimated_contrast": float(quotient_estimated_contrast),
        "true_contrast": float(quotient_true_contrast),
        # Store explicit geometry labels so the pure-phase diagnostic can
        # contrast a common-clock effect with the amplitude estimand.
        "quotient_contrast_error": float(
            abs(quotient_estimated_contrast - quotient_true_contrast)
        ),
        "quotient_estimated_contrast": float(quotient_estimated_contrast),
        "quotient_true_contrast": float(quotient_true_contrast),
        "ambient_contrast_error": float(
            abs(ambient_estimated_contrast - ambient_true_contrast)
        ),
        "ambient_estimated_contrast": float(ambient_estimated_contrast),
        "ambient_true_contrast": float(ambient_true_contrast),
    }
