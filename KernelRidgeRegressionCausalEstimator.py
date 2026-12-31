"""Causal kernel ridge regression for scalar and functional outcomes."""

import numpy as np

from benchmarks.estimators import CausalKRR, intrinsic_quotient_mean_at_dose
from benchmarks.geometry import srsf_from_curve


class KernelRidgeRegressionCausalEstimator:
    """Estimate partial means for binary or continuous treatments.

    X contains covariates, D is treatment and Y has one row per subject.
    lambd1 sets the ridge penalty. Bandwidths default to median distances.
    output_operator accepts identity (default), covariance or rbf.
    """

    def __init__(
        self,
        lambd1,
        lambd2=None,
        lambd3=None,
        kernel_sigma=None,
        treatment="discrete",
        use_operator_valued_kernel=False,
        apply_srfv_Y=False,
        srfv_Y_groups=None,
        apply_srfv_X=False,
        srfv_X_groups=None,
        *,
        treatment_bandwidth=None,
        output_operator=None,
        output_bandwidth=None,
        output_shrinkage=0.1,
    ):
        self.lambd1, self.lambd2, self.lambd3 = lambd1, lambd2, lambd3
        self.kernel_sigma = kernel_sigma
        self.treatment = treatment.lower()
        if self.treatment not in ("discrete", "binary", "continuous"):
            raise ValueError("Use discrete, binary or continuous treatment.")
        self.treatment_type = (
            "binary" if self.treatment == "discrete" else self.treatment
        )
        self.use_operator_valued_kernel = use_operator_valued_kernel
        # Retain the original argument positions for existing callers.
        if lambd2 is not None or lambd3 is not None:
            raise ValueError("CATE estimation belongs to the earlier implementation.")
        if apply_srfv_Y or apply_srfv_X or srfv_Y_groups is not None or srfv_X_groups is not None:
            raise ValueError(
                "Preliminary registration belongs to the earlier implementation. "
                "For amplitude estimation, fit the original curves and call quotient_center()."
            )
        if output_operator is None and use_operator_valued_kernel:
            output_operator = "covariance"
        for value in (lambd1, kernel_sigma, treatment_bandwidth, output_bandwidth):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("Ridge and bandwidths must be positive and finite.")
        self._model = CausalKRR(
            lambd1,
            treatment_type=self.treatment_type,
            covariate_bandwidth=kernel_sigma,
            treatment_bandwidth=(
                kernel_sigma if treatment_bandwidth is None else treatment_bandwidth
            ),
            output_operator=output_operator,
            output_bandwidth=output_bandwidth,
            output_shrinkage=output_shrinkage,
        )

    def fit(self, X, V=None, D=None, Y=None, *, output_grid=None):
        """Return adjusted means at the observed doses and an empty CATE result."""
        if V is not None:
            raise ValueError("Include all adjustment variables as columns of X.")
        if D is None or Y is None:
            raise ValueError("Supply fit(X, D=treatment, Y=outcomes).")
        x, d, y = (np.asarray(a, dtype=float) for a in (X, D, Y))
        if d.ndim == 2 and d.shape[1] == 1:
            d = d[:, 0]
        if (
            d.ndim != 1
            or not d.size
            or x.ndim < 1
            or y.ndim not in (1, 2)
            or len(x) != len(d)
            or len(y) != len(d)
            or not x.size
            or not y.size
            or not all(np.isfinite(a).all() for a in (x, d, y))
        ):
            raise ValueError("Expected finite X, D, Y with one row per observation.")
        if self.treatment_type == "binary" and set(d) != {0, 1}:
            raise ValueError("Binary training data must contain both 0 and 1.")
        if output_grid is not None:
            grid = np.asarray(output_grid, dtype=float)
            if (
                grid.shape != (y.reshape(len(y), -1).shape[1],)
                or not np.isfinite(grid).all()
                or np.any(np.diff(grid) <= 0)
            ):
                raise ValueError(
                    "Use an increasing grid with one value per output column."
                )
        self._model.fit(d, x, y, output_grid=output_grid)
        self.X_train, self.D_train, self.Y_train = x, d[:, None], self._model.outcomes_
        self.n_samples, self.n_timepoints = self.Y_train.shape
        self.weights_model_ = self._model.weights_model_
        queries, indices = np.unique(d, return_inverse=True)
        self.theta_ate_vector_per_t = self.partial_mean(queries)[indices]
        self.theta_cate_vector_per_t = None
        return self.theta_ate_vector_per_t, self.theta_cate_vector_per_t

    def _queries(self, doses):
        if not hasattr(self, "weights_model_"):
            raise RuntimeError(
                "Fit the revised model before requesting adjusted estimates."
            )
        doses = np.asarray(doses, dtype=float).reshape(-1)
        if not doses.size or not np.isfinite(doses).all():
            raise ValueError("Supply finite treatment queries.")
        if self.treatment_type == "binary" and not np.isin(doses, [0, 1]).all():
            raise ValueError("Binary queries must be 0 or 1.")
        return doses

    def _reference(self, values):
        if values is None:
            return None
        reference = np.asarray(values, dtype=float)
        if (
            not reference.size
            or not reference.ndim
            or not np.isfinite(reference).all()
            or reference.reshape(len(reference), -1).shape[1]
            != self.weights_model_.covariates_.shape[1]
        ):
            raise ValueError(
                "Reference covariates must match the fitted feature dimension."
            )
        return reference

    def partial_mean(self, doses, reference_covariates=None):
        """One adjusted outcome row per dose, using a common covariate distribution."""
        queries = self._queries(doses)
        return self._model.partial_mean(queries, self._reference(reference_covariates))

    def predict(self, X_new=None, V_new=None, D_new=None):
        """Use all X_new rows as the reference population at every D_new."""
        if V_new is not None:
            raise ValueError("Include all reference covariates in X_new.")
        return self.partial_mean(D_new, X_new)

    def contrast(self, treated=1, control=0, reference_covariates=None):
        """Difference in common-time partial means, treated minus control."""
        mu0, mu1 = self.partial_mean([control, treated], reference_covariates)
        return mu1 - mu0

    def weights(self, doses, reference_covariates=None, *, normalize=True):
        """Input weights for scalar losses, one row per dose. Signs are preserved."""
        queries = self._queries(doses)
        return self.weights_model_.weights_many(
            queries, self._reference(reference_covariates), normalize=normalize
        )

    def causal_risk(self, doses, losses, reference_covariates=None):
        """Estimated risk for an n by m matrix of observed losses at m candidates."""
        weights = self.weights(doses, reference_covariates)
        losses = np.asarray(losses, dtype=float)
        if (
            losses.ndim != 2
            or len(losses) != self.n_samples
            or not losses.size
            or not np.isfinite(losses).all()
        ):
            raise ValueError("Supply a finite loss matrix with observations in rows.")
        return weights @ losses

    def quotient_center(self, dose, reference_covariates=None, **solver_options):
        """Fit a finite-warp center without a Sobolev constraint and return diagnostics."""
        query = self._queries(dose)
        if query.size != 1 or self.n_timepoints < 2:
            raise ValueError(
                "Use one dose and trajectories with at least two grid points."
            )
        # The finite-warp basis acts on the unit interval.
        grid = self._model.output_grid_
        time = (grid - grid[0]) / (grid[-1] - grid[0])
        q = np.stack([srsf_from_curve(row, time) for row in self.Y_train])
        return intrinsic_quotient_mean_at_dose(
            self.weights_model_,
            query[0],
            q,
            time,
            reference_covariates=self._reference(reference_covariates),
            solver_options=solver_options,
        )
