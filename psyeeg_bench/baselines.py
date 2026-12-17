"""Clock+dose baselines, two-stage residual model, and joint penalized model."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .splits import participant_balanced_weights


def build_clock_design(time, visit_order, dose, spline: SplineTransformer | None = None, fit: bool = False):
    """Unpenalized clock+dose design: cubic B-spline(time) + visit + dose + spline×dose."""
    time = np.asarray(time, dtype=float).ravel()
    visit_order = np.asarray(visit_order, dtype=float).ravel()
    dose = np.asarray(dose, dtype=float).ravel()
    n = len(time)
    if not (len(visit_order) == len(dose) == n):
        raise ValueError("time, visit_order and dose must have equal length")
    if fit:
        spline = SplineTransformer(n_knots=6, degree=3, include_bias=False, extrapolation="constant")
        B = spline.fit_transform(time[:, None])
    else:
        if spline is None:
            raise ValueError("spline must be provided when fit=False")
        B = spline.transform(time[:, None])
    Z = np.hstack([B, visit_order[:, None], dose[:, None], B * dose[:, None]])
    return Z, spline


class UnpenalizedClockBaseline:
    """Participant-balanced weighted least squares on unpenalized clock+dose design."""

    def __init__(self, n_knots: int = 6, degree: int = 3):
        self.n_knots = int(n_knots)
        self.degree = int(degree)

    def _design(self, time, visit_order, dose, fit=False):
        time = np.asarray(time, dtype=float).ravel()
        visit_order = np.asarray(visit_order, dtype=float).ravel()
        dose = np.asarray(dose, dtype=float).ravel()
        if fit:
            self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=self.degree,
                                             include_bias=False, extrapolation="constant")
            B = self.spline_.fit_transform(time[:, None])
        else:
            B = self.spline_.transform(time[:, None])
        return np.hstack([B, visit_order[:, None], dose[:, None], B * dose[:, None]])

    def fit(self, time, visit_order, dose, y, sample_weight=None):
        y = np.asarray(y, dtype=float).ravel()
        Z = self._design(time, visit_order, dose, fit=True)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float).ravel()
        if len(w) != len(y) or np.any(w < 0):
            raise ValueError("sample_weight must be nonnegative and match y")
        sw = np.sqrt(w)
        coef, _, _, _ = np.linalg.lstsq(Z * sw[:, None], y * sw, rcond=None)
        self.coef_ = coef
        self.n_features_in_ = Z.shape[1]
        return self

    def predict(self, time, visit_order, dose):
        Z = self._design(time, visit_order, dose, fit=False)
        return Z @ self.coef_


class TwoStageResidualRegressor:
    """Stage-1 unpenalized clock baseline, then Stage-2 Ridge on residuals with fixed alpha."""

    def __init__(self, alpha: float = 100.0, weighted: bool = True, n_knots: int = 6,
                 degree: int = 3, standardize: bool = True):
        self.alpha = float(alpha)
        self.weighted = bool(weighted)
        self.n_knots = int(n_knots)
        self.degree = int(degree)
        self.standardize = bool(standardize)

    def _transform(self, X_sensor, fit=False):
        X = np.asarray(X_sensor, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if self.standardize:
            if fit:
                self.scaler_ = StandardScaler().fit(X)
            return self.scaler_.transform(X)
        return X

    def fit(self, time, visit_order, dose, X_sensor, y, groups=None):
        y = np.asarray(y, dtype=float).ravel()
        X_sensor = np.asarray(X_sensor, dtype=float)
        if X_sensor.ndim == 1:
            X_sensor = X_sensor[:, None]
        w_clock = None
        if groups is not None and self.weighted:
            w_clock = participant_balanced_weights(groups)
        self.clock_ = UnpenalizedClockBaseline(n_knots=self.n_knots, degree=self.degree).fit(
            time, visit_order, dose, y, sample_weight=w_clock)
        resid = y - self.clock_.predict(time, visit_order, dose)
        Z = self._transform(X_sensor, fit=True)
        if groups is not None and self.weighted:
            w = participant_balanced_weights(groups)
            sw = w / w.sum()
            xm = sw @ Z
            ym = float(sw @ resid)
            Xc = Z - xm
            self.coef_ = np.linalg.solve(Xc.T @ (w[:, None] * Xc) + self.alpha * np.eye(Z.shape[1]),
                                         Xc.T @ (w * (resid - ym)))
            self.intercept_ = float(ym - xm @ self.coef_)
        else:
            xm = Z.mean(axis=0)
            ym = float(resid.mean())
            Xc = Z - xm
            self.coef_ = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(Z.shape[1]),
                                         Xc.T @ (resid - ym))
            self.intercept_ = float(ym - xm @ self.coef_)
        self.n_sensor_features_ = Z.shape[1]
        return self

    def predict(self, time, visit_order, dose, X_sensor):
        Z = self._transform(X_sensor, fit=False)
        return self.clock_.predict(time, visit_order, dose) + Z @ self.coef_ + self.intercept_


class JointUnpenalizedDesignRidge:
    """Joint fit: unpenalized clock+dose design columns + L2-penalized sensor columns.

    Solves weighted penalized least squares with penalty zero on design columns and
    ``alpha`` on standardized sensor columns. Fitted strictly within training folds.
    """

    def __init__(self, alpha: float = 100.0, weighted: bool = True, n_knots: int = 6,
                 degree: int = 3, standardize: bool = True):
        self.alpha = float(alpha)
        self.weighted = bool(weighted)
        self.n_knots = int(n_knots)
        self.degree = int(degree)
        self.standardize = bool(standardize)

    def _build(self, time, visit_order, dose, X_sensor, fit=False):
        Z_design, self.spline_ = build_clock_design(
            time, visit_order, dose,
            spline=None if fit else getattr(self, "spline_", None), fit=fit)
        if self.n_knots != 6 or self.degree != 3:
            # re-fit spline with requested settings for API completeness
            time_a = np.asarray(time, dtype=float).ravel()
            if fit:
                self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=self.degree,
                                                 include_bias=False, extrapolation="constant")
                B = self.spline_.fit_transform(time_a[:, None])
            else:
                B = self.spline_.transform(time_a[:, None])
            vo = np.asarray(visit_order, float).ravel(); d = np.asarray(dose, float).ravel()
            Z_design = np.hstack([B, vo[:, None], d[:, None], B * d[:, None]])
        X = np.asarray(X_sensor, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        if self.standardize:
            if fit:
                self.scaler_ = StandardScaler().fit(X)
            S = self.scaler_.transform(X)
        else:
            S = X
        return Z_design, S

    def fit(self, time, visit_order, dose, X_sensor, y, groups=None):
        y = np.asarray(y, dtype=float).ravel()
        Z_design, S = self._build(time, visit_order, dose, X_sensor, fit=True)
        self.design_n_features_ = Z_design.shape[1]
        self.sensor_n_features_ = S.shape[1]
        Z = np.hstack([Z_design, S])
        w = participant_balanced_weights(groups) if (groups is not None and self.weighted) else np.ones(len(y))
        G = Z.T @ (w[:, None] * Z)
        pen = np.zeros(Z.shape[1])
        pen[self.design_n_features_:] = self.alpha
        try:
            self.coef_ = np.linalg.solve(G + np.diag(pen), Z.T @ (w * y))
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.pinv(G + np.diag(pen)) @ (Z.T @ (w * y))
        return self

    def predict(self, time, visit_order, dose, X_sensor):
        Z_design, S = self._build(time, visit_order, dose, X_sensor, fit=False)
        return np.hstack([Z_design, S]) @ self.coef_
