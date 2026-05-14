"""Evaluation metrics for verification-routing policies."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.model import ROUTE_PARAMS


def _route_param_array(routes: np.ndarray, key: str) -> np.ndarray:
    return np.array([ROUTE_PARAMS[route][key] for route in routes])


def evaluate_routes(y_true: pd.Series, routes: np.ndarray, method_name: str) -> Dict[str, float | str]:
    """Evaluate routing decisions with simplified research metrics.

    Parameters
    ----------
    y_true:
        Binary abuse labels for held-out events.
    routes:
        Chosen route for each event.
    method_name:
        Name used in the metrics table.
    """
    y = y_true.to_numpy()
    friction = _route_param_array(routes, "friction_cost")
    abuse_reduction = _route_param_array(routes, "abuse_reduction")

    conversion_proxy = float(np.mean(1.0 - friction))
    challenge_rate = float(np.mean(routes != "silent"))
    severe_friction_rate = float(np.mean(routes == "document"))

    abusive_mask = y == 1
    if abusive_mask.any():
        abuse_recall = float(np.mean(abuse_reduction[abusive_mask]))
    else:
        abuse_recall = 0.0

    residual_abuse = y * (1.0 - abuse_reduction)
    expected_utility = float(np.mean((1.0 - friction) - 1.40 * residual_abuse))

    return {
        "method": method_name,
        "expected_utility": expected_utility,
        "conversion_proxy": conversion_proxy,
        "abuse_recall": abuse_recall,
        "challenge_rate": challenge_rate,
        "severe_friction_rate": severe_friction_rate,
    }


def evaluate_by_segment(X: pd.DataFrame, y_true: pd.Series, routes: np.ndarray, method_name: str) -> pd.DataFrame:
    """Evaluate expected utility by synthetic user segment."""
    rows = []
    for segment, idx in X.groupby("segment").groups.items():
        segment_metrics = evaluate_routes(y_true.iloc[list(idx)], routes[list(idx)], method_name)
        segment_metrics["segment"] = segment
        rows.append(segment_metrics)
    return pd.DataFrame(rows)
