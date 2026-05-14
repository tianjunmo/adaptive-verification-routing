"""Fixed-threshold baseline routing policy."""

from __future__ import annotations

import numpy as np
import pandas as pd

ROUTES = np.array(["silent", "sms", "document"])


def threshold_router(
    X: pd.DataFrame, sms_threshold: float = 0.18, document_threshold: float = 0.42
) -> np.ndarray:
    """Route registrations using a simple threshold over a risk score.

    Low score -> silent, medium score -> sms, high score -> document.
    """
    scores = X["risk_score"].to_numpy()
    routes = np.where(scores >= document_threshold, "document", np.where(scores >= sms_threshold, "sms", "silent"))
    return routes
