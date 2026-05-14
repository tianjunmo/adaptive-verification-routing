"""Improved cost-sensitive verification router."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor

ROUTES = np.array(["silent", "sms", "document"])

# Route parameters represent simplified research assumptions.
# friction_cost: expected conversion loss from additional confirmation.
# abuse_reduction: probability that the route blocks or catches abusive signup.
ROUTE_PARAMS: Dict[str, Dict[str, float]] = {
    "silent": {"friction_cost": 0.00, "abuse_reduction": 0.05},
    "sms": {"friction_cost": 0.07, "abuse_reduction": 0.55},
    "document": {"friction_cost": 0.18, "abuse_reduction": 0.86},
}


@dataclass
class CostSensitiveRouter:
    """Train an abuse-risk model and choose the route with best utility."""

    abuse_cost: float = 1.40
    conversion_value: float = 1.00
    random_state: int = 42

    def __post_init__(self) -> None:
        self.pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=7,
                        min_samples_leaf=18,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CostSensitiveRouter":
        """Fit the underlying abuse-risk estimator."""
        self.pipeline.fit(X, y)
        return self

    def predict_abuse_probability(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted probability of abusive registration."""
        return self.pipeline.predict_proba(X)[:, 1]

    def route_utilities(self, abuse_probability: np.ndarray) -> np.ndarray:
        """Compute expected utility for each route.

        Utility rewards successful legitimate conversion and penalizes residual
        abuse after the route's estimated abuse-reduction effect.
        """
        utilities = []
        for route in ROUTES:
            params = ROUTE_PARAMS[route]
            conversion_component = self.conversion_value * (1.0 - params["friction_cost"])
            residual_abuse_penalty = self.abuse_cost * abuse_probability * (1.0 - params["abuse_reduction"])
            utilities.append(conversion_component - residual_abuse_penalty)
        return np.vstack(utilities).T

    def predict_routes(self, X: pd.DataFrame) -> np.ndarray:
        """Predict best route for each registration event."""
        probs = self.predict_abuse_probability(X)
        utilities = self.route_utilities(probs)
        return ROUTES[np.argmax(utilities, axis=1)]
