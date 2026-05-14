"""Run the reproducible adaptive verification routing experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import threshold_router
from src.data_generator import generate_registration_data
from src.evaluation import evaluate_by_segment, evaluate_routes
from src.model import CostSensitiveRouter
from src.preprocessing import split_data
from src.visualization import plot_routing_distribution, plot_utility_by_segment


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_registration_data(n_samples=8000, seed=42)
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.30, seed=42)

    baseline_routes = threshold_router(X_test)

    router = CostSensitiveRouter(abuse_cost=1.40, conversion_value=1.00, random_state=42)
    router.fit(X_train, y_train)
    improved_routes = router.predict_routes(X_test)

    metrics = pd.DataFrame(
        [
            evaluate_routes(y_test, baseline_routes, "baseline_threshold"),
            evaluate_routes(y_test, improved_routes, "cost_sensitive_router"),
        ]
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    route_df = pd.DataFrame(
        {
            "method": ["baseline_threshold"] * len(baseline_routes)
            + ["cost_sensitive_router"] * len(improved_routes),
            "route": list(baseline_routes) + list(improved_routes),
        }
    )
    plot_routing_distribution(route_df, output_dir / "routing_distribution.png")

    segment_metrics = pd.concat(
        [
            evaluate_by_segment(X_test.reset_index(drop=True), y_test.reset_index(drop=True), baseline_routes, "baseline_threshold"),
            evaluate_by_segment(X_test.reset_index(drop=True), y_test.reset_index(drop=True), improved_routes, "cost_sensitive_router"),
        ],
        ignore_index=True,
    )
    segment_metrics.to_csv(output_dir / "segment_metrics.csv", index=False)
    plot_utility_by_segment(segment_metrics, output_dir / "utility_by_segment.png")

    summary_lines = ["Method comparison"]
    for row in metrics.to_dict(orient="records"):
        summary_lines.append(
            f"{row['method']}: expected_utility={row['expected_utility']:.3f}, "
            f"conversion_proxy={row['conversion_proxy']:.3f}, "
            f"abuse_recall={row['abuse_recall']:.3f}, "
            f"challenge_rate={row['challenge_rate']:.3f}"
        )
    summary_text = "\n".join(summary_lines)
    (output_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)
    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
