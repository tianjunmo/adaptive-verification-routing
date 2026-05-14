"""Plotting helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_routing_distribution(route_df: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart of routing distribution by method."""
    counts = (
        route_df.groupby(["method", "route"])
        .size()
        .reset_index(name="count")
        .pivot(index="route", columns="method", values="count")
        .fillna(0)
    )
    ax = counts.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Routing distribution by method")
    ax.set_xlabel("Route")
    ax.set_ylabel("Number of test events")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_utility_by_segment(segment_metrics: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart of expected utility by segment and method."""
    pivot = segment_metrics.pivot(index="segment", columns="method", values="expected_utility")
    ax = pivot.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Expected utility by synthetic segment")
    ax.set_xlabel("Segment")
    ax.set_ylabel("Expected utility")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
