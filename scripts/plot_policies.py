from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/triage"

df = pd.read_csv(
    OUT / "test_policy_comparison.csv"
)

names = [
    "Default",
    "F1-optimal",
    "Cost-optimal",
    "PathoGuard"
]

plt.figure(figsize=(9, 5))

bars = plt.bar(
    names,
    df["cost_per_patch"]
)

plt.bar_label(bars, fmt="%.3f")
plt.ylabel("Simulated cost per patch")
plt.title("Independent Test: Decision Policy Comparison")
plt.tight_layout()
plt.savefig(OUT / "test_cost_comparison.png", dpi=200)
plt.close()

plt.figure(figsize=(9, 5))

bars = plt.bar(
    names,
    df["missed_positive"]
)

plt.bar_label(bars)
plt.ylabel("Positive patches assigned routine review")
plt.title("Independent Test: Missed Positive Patches")
plt.tight_layout()
plt.savefig(OUT / "test_missed_positive.png", dpi=200)
plt.close()

plot_df = df[
    ["routine", "uncertain", "high_priority"]
].copy()

plot_df.index = names

ax = plot_df.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5),
    rot=0
)

ax.set_ylabel("Number of patches")
ax.set_title("Review Priority Distribution")
plt.tight_layout()
plt.savefig(OUT / "test_review_distribution.png", dpi=200)
plt.close()

print("Policy comparison plots generated.")
