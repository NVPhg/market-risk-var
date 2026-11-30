"""Figures for the banking-book and regulatory modules."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plots import BLUE, GREEN, INK, MUTED, ORANGE, RED, YELLOW  # shared style

from marketrisk.curve import SCENARIOS


def irrbb_chart(path: Path, irr: dict, hedge: dict) -> None:
    t1 = irr["tier1"]
    before = np.array([irr["delta_eve"][s] for s in SCENARIOS]) / t1 * 100
    after = np.array([hedge["delta_eve_after"][s] for s in SCENARIOS]) / t1 * 100
    nii_b = np.array([irr["delta_nii"][s] for s in SCENARIOS])
    nii_a = np.array([hedge["delta_nii_after"][s] for s in SCENARIOS])
    x = np.arange(len(SCENARIOS))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.bar(x - 0.2, before, 0.4, color=BLUE, label="Before hedge")
    ax.bar(x + 0.2, after, 0.4, color=ORANGE, label=f"After USD {hedge['notional']:.0f}m 10y payer swap")
    ax.axhline(-15, color=RED, lw=1.2, ls="--")
    ax.text(len(SCENARIOS) - 0.5, -15, "Outlier threshold −15% of Tier 1", color=RED, ha="right",
            va="top", fontsize=8.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, [s.replace(" ", "\n", 1) for s in SCENARIOS], fontsize=8.5)
    ax.set_ylabel("% of Tier 1 capital")
    ax.set_title("ΔEVE under the six Basel rate shocks")
    ax.legend(fontsize=8.5, loc="upper left")
    ax = axes[1]
    ax.bar(x - 0.2, nii_b, 0.4, color=BLUE, label="Before hedge")
    ax.bar(x + 0.2, nii_a, 0.4, color=ORANGE, label="After hedge")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, [s.replace(" ", "\n", 1) for s in SCENARIOS], fontsize=8.5)
    ax.set_ylabel("USD million")
    ax.set_title("ΔNII over 12 months (constant balance sheet)")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def gap_chart(path: Path, gap) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(gap))
    ax.bar(x, gap["gap"], color=[GREEN if v >= 0 else RED for v in gap["gap"]], label="Repricing gap")
    ax.plot(x, gap["cumulative_gap"], color=INK, marker="o", lw=1.4, label="Cumulative gap")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, gap.index)
    ax.set_ylabel("USD million")
    ax.set_title("Repricing gap: assets minus liabilities repricing in each bucket")
    ax.legend(fontsize=9, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def liquidity_chart(path: Path, lcr: dict, nsfr: dict, paths: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    vals = [lcr["lcr"] * 100, nsfr["nsfr"] * 100]
    ax.bar(["LCR", "NSFR"], vals, color=[BLUE, "#60a5fa"], width=0.55)
    ax.axhline(100, color=RED, lw=1.2, ls="--")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=10, color=INK)
    ax.text(0.5, 102, "Minimum 100%", color=RED, ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("Basel III liquidity ratios")
    ax = axes[1]
    colors = [GREEN, YELLOW, ORANGE, RED]
    for (name, p), c in zip(paths.items(), colors):
        ax.plot(p.index, p["buffer"], color=c, lw=1.6, label=name)
    ax.axhline(0, color=INK, lw=0.9)
    ax.axvline(30, color=MUTED, lw=0.9, ls=":")
    ax.text(30.5, ax.get_ylim()[1] * 0.92, "30-day risk appetite", color=MUTED, fontsize=8.5)
    ax.set_xlabel("Days into the stress")
    ax.set_ylabel("Liquidity buffer, USD million")
    ax.set_title("Survival horizon: HQLA + inflows − outflows")
    ax.legend(fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.62))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def frtb_chart(path: Path, fr: dict) -> None:
    labels = ["1-day ES × √10", "10-day ES\n(overlapping)", "LH-adjusted ES\n(current)",
              "LH-adjusted ES\n(stressed period)"]
    vals = np.array([fr["es_1d_sqrt10"], fr["es_10d_overlapping"], fr["es_lh_current"],
                     fr["es_lh_stressed"]]) / 1e6
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(labels, vals, color=["#9ca3af", "#60a5fa", BLUE, RED], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + vals.max() * 0.02, f"{v:.2f}m", ha="center", fontsize=9.5, color=INK)
    ax.set_ylabel("USD million")
    ax.set_ylim(0, vals.max() * 1.18)
    ax.set_title("FRTB Expected Shortfall 97.5% for the trading book")
    fig.savefig(path)
    plt.close(fig)


def make_all(fig_dir: Path, irr, hedge, gap, lcr, nsfr, paths, fr, curve) -> None:
    fig_dir.mkdir(exist_ok=True)
    irrbb_chart(fig_dir / "irrbb_eve_nii.png", irr, hedge)
    gap_chart(fig_dir / "repricing_gap.png", gap)
    liquidity_chart(fig_dir / "liquidity.png", lcr, nsfr, paths)
    frtb_chart(fig_dir / "frtb_es.png", fr)
