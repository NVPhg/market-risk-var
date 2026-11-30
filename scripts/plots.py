"""Figures for the README."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.stats import norm  # noqa: E402

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
BLUE, ORANGE, RED, GREEN, YELLOW = "#2563eb", "#ea580c", "#dc2626", "#16a34a", "#ca8a04"
MUSD = FuncFormatter(lambda x, _: f"{x / 1e6:,.1f}")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 11.5, "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 140, "savefig.bbox": "tight",
})


def backtest_chart(path: Path, daily) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.bar(daily.index, daily["pnl"], width=1.0, color="#9ca3af", label="Next-day P&L (hypothetical)")
    ax.plot(daily.index, -daily["HS_var99"], color=BLUE, lw=1.3, label="−VaR 99%, historical simulation")
    ax.plot(daily.index, -daily["FHS_var99"], color=ORANGE, lw=1.3, label="−VaR 99%, filtered HS (EWMA)")
    exc = daily[daily["HS_exc"]]
    ax.scatter(exc.index, exc["pnl"], s=16, color=RED, zorder=3, label=f"HS exceptions ({len(exc)})")
    ax.yaxis.set_major_formatter(MUSD)
    ax.set_ylabel("USD million")
    ax.set_title("1-day 99% VaR backtest: static USD 100m book")
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def distribution_chart(path: Path, pnl, var99, es975) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(pnl, bins=60, color="#93c5fd", edgecolor="white", density=True, label="Historical scenarios (500 days)")
    x = np.linspace(pnl.min(), pnl.max(), 400)
    ax.plot(x, norm.pdf(x, pnl.mean(), pnl.std()), color=INK, lw=1.2, ls="--", label="Normal, same mean and s.d.")
    ax.axvline(-var99, color=BLUE, lw=1.6, label=f"VaR 99% = {var99 / 1e6:.2f}m")
    ax.axvline(-es975, color=RED, lw=1.6, label=f"ES 97.5% = {es975 / 1e6:.2f}m")
    ax.xaxis.set_major_formatter(MUSD)
    ax.set_xlabel("1-day P&L, USD million")
    ax.set_yticks([])
    ax.set_title("Today's book: 1-day P&L distribution (full revaluation)")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def traffic_chart(path: Path, daily) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axhspan(-0.5, 4.5, color=GREEN, alpha=0.08)
    ax.axhspan(4.5, 9.5, color=YELLOW, alpha=0.10)
    ax.axhspan(9.5, 40, color=RED, alpha=0.07)
    for tag, label, col in [("HS", "Historical simulation", BLUE), ("FHS", "Filtered HS", ORANGE),
                            ("EWMA", "Delta-normal EWMA", "#7c3aed"), ("DN", "Delta-normal 500d", MUTED)]:
        roll = daily[f"{tag}_exc"].astype(int).rolling(250).sum()
        ax.plot(roll.index, roll, lw=1.4, color=col, label=label)
    ax.set_ylim(-0.5, max(12, float(daily[[c for c in daily if c.endswith('_exc')]].astype(int)
                                    .rolling(250).sum().max().max()) + 1.5))
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for y, txt, col in [(3.6, "Green (0–4)", GREEN), (8.6, "Yellow (5–9)", YELLOW), (10.6, "Red (10+)", RED)]:
        ax.text(0.995, y, txt, color=col, fontsize=9, ha="right", transform=tr)
    ax.set_ylabel("Exceptions in last 250 days")
    ax.set_title("Basel traffic light: rolling 250-day count of 99% VaR exceptions")
    ax.legend(loc="upper left", ncol=4, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def stress_chart(path: Path, stress) -> None:
    df = stress.sort_values("pnl_total", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    cols = [RED if v < 0 else GREEN for v in df["pnl_total"]]
    ax.barh(df["scenario"], df["pnl_total"], color=cols)
    for y, v in enumerate(df["pnl_total"]):
        ax.text(v, y, f" {v / 1e6:+.2f}m ", va="center", ha="left" if v >= 0 else "right", fontsize=9, color=INK)
    ax.xaxis.set_major_formatter(MUSD)
    ax.set_xlabel("P&L, USD million")
    ax.grid(axis="y", visible=False)
    lo = df["pnl_total"].min()
    ax.set_xlim(lo * 1.35, max(df["pnl_total"].max() * 1.6, -lo * 0.25))
    ax.set_title("Stress tests on today's book (full revaluation)")
    fig.savefig(path)
    plt.close(fig)


def component_chart(path: Path, comp: dict, standalone: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    names = list(comp)
    axes[0].bar(names, [comp[n] for n in names], color=BLUE)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[0].yaxis.set_major_formatter(MUSD)
    axes[0].set_title("Component VaR 99% by risk factor (EWMA)")
    axes[0].set_ylabel("USD million")
    pos = list(standalone)
    axes[1].bar(pos, [standalone[p] for p in pos], color="#60a5fa")
    axes[1].yaxis.set_major_formatter(MUSD)
    axes[1].set_title("Standalone HS VaR 99% by position")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_all(fig_dir: Path, snap: dict, daily, bt_res: dict, stress) -> None:
    fig_dir.mkdir(exist_ok=True)
    hs = snap["models"][0]
    backtest_chart(fig_dir / "backtest.png", daily)
    distribution_chart(fig_dir / "pnl_distribution.png", snap["_pnl_hs"], hs["var_99"], hs["es_975"])
    traffic_chart(fig_dir / "traffic_light.png", daily)
    stress_chart(fig_dir / "stress_tests.png", stress)
    component_chart(fig_dir / "risk_contribution.png", snap["component_var_99"], snap["standalone_var_99"])
