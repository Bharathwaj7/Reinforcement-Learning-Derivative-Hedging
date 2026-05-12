import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from env.hedge_env import HedgeEnv
from utils.black_scholes import bs_delta
from stable_baselines3 import SAC

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parents[1]
MODELS_DIR  = BASE_DIR / "models" / "checkpoints"
RESULTS_DIR = BASE_DIR / "analysis" / "results"
PLOTS_DIR   = BASE_DIR / "analysis" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f0f0f",
    "axes.facecolor":    "#1a1a1a",
    "axes.edgecolor":    "#333333",
    "axes.labelcolor":   "#e0e0e0",
    "axes.titlecolor":   "#ffffff",
    "xtick.color":       "#aaaaaa",
    "ytick.color":       "#aaaaaa",
    "text.color":        "#e0e0e0",
    "grid.color":        "#2a2a2a",
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
    "font.family":       "monospace",
    "figure.dpi":        150
})

COLORS = {
    "delta":    "#00e676",
    "sac":      "#e040fb",
    "no_hedge": "#ff1744",
    "stock":    "#ffc400",
}


# ── Load SAC model ─────────────────────────────────────────────
def load_models():
    models = {}
    sac_path = MODELS_DIR / "sac_hedge_final.zip"
    if sac_path.exists():
        models["SAC"] = SAC.load(str(sac_path), device="cpu")
        print(f"Loaded SAC model")
    else:
        print("SAC model not found")
    return models


# ── Run episode for visualization ──────────────────────────────
def run_visual_episode(env, models, seed=42):
    results = {}

    policies = {
        "Delta Hedge": lambda obs, e: float(np.clip(
            bs_delta(e.stock_path[e.step_idx], e.K,
                     (e.T_days - e.step_idx) * e.dt,
                     e.r, e.vol_path[e.step_idx]) - e.hedge_ratio,
            -0.2, 0.2
        )),
        "No Hedge": lambda obs, e: 0.0,
    }

    for name, model in models.items():
        def make_policy(m):
            def _p(obs, e):
                action, _ = m.predict(obs, deterministic=True)
                return float(action[0])
            return _p
        policies[name] = make_policy(model)

    for name, policy_fn in policies.items():
        obs, _  = env.reset(seed=seed)
        done    = False
        pnl     = []
        hedge   = []
        delta   = []
        stock   = []
        cum_pnl = []
        running = 0

        while not done:
            action = policy_fn(obs, env)
            obs, _, term, trunc, info = env.step(
                np.array([action], dtype=np.float32)
            )
            done = term or trunc
            pnl.append(info["step_pnl"])
            hedge.append(info["hedge_ratio"])
            delta.append(info["bs_delta"])
            stock.append(info["S"])
            running += info["step_pnl"]
            cum_pnl.append(running)

        results[name] = {
            "pnl":     np.array(pnl),
            "hedge":   np.array(hedge),
            "delta":   np.array(delta),
            "stock":   np.array(stock),
            "cum_pnl": np.array(cum_pnl),
        }

    return results


# ── 1. Hedge ratio vs delta ────────────────────────────────────
def plot_hedge_vs_delta(results):
    n         = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n), sharex=True)
    if n == 1:
        axes = [axes]

    fig.suptitle("Hedge Ratio vs BS Delta Over Episode",
                 fontsize=14, fontweight="bold")

    color_map = {
        "Delta Hedge": COLORS["delta"],
        "No Hedge":    COLORS["no_hedge"],
        "SAC":         COLORS["sac"],
    }
    steps = np.arange(63)

    for ax, (name, data) in zip(axes, results.items()):
        color = color_map.get(name, COLORS["sac"])
        ax.plot(steps, data["delta"], color=COLORS["delta"],
                linewidth=2, label="BS Delta (target)",
                linestyle="--")
        ax.plot(steps, data["hedge"], color=color,
                linewidth=1.8, label=f"{name} hedge ratio",
                alpha=0.9)
        ax.fill_between(steps, data["delta"], data["hedge"],
                        alpha=0.15, color=color,
                        label="Tracking error")
        ax.set_ylabel("Hedge Ratio")
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.grid(True)

    axes[-1].set_xlabel("Trading Day")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "hedge_vs_delta.png", bbox_inches="tight")
    plt.close()
    print("Saved: hedge_vs_delta.png")


# ── 2. Cumulative P&L comparison ───────────────────────────────
def plot_cumulative_pnl(results):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10),
                             gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle("Cumulative P&L Comparison",
                 fontsize=14, fontweight="bold")

    color_map = {
        "Delta Hedge": COLORS["delta"],
        "No Hedge":    COLORS["no_hedge"],
        "SAC":         COLORS["sac"],
    }
    steps = np.arange(63)

    ax = axes[0]
    for name, data in results.items():
        color = color_map.get(name, COLORS["sac"])
        ax.plot(steps, data["cum_pnl"], color=color,
                linewidth=2, label=name)
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Cumulative P&L")
    ax.legend()
    ax.grid(True)

    ax2      = axes[1]
    names    = list(results.keys())
    pnl_stds = [np.std(data["pnl"]) for data in results.values()]
    colors   = [color_map.get(n, COLORS["sac"]) for n in names]

    bars = ax2.bar(names, pnl_stds, color=colors,
                   alpha=0.85, edgecolor="#333333")
    ax2.set_ylabel("P&L Std (lower = better hedge)")
    ax2.set_title("P&L Volatility per Strategy")
    ax2.grid(True, axis="y")

    for bar, val in zip(bars, pnl_stds):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.001,
                 f"{val:.4f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cumulative_pnl.png", bbox_inches="tight")
    plt.close()
    print("Saved: cumulative_pnl.png")


# ── 3. Strategy comparison bar chart ──────────────────────────
def plot_strategy_comparison():
    path = RESULTS_DIR / "strategy_comparison.csv"
    if not path.exists():
        print("Skipping — run backtest first")
        return

    df = pd.read_csv(path)

    color_map = {
        "No Hedge":    COLORS["no_hedge"],
        "Full Hedge":  "#ff6d00",
        "Delta Hedge": COLORS["delta"],
        "SAC Agent":   COLORS["sac"],
    }
    bar_colors = [color_map.get(s, COLORS["sac"])
                  for s in df["strategy"]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Strategy Comparison — 200 Episodes",
                 fontsize=14, fontweight="bold")

    metrics = [
        ("mean_pnl_std",    "Mean P&L Std\n(lower = better hedge)"),
        ("mean_txn_cost",   "Mean Transaction Cost"),
        ("mean_hedge_error","Mean Hedge Error vs Delta"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        bars = ax.bar(df["strategy"], df[col],
                      color=bar_colors, alpha=0.85,
                      edgecolor="#333333")
        ax.set_title(title)
        ax.set_ylabel(col.replace("_", " ").title())
        ax.grid(True, axis="y")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

        for bar, val in zip(bars, df[col]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.001,
                    f"{val:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "strategy_comparison.png",
                bbox_inches="tight")
    plt.close()
    print("Saved: strategy_comparison.png")


# ── 4. Vol regime analysis ─────────────────────────────────────
def plot_vol_regime():
    path = RESULTS_DIR / "vol_regime_analysis.csv"
    if not path.exists():
        print("Skipping vol regime — run backtest first")
        return

    df         = pd.read_csv(path)
    strategies = df["strategy"].unique()
    regimes    = df["regime"].unique()
    x          = np.arange(len(regimes))
    width      = 0.8 / len(strategies)

    color_map = {
        "Delta Hedge": COLORS["delta"],
        "SAC Agent":   COLORS["sac"],
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("P&L Std by Volatility Regime",
                 fontsize=14, fontweight="bold")

    for i, strat in enumerate(strategies):
        subset = df[df["strategy"] == strat]
        offset = (i - len(strategies)/2 + 0.5) * width
        color  = color_map.get(strat, COLORS["sac"])
        ax.bar(x + offset, subset["mean_pnl_std"],
               width, label=strat, color=color,
               alpha=0.85, edgecolor="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Mean P&L Std (lower = better)")
    ax.set_xlabel("Volatility Regime")
    ax.legend()
    ax.grid(True, axis="y")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "vol_regime.png", bbox_inches="tight")
    plt.close()
    print("Saved: vol_regime.png")


# ── 5. Training convergence ────────────────────────────────────
def plot_training_convergence():
    import re

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("SAC Training Convergence",
                 fontsize=14, fontweight="bold")

    log_path = BASE_DIR / "sac_calibrated_log.txt"
    if not log_path.exists():
        log_path = BASE_DIR / "sac_training_log.txt"

    if not log_path.exists():
        print("Skipping convergence — log not found")
        return

    steps    = []
    pnl_stds = []

    with open(log_path) as f:
        for line in f:
            m = re.search(
                r"Step\s+(\d+).*PnL std:\s+([\d.]+)", line
            )
            if m:
                steps.append(int(m.group(1)))
                pnl_stds.append(float(m.group(2)))

    if not steps:
        print("No training data found in log")
        return

    ax.plot(steps, pnl_stds, color=COLORS["sac"],
            linewidth=2, label="SAC PnL std")
    ax.axhline(0.082, color=COLORS["delta"], linewidth=1.5,
               linestyle="--",
               label="Delta hedge baseline (0.082)")
    ax.set_xlabel("Training Steps")
    ax.set_ylabel("P&L Std")
    ax.set_title("SAC Training Curve — Real Vol Calibration")
    ax.legend()
    ax.grid(True)

    best_idx = np.argmin(pnl_stds)
    ax.annotate(
        f"Best: {pnl_stds[best_idx]:.4f}",
        xy=(steps[best_idx], pnl_stds[best_idx]),
        xytext=(steps[best_idx], pnl_stds[best_idx] + 0.02),
        arrowprops=dict(arrowstyle="->", color="#ffffff"),
        color="#ffffff", fontsize=9
    )

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "training_convergence.png",
                bbox_inches="tight")
    plt.close()
    print("Saved: training_convergence.png")


# ── 6. Real validation results ─────────────────────────────────
def plot_real_validation():
    path = RESULTS_DIR / "real_validation.csv"
    if not path.exists():
        print("Skipping real validation — run real_validation.py first")
        return

    df = pd.read_csv(path)

    color_map = {
        "No Hedge":    COLORS["no_hedge"],
        "Delta Hedge": COLORS["delta"],
        "SAC Agent":   COLORS["sac"],
    }
    bar_colors = [color_map.get(s, COLORS["sac"])
                  for s in df["strategy"]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Out-of-Sample Validation — Real SPY Data (2023-2026)",
                 fontsize=14, fontweight="bold")

    metrics = [
        ("mean_pnl_std",  "Mean P&L Std\n(lower = better)"),
        ("mean_total_pnl","Mean Total P&L"),
        ("sharpe",        "Sharpe Ratio"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        bars = ax.bar(df["strategy"], df[col],
                      color=bar_colors, alpha=0.85,
                      edgecolor="#333333")
        ax.set_title(title)
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.grid(True, axis="y")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

        for bar, val in zip(bars, df[col]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.001,
                    f"{val:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "real_validation.png",
                bbox_inches="tight")
    plt.close()
    print("Saved: real_validation.png")


# ── Run all ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading models...")
    models = load_models()

    env = HedgeEnv(
        S0=100.0, K=100.0, T=63,
        r=0.05, sigma=0.2, mu=0.05,
        cost_bps=10, risk_aversion=0.1,
        use_real_vol=True
    )

    print("Running visual episode...")
    results = run_visual_episode(env, models, seed=42)

    print("Generating plots...")
    plot_hedge_vs_delta(results)
    plot_cumulative_pnl(results)
    plot_strategy_comparison()
    plot_vol_regime()
    plot_training_convergence()
    plot_real_validation()

    print(f"\nAll plots saved to analysis/plots/")