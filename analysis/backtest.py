import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import logging
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from env.hedge_env import HedgeEnv
from utils.black_scholes import bs_delta

# ── Logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parents[1]
MODELS_DIR  = BASE_DIR / "models" / "checkpoints"
RESULTS_DIR = BASE_DIR / "analysis" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Run one episode ────────────────────────────────────────────
def run_episode(env, policy_fn, seed=None) -> dict:
    obs, _ = env.reset(seed=seed)
    done   = False

    pnl_history   = []
    hedge_history = []
    delta_history = []
    txn_history   = []
    stock_history = []

    while not done:
        action = policy_fn(obs, env)
        obs, reward, term, trunc, info = env.step(
            np.array([action], dtype=np.float32)
        )
        done = term or trunc

        pnl_history.append(info["step_pnl"])
        hedge_history.append(info["hedge_ratio"])
        delta_history.append(info["bs_delta"])
        txn_history.append(info["txn_cost"])
        stock_history.append(info["S"])

    return {
        "pnl":         np.array(pnl_history),
        "hedge":       np.array(hedge_history),
        "delta":       np.array(delta_history),
        "txn":         np.array(txn_history),
        "stock":       np.array(stock_history),
        "total_pnl":   sum(pnl_history),
        "pnl_std":     np.std(pnl_history),
        "total_txn":   sum(txn_history),
        "hedge_error": np.mean(np.abs(
            np.array(hedge_history) - np.array(delta_history)
        ))
    }


# ── Policy functions ───────────────────────────────────────────
def delta_hedge_policy(obs, env):
    S     = env.stock_path[env.step_idx]
    T_rem = (env.T_days - env.step_idx) * env.dt
    return float(np.clip(
        bs_delta(S, env.K, T_rem, env.r,
                 env.vol_path[env.step_idx]) - env.hedge_ratio,
        -0.2, 0.2
    ))


def no_hedge_policy(obs, env):
    return 0.0


def full_hedge_policy(obs, env):
    adjustment = 1.0 - env.hedge_ratio
    return float(np.clip(adjustment, -0.2, 0.2))


def sac_policy(model):
    def _policy(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return float(action[0])
    return _policy


# ── Run full comparison ────────────────────────────────────────
def run_comparison(n_episodes=200, use_heston=False) -> tuple:
    logger.info(
        f"Running comparison: {n_episodes} episodes, "
        f"heston={use_heston}"
    )

    env = HedgeEnv(
        S0=100.0, K=100.0, T=63,
        r=0.05, sigma=0.2, mu=0.05,
        cost_bps=10, risk_aversion=0.1,
        use_heston=use_heston,
        use_real_vol=True
    )

    # ── Load SAC ───────────────────────────────────────────────
    sac_model = None
    sac_path  = MODELS_DIR / "sac_hedge_final.zip"

    if sac_path.exists():
        logger.info("Loading SAC model...")
        sac_model = SAC.load(str(sac_path), device="cpu")
    else:
        logger.warning("SAC model not found, skipping")

    # ── Define strategies ──────────────────────────────────────
    strategies = {
        "No Hedge":    no_hedge_policy,
        "Full Hedge":  full_hedge_policy,
        "Delta Hedge": delta_hedge_policy,
    }
    if sac_model:
        strategies["SAC Agent"] = sac_policy(sac_model)

    # ── Run episodes ───────────────────────────────────────────
    all_results = {name: [] for name in strategies}

    for episode in range(n_episodes):
        seed = episode * 42
        for name, policy_fn in strategies.items():
            result = run_episode(env, policy_fn, seed=seed)
            all_results[name].append(result)
        if episode % 50 == 0:
            logger.info(f"Episode {episode}/{n_episodes}")

    # ── Aggregate metrics ──────────────────────────────────────
    rows = []
    for name, episodes in all_results.items():
        pnl_stds   = [e["pnl_std"]     for e in episodes]
        total_pnls = [e["total_pnl"]   for e in episodes]
        total_txns = [e["total_txn"]   for e in episodes]
        hedge_errs = [e["hedge_error"] for e in episodes]

        rows.append({
            "strategy":         name,
            "mean_pnl_std":     np.mean(pnl_stds),
            "median_pnl_std":   np.median(pnl_stds),
            "mean_total_pnl":   np.mean(total_pnls),
            "std_total_pnl":    np.std(total_pnls),
            "mean_txn_cost":    np.mean(total_txns),
            "mean_hedge_error": np.mean(hedge_errs),
            "pct_positive_pnl": np.mean(
                [p > 0 for p in total_pnls]
            ) * 100,
            "sharpe": (
                np.mean(total_pnls) / np.std(total_pnls)
                if np.std(total_pnls) > 0 else 0
            ),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "strategy_comparison.csv", index=False)
    logger.info("Saved comparison results")
    return df, all_results


# ── Volatility regime analysis ─────────────────────────────────
def run_vol_regime_analysis(n_episodes=100) -> pd.DataFrame:
    regimes = {
        "Low Vol (10%)":    0.10,
        "Normal Vol (20%)": 0.20,
        "High Vol (40%)":   0.40,
    }

    sac_path  = MODELS_DIR / "sac_hedge_final.zip"
    sac_model = SAC.load(str(sac_path), device="cpu") \
                if sac_path.exists() else None

    rows = []
    for regime_name, sigma in regimes.items():
        env = HedgeEnv(
            S0=100.0, K=100.0, T=63,
            r=0.05, sigma=sigma, mu=0.05,
            cost_bps=10, risk_aversion=0.1,
            use_real_vol=False   # use fixed sigma for regime test
        )

        strategies = {"Delta Hedge": delta_hedge_policy}
        if sac_model:
            strategies["SAC Agent"] = sac_policy(sac_model)

        for strat_name, policy_fn in strategies.items():
            pnl_stds = []
            for ep in range(n_episodes):
                result = run_episode(env, policy_fn, seed=ep)
                pnl_stds.append(result["pnl_std"])

            rows.append({
                "regime":       regime_name,
                "strategy":     strat_name,
                "mean_pnl_std": np.mean(pnl_stds),
                "sigma":        sigma
            })
            logger.info(
                f"{regime_name} | {strat_name} | "
                f"PnL std: {np.mean(pnl_stds):.4f}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "vol_regime_analysis.csv", index=False)
    return df


# ── Entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n── Strategy Comparison (200 episodes) ──────────────")
    df, all_results = run_comparison(n_episodes=200)
    print(df[[
        "strategy", "mean_pnl_std", "mean_total_pnl",
        "mean_txn_cost", "sharpe", "pct_positive_pnl"
    ]].to_string(index=False))

    print("\n── Volatility Regime Analysis ───────────────────────")
    vol_df = run_vol_regime_analysis(n_episodes=100)
    print(vol_df.to_string(index=False))