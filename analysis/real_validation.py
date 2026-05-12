import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yfinance as yf
import logging
from pathlib import Path
from stable_baselines3 import SAC
from utils.black_scholes import bs_delta, bs_call_price, bs_gamma, bs_vega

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
DATA_DIR    = BASE_DIR / "data"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Fetch real SPY data ────────────────────────────────────────
def fetch_spy_data(
    ticker: str = "SPY",
    start:  str = "2023-01-01",
    end:    str = "2026-01-01"
) -> pd.DataFrame:
    """
    Fetch real SPY daily price data.
    Out-of-sample test set — agent never saw this data.
    """
    logger.info(f"Fetching real {ticker} data {start} to {end}...")
    df = yf.download(ticker, start=start, end=end,
                     auto_adjust=True, progress=False)
    df = df[["Close"]].copy()
    df.columns = ["close"]
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df = df.dropna().reset_index()
    df.columns = ["date", "close", "log_return"]
    logger.info(f"Fetched {len(df)} trading days")
    return df


# ── Slice into episodes ────────────────────────────────────────
def slice_episodes(
    df: pd.DataFrame,
    episode_len: int = 63,
    stride: int = 5
) -> list[dict]:
    """
    Slice real price data into overlapping 63-day episodes.
    stride=5  → weekly start → ~140 episodes from 3 years
    stride=21 → monthly start → ~33 episodes from 3 years

    More episodes = more robust statistical estimates.
    """
    episodes = []
    prices   = df["close"].values
    dates    = df["date"].values

    for start in range(0, len(prices) - episode_len, stride):
        end         = start + episode_len + 1
        price_slice = prices[start:end]
        date_slice  = dates[start:end]

        returns     = np.diff(np.log(price_slice))
        episode_vol = np.std(returns) * np.sqrt(252)

        episodes.append({
            "prices":       price_slice,
            "dates":        date_slice,
            "start_date":   date_slice[0],
            "end_date":     date_slice[-1],
            "S0":           price_slice[0],
            "realized_vol": episode_vol,
            "n_steps":      episode_len
        })

    logger.info(f"Created {len(episodes)} episodes from real data "
                f"(stride={stride})")
    return episodes


# ── Run episode on real price path ────────────────────────────
def run_real_episode(
    price_path:   np.ndarray,
    realized_vol: float,
    policy_fn,
    K_offset: float = 0.0,
    r:        float = 0.05,
    cost_bps: int   = 10
) -> dict:
    """
    Run a hedging episode on a real price path.
    Uses realized vol as the volatility estimate.
    """
    S0        = price_path[0]
    K         = S0 * (1 + K_offset)
    T_days    = len(price_path) - 1
    dt        = 1 / 252
    cost_rate = cost_bps / 10000
    sigma     = max(realized_vol, 0.05)

    hedge_ratio = 0.0
    option_val  = bs_call_price(S0, K, T_days * dt, r, sigma)
    cash        = option_val

    pnl_history   = []
    hedge_history = []
    delta_history = []
    txn_history   = []

    for t in range(T_days):
        S_curr = price_path[t]
        T_curr = (T_days - t) * dt

        opt_val_curr = bs_call_price(S_curr, K, T_curr, r, sigma) \
                       if T_curr > 0 else max(S_curr - K, 0.0)

        T_rem  = T_curr
        delta  = bs_delta(S_curr, K, T_rem, r, sigma) \
                 if T_rem > 0 else (1.0 if S_curr > K else 0.0)
        gamma  = bs_gamma(S_curr, K, T_rem, r, sigma) if T_rem > 0 else 0.0
        vega   = bs_vega(S_curr,  K, T_rem, r, sigma) if T_rem > 0 else 0.0

        last_pnl = pnl_history[-1] if pnl_history else 0.0

        obs = np.array([
            S_curr / S0,
            hedge_ratio,
            delta,
            T_rem / (T_days * dt),
            np.log(S_curr / K),
            sigma / 0.2,
            gamma * S_curr,
            vega / (S0 * 0.01),
            last_pnl / S0 * 100,
        ], dtype=np.float32)

        action     = policy_fn(obs, hedge_ratio)
        new_hedge  = float(np.clip(hedge_ratio + action, 0.0, 1.0))

        hedge_change = abs(new_hedge - hedge_ratio)
        txn_cost     = hedge_change * S_curr * cost_rate

        cash        -= (new_hedge - hedge_ratio) * S_curr
        cash        -= txn_cost
        hedge_ratio  = new_hedge

        S_next = price_path[t + 1]
        T_next = (T_days - t - 1) * dt

        opt_val_next = bs_call_price(S_next, K, T_next, r, sigma) \
                       if T_next > 0 else max(S_next - K, 0.0)

        stock_pnl  =  hedge_ratio * (S_next - S_curr)
        option_pnl = -(opt_val_next - opt_val_curr)
        step_pnl   = stock_pnl + option_pnl - txn_cost

        pnl_history.append(step_pnl)
        hedge_history.append(hedge_ratio)
        delta_history.append(delta)
        txn_history.append(txn_cost)

    return {
        "pnl":         np.array(pnl_history),
        "hedge":       np.array(hedge_history),
        "delta":       np.array(delta_history),
        "txn":         np.array(txn_history),
        "total_pnl":   sum(pnl_history),
        "pnl_std":     np.std(pnl_history),
        "total_txn":   sum(txn_history),
        "hedge_error": np.mean(np.abs(
            np.array(hedge_history) - np.array(delta_history)
        ))
    }


# ── Policy wrappers ────────────────────────────────────────────
def make_sac_policy(model):
    def _policy(obs, hedge_ratio):
        action, _ = model.predict(obs, deterministic=True)
        return float(action[0])
    return _policy


def make_delta_policy():
    def _policy(obs, hedge_ratio):
        target     = float(obs[2])
        adjustment = target - hedge_ratio
        return float(np.clip(adjustment, -0.2, 0.2))
    return _policy


def make_no_hedge_policy():
    def _policy(obs, hedge_ratio):
        return 0.0
    return _policy


# ── Run all episodes ───────────────────────────────────────────
def run_all_episodes(
    policies: dict,
    episodes: list,
) -> dict:
    """Run all policies on all episodes. Returns raw results dict."""
    all_results = {name: [] for name in policies}

    for i, episode in enumerate(episodes):
        if i % 20 == 0:
            logger.info(f"Episode {i}/{len(episodes)} | "
                        f"Start: {episode['start_date']} | "
                        f"Vol: {episode['realized_vol']:.3f}")

        for name, policy_fn in policies.items():
            result = run_real_episode(
                price_path   = episode["prices"],
                realized_vol = episode["realized_vol"],
                policy_fn    = policy_fn
            )
            result["start_date"]   = str(episode["start_date"])
            result["realized_vol"] = episode["realized_vol"]
            all_results[name].append(result)

    return all_results


# ── Aggregate metrics ──────────────────────────────────────────
def aggregate_metrics(all_results: dict) -> pd.DataFrame:
    rows = []
    for name, episodes_results in all_results.items():
        pnl_stds   = [e["pnl_std"]     for e in episodes_results]
        total_pnls = [e["total_pnl"]   for e in episodes_results]
        total_txns = [e["total_txn"]   for e in episodes_results]
        hedge_errs = [e["hedge_error"] for e in episodes_results]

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
            "n_episodes": len(episodes_results)
        })

    return pd.DataFrame(rows)


# ── Bootstrap confidence intervals ────────────────────────────
def bootstrap_metrics(
    all_results:  dict,
    n_bootstrap:  int = 1000
) -> pd.DataFrame:
    """
    Bootstrap resample episodes to compute 95% confidence intervals
    on Sharpe ratio, PnL std, and total PnL for each strategy.

    This tests whether SAC outperformance is statistically robust
    or could be due to chance given the episode sample.
    """
    logger.info(f"Running bootstrap CI ({n_bootstrap} simulations)...")
    rows = []

    for name, episodes in all_results.items():
        n          = len(episodes)
        pnl_stds   = np.array([e["pnl_std"]   for e in episodes])
        total_pnls = np.array([e["total_pnl"]  for e in episodes])

        boot_pnl_std   = []
        boot_sharpe    = []
        boot_total_pnl = []

        for _ in range(n_bootstrap):
            idx    = np.random.choice(n, size=n, replace=True)
            s_pnl  = pnl_stds[idx]
            s_tpnl = total_pnls[idx]

            boot_pnl_std.append(np.mean(s_pnl))
            boot_sharpe.append(
                np.mean(s_tpnl) / np.std(s_tpnl)
                if np.std(s_tpnl) > 0 else 0
            )
            boot_total_pnl.append(np.mean(s_tpnl))

        boot_pnl_std   = np.array(boot_pnl_std)
        boot_sharpe    = np.array(boot_sharpe)
        boot_total_pnl = np.array(boot_total_pnl)

        rows.append({
            "strategy":          name,
            "n_episodes":        n,
            "pnl_std_mean":      round(np.mean(boot_pnl_std),         4),
            "pnl_std_ci_low":    round(np.percentile(boot_pnl_std,  2.5), 4),
            "pnl_std_ci_high":   round(np.percentile(boot_pnl_std, 97.5), 4),
            "sharpe_mean":       round(np.mean(boot_sharpe),          4),
            "sharpe_ci_low":     round(np.percentile(boot_sharpe,   2.5), 4),
            "sharpe_ci_high":    round(np.percentile(boot_sharpe,  97.5), 4),
            "total_pnl_mean":    round(np.mean(boot_total_pnl),       4),
            "total_pnl_ci_low":  round(np.percentile(boot_total_pnl, 2.5), 4),
            "total_pnl_ci_high": round(np.percentile(boot_total_pnl,97.5), 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "bootstrap_ci.csv", index=False)
    logger.info("Saved bootstrap CI results")
    return df


# ── Vol regime breakdown ───────────────────────────────────────
def run_vol_regime_validation(all_results: dict) -> pd.DataFrame:
    rows = []
    for name, episodes_results in all_results.items():
        for ep in episodes_results:
            vol = ep["realized_vol"]
            if vol < 0.12:
                regime = "Low Vol (<12%)"
            elif vol < 0.20:
                regime = "Normal Vol (12-20%)"
            else:
                regime = "High Vol (>20%)"

            rows.append({
                "strategy":  name,
                "regime":    regime,
                "pnl_std":   ep["pnl_std"],
                "total_pnl": ep["total_pnl"],
            })

    df      = pd.DataFrame(rows)
    summary = df.groupby(["strategy", "regime"]).agg(
        mean_pnl_std   = ("pnl_std",   "mean"),
        mean_total_pnl = ("total_pnl", "mean"),
        count          = ("pnl_std",   "count")
    ).reset_index()

    summary.to_csv(
        RESULTS_DIR / "real_vol_regime_validation.csv", index=False
    )
    logger.info(f"\nVol regime breakdown:\n{summary.to_string()}")
    return summary


# ── Run full validation ────────────────────────────────────────
def run_validation(
    ticker:      str  = "SPY",
    start:       str  = "2023-01-01",
    end:         str  = "2026-01-01",
    episode_len: int  = 63,
    stride:      int  = 5
) -> pd.DataFrame:
    sac_path = MODELS_DIR / "sac_hedge_final.zip"
    if not sac_path.exists():
        logger.error("SAC model not found — train first")
        return pd.DataFrame()

    logger.info("Loading SAC model...")
    sac_model = SAC.load(str(sac_path), device="cpu")

    policies = {
        "Delta Hedge": make_delta_policy(),
        "No Hedge":    make_no_hedge_policy(),
        "SAC Agent":   make_sac_policy(sac_model),
    }

    df       = fetch_spy_data(ticker, start, end)
    episodes = slice_episodes(df, episode_len, stride)

    logger.info(f"Running validation on {len(episodes)} episodes...")
    all_results = run_all_episodes(policies, episodes)

    df_results = aggregate_metrics(all_results)
    df_results.to_csv(RESULTS_DIR / "real_validation.csv", index=False)
    logger.info("Saved real validation results")

    return df_results, all_results


# ── Entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n── Out-of-Sample Validation on Real SPY Data ────────")
    df_results, all_results = run_validation(
        ticker      = "SPY",
        start       = "2023-01-01",
        end         = "2026-01-01",
        episode_len = 63,
        stride      = 5          # weekly stride = ~140 episodes
    )

    if not df_results.empty:
        print(df_results[[
            "strategy", "mean_pnl_std", "mean_total_pnl",
            "mean_txn_cost", "sharpe", "n_episodes"
        ]].to_string(index=False))

        # Bootstrap confidence intervals
        print("\n── Bootstrap Confidence Intervals (1000 sims) ───────")
        ci_df = bootstrap_metrics(all_results, n_bootstrap=1000)

        print("\nSharpe Ratio — 95% Confidence Intervals:")
        for _, row in ci_df.iterrows():
            print(
                f"  {row['strategy']:<15} "
                f"Sharpe: {row['sharpe_mean']:.3f} "
                f"[{row['sharpe_ci_low']:.3f}, "
                f"{row['sharpe_ci_high']:.3f}] "
                f"n={row['n_episodes']}"
            )

        print("\nPnL Std — 95% Confidence Intervals:")
        for _, row in ci_df.iterrows():
            print(
                f"  {row['strategy']:<15} "
                f"PnL std: {row['pnl_std_mean']:.4f} "
                f"[{row['pnl_std_ci_low']:.4f}, "
                f"{row['pnl_std_ci_high']:.4f}]"
            )

        print("\nTotal P&L — 95% Confidence Intervals:")
        for _, row in ci_df.iterrows():
            print(
                f"  {row['strategy']:<15} "
                f"P&L: {row['total_pnl_mean']:.4f} "
                f"[{row['total_pnl_ci_low']:.4f}, "
                f"{row['total_pnl_ci_high']:.4f}]"
            )

        # Vol regime breakdown
        print("\n── Vol Regime Breakdown ─────────────────────────────")
        regime_df = run_vol_regime_validation(all_results)
        print(regime_df.to_string(index=False))