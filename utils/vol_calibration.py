import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yfinance as yf
import logging
from scipy import stats
from pathlib import Path

# ── Logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parents[1]
DATA_DIR  = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ── Fetch real volatility data ─────────────────────────────────
def fetch_realized_vol(
    ticker: str = "SPY",
    start:  str = "2020-01-01",
    end:    str = None,
    window: int = 20
) -> pd.DataFrame:
    """
    Fetch historical prices and compute rolling realized volatility.

    Parameters:
        ticker : stock ticker (default SPY)
        start  : start date
        end    : end date (default today)
        window : rolling window in days (default 20)

    Returns:
        DataFrame with date, close, log_return, realized_vol
    """
    logger.info(f"Fetching {ticker} price data from {start}...")
    df = yf.download(ticker, start=start, end=end,
                     auto_adjust=True, progress=False)

    df = df[["Close"]].copy()
    df.columns = ["close"]
    df["log_return"]    = np.log(df["close"] / df["close"].shift(1))
    df["realized_vol"]  = (
        df["log_return"]
        .rolling(window)
        .std() * np.sqrt(252)
    )
    df = df.dropna()
    df.index.name = "date"
    df = df.reset_index()

    logger.info(f"Fetched {len(df)} days of data")
    logger.info(
        f"Vol stats: mean={df['realized_vol'].mean():.3f}, "
        f"std={df['realized_vol'].std():.3f}, "
        f"min={df['realized_vol'].min():.3f}, "
        f"max={df['realized_vol'].max():.3f}"
    )

    return df


# ── Fit vol distribution ───────────────────────────────────────
def fit_vol_distribution(vol_series: pd.Series) -> dict:
    """
    Fit a lognormal distribution to realized volatility.
    Lognormal is standard for volatility modeling.

    Returns dict with distribution parameters and statistics.
    """
    # Remove outliers beyond 3 sigma for fitting
    clean = vol_series.dropna()
    clean = clean[clean < clean.mean() + 3 * clean.std()]

    # Fit lognormal
    log_vols       = np.log(clean)
    mu_log         = log_vols.mean()
    sigma_log      = log_vols.std()

    # Also fit normal for comparison
    mu_norm        = clean.mean()
    sigma_norm     = clean.std()

    # KS test for lognormal fit
    ks_stat, ks_pval = stats.kstest(
        clean,
        "lognorm",
        args=(sigma_log, 0, np.exp(mu_log))
    )

    params = {
        "mu_log":     mu_log,
        "sigma_log":  sigma_log,
        "mu_norm":    mu_norm,
        "sigma_norm": sigma_norm,
        "min_vol":    clean.quantile(0.05),
        "max_vol":    clean.quantile(0.95),
        "p5_vol":     clean.quantile(0.05),
        "p25_vol":    clean.quantile(0.25),
        "p50_vol":    clean.quantile(0.50),
        "p75_vol":    clean.quantile(0.75),
        "p95_vol":    clean.quantile(0.95),
        "ks_stat":    ks_stat,
        "ks_pval":    ks_pval,
        "n_samples":  len(clean)
    }

    logger.info(f"Vol distribution fit:")
    logger.info(f"  Lognormal: mu={mu_log:.4f}, sigma={sigma_log:.4f}")
    logger.info(f"  Normal:    mu={mu_norm:.4f}, sigma={sigma_norm:.4f}")
    logger.info(f"  KS test:   stat={ks_stat:.4f}, p={ks_pval:.4f}")
    logger.info(f"  Percentiles: p5={params['p5_vol']:.3f}, "
                f"p50={params['p50_vol']:.3f}, "
                f"p95={params['p95_vol']:.3f}")

    return params


# ── Sample vol from calibrated distribution ────────────────────
def sample_vol(params: dict, n: int = 1) -> np.ndarray:
    """
    Sample volatility from the calibrated lognormal distribution.
    Used to parameterize each training episode.
    """
    samples = np.random.lognormal(
        mean=params["mu_log"],
        sigma=params["sigma_log"],
        size=n
    )
    # Clip to realistic range
    samples = np.clip(samples, params["p5_vol"], params["p95_vol"])
    return samples


# ── Calibrate and save ─────────────────────────────────────────
def calibrate_and_save(
    ticker: str = "SPY",
    start:  str = "2020-01-01",
    window: int = 20
) -> dict:
    """
    Full calibration pipeline:
    1. Fetch real price data
    2. Compute realized vol
    3. Fit distribution
    4. Save calibration params
    """
    df     = fetch_realized_vol(ticker, start=start, window=window)
    params = fit_vol_distribution(df["realized_vol"])

    # Save calibration data
    df.to_csv(DATA_DIR / f"{ticker}_realized_vol.csv", index=False)

    import json
    with open(DATA_DIR / "vol_calibration.json", "w") as f:
        json.dump({k: float(v) for k, v in params.items()}, f, indent=2)

    logger.info(f"Saved calibration to data/vol_calibration.json")
    return params, df


# ── Load saved calibration ─────────────────────────────────────
def load_calibration() -> dict:
    """Load saved calibration parameters."""
    import json
    cal_path = DATA_DIR / "vol_calibration.json"
    if not cal_path.exists():
        logger.warning("No calibration found, using defaults")
        return {
            "mu_log":    np.log(0.18),
            "sigma_log": 0.4,
            "p5_vol":    0.10,
            "p95_vol":   0.45,
        }
    with open(cal_path) as f:
        return json.load(f)


# ── Entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    params, df = calibrate_and_save(
        ticker="SPY",
        start="2020-01-01",
        window=20
    )

    print("\nCalibration complete:")
    print(f"  Mean vol    : {params['mu_norm']:.3f} ({params['mu_norm']*100:.1f}%)")
    print(f"  Vol of vol  : {params['sigma_norm']:.3f}")
    print(f"  5th pct     : {params['p5_vol']:.3f} ({params['p5_vol']*100:.1f}%)")
    print(f"  50th pct    : {params['p50_vol']:.3f} ({params['p50_vol']*100:.1f}%)")
    print(f"  95th pct    : {params['p95_vol']:.3f} ({params['p95_vol']*100:.1f}%)")

    # Test sampling
    samples = sample_vol(params, n=1000)
    print(f"\nSample test (n=1000):")
    print(f"  Mean : {samples.mean():.3f}")
    print(f"  Std  : {samples.std():.3f}")
    print(f"  Min  : {samples.min():.3f}")
    print(f"  Max  : {samples.max():.3f}")