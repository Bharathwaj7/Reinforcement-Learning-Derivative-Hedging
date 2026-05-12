import numpy as np
from scipy.stats import norm


# ── Black-Scholes pricing ──────────────────────────────────────
def bs_call_price(S, K, T, r, sigma):
    """
    Black-Scholes call option price.

    Parameters:
        S     : current stock price
        K     : strike price
        T     : time to expiry in years
        r     : risk-free rate (annualised)
        sigma : volatility (annualised)

    Returns:
        call price
    """
    if T <= 0:
        return max(S - K, 0.0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# ── Greeks ─────────────────────────────────────────────────────
def bs_delta(S, K, T, r, sigma):
    """
    Black-Scholes delta for a call option.
    Delta = dC/dS = N(d1)
    Range: [0, 1]
    """
    if T <= 0:
        return 1.0 if S > K else 0.0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1)


def bs_gamma(S, K, T, r, sigma):
    """
    Black-Scholes gamma.
    Gamma = d²C/dS² = N'(d1) / (S * sigma * sqrt(T))
    Measures how fast delta changes.
    """
    if T <= 0:
        return 0.0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, T, r, sigma):
    """
    Black-Scholes vega.
    Vega = dC/dsigma
    Measures sensitivity to volatility changes.
    """
    if T <= 0:
        return 0.0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T)


def bs_theta(S, K, T, r, sigma):
    """
    Black-Scholes theta (per day).
    Theta = dC/dT — time decay of the option.
    """
    if T <= 0:
        return 0.0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    theta = (
        -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
        - r * K * np.exp(-r * T) * norm.cdf(d2)
    )
    return theta / 365  # per day


# ── Implied volatility ─────────────────────────────────────────
def implied_volatility(market_price, S, K, T, r,
                       tol=1e-6, max_iter=200):
    """
    Compute implied volatility via bisection method.
    Inverts Black-Scholes to find sigma given market price.
    """
    if T <= 0:
        return 0.0

    intrinsic = max(S - K * np.exp(-r * T), 0)
    if market_price <= intrinsic:
        return 0.0

    lo, hi = 1e-6, 10.0

    for _ in range(max_iter):
        mid   = (lo + hi) / 2
        price = bs_call_price(S, K, T, r, mid)

        if abs(price - market_price) < tol:
            return mid
        if price < market_price:
            lo = mid
        else:
            hi = mid

    return (lo + hi) / 2


# ── Stock price simulation ─────────────────────────────────────
def simulate_gbm(S0, mu, sigma, dt, n_steps, seed=None):
    """
    Simulate stock price path using Geometric Brownian Motion.

    dS = mu*S*dt + sigma*S*dW

    Parameters:
        S0      : initial stock price
        mu      : drift (annualised)
        sigma   : volatility (annualised)
        dt      : time step in years (e.g. 1/252 for daily)
        n_steps : number of steps
        seed    : random seed for reproducibility

    Returns:
        numpy array of shape (n_steps+1,) with price path
    """
    if seed is not None:
        np.random.seed(seed)

    prices    = np.zeros(n_steps + 1)
    prices[0] = S0

    for t in range(1, n_steps + 1):
        z          = np.random.standard_normal()
        prices[t]  = prices[t-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        )

    return prices


def simulate_heston(S0, v0, mu, kappa, theta, xi, rho,
                    dt, n_steps, seed=None):
    """
    Simulate stock price under Heston stochastic volatility model.
    More realistic than GBM — volatility itself is random.

    Parameters:
        S0    : initial stock price
        v0    : initial variance
        mu    : drift
        kappa : mean reversion speed of variance
        theta : long-run variance
        xi    : volatility of variance (vol of vol)
        rho   : correlation between stock and variance shocks
        dt    : time step
        n_steps: number of steps

    Returns:
        prices array, variance array
    """
    if seed is not None:
        np.random.seed(seed)

    prices    = np.zeros(n_steps + 1)
    variances = np.zeros(n_steps + 1)
    prices[0]    = S0
    variances[0] = v0

    for t in range(1, n_steps + 1):
        z1 = np.random.standard_normal()
        z2 = rho * z1 + np.sqrt(1 - rho**2) * np.random.standard_normal()

        # Variance process — Feller condition: 2*kappa*theta > xi^2
        v_prev        = max(variances[t-1], 0)
        variances[t]  = (
            v_prev
            + kappa * (theta - v_prev) * dt
            + xi * np.sqrt(v_prev * dt) * z2
        )
        variances[t]  = max(variances[t], 0)  # keep non-negative

        prices[t] = prices[t-1] * np.exp(
            (mu - 0.5 * v_prev) * dt + np.sqrt(v_prev * dt) * z1
        )

    return prices, variances


# ── Quick sanity check ─────────────────────────────────────────
if __name__ == "__main__":
    S, K, T, r, sigma = 100, 100, 0.25, 0.05, 0.2

    price = bs_call_price(S, K, T, r, sigma)
    delta = bs_delta(S, K, T, r, sigma)
    gamma = bs_gamma(S, K, T, r, sigma)
    vega  = bs_vega(S, K, T, r, sigma)
    theta = bs_theta(S, K, T, r, sigma)

    print(f"Black-Scholes Sanity Check")
    print(f"  S={S}, K={K}, T={T}, r={r}, sigma={sigma}")
    print(f"  Call Price : {price:.4f}")
    print(f"  Delta      : {delta:.4f}")
    print(f"  Gamma      : {gamma:.4f}")
    print(f"  Vega       : {vega:.4f}")
    print(f"  Theta/day  : {theta:.4f}")

    # Test IV recovery
    iv = implied_volatility(price, S, K, T, r)
    print(f"  IV (should = {sigma}): {iv:.4f}")

    # Test GBM
    path = simulate_gbm(100, 0.05, 0.2, 1/252, 63)
    print(f"\nGBM path: start={path[0]:.2f}, end={path[-1]:.2f}, "
          f"min={path.min():.2f}, max={path.max():.2f}")

    # Test Heston
    prices, vols = simulate_heston(100, 0.04, 0.05, 2.0, 0.04, 0.3, -0.7,
                                    1/252, 63)
    print(f"Heston path: start={prices[0]:.2f}, end={prices[-1]:.2f}, "
          f"avg vol={np.sqrt(vols.mean()):.4f}")