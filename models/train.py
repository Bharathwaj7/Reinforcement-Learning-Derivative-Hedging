import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import logging
import argparse
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    CheckpointCallback, BaseCallback
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize
from pathlib import Path
from env.hedge_env import HedgeEnv

# ── Logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models" / "checkpoints"
LOGS_DIR   = BASE_DIR / "models" / "logs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ── Device ─────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")


# ── Custom callback ────────────────────────────────────────────
class HedgeMetricsCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=10_000, verbose=0):
        super().__init__(verbose)
        self.eval_env  = eval_env
        self.eval_freq = eval_freq
        self.metrics   = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            pnl_stds     = []
            txn_costs    = []
            hedge_errors = []
            total_pnls   = []

            for seed in range(10):
                obs, _ = self.eval_env.reset(seed=seed)
                done   = False
                ep_pnl = []
                ep_txn = []
                ep_err = []

                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = \
                        self.eval_env.step(action)
                    done = terminated or truncated
                    ep_pnl.append(info["step_pnl"])
                    ep_txn.append(info["txn_cost"])
                    ep_err.append(
                        abs(info["hedge_ratio"] - info["bs_delta"])
                    )

                pnl_stds.append(np.std(ep_pnl))
                txn_costs.append(sum(ep_txn))
                hedge_errors.append(np.mean(ep_err))
                total_pnls.append(sum(ep_pnl))

            avg_pnl_std   = np.mean(pnl_stds)
            avg_txn_cost  = np.mean(txn_costs)
            avg_hedge_err = np.mean(hedge_errors)
            avg_total_pnl = np.mean(total_pnls)

            self.metrics.append({
                "step":        self.n_calls,
                "pnl_std":     avg_pnl_std,
                "txn_cost":    avg_txn_cost,
                "hedge_error": avg_hedge_err,
                "total_pnl":   avg_total_pnl,
            })

            logger.info(
                f"Step {self.n_calls:>7} | "
                f"PnL std: {avg_pnl_std:.4f} | "
                f"Txn cost: {avg_txn_cost:.4f} | "
                f"Hedge err: {avg_hedge_err:.4f} | "
                f"Total PnL: {avg_total_pnl:.4f}"
            )

        return True


# ── Environment factory ────────────────────────────────────────
def make_env(use_heston=False, seed=None):
    def _init():
        env = HedgeEnv(
            S0=100.0, K=100.0, T=63,
            r=0.05, sigma=0.2, mu=0.05,
            cost_bps=10, risk_aversion=0.1,
            use_heston=use_heston, seed=seed
        )
        return Monitor(env)
    return _init


# ── Train PPO ──────────────────────────────────────────────────
def train_ppo(
    total_timesteps: int = 2_000_000,
    n_envs: int = 8,
    use_heston: bool = False
) -> tuple:
    logger.info(
        f"Training PPO | timesteps={total_timesteps} | "
        f"envs={n_envs} | heston={use_heston}"
    )

    train_env = make_vec_env(
        make_env(use_heston=use_heston),
        n_envs=n_envs, seed=0
    )
    train_env = VecNormalize(
        train_env, norm_obs=True, norm_reward=True
    )

    eval_env = HedgeEnv(
        S0=100.0, K=100.0, T=63,
        r=0.05, sigma=0.2, mu=0.05,
        cost_bps=10, risk_aversion=0.1,
        use_heston=use_heston
    )

    metrics_cb    = HedgeMetricsCallback(eval_env, eval_freq=10_000)
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path=str(MODELS_DIR),
        name_prefix="ppo_hedge"
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=[256, 256, 128],
            activation_fn=torch.nn.ReLU
        ),
        tensorboard_log=str(LOGS_DIR),
        device="cpu",
        verbose=0
    )

    logger.info("Starting PPO training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[metrics_cb, checkpoint_cb],
        progress_bar=True
    )

    model.save(str(MODELS_DIR / "ppo_hedge_final"))
    train_env.save(str(MODELS_DIR / "vec_normalize.pkl"))
    logger.info("PPO training complete")

    return model, train_env, metrics_cb.metrics


# ── Train SAC ──────────────────────────────────────────────────
def train_sac(
    total_timesteps: int = 500_000,
    use_heston: bool = False
) -> tuple:
    logger.info(
        f"Training SAC | timesteps={total_timesteps} | "
        f"heston={use_heston}"
    )

    train_env = Monitor(HedgeEnv(
        S0=100.0, K=100.0, T=63,
        r=0.05, sigma=0.2, mu=0.05,
        cost_bps=10, risk_aversion=0.1,
        use_heston=use_heston
    ))

    eval_env = HedgeEnv(
        S0=100.0, K=100.0, T=63,
        r=0.05, sigma=0.2, mu=0.05,
        cost_bps=10, risk_aversion=0.1,
        use_heston=use_heston
    )

    metrics_cb    = HedgeMetricsCallback(eval_env, eval_freq=10_000)
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path=str(MODELS_DIR),
        name_prefix="sac_hedge"
    )

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=200_000,
        learning_starts=5_000,
        batch_size=1024,        # increased for better GPU utilization
        tau=0.005,
        gamma=0.99,
        train_freq=4,           # update every 4 steps
        gradient_steps=4,       # 4 gradient updates per train call
        policy_kwargs=dict(
            net_arch=[256, 256, 128],
            activation_fn=torch.nn.ReLU
        ),
        tensorboard_log=str(LOGS_DIR),
        device=DEVICE,
        verbose=0
    )

    logger.info("Starting SAC training...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[metrics_cb, checkpoint_cb],
        progress_bar=True
    )

    model.save(str(MODELS_DIR / "sac_hedge_final"))
    logger.info("SAC training complete")

    return model, train_env, metrics_cb.metrics


# ── Entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algo", type=str, default="ppo",
        choices=["ppo", "sac"],
        help="Algorithm to train"
    )
    parser.add_argument(
        "--timesteps", type=int, default=None,
        help="Override default timesteps"
    )
    args = parser.parse_args()

    if args.algo == "ppo":
        ts    = args.timesteps or 2_000_000
        model, train_env, metrics = train_ppo(
            total_timesteps=ts,
            n_envs=8,
            use_heston=False
        )
    else:
        ts    = args.timesteps or 500_000
        model, train_env, metrics = train_sac(
            total_timesteps=ts,
            use_heston=False
        )

    print(f"\n{args.algo.upper()} Training complete")
    if metrics:
        final = metrics[-1]
        print(f"  Final PnL std    : {final['pnl_std']:.4f}")
        print(f"  Final txn cost   : {final['txn_cost']:.4f}")
        print(f"  Final hedge error: {final['hedge_error']:.4f}")
        print(f"  Final total PnL  : {final['total_pnl']:.4f}")

        print(f"\nBest PnL std during training: "
              f"{min(m['pnl_std'] for m in metrics):.4f} "
              f"at step "
              f"{min(metrics, key=lambda x: x['pnl_std'])['step']}")