"""Chapter 12: Hybrid & Physics-Informed GeoAI.

Implements reproducible offline workflows aligned with Part V, Chapter 12:
- Recipe 12.1: Mass-balance-constrained PyTorch PINN runoff surrogate vs. unconstrained MLP.
- Recipe 12.2: Hybrid SCS-CN + gradient-boosted residual corrector vs. pure ML.
- Recipe 12.3: Compound rainfall-tailwater probabilistic flood ensemble (Cholesky sampling).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def _nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """Compute Nash-Sutcliffe Efficiency (NSE)."""
    obs_arr = np.asarray(obs, dtype=float)
    sim_arr = np.asarray(sim, dtype=float)
    denom = float(np.sum((obs_arr - np.mean(obs_arr)) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.sum((obs_arr - sim_arr) ** 2) / denom)


def _simulate_linear_reservoir(
    precip: np.ndarray,
    et: np.ndarray,
    k_hr_inv: float = 0.18,
    s0: float = 4.0,
    dt: float = 1.0,
    substeps: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate ``dS/dt = P - ET - k*S`` accurately with sub-stepped RK4."""
    n = len(precip)
    storage = np.zeros(n, dtype=float)
    runoff = np.zeros(n, dtype=float)
    s_cur = float(s0)
    h = dt / substeps
    storage[0] = s_cur
    runoff[0] = k_hr_inv * s_cur

    for i in range(1, n):
        p_val = float(precip[i])
        et_val = float(et[i])
        for _ in range(substeps):
            net_in = p_val - et_val
            k1 = net_in - k_hr_inv * s_cur
            k2 = net_in - k_hr_inv * max(0.0, s_cur + 0.5 * h * k1)
            k3 = net_in - k_hr_inv * max(0.0, s_cur + 0.5 * h * k2)
            k4 = net_in - k_hr_inv * max(0.0, s_cur + h * k3)
            s_cur = max(0.0, s_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        storage[i] = s_cur
        runoff[i] = k_hr_inv * s_cur
    return storage, runoff


def _build_hydro_features(precip: np.ndarray, et: np.ndarray, k_hr_inv: float, s0: float) -> np.ndarray:
    """Build causal forcing features including exact antecedent moisture index."""
    n = len(precip)
    api = np.zeros(n, dtype=float)
    api[0] = s0
    decay = float(np.exp(-k_hr_inv))
    for i in range(1, n):
        api[i] = max(0.0, decay * api[i - 1] + (1.0 - decay) / max(k_hr_inv, 1e-6) * (precip[i] - et[i]))
    p_lag1 = np.roll(precip, 1)
    p_lag1[0] = 0.0
    p_lag2 = np.roll(precip, 2)
    p_lag2[:2] = 0.0
    return np.column_stack([precip, et, p_lag1, p_lag2, api])


class _UnconstrainedMLP(nn.Module):
    """Compact feedforward surrogate with no physical positivity or mass constraints."""

    def __init__(self, in_features: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        return out[:, 0], out[:, 1]


class _MassBalancePINN(nn.Module):
    """Compact PyTorch surrogate enforcing non-negative runoff/storage via Softplus."""

    def __init__(self, in_features: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.softplus(self.net(x))
        return out[:, 0], out[:, 1]


def train_mass_balance_pinn_vs_mlp(
    epochs: int = 140,
    lambda_mass: float = 4.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a mass-balance-constrained PyTorch PINN vs. unconstrained MLP.

    Trains both compact CPU neural networks on synthetic multi-storm catchment
    hydrographs governed by ``dS/dt = P - ET - Q`` and ``Q = k * S`` (``dt=1 hr``),
    then evaluates extrapolation on an **out-of-distribution 100-year extreme
    storm pulse**.

    Parameters
    ----------
    epochs : int, default 140
        Number of Adam optimization epochs for each model.
    lambda_mass : float, default 4.0
        Weight applied to the PINN mass-balance and rating-curve residual loss.
    seed : int, default 42
        Random seed for NumPy and PyTorch.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``train_df``, ``test_df``, ``loss_history``,
        ``metrics_df``, ``mlp_metrics``, ``pinn_metrics``, and ``parameters``.
    """
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    k_hr_inv = 0.18
    dt = 1.0

    # Training series: 240 hr multi-storm record (moderate storms: peak ~17 mm/hr)
    n_train = 240
    t_tr = np.arange(n_train, dtype=float)
    p_tr = (
        10.5 * np.exp(-((t_tr - 32.0) / 4.2) ** 2)
        + 14.0 * np.exp(-((t_tr - 92.0) / 5.0) ** 2)
        + 17.5 * np.exp(-((t_tr - 154.0) / 3.8) ** 2)
        + 8.5 * np.exp(-((t_tr - 204.0) / 5.5) ** 2)
    )
    et_tr = 0.18 + 0.10 * np.maximum(0.0, np.sin(2.0 * np.pi * (t_tr - 6.0) / 24.0))
    s_tr_true, q_tr_true = _simulate_linear_reservoir(p_tr, et_tr, k_hr_inv=k_hr_inv, s0=3.0, dt=dt)

    # Noisy sensor observations for supervised training
    q_tr_obs = q_tr_true + rng.normal(0.0, 0.22, size=n_train)
    s_tr_obs = s_tr_true + rng.normal(0.0, 0.65, size=n_train)

    # Out-of-distribution test series: 72 hr 100-year extreme storm pulse (~48 mm/hr)
    n_test = 72
    t_te = np.arange(n_test, dtype=float)
    p_te = (
        48.0 * np.exp(-((t_te - 20.0) / 3.6) ** 2)
        + 12.0 * np.exp(-((t_te - 32.0) / 2.8) ** 2)
    )
    et_te = 0.18 + 0.09 * np.maximum(0.0, np.sin(2.0 * np.pi * (t_te - 6.0) / 24.0))
    s_te_true, q_te_true = _simulate_linear_reservoir(p_te, et_te, k_hr_inv=k_hr_inv, s0=3.0, dt=dt)

    # Build normalized input features using training statistics
    X_tr_raw = _build_hydro_features(p_tr, et_tr, k_hr_inv, s0=3.0)
    X_te_raw = _build_hydro_features(p_te, et_te, k_hr_inv, s0=3.0)
    x_mean = X_tr_raw.mean(axis=0)
    x_std = np.where(X_tr_raw.std(axis=0) < 1e-6, 1.0, X_tr_raw.std(axis=0))

    X_tr_t = torch.tensor((X_tr_raw - x_mean) / x_std, dtype=torch.float32)
    X_te_t = torch.tensor((X_te_raw - x_mean) / x_std, dtype=torch.float32)
    p_tr_t = torch.tensor(p_tr, dtype=torch.float32)
    et_tr_t = torch.tensor(et_tr, dtype=torch.float32)
    q_tr_t = torch.tensor(q_tr_obs, dtype=torch.float32)
    s_tr_t = torch.tensor(s_tr_obs, dtype=torch.float32)

    # 1. Train unconstrained MLP (pure MSE data loss)
    torch.manual_seed(seed)
    mlp = _UnconstrainedMLP(in_features=X_tr_t.shape[1], hidden=32)
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=0.025)
    mlp_losses: list[float] = []

    for _ in range(epochs):
        opt_mlp.zero_grad()
        q_hat, s_hat = mlp(X_tr_t)
        loss = torch.mean((q_hat - q_tr_t) ** 2) + 0.15 * torch.mean((s_hat - s_tr_t) ** 2)
        loss.backward()
        opt_mlp.step()
        mlp_losses.append(float(loss.item()))

    # 2. Train mass-balance-constrained PINN (Softplus + continuity + rating curve)
    torch.manual_seed(seed)
    pinn = _MassBalancePINN(in_features=X_tr_t.shape[1], hidden=32)
    opt_pinn = torch.optim.Adam(pinn.parameters(), lr=0.025)
    pinn_total_losses: list[float] = []
    pinn_data_losses: list[float] = []
    pinn_phys_losses: list[float] = []

    for _ in range(epochs):
        opt_pinn.zero_grad()
        q_hat, s_hat = pinn(X_tr_t)
        data_loss = torch.mean((q_hat - q_tr_t) ** 2) + 0.15 * torch.mean((s_hat - s_tr_t) ** 2)

        # Discrete water-balance continuity residual: dS/dt = P - ET - Q
        ds_dt = (s_hat[1:] - s_hat[:-1]) / dt
        rhs = p_tr_t[1:] - et_tr_t[1:] - 0.5 * (q_hat[1:] + q_hat[:-1])
        res_continuity = ds_dt - rhs
        # Linear reservoir constitutive rating residual: Q = k * S
        res_rating = q_hat - k_hr_inv * s_hat
        phys_loss = torch.mean(res_continuity**2) + 2.0 * torch.mean(res_rating**2)

        total_loss = data_loss + lambda_mass * phys_loss
        total_loss.backward()
        opt_pinn.step()

        pinn_total_losses.append(float(total_loss.item()))
        pinn_data_losses.append(float(data_loss.item()))
        pinn_phys_losses.append(float(phys_loss.item()))

    # Evaluate on OOD 100-year extreme storm pulse
    mlp.eval()
    pinn.eval()
    with torch.no_grad():
        q_mlp_te, s_mlp_te = (t.numpy() for t in mlp(X_te_t))
        q_pinn_te, s_pinn_te = (t.numpy() for t in pinn(X_te_t))

    def _eval_metrics(label: str, q_pred: np.ndarray, s_pred: np.ndarray) -> dict[str, Any]:
        rmse = float(root_mean_squared_error(q_te_true, q_pred))
        nse_val = _nse(q_te_true, q_pred)
        neg_count = int(np.sum(q_pred < 0.0))
        total_in = float(np.sum(p_te[1:] - et_te[1:]) * dt)
        total_out = float(np.sum(0.5 * (q_pred[1:] + q_pred[:-1])) * dt + (s_pred[-1] - s_pred[0]))
        denom = max(float(np.sum(p_te[1:]) * dt), 1e-6)
        mb_err_pct = float(100.0 * abs(total_out - total_in) / denom)
        peak_err_pct = float(100.0 * (np.max(q_pred) - np.max(q_te_true)) / max(np.max(q_te_true), 1e-6))
        return {
            "model": label,
            "rmse_mm_hr": round(rmse, 3),
            "nse": round(nse_val, 4),
            "negative_flow_count": neg_count,
            "mass_balance_error_pct": round(mb_err_pct, 2),
            "peak_flow_error_pct": round(peak_err_pct, 2),
        }

    mlp_metrics = _eval_metrics("Unconstrained MLP", q_mlp_te, s_mlp_te)
    pinn_metrics = _eval_metrics("Mass-Balance PINN", q_pinn_te, s_pinn_te)
    metrics_df = pd.DataFrame([mlp_metrics, pinn_metrics])

    train_df = pd.DataFrame(
        {
            "time_hr": t_tr,
            "precip_mm_hr": np.round(p_tr, 3),
            "et_mm_hr": np.round(et_tr, 3),
            "q_true_mm_hr": np.round(q_tr_true, 3),
            "q_obs_mm_hr": np.round(q_tr_obs, 3),
            "s_true_mm": np.round(s_tr_true, 3),
        }
    )
    test_df = pd.DataFrame(
        {
            "time_hr": t_te,
            "precip_mm_hr": np.round(p_te, 3),
            "et_mm_hr": np.round(et_te, 3),
            "q_true_mm_hr": np.round(q_te_true, 3),
            "s_true_mm": np.round(s_te_true, 3),
            "q_mlp_mm_hr": np.round(q_mlp_te, 3),
            "s_mlp_mm": np.round(s_mlp_te, 3),
            "q_pinn_mm_hr": np.round(q_pinn_te, 3),
            "s_pinn_mm": np.round(s_pinn_te, 3),
        }
    )

    runtime_sec = round(time.perf_counter() - t_start, 3)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "loss_history": {
            "epoch": np.arange(1, epochs + 1, dtype=int),
            "mlp_loss": mlp_losses,
            "pinn_total_loss": pinn_total_losses,
            "pinn_data_loss": pinn_data_losses,
            "pinn_physics_loss": pinn_phys_losses,
        },
        "metrics_df": metrics_df,
        "mlp_metrics": mlp_metrics,
        "pinn_metrics": pinn_metrics,
        "parameters": {
            "k_hr_inv": k_hr_inv,
            "dt_hr": dt,
            "epochs": int(epochs),
            "lambda_mass": float(lambda_mass),
            "train_peak_precip_mm_hr": round(float(np.max(p_tr)), 1),
            "ood_peak_precip_mm_hr": round(float(np.max(p_te)), 1),
            "runtime_sec": runtime_sec,
            "seed": int(seed),
        },
    }


def _scs_cn_runoff_mm(precip_mm: np.ndarray, cn: float = 78.0) -> tuple[np.ndarray, float, float]:
    """Compute storm runoff depth (mm) using the standard SCS Curve Number equation."""
    s_mm = 25400.0 / float(cn) - 254.0
    ia_mm = 0.2 * s_mm
    eff = np.maximum(0.0, np.asarray(precip_mm, dtype=float) - ia_mm)
    q_mm = np.where(eff > 0.0, (eff**2) / (eff + s_mm), 0.0)
    return q_mm, float(s_mm), float(ia_mm)


def train_hybrid_scscn_residual_model(seed: int = 42) -> dict[str, Any]:
    """Train a hybrid SCS-CN (CN=78) + residual ML corrector vs. pure ML.

    Demonstrates physics-guided residual learning on a data-scarce catchment
    storm catalog where antecedent moisture, imperviousness, and intensity cause
    systematic bias relative to a static Curve Number baseline.

    Parameters
    ----------
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``events_df``, ``metrics_df``, ``cn_value``,
        ``s_potential_mm``, ``ia_mm``, ``n_train``, and ``n_test``.
    """
    rng = np.random.default_rng(seed)
    n_events = 60
    cn_base = 78.0

    # Generate storm events with realistic rainfall and antecedent conditions
    precip_mm = np.round(np.concatenate([rng.uniform(18.0, 95.0, 42), rng.uniform(70.0, 145.0, 18)]), 1)
    api_5d_mm = np.round(rng.uniform(4.0, 68.0, n_events), 1)
    duration_hr = np.round(rng.uniform(2.0, 18.0, n_events), 1)
    impervious_pct = np.round(rng.uniform(18.0, 64.0, n_events), 1)
    slope_pct = np.round(rng.uniform(1.5, 11.0, n_events), 2)
    intensity_mm_hr = np.round(precip_mm / duration_hr, 2)

    q_scscn, s_mm, ia_mm = _scs_cn_runoff_mm(precip_mm, cn=cn_base)

    # Effective dynamic CN shifts upward with wet API, high imperviousness, and flash intensity
    cn_eff = np.clip(
        cn_base
        + 0.19 * (api_5d_mm - 28.0)
        + 0.16 * (impervious_pct - 35.0)
        + 0.12 * (intensity_mm_hr - 8.0)
        + rng.normal(0.0, 1.3, n_events),
        58.0,
        96.0,
    )
    s_eff = 25400.0 / cn_eff - 254.0
    ia_eff = 0.2 * s_eff
    eff_rain = np.maximum(0.0, precip_mm - ia_eff)
    q_obs_mm = np.clip(
        np.where(eff_rain > 0.0, (eff_rain**2) / (eff_rain + s_eff), 0.0) + rng.normal(0.0, 0.9, n_events),
        0.0,
        precip_mm,
    )
    residual_true = q_obs_mm - q_scscn

    features = np.column_stack([precip_mm, api_5d_mm, duration_hr, impervious_pct, slope_pct, intensity_mm_hr])

    # Data-scarce split: 42 moderate training storms, 18 held-out (including extreme) test storms
    n_train = 42
    X_train, X_test = features[:n_train], features[n_train:]
    q_train_obs, q_test_obs = q_obs_mm[:n_train], q_obs_mm[n_train:]
    res_train, res_test = residual_true[:n_train], residual_true[n_train:]
    q_test_cn = q_scscn[n_train:]

    pure_ml = HistGradientBoostingRegressor(
        max_iter=120,
        max_depth=4,
        min_samples_leaf=5,
        learning_rate=0.07,
        random_state=seed,
    )
    pure_ml.fit(X_train, q_train_obs)
    q_test_pure_ml = np.clip(pure_ml.predict(X_test), 0.0, precip_mm[n_train:])

    res_ml = HistGradientBoostingRegressor(
        max_iter=120,
        max_depth=3,
        min_samples_leaf=5,
        learning_rate=0.06,
        random_state=seed,
    )
    res_ml.fit(X_train, res_train)
    res_test_pred = res_ml.predict(X_test)
    q_test_hybrid = np.clip(q_test_cn + res_test_pred, 0.0, precip_mm[n_train:])

    def _row(name: str, q_pred: np.ndarray) -> dict[str, Any]:
        rmse = float(root_mean_squared_error(q_test_obs, q_pred))
        mae = float(mean_absolute_error(q_test_obs, q_pred))
        nse_val = _nse(q_test_obs, q_pred)
        bias_pct = float(100.0 * (np.sum(q_pred) - np.sum(q_test_obs)) / max(np.sum(q_test_obs), 1e-6))
        return {
            "model": name,
            "rmse_mm": round(rmse, 3),
            "mae_mm": round(mae, 3),
            "nse": round(nse_val, 4),
            "bias_pct": round(bias_pct, 2),
        }

    metrics_df = pd.DataFrame(
        [
            _row("SCS-CN Baseline (CN=78)", q_test_cn),
            _row("Pure ML (HistGBR)", q_test_pure_ml),
            _row("Hybrid SCS-CN + Residual ML", q_test_hybrid),
        ]
    )

    events_df = pd.DataFrame(
        {
            "event_id": [f"ST-{i + 1:02d}" for i in range(n_events - n_train)],
            "precip_mm": precip_mm[n_train:],
            "api_5d_mm": api_5d_mm[n_train:],
            "duration_hr": duration_hr[n_train:],
            "impervious_pct": impervious_pct[n_train:],
            "intensity_mm_hr": intensity_mm_hr[n_train:],
            "q_obs_mm": np.round(q_test_obs, 2),
            "q_scscn_mm": np.round(q_test_cn, 2),
            "q_pure_ml_mm": np.round(q_test_pure_ml, 2),
            "q_hybrid_mm": np.round(q_test_hybrid, 2),
            "residual_true_mm": np.round(res_test, 2),
            "residual_pred_mm": np.round(res_test_pred, 2),
        }
    )

    return {
        "events_df": events_df,
        "metrics_df": metrics_df,
        "cn_value": cn_base,
        "s_potential_mm": round(s_mm, 2),
        "ia_mm": round(ia_mm, 2),
        "n_train": int(n_train),
        "n_test": int(n_events - n_train),
    }


def simulate_compound_flood_ensemble(
    n_members: int = 50,
    rain_scale: float = 1.0,
    tailwater_m: float = 1.8,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate a correlated compound rainfall-tailwater flood stage ensemble.

    Uses Cholesky decomposition of the joint forcing covariance matrix to sample
    correlated peak rainfall and downstream tailwater surge anomalies, then
    routes each ensemble member through a fast unit-hydrograph and backwater
    stage emulator.

    Parameters
    ----------
    n_members : int, default 50
        Number of Monte Carlo ensemble members.
    rain_scale : float, default 1.0
        Multiplicative climate/scenario scaling applied to rainfall intensity.
    tailwater_m : float, default 1.8
        Baseline mean peak receiving-water tailwater stage (m).
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ensemble arrays, ``envelope_df``, ``forcings_df``,
        percentile envelopes, levee freeboard exceedance probability, and
        summary metadata.
    """
    if n_members < 5:
        raise ValueError("n_members must be at least 5.")

    rng = np.random.default_rng(seed)
    n_hours = 48
    time_hr = np.arange(n_hours, dtype=float)

    # Correlated bivariate forcing anomalies via Cholesky factorization
    rho = 0.68
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    chol = np.linalg.cholesky(cov)
    z = rng.standard_normal((n_members, 2)) @ chol.T

    peak_rain = np.clip((34.0 + 9.5 * z[:, 0]) * float(rain_scale), 8.0, 95.0)
    tailwater_peak = np.clip(float(tailwater_m) + 0.55 * z[:, 1], 0.6, 5.2)
    storm_phase = rng.normal(0.0, 1.8, size=n_members)
    surge_phase = rng.normal(2.5, 2.2, size=n_members)

    # Nash-style unit hydrograph kernel (normalized to unit sum)
    uh_t = np.arange(0, 20, dtype=float)
    uh = ((uh_t / 3.5) ** 2.2) * np.exp(-uh_t / 3.5)
    uh = uh / np.sum(uh)

    levee_crest_m = 5.4
    freeboard_m = 0.9
    freeboard_limit_m = levee_crest_m - freeboard_m

    stage_ensemble = np.zeros((n_members, n_hours), dtype=float)
    flow_ensemble = np.zeros((n_members, n_hours), dtype=float)
    forcing_rows: list[dict[str, Any]] = []

    for m in range(n_members):
        t_peak_r = 16.0 + storm_phase[m]
        hyetograph = peak_rain[m] * np.exp(-((time_hr - t_peak_r) / 4.2) ** 2)
        eff_rain = np.maximum(0.0, hyetograph - 2.2)
        flow_cms = 38.0 + 11.5 * np.convolve(eff_rain, uh, mode="full")[:n_hours]

        # Downstream tidal/riverine tailwater surge curve
        t_peak_tw = t_peak_r + surge_phase[m]
        tw_stage = 0.95 + (tailwater_peak[m] - 0.95) * np.exp(-((time_hr - t_peak_tw) / 8.5) ** 2)

        # Smooth nonlinear backwater stage-discharge emulator (hydrostatic + compound tailwater)
        q_head = 0.85 * ((flow_cms / 18.0) ** 0.65)
        stage_m = ((tw_stage**1.9) + (q_head**1.9)) ** (1.0 / 1.9)

        flow_ensemble[m] = flow_cms
        stage_ensemble[m] = stage_m
        pk_stage = float(np.max(stage_m))

        forcing_rows.append(
            {
                "member_id": f"M-{m + 1:03d}",
                "peak_rain_mm_hr": round(float(peak_rain[m]), 2),
                "total_rain_mm": round(float(np.sum(hyetograph)), 1),
                "tailwater_peak_m": round(float(tailwater_peak[m]), 2),
                "peak_flow_cms": round(float(np.max(flow_cms)), 1),
                "peak_stage_m": round(pk_stage, 3),
                "exceeds_freeboard": bool(pk_stage >= freeboard_limit_m),
                "exceeds_crest": bool(pk_stage >= levee_crest_m),
            }
        )

    p10 = np.percentile(stage_ensemble, 10, axis=0)
    p50 = np.percentile(stage_ensemble, 50, axis=0)
    p90 = np.percentile(stage_ensemble, 90, axis=0)
    p99 = np.percentile(stage_ensemble, 99, axis=0)
    p50_flow = np.percentile(flow_ensemble, 50, axis=0)

    peak_stages = np.max(stage_ensemble, axis=1)
    freeboard_exceedance_prob = float(np.mean(peak_stages >= freeboard_limit_m))
    crest_overtopping_prob = float(np.mean(peak_stages >= levee_crest_m))

    envelope_df = pd.DataFrame(
        {
            "time_hr": time_hr,
            "p10_stage_m": np.round(p10, 3),
            "p50_stage_m": np.round(p50, 3),
            "p90_stage_m": np.round(p90, 3),
            "p99_stage_m": np.round(p99, 3),
            "p50_flow_cms": np.round(p50_flow, 1),
            "freeboard_limit_m": freeboard_limit_m,
            "levee_crest_m": levee_crest_m,
        }
    )
    forcings_df = pd.DataFrame(forcing_rows)

    return {
        "time_hr": time_hr,
        "stage_ensemble": stage_ensemble,
        "flow_ensemble": flow_ensemble,
        "p10_stage_m": p10,
        "p50_stage_m": p50,
        "p90_stage_m": p90,
        "p99_stage_m": p99,
        "peak_stages_m": peak_stages,
        "envelope_df": envelope_df,
        "forcings_df": forcings_df,
        "levee_crest_m": levee_crest_m,
        "freeboard_m": freeboard_m,
        "freeboard_limit_m": freeboard_limit_m,
        "freeboard_exceedance_prob": round(freeboard_exceedance_prob, 4),
        "crest_overtopping_prob": round(crest_overtopping_prob, 4),
        "correlation_rho": rho,
        "n_members": int(n_members),
        "rain_scale": float(rain_scale),
        "tailwater_m": float(tailwater_m),
    }


__all__ = [
    "train_mass_balance_pinn_vs_mlp",
    "train_hybrid_scscn_residual_model",
    "simulate_compound_flood_ensemble",
]
