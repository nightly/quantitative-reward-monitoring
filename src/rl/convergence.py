import numpy as np 

def has_converged(rewards, window_size=100, threshold=0.1):
    """
    Checks reward convergence over two consecutive windows of size `window_size`.
    If the average reward does not improve more than `threshold`, we say it has converged.
    However, if either window's average is negative, we avoid declaring convergence.
    """
    if len(rewards) < 2 * window_size:
        return False
    
    recent_rewards = rewards[-window_size:]
    past_rewards = rewards[-2 * window_size : -window_size]
    recent_avg = np.mean(recent_rewards)
    past_avg = np.mean(past_rewards)
    
    # Avoid convergence if either window has a negative average reward.
    if recent_avg < 0 or past_avg < 0:
        return False

    avg_change = recent_avg - past_avg
    return avg_change < threshold

def has_converged_ema(
    rewards,
    window_size=32,
    beta=None,                 # if None, derived from window_size (EMA span)
    rel_tol=0.01,
    abs_tol=None,
    patience=5,
    min_mean=None,
    allow_negative=True,
    noise_adapt=True,          # adapt rel_tol to recent noise
    min_rel_tol=0.002,         # clamp so it's not too lenient/strict
    max_rel_tol=0.02,
):
    if len(rewards) < window_size:
        return False

    # derive beta from EMA span if not provided: alpha = 2/(span+1), beta = 1-alpha
    if beta is None:
        alpha = 2.0 / (window_size + 1.0)
        beta = 1.0 - alpha

    # ---- streaming EMA ----
    ema = None
    emas = []
    for r in rewards:
        ema = r if ema is None else beta * ema + (1 - beta) * r
        emas.append(ema)
    emas = np.asarray(emas)

    # ---- evaluate every window_size steps ----
    checkpoints = emas[window_size - 1 :: window_size]
    if len(checkpoints) < patience + 1:
        return False

    # ---- optional guards ----
    latest = checkpoints[-1]
    if not allow_negative and latest < 0:
        return False
    if min_mean is not None and latest < min_mean:
        return False

    # ---- optionally adapt rel_tol to recent noise ----
    if noise_adapt and rel_tol is not None and len(checkpoints) >= 4:
        recent = np.diff(checkpoints[-4:])  # last 3 deltas
        # robust scale ~ 1.4826 * MAD (avoid div-by-zero later)
        mad = np.median(np.abs(recent - np.median(recent))) + 1e-12
        noise_scale = 1.4826 * mad
        # scale tolerance relative to current level (scale-free)
        level = max(1e-12, abs(checkpoints[-2]))
        rel_from_noise = noise_scale / level
        rel_tol = float(np.clip(rel_from_noise, min_rel_tol, max_rel_tol))

    # ---- plateau test ----
    def improved(a, b):
        if rel_tol is not None:
            return (a - b) / max(1e-12, abs(b)) >= rel_tol
        else:
            if abs_tol is None:
                raise ValueError("abs_tol must be set when rel_tol is None")
            return (a - b) >= abs_tol

    no_improve = 0
    for i in range(len(checkpoints) - 1, 0, -1):
        if not improved(checkpoints[i], checkpoints[i - 1]):
            no_improve += 1
        else:
            break

    return no_improve >= patience


def has_converged_blocks(
    rewards,
    K=20,          # episodes per checkpoint
    W=10,          # lookback checkpoints (>=3)
    ci_rel_tau=0.03,
    slope_alpha=0.05,   # test slope == 0 at (1 - alpha)
    min_mean=None,
    allow_negative=True,
):
    r = np.asarray(rewards, dtype=float)
    r = r[np.isfinite(r)]
    n = (len(r) // K) * K
    if n < K * (W + 1) or K < 2 or W < 3:
        return False, {"reason":"not_enough_data", "n":int(n), "K":int(K), "W":int(W)}

    blocks = r[-n:].reshape(-1, K)
    means  = blocks.mean(axis=1)
    stds   = blocks.std(axis=1, ddof=1)

    y = means[-W:]            # last W checkpoint means
    s = stds[-W:]
    latest = float(y[-1])

    if not allow_negative and latest < 0:
        return False, {"reason":"neg_level", "latest":latest}
    if min_mean is not None and latest < min_mean:
        return False, {"reason":"below_min_mean", "latest":latest, "min_mean":float(min_mean)}

    # Robust scale (for relative thresholds / safety near 0)
    def _mad(x):
        m = np.median(x); return np.median(np.abs(x - m)) + 1e-8
    r_scale = _mad(means)
    level = max(abs(latest), r_scale)

    # --- (1) Flat trend via t-test on slope ---
    x = np.arange(W, dtype=float)
    x_mean = x.mean()
    Sxx = np.sum((x - x_mean)**2)
    b1 = np.polyfit(x, y, 1)[0]                        # slope
    y_hat = (b1 * (x - x_mean)) + y.mean()
    resid = y - y_hat
    sigma2 = np.sum(resid**2) / (W - 2)
    se_b1 = np.sqrt(sigma2 / Sxx)
    t_stat = 0.0 if se_b1 == 0 else b1 / se_b1

    # t critical (approx) without SciPy; good enough for W>=6
    # Use normal for W>30, else a small-sample inflation.
    df = W - 2
    if df > 30:
        tcrit = 1.96
    elif df >= 8:
        tcrit = 2.26  # ~ df=8–10
    else:
        tcrit = 2.57  # ~ df=4–6
    trend_ok = abs(t_stat) < tcrit

    # --- (2) Tight uncertainty over the window (per-block mean CIs) ---
    se_block = s / np.sqrt(K)
    # tcrit for block mean: use same heuristic; df=K-1
    if K - 1 > 30:
        tcrit_block = 1.96
    elif K - 1 >= 8:
        tcrit_block = 2.26
    else:
        tcrit_block = 2.57
    ci_width = 2 * tcrit_block * se_block
    rel_ci = float(np.mean(ci_width / level))
    ci_ok = rel_ci <= ci_rel_tau

    passed = bool(trend_ok and ci_ok)
    info = dict(
        passed=passed,
        slope=float(b1), t_stat=float(t_stat), tcrit=float(tcrit),
        rel_ci=float(rel_ci), ci_rel_tau=float(ci_rel_tau),
        latest=latest, K=int(K), W=int(W),
        r_scale=float(r_scale), level=float(level),
        trend_ok=bool(trend_ok), ci_ok=bool(ci_ok),
    )
    return passed
    # return passed, info