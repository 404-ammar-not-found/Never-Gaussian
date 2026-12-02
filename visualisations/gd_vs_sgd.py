"""Figure 1.1: GD against mini-batch SGD on least squares, by wall-clock time.

N = 10^6 points, 20 features, condition number 100. SGD (B = 16, eta = 0.05)
reaches excess loss 1e-2 sooner, then fluctuates around the optimum while GD
keeps converging. Each method runs for a fixed wall-clock budget, so the
timings (not the data) vary from machine to machine.

Run: make figures (from the repository root)  ->  figures/gd_vs_sgd.png
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

N_SAMPLES = 1_000_000
N_FEATURES = 20
NOISE_STD = 0.5
CONDITION_NUMBER = 100

TOLERANCE = 1e-2  # Reference line only; does not stop training
MAX_RUNTIME_SECONDS = 5.0

GD_MAX_STEPS = 1000
SGD_MAX_STEPS = 10_000_000
SGD_BATCH = 16
SGD_STEP = 0.05
SGD_RECORD_EVERY = 500
SEED = 0


def make_data(rng):
    scales = np.logspace(
        0, -0.5 * np.log10(CONDITION_NUMBER), N_FEATURES
    )
    x = rng.standard_normal((N_SAMPLES, N_FEATURES)) * scales
    w_true = rng.standard_normal(N_FEATURES)
    y = x @ w_true + NOISE_STD * rng.standard_normal(N_SAMPLES)
    w_star = np.linalg.lstsq(x, y, rcond=None)[0]
    return x, y, w_star


def loss(w, x, y):
    return 0.5 * np.mean((x @ w - y) ** 2)


def run_gd(x, y, best_loss):
    n = len(y)
    step = 1 / np.linalg.eigvalsh(x.T @ x / n).max()
    w = np.zeros(x.shape[1])

    times = [0.0]
    losses = [loss(w, x, y) - best_loss]
    start_total = time.perf_counter()
    steps = 0

    while steps < GD_MAX_STEPS:
        if time.perf_counter() - start_total >= MAX_RUNTIME_SECONDS:
            break

        w -= step * x.T @ (x @ w - y) / n
        steps += 1

        excess = loss(w, x, y) - best_loss
        times.append(time.perf_counter() - start_total)
        losses.append(excess)

    return w, times, losses, steps


def run_sgd(x, y, best_loss, rng):
    n = len(y)
    w = np.zeros(x.shape[1])

    times = [0.0]
    losses = [loss(w, x, y) - best_loss]
    start_total = time.perf_counter()
    steps = 0

    while steps < SGD_MAX_STEPS:
        if time.perf_counter() - start_total >= MAX_RUNTIME_SECONDS:
            break

        i = rng.integers(n, size=SGD_BATCH)
        xb = x[i]
        w -= SGD_STEP * xb.T @ (xb @ w - y[i]) / SGD_BATCH
        steps += 1

        if steps % SGD_RECORD_EVERY == 0:
            excess = loss(w, x, y) - best_loss
            times.append(time.perf_counter() - start_total)
            losses.append(excess)

    # Always record the final state
    excess = loss(w, x, y) - best_loss
    elapsed = time.perf_counter() - start_total

    if not times or times[-1] != elapsed:
        times.append(elapsed)
        losses.append(excess)

    return w, times, losses, steps


def main():
    rng = np.random.default_rng(SEED)
    x, y, w_star = make_data(rng)

    best_loss = loss(w_star, x, y)

    print("Running Gradient Descent...")
    gd_w, gd_times, gd_losses, gd_steps = run_gd(
        x, y, best_loss
    )

    print(f"Running mini-batch SGD (batch size {SGD_BATCH})...")
    sgd_w, sgd_times, sgd_losses, sgd_steps = run_sgd(
        x, y, best_loss, rng
    )

    plt.rcParams["font.size"] = 12  # printed at 0.75 of its width
    fig, ax = plt.subplots(figsize=(6, 3.4))

    ax.semilogy(gd_times, gd_losses, label="Gradient Descent")
    ax.semilogy(sgd_times, sgd_losses, label=f"Mini-batch SGD ($B = {SGD_BATCH}$)")

    ax.axhline(
        TOLERANCE,
        color="grey",
        linestyle=":",
        linewidth=1
    )

    ax.set_xlabel("Wall-clock time (seconds)")
    ax.set_ylabel("Excess loss")
    ax.legend()

    fig.tight_layout()

    output = Path(__file__).parent / "figures" / "gd_vs_sgd.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=300)

    cross = [next(t for t, l in zip(ts, ls) if l < TOLERANCE)
             for ts, ls in ((gd_times, gd_losses), (sgd_times, sgd_losses))]
    print(f"Time to excess loss {TOLERANCE:g}: GD {cross[0]:.3f}s, "
          f"SGD {cross[1]:.3f}s, ratio {cross[0] / cross[1]:.0f}")
    print(f"\nRuntime target: {MAX_RUNTIME_SECONDS:.1f}s per method")
    print(f"Tolerance reference: {TOLERANCE:g}")

    print(
        f"GD:  {gd_steps} steps, {gd_times[-1]:.3f}s, "
        f"excess loss {gd_losses[-1]:.2e}"
    )

    print(
        f"SGD: {sgd_steps} steps, {sgd_times[-1]:.3f}s, "
        f"excess loss {sgd_losses[-1]:.2e}"
    )

    print(f"GD parameter distance:  {np.linalg.norm(gd_w - w_star):.2e}")
    print(f"SGD parameter distance: {np.linalg.norm(sgd_w - w_star):.2e}")

    print(output)


if __name__ == "__main__":
    main()
