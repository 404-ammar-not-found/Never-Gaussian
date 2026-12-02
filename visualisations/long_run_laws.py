"""Long-run distributions of constant-step mini-batch SGD: never Gaussian.

Batches of size B are drawn with replacement. The toy problem fits y = w x
to points with x^2 = 1; a fraction p of them prefer slope 3 and the rest
prefer slope 1. One step on the error X = w - w* is X <- (1-eta) X + eta c,
where c = 2 (K / B - p) and K ~ Binomial(B, p) counts the batch's outliers.

figures/fractals.png     top row B = 1 (balanced data): nearly Gaussian,
                         uniform, Cantor set, Sierpinski triangle. Bottom
                         row B = 16: balanced data is nearly Gaussian at
                         eta = 1/2 but a fractal comb at eta = 0.95; with
                         one outlier in 32 the law is skewed.
figures/heavy_tails.png  heavy power-law tails: simulated tail against
                         Kesten's prediction, and the tail index across eta
                         for several batch sizes.
figures/singular.png     singular at the golden-ratio step size (B = 1):
                         the Fourier transform never decays.
figures/lumpy.png        zooming into the histogram: smooth at eta = 0.37,
                         spiky at every scale at the golden ratio.
figures/poster_hero.png  poster version: skewed, Cantor set, Sierpinski.

Run: make figures (from the repository root). Checks: test_theory.py.
"""
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NAVY, RED, GREY = "#2F5D8C", "#D55E00", "#555555"
PHI = (1 + 5 ** 0.5) / 2
SEED = 0
FIGURES = Path(__file__).parent / "figures"

BATCH = 16  # the running mini-batch example
P_OUTLIER = 1 / 32  # one point in 32 prefers the other slope

# Heavy-tail data set for y = w a: 80% of points have a^2 = 1, 20% have
# a^2 = 5, and every residual r = y - a w* is +1 or -1 (so m(a r) = 0).
P_BIG = 0.2  # fraction of points with a^2 = 5
TAIL_ETA = 1.1


def toy_sgd(eta, n_chains, rng, batch=1, p=0.5, tol=1e-6):
    """Run X <- (1 - eta) X + eta c on many independent chains.

    c = 2 (K / batch - p) with K ~ Binomial(batch, p); for p = 1/2 and
    batch = 1 this is c = +-1. Runs until the starting point's influence
    |1 - eta|^k is below tol, so the values are long-run samples.
    """
    steps = int(np.ceil(np.log(tol) / np.log(abs(1 - eta))))
    x = np.zeros(n_chains)
    for _ in range(steps):
        c = 2 * (rng.binomial(batch, p, n_chains) / batch - p)
        x = (1 - eta) * x + eta * c
    return x


def toy_skewness(eta, batch, p):
    """Exact skewness of the long-run error of toy_sgd."""
    shape = np.sqrt(eta) * (2 - eta) ** 1.5 / (3 - 3 * eta + eta ** 2)
    return shape * (1 - 2 * p) / np.sqrt(batch * p * (1 - p))


def affine_sgd(eta, n_chains, steps, rng, batch=1):
    """Run X <- A X + B for the heavy-tail data set on many chains.

    A = 1 - eta mean(a^2) and B = eta mean(a r), averaged over a batch.
    Only the counts matter: K big points (a = sqrt 5), and the number of
    r = +1 among the big and the small points.
    """
    x = np.zeros(n_chains)
    for _ in range(steps):
        big = rng.binomial(batch, P_BIG, n_chains)
        small = batch - big
        signs_big = 2 * rng.binomial(big, 0.5) - big
        signs_small = 2 * rng.binomial(small, 0.5) - small
        a_sq_mean = (small + 5 * big) / batch
        ar_mean = (signs_small + np.sqrt(5) * signs_big) / batch
        x = (1 - eta * a_sq_mean) * x + eta * ar_mean
    return x


def kesten_alpha(eta, batch=1):
    """Tail index alpha solving E|A|^alpha = 1, A = 1 - eta mean(a^2).

    The number K of big points (a^2 = 5) in a batch is Binomial(batch,
    P_BIG). Returns inf if no step stretches (bounded law) and nan if
    stretching wins on average (SGD blows up).
    """
    k = np.arange(batch + 1)
    weights = np.array([comb(batch, j) * P_BIG ** j
                        * (1 - P_BIG) ** (batch - j) for j in k])
    multipliers = np.abs(1 - eta * (1 + 4 * k / batch))
    if multipliers.max() <= 1:
        return np.inf
    with np.errstate(divide="ignore"):
        if np.sum(weights * np.log(multipliers)) >= 0:
            return np.nan

    def excess(alpha):
        return np.sum(weights * multipliers ** alpha) - 1

    low, high = 1e-9, 1.0
    while excess(high) < 0:
        low, high = high, 2 * high
    for _ in range(60):  # bisection
        mid = (low + high) / 2
        low, high = (mid, high) if excess(mid) < 0 else (low, mid)
    return (low + high) / 2


def hill_estimate(x, fraction=0.01):
    """Hill estimator of the tail index from the largest values of |x|."""
    tail = np.sort(np.abs(x))[::-1]
    k = int(fraction * len(x))
    return 1 / np.mean(np.log(tail[:k] / tail[k]))


def fourier_transform(eta, t):
    """Exact |characteristic function| of the B = 1 balanced law at t.

    nu_hat(t) = prod_k cos(eta (1 - eta)^k t), truncated once the
    arguments are so small that the remaining factors equal 1.
    """
    n_terms = int(np.ceil(np.log(1e-9 / (eta * t.max())) / np.log(1 - eta)))
    k = np.arange(n_terms)[:, None]
    return np.abs(np.prod(np.cos(eta * (1 - eta) ** k * t), axis=0))


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def gaussian(ax, x, label=None):
    """Overlay a Gaussian with the same mean and variance as x."""
    grid = np.linspace(x.min(), x.max(), 400)
    mean, var = x.mean(), x.var()
    return ax.plot(grid, np.exp(-(grid - mean) ** 2 / (2 * var))
                   / np.sqrt(2 * np.pi * var), "C1", label=label)[0]


def chaos_game(eta, batch, rng, n_samples=10 ** 6):
    """Long-run samples of SGD on three corners c_i, loss |w - c_i|^2 / 2.

    One step is w <- (1 - eta) w + eta t, with t the mean of the batch's
    corners. Unrolled, w = sum_k eta (1 - eta)^k t_k; terms past
    (1 - eta)^k < 1e-6 are invisible, so the sum is truncated there.
    """
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    w = np.zeros((n_samples, 2))
    for k in range(int(np.ceil(np.log(1e-6) / np.log(1 - eta)))):
        counts = rng.multinomial(batch, [1 / 3] * 3, size=n_samples)
        w += eta * (1 - eta) ** k * (counts @ corners) / batch
    return corners, w


@plt.rc_context({"font.size": 11})  # 8.5 in printed at 6.3 in
def plot_fractals(rng):
    """Rows: batch size. Columns: from nearly Gaussian to fractal."""
    fig, axes = plt.subplots(2, 4, figsize=(8.5, 5.6))
    # (row, column): (step size, outlier share p, title)
    panels = {
        (0, 0): (0.05, 0.5, r"$B = 1$, $\eta = 0.05$"),
        (0, 1): (0.5, 0.5, r"$B = 1$, $\eta = 1/2$: uniform"),
        (0, 2): (2 / 3, 0.5, r"$B = 1$, $\eta = 2/3$: Cantor"),
        (1, 0): (0.5, 0.5, r"$B = 16$, $\eta = 1/2$"),
        (1, 1): (0.5, P_OUTLIER, r"$B = 16$, $\eta = 1/2$, 1 outlier"),
        (1, 2): (0.95, 0.5, r"$B = 16$, $\eta = 0.95$: comb"),
    }
    letters = iter("abcdefgh")
    for row, batch in enumerate((1, BATCH)):
        for col in range(3):
            ax = axes[row, col]
            eta, p, title = panels[row, col]
            x = toy_sgd(eta, 10 ** 6, rng, batch, p)
            bins = 3 ** 6 if (row, col) == (0, 2) else 400
            ax.hist(x, bins=bins, density=True)
            if (row, col) != (0, 2):
                line = gaussian(ax, x, "Gaussian, same variance")
            ax.set_title(f"({next(letters)}) {title}", fontsize="small")
            ax.set_xlabel("error $X$")
            ax.set_yticks([])

        # Column 4: SGD on three data points (the corners of a triangle).
        ax = axes[row, 3]
        eta = 0.5 if batch == 1 else 0.95
        corners, w = chaos_game(eta, batch, rng)
        centre = corners.mean(axis=0)
        ax.plot(*w.T, ",", rasterized=True)
        star, = ax.plot(*centre, "r*", markersize=8, label="optimum $w^*$")
        ax.set_title(f"({next(letters)}) $B = {batch}$, $\\eta = "
                     f"{'1/2' if batch == 1 else '0.95'}$: 3 points",
                     fontsize="small")
        ax.set_xlabel("weight $w_1$")
        ax.set_ylabel("weight $w_2$")
        ax.set_aspect("equal")

    # Zoom in on the B = 16 optimum: it sits in a gap between the pieces.
    zoom = axes[1, 3].inset_axes([0.62, 0.62, 0.36, 0.36])
    near = np.abs(w - centre).max(axis=1) < 0.06
    zoom.plot(*w[near].T, ",", rasterized=True)
    zoom.plot(*centre, "r*", markersize=6)
    zoom.set(xlim=centre[0] + np.array([-0.06, 0.06]),
             ylim=centre[1] + np.array([-0.06, 0.06]),
             xticks=[], yticks=[], aspect="equal")

    fig.legend(handles=[line, star], loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "fractals.png", dpi=300)


# STIX matches the poster's Times text and ships with matplotlib.
SERIF = {"font.family": "STIXGeneral", "mathtext.fontset": "stix"}
POSTER_STYLE = {"font.size": 22, "axes.titlesize": 24, **SERIF}


@plt.rc_context({**SERIF, "font.size": 11})
def plot_poster_hero(rng):
    """Three panels for the poster."""
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4))

    # (a) skewed: one outlier in 32, batches of 16.
    x = toy_sgd(0.5, 10 ** 6, rng, BATCH, P_OUTLIER)
    grid = np.linspace(x.min(), x.max(), 400)
    axes[0].hist(x, bins=48, density=True, label="SGD")
    axes[0].plot(grid, np.exp(-grid ** 2 / (2 * x.var()))
                 / np.sqrt(2 * np.pi * x.var()), label="Gaussian,\nsame variance")
    axes[0].set_yscale("log")  # the tail the Gaussian misses
    axes[0].set_ylim(1e-3, 300)  # headroom for the legend
    axes[0].set_xlim(right=0.32)
    axes[0].set_title(r"(a) 1 outlier in 32, $B = 16$, $\eta = 1/2$")
    axes[0].set_xlabel("error $X = w - w^*$")
    axes[0].set_ylabel("frequency density")  # singular law: a histogram, no pdf
    axes[0].legend(loc="upper right", frameon=False, fontsize="small")

    # (b) Cantor set: the optimum X = 0 sits in the middle gap.
    x = toy_sgd(2 / 3, 10 ** 6, rng)
    axes[1].hist(x, bins=3 ** 6, density=True)
    axes[1].plot(0, 0, "r*", markersize=12, clip_on=False)
    axes[1].set_title(r"(b) $B = 1$, $\eta = 2/3$: Cantor set")
    axes[1].set_xlabel("error $X = w - w^*$")
    axes[1].set_ylabel("frequency density")

    # (c) Sierpinski triangle: SGD on three points, eta = 1/2.
    corners, w = chaos_game(0.5, 1, rng)
    axes[2].plot(*w.T, ",", rasterized=True)
    axes[2].plot([], [], "o", color="C0", markersize=4,
                 label="one run")  # legend proxy
    axes[2].plot(*corners.mean(axis=0), "r*", markersize=12,
                 label="optimum")
    axes[2].set_title(r"(c) 3 points, $B = 1$, $\eta = 1/2$")
    axes[2].set_xlabel("weight $w_1$")
    axes[2].set_ylabel("weight $w_2$")
    # Same box size as (a) and (b): stretch the limits, not the box.
    axes[2].set_aspect("equal", adjustable="datalim")
    axes[2].legend(loc="upper left", bbox_to_anchor=(-0.04, 1.03),
                   frameon=False, fontsize="small")  # empty corner

    fig.tight_layout()
    fig.savefig(FIGURES / "poster_hero.png", dpi=300)


def plot_poster_lumpy(rng):
    """Poster version of plot_lumpy: zoom x1 and x100 only, big text."""
    golden = 1 - 1 / PHI
    windows = ((0, 1), (0.1, 0.01))
    with plt.rc_context(POSTER_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 4.6))
        for row, eta, label in ((0, 0.37, "smooth\n$\\eta = 0.37$"),
                                (1, 1 - 1 / PHI,
                                 "jagged\ngolden $\\eta$")):
            x = toy_sgd(eta, 10 ** 7, rng)
            for col, (centre, half) in enumerate(windows):
                ax = axes[row, col]
                inside = x[np.abs(x - centre) < half]
                ax.hist(inside, bins=80, color=NAVY)
                if col == 0:
                    ax.axvspan(0.09, 0.11, color=RED,  # the x100 window
                               alpha=0.6, lw=0)
                    ax.set_ylabel(label)
                ax.set(yticks=[], xticks=[centre - half, centre + half])
                if row == 0:
                    ax.set_title(f"zoom $\\times{round(1 / half)}$")
                clean(ax)
        fig.tight_layout()
        fig.savefig(FIGURES / "poster_lumpy.png", dpi=300)


def plot_poster_tails(rng):
    """Log-log tail of the heavy-tailed example against a Gaussian."""
    with plt.rc_context(POSTER_STYLE):
        fig, ax = plt.subplots(figsize=(10.4, 3.9))
        x = np.sort(np.abs(affine_sgd(TAIL_ETA, 2 * 10 ** 5, 2000, rng,
                                      BATCH)))
        survival = 1 - np.arange(len(x)) / len(x)
        ax.loglog(x, survival, color=NAVY, lw=4, label="SGD")
        scale = np.subtract(*np.quantile(x, [0.75, 0.25])) / 1.349
        normal = np.sort(np.abs(rng.normal(0, scale, len(x))))
        ax.loglog(normal, survival, color=GREY, lw=3, ls="--",
                  label="Gaussian")
        alpha = kesten_alpha(TAIL_ETA, BATCH)
        anchor = np.quantile(x, 0.99)
        grid = np.geomspace(1e2, 1e4, 50)
        # Reference slope, shifted up x3 so it does not hide the data.
        ref = 3 * 0.01 * (grid / anchor) ** -alpha
        ax.loglog(grid, ref, color=RED, lw=3, ls="--")
        ax.annotate(rf"slope $-\alpha$, $\alpha \approx {alpha:.1f}$",
                    (grid[20], ref[20]), xytext=(10, 12),
                    textcoords="offset points", color=RED, fontsize=26)
        ax.set(xlabel="distance from optimum $x$",
               ylabel=r"$P(|X| > x)$", ylim=(1 / len(x), 1.5),
               xlim=(1e-2, None))
        ax.legend(frameon=False, loc="upper right")
        clean(ax)
        fig.tight_layout()
        fig.savefig(FIGURES / "poster_tails.png", dpi=300)


def plot_heavy_tails(rng):  # drawn at the printed width, 6.3 in
    fig, (ax_tail, ax_alpha) = plt.subplots(1, 2, figsize=(6.3, 2.9))

    # (a) Survival function P(|X| > x) on log-log axes.
    x = np.abs(affine_sgd(TAIL_ETA, 10 ** 6, 2000, rng, BATCH))
    x.sort()
    survival = 1 - np.arange(len(x)) / len(x)
    ax_tail.loglog(x, survival, label="SGD (simulated)")
    alpha = kesten_alpha(TAIL_ETA, BATCH)
    anchor = np.quantile(x, 0.99)
    grid = np.geomspace(anchor, x.max(), 50)
    ax_tail.loglog(grid, 0.01 * (grid / anchor) ** -alpha, "--",
                   label=rf"Kesten: slope $-{alpha:.2f}$")
    # Gaussian with the same interquartile range, for comparison.
    scale = np.subtract(*np.quantile(x, [0.75, 0.25])) / 1.349
    normal = np.sort(np.abs(rng.normal(0, scale, len(x))))
    ax_tail.loglog(normal, survival, label="Gaussian")
    ax_tail.set(xlabel="$x$", ylabel=r"$P(|X| > x)$",
                ylim=(1 / len(x), 1.5), xlim=(1e-3, None),
                title=rf"(a) tail, $B = {BATCH}$, $\eta = {TAIL_ETA}$")
    ax_tail.legend(fontsize="small")

    # (b) Tail index against step size, for several batch sizes.
    etas = np.linspace(0.01, 2.2, 600)
    for batch in (1, 4, 16, 64):
        alphas = np.array([kesten_alpha(e, batch) for e in etas])
        ax_alpha.plot(etas, np.where(np.isfinite(alphas), alphas, np.nan),
                      label=rf"$B = {batch}$")
    sim_etas = (1.0, 1.05, 1.1, 1.15)
    sim = [hill_estimate(affine_sgd(e, 2 * 10 ** 5, 2000, rng, BATCH))
           for e in sim_etas]
    ax_alpha.plot(sim_etas, sim, "ko", label=rf"Hill, $B = {BATCH}$")
    ax_alpha.axhline(2, color="k", ls=":")
    ax_alpha.text(1.5, 2.3, r"below: infinite variance", fontsize="small")
    ax_alpha.set(xlabel=r"step size $\eta$", ylabel=r"tail index $\alpha$",
                 ylim=(0, 8), xlim=(etas[0], etas[-1]),
                 title="(b) Kesten's $\\alpha$")
    ax_alpha.legend(fontsize="small")

    fig.tight_layout()
    fig.savefig(FIGURES / "heavy_tails.png", dpi=300)


@plt.rc_context({"font.size": 12})  # printed at 0.75 of its width
def plot_singular():
    """Largest |nu_hat| in each window of t, golden vs a nearby step size.

    The Fourier transform oscillates wildly, so we plot its envelope: by
    Riemann-Lebesgue it must tend to 0 if the law has a density.
    """
    golden = 1 - 1 / PHI
    other = 0.37
    # Peaks have width of order 1 in t, so sample finely.
    t = np.arange(1, 3e4, 0.05)
    edges = np.geomspace(t[0], t[-1], 60)
    window = np.digitize(t, edges)
    fig, ax = plt.subplots(figsize=(6, 3.6))

    for eta, label in ((other, rf"$\eta = {other}$: appears to decay"),
                       (golden, r"$\eta = 1 - 1/\varphi$ (golden): "
                        "does not decay")):
        nu = fourier_transform(eta, t)
        peaks = [nu[window == w].max() for w in range(1, len(edges))]
        ax.loglog(edges[1:], peaks, ".-", label=label)

    t_peaks = np.pi * PHI ** np.arange(1, 40) / golden
    t_peaks = t_peaks[t_peaks <= t[-1]]
    ax.loglog(t_peaks, fourier_transform(golden, t_peaks), "ko",
              label=r"golden at $t = \pi\varphi^n/\eta$")
    ax.set(xlabel="frequency $t$",
           ylabel=r"largest $|\hat\nu_\eta|$ near $t$")
    ax.legend(loc="lower left", fontsize="small")

    fig.savefig(FIGURES / "singular.png", dpi=300, bbox_inches="tight")


@plt.rc_context({"font.size": 11})  # 8 in printed at 6.3 in
def plot_lumpy(rng):
    """Zoom into the B = 1 histogram: a density flattens, a singular law
    stays spiky at every scale."""
    golden = 1 - 1 / PHI
    # (centre, half-width) of each zoom window; each is 10x the last.
    windows = ((0, 1), (0.1, 0.1), (0.1, 0.01))
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.4))
    for row, eta, label in ((0, 0.37, r"$\eta = 0.37$: looks smooth"),
                            (1, golden, r"golden $\eta$: no density")):
        x = toy_sgd(eta, 10 ** 7, rng)
        for col, (centre, half) in enumerate(windows):
            ax = axes[row, col]
            inside = x[np.abs(x - centre) < half]
            ax.hist(inside, bins=200,
                    weights=np.full(len(inside), 200 / (2 * half * len(x))))
            if col < 2:  # shade the window shown in the next panel
                nxt_centre, nxt_half = windows[col + 1]
                ax.axvspan(nxt_centre - nxt_half, nxt_centre + nxt_half,
                           color="C1", alpha=0.4, lw=0)
            ax.set_title(f"{label}, zoom $\\times {round(1 / half)}$",
                         fontsize="small")
            ax.set_xlabel("error $X$")
            ax.set_yticks([])
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    fig.tight_layout()
    fig.savefig(FIGURES / "lumpy.png", dpi=300)


def main():
    FIGURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    plot_fractals(rng)
    plot_heavy_tails(rng)
    plot_singular()
    plot_lumpy(rng)
    plot_poster_hero(rng)
    plot_poster_lumpy(rng)
    plot_poster_tails(rng)
    print("wrote fractals, heavy_tails, singular, lumpy, poster_hero to",
          FIGURES)


if __name__ == "__main__":
    main()
