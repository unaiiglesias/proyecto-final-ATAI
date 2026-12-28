"""One figure per noisy variant: its seeds next to the seeds of its epsilon-greedy version.

Reads the per-seed results written by benchmark.py and saves <noisy variant>.png in <results dir>/per-variant/.
Each figure shows the training curve of every seed (100-episode moving average, as in the notebooks) of the
epsilon-greedy and the noisy version on the same scale, and the test score of every seed.

Usage: uv run python src/benchmark/plot_noisy.py [results dir]
(default results dir: results/MinAtar-Breakout-v1_300000frames)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WINDOW = 100  # Moving average of the last 100 episodes, as in the notebooks


def moving_average(x, w=WINDOW):
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def load(variant_dir):
    return [json.loads(f.read_text()) for f in sorted(variant_dir.glob("seed_*.json"), key=lambda p: int(p.stem[5:]))]


def draw(ax, runs, color, label):
    grid = np.linspace(0, runs[0]["frames"], 300)
    curves = []
    for r in runs:
        frames = [e[0] for e in r["train_episodes"]]
        returns = [e[1] for e in r["train_episodes"]]
        curve = moving_average(returns)
        ax.plot(frames, curve, color=color, alpha=0.25, linewidth=0.8)
        curves.append(np.interp(grid, frames, curve, left=np.nan))
    ax.plot(grid, np.nanmean(curves, axis=0), color=color, linewidth=2.2, label=f"{label} (mean of {len(runs)} seeds)")


def main():
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results/MinAtar-Breakout-v1_300000frames")
    out = results / "per-variant"
    out.mkdir(parents=True, exist_ok=True)
    for noisy_dir in sorted(results.glob("noisy-*")):
        base = noisy_dir.name.removeprefix("noisy-")
        noisy, eps = load(noisy_dir), load(results / base)
        if len(noisy) < 10:
            print(f"skip {noisy_dir.name}: {len(noisy)} seeds")
            continue

        fig, (ax_eps, ax_noisy, ax_test) = plt.subplots(
            1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.6]}
        )
        draw(ax_eps, eps, "C0", base)
        draw(ax_noisy, noisy, "C3", noisy_dir.name)
        top = max(ax_eps.get_ylim()[1], ax_noisy.get_ylim()[1])
        for ax, name in ((ax_eps, f"{base} (epsilon-greedy)"), (ax_noisy, noisy_dir.name)):
            ax.set(title=f"{name}: one thin line per seed", xlabel="frame",
                   ylabel=f"training return ({WINDOW}-episode average)", ylim=(0, top))
            ax.legend(loc="upper left")

        for i, (runs, name, color) in enumerate(((eps, base, "C0"), (noisy, noisy_dir.name, "C3"))):
            scores = {r["seed"]: np.mean(r["test_returns"]) for r in runs}
            ax_test.scatter([i] * len(scores), list(scores.values()), color=color, alpha=0.7)
            for seed, s in scores.items():
                ax_test.annotate(str(seed), (i, s), xytext=(6, -3), textcoords="offset points", fontsize=7)
            m = np.mean(list(scores.values()))
            ax_test.hlines(m, i - 0.25, i + 0.25, color=color)
        ax_test.set(xticks=[0, 1], xticklabels=[base, noisy_dir.name], xlim=(-0.6, 1.6),
                    title="Test score per seed (number = seed)", ylabel="return (100 test episodes)")

        fig.suptitle(f"MinAtar Breakout, 300k frames: {noisy_dir.name} vs {base}")
        fig.tight_layout()
        path = out / f"{noisy_dir.name}.png"
        fig.savefig(path, dpi=100)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
