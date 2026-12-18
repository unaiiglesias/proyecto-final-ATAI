"""Train every DQN variant over several seeds and compare them.

Each run (variant x seed) is saved to results/<env>_<frames>frames/<variant>/seed_<n>.json as soon as it
finishes, and runs already saved are skipped, so you can run variants one by one or resume after stopping.

Usage (from the repo root):
    uv run python src/benchmark/benchmark.py run                   # every variant, 10 seeds
    uv run python src/benchmark/benchmark.py run baseline rainbow  # only some variants
    uv run python src/benchmark/benchmark.py report                # table + plot from the saved results
Options: --env (default CartPole-v1), --seeds, --frames, --jobs, --force (redo saved runs)

The agents are copies of the notebook classes, in agents.py. To add a variant, copy its class there
and add it to VARIANTS.
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium
import matplotlib

matplotlib.use("Agg")  # only save plots to files, never open windows
import matplotlib.pyplot as plt
import numpy as np
import torch

from agents import (
    BaselineDQN,
    DoubleDQN,
    DuelingDoubleDQN,
    NStepDQN,
    PERDQN,
    RainbowDQN,
)

VARIANTS = {
    "baseline": BaselineDQN,
    "n-step": NStepDQN,
    "double": DoubleDQN,
    "dueling": DuelingDoubleDQN,
    "per": PERDQN,
    "rainbow": RainbowDQN,
}
RESULTS = Path(
    "results"
)  # relative to where you run the script from: run it from the repo root

# After training, the network is tested on this many episodes with epsilon = 0 (the notebooks' test()
# plays only 1)
TEST_EPISODES = 100

# Training returns are very noisy from one episode to the next, so curves and "solved at frame"
# use the average of the last SMOOTHING episodes
SMOOTHING = 10


# ================================================================== running


def run_one(variant, seed, env_id, frames, out_path):
    """Train one agent, test it on TEST_EPISODES episodes and save everything to out_path."""
    torch.set_num_threads(1)  # several runs go in parallel, one CPU core each

    # Seed every source of randomness so the run can be repeated exactly
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = gymnasium.make(env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    agent = VARIANTS[variant](env.observation_space.shape[0], env.action_space.n)
    if hasattr(
        agent.replay_buffer, "rng"
    ):  # the PER buffers have their own random generator
        agent.replay_buffer.rng = np.random.default_rng(seed)

    start = time.time()
    episodes = agent.train_agent(
        env, num_frames=frames
    )  # [(frame the episode ended at, return), ...]
    train_time = time.time() - start

    # Test: play TEST_EPISODES episodes always taking the best action (epsilon = 0)
    test_returns = []
    for episode in range(TEST_EPISODES):
        state, _ = env.reset(
            seed=1_000_000 + episode
        )  # same test episodes for every run
        total, done = 0.0, False
        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.act(state, 0))
            total += float(reward)
            done = terminated or truncated
        test_returns.append(total)

    result = {
        "variant": variant,
        "seed": seed,
        "env": env_id,
        "frames": frames,
        "reward_threshold": env.spec.reward_threshold,  # return at which gymnasium considers the env solved
        "train_time": train_time,
        "train_episodes": episodes,
        "test_returns": test_returns,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result))
    return result


def cmd_run(args, exp_dir):
    # Every (variant, seed) pair that is not saved yet, or all of them with --force
    todo = []
    for variant in args.variants:
        for seed in range(args.seeds):
            out_path = exp_dir / variant / f"seed_{seed}.json"
            if args.force or not out_path.exists():
                todo.append((variant, seed, args.env, args.frames, out_path))

    if not todo:
        print(
            "Nothing to run: all these runs are already saved (use --force to redo them)."
        )
    else:
        print(f"{len(todo)} runs, {args.jobs} at a time. Results go to {exp_dir}")
        start = time.time()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(run_one, *job) for job in todo]
            for n, job in enumerate(as_completed(jobs), 1):  # in the order they finish
                r = job.result()
                print(
                    f"[{n}/{len(todo)}] {r['variant']:10s} seed {r['seed']}: "
                    f"test {np.mean(r['test_returns']):6.1f}  ({r['train_time']:.0f}s, "
                    f"{(time.time() - start) / 60:.1f} min elapsed)",
                    flush=True,
                )

    cmd_report(args, exp_dir)


# ================================================================== report


def smooth(returns):
    """Each episode's return replaced by the average of it and the SMOOTHING - 1 episodes before it."""
    return np.array(
        [
            np.mean(returns[max(0, i - SMOOTHING + 1) : i + 1])
            for i in range(len(returns))
        ]
    )


def summarize(variant, runs, threshold):
    """One table row for a variant, from all its seeds."""
    test = np.array([np.mean(r["test_returns"]) for r in runs])  # one score per seed

    train_avg, last_100, solved_at = [], [], []
    for r in runs:
        frames = [e[0] for e in r["train_episodes"]]
        returns = np.array([e[1] for e in r["train_episodes"]])
        train_avg.append(returns.mean())
        last_100.append(returns[-100:].mean())
        reached = np.nonzero(smooth(returns) >= threshold)[
            0
        ]  # episodes where the smoothed return >= threshold
        if len(reached):
            solved_at.append(
                frames[reached[0]]
            )  # frame at which that happened for the first time

    return [
        variant,
        len(runs),
        f"{test.mean():.1f} ± {test.std():.1f}",
        f"{test.min():.1f}",
        f"{np.sum(test >= threshold)}/{len(runs)}",
        f"{np.mean(train_avg):.1f}",
        f"{np.mean(last_100):.1f}",
        f"{np.median(solved_at):.0f} ({len(solved_at)}/{len(runs)})"
        if solved_at
        else "never",
        f"{np.mean([r['train_time'] for r in runs]):.0f}s",
    ]


COLUMNS = [
    ("variant", "variant name"),
    ("seeds", "number of runs"),
    (
        "test mean ± std",
        f"test score (mean of {TEST_EPISODES} episodes), mean and std over seeds",
    ),
    ("worst seed", "lowest test score of any seed"),
    ("solved", "seeds whose test score reaches the env's reward_threshold"),
    ("train avg", "average return over all training episodes: higher = learned sooner"),
    ("last 100 ep", "average return of the last 100 training episodes"),
    (
        "solved@frame",
        (
            f"median frame at which the training return ({SMOOTHING}-episode average) first "
            "reached the threshold, and in how many seeds it did"
        ),
    ),
    ("time", "average training time per run"),
]


def format_row(cells):
    widths = [10, 5, 16, 10, 6, 9, 11, 14, 5]
    return "  ".join(
        f"{c!s:<{w}}" if i == 0 else f"{c!s:>{w}}"
        for i, (c, w) in enumerate(zip(cells, widths))
    )


def plot(data, exp_dir):
    """Left: training curves (mean ± std over seeds). Right: test score of every seed."""
    fig, (ax_curve, ax_test) = plt.subplots(1, 2, figsize=(14, 5))

    for variant, runs in data.items():
        # Episodes end at different frames in every seed, so to average the seeds we first read each
        # seed's smoothed curve at the same 200 frames (np.interp), then average those.
        grid = np.linspace(0, runs[0]["frames"], 200)
        curves = []
        for r in runs:
            frames = [e[0] for e in r["train_episodes"]]
            returns = [e[1] for e in r["train_episodes"]]
            curves.append(
                np.interp(grid, frames, smooth(returns), left=np.nan)
            )  # nan before the 1st episode ends
        mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
        ax_curve.plot(grid, mean, label=variant)
        ax_curve.fill_between(grid, mean - std, mean + std, alpha=0.12)

        test_scores = [np.mean(r["test_returns"]) for r in runs]
        ax_test.scatter([variant] * len(runs), test_scores, alpha=0.6)

    fig.suptitle(exp_dir.name)
    ax_curve.set(
        title=f"Training return ({SMOOTHING}-episode average), mean ± std over seeds",
        xlabel="frame",
        ylabel="return",
    )
    ax_curve.legend()
    ax_test.set(
        title=f"Test score ({TEST_EPISODES} episodes, epsilon = 0), one dot per seed",
        ylabel="return",
    )
    fig.tight_layout()
    fig.savefig(exp_dir / "comparison.png", dpi=100)


def cmd_report(args, exp_dir):
    # Load every saved run: {variant: [run, run, ...]}
    data = {}
    for variant in args.variants:
        runs = [
            json.loads(f.read_text())
            for f in sorted((exp_dir / variant).glob("seed_*.json"))
        ]
        if runs:
            data[variant] = runs
    if not data:
        sys.exit(f"No results in {exp_dir}")

    threshold = next(iter(data.values()))[0]["reward_threshold"]
    lines = [f"{exp_dir.name}  (solved = return >= {threshold})", ""]
    lines += [format_row([name for name, _ in COLUMNS])]
    lines += [
        format_row(summarize(variant, runs, threshold))
        for variant, runs in data.items()
    ]
    lines += [""] + [f"{name:>16}: {meaning}" for name, meaning in COLUMNS[1:]]

    print("\n" + "\n".join(lines))
    (exp_dir / "comparison.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(data, exp_dir)
    print(f"\nSaved {exp_dir / 'comparison.txt'} and {exp_dir / 'comparison.png'}")


# ================================================================== command line


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument(
        "variants", nargs="*", choices=list(VARIANTS), help="default: all"
    )
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument(
        "--frames", type=int, default=25000, help="training frames per run"
    )
    parser.add_argument(
        "--jobs", type=int, default=max(1, os.cpu_count() - 2), help="runs in parallel"
    )
    parser.add_argument(
        "--force", action="store_true", help="redo runs that are already saved"
    )
    args = parser.parse_args()
    args.variants = args.variants or list(VARIANTS)
    sys.stdout.reconfigure(encoding="utf-8")  # so ± prints on Windows consoles

    exp_dir = RESULTS / f"{args.env}_{args.frames}frames"
    {"run": cmd_run, "report": cmd_report}[args.command](args, exp_dir)


if __name__ == "__main__":
    main()
