"""
The full comparison: 3 algorithms x 4 mazes x 5 seeds, plus a smaller run
with minimal rewards (time penalty, door and escape only).

    python experiments.py run --workers 12          # trains everything, finished runs are skipped
    python experiments.py report                    # results/results.md and results/learning_curves.png

    python experiments.py run --rewards minimal --mazes easy hard --seeds 3
    python experiments.py report --rewards minimal
"""

import argparse
import csv
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from escape_env import MAZES
from ppo import ALGOS, Config
from train import STEPS, train

RESULTS = Path("results")
LABELS = {"ippo": "IPPO", "shared": "Shared PPO", "mappo": "MAPPO"}
COLORS = {"ippo": "#257de0", "shared": "#f47230", "mappo": "#00b894"}


def runs_dir(rewards):
    return Path("runs") if rewards == "shaped" else Path("runs") / rewards


def _job(job):
    algo, maze, seed, rewards = job
    return train(algo, maze, seed, out_dir=runs_dir(rewards), config=Config(rewards=rewards), verbose=False)


def run(workers, seeds, rewards, mazes):
    jobs = [(a, m, s, rewards) for m in mazes for a in ALGOS for s in range(seeds)
            if not (runs_dir(rewards) / f"{a}-{m}-s{s}" / "eval.json").exists()]
    jobs.sort(key=lambda j: -STEPS[j[1]])  # long runs first, so we don't wait for one hard run at the end
    print(f"{len(jobs)} runs to go", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for f in as_completed(futures):
            r = f.result()
            print(f"done {r['algo']:6s} {r['maze']:11s} s{r['seed']}  "
                  f"success {r['sampled']['success_rate']:.3f}  greedy {r['greedy']['success_rate']:.3f}  "
                  f"({r['train_minutes']} min)", flush=True)


def load_runs(folder):
    runs = []
    for path in sorted(folder.glob("*/eval.json")):
        result = json.load(open(path))
        with open(path.parent / "curve.csv") as f:
            result["curve"] = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        runs.append(result)
    return runs


def steps_to(curve, level=0.9):
    """First evaluation point where the sampled success rate reached `level`."""
    return next((p["env_steps"] for p in curve if p["success"] >= level), None)


def table(runs):
    # "solved" = the final model escapes in at least 90% of the test games.
    # Escape rate is averaged over all seeds, moves and training steps only over the solved ones.
    lines = [
        "| Maze | Method | Seeds solved | Escape rate | Moves to escape | Training steps to 90% |",
        "|---|---|---|---|---|---|",
    ]

    def pct(x):
        return f"{x:.1%}".replace(".0%", "%")

    summary = []
    for maze in MAZES:
        for algo in ALGOS:
            rs = [r for r in runs if r["algo"] == algo and r["maze"] == maze]
            if not rs:
                continue
            solved = [r for r in rs if r["sampled"]["success_rate"] >= 0.9]
            escape = np.mean([r["sampled"]["success_rate"] for r in rs])
            moves = f"{np.mean([r['sampled']['moves_when_won'] for r in solved]):.0f}" if solved else "-"
            reached = [s for s in (steps_to(r["curve"]) for r in solved) if s is not None]
            speed = f"{np.median(reached) / 1e6:.1f}M" if reached else "-"
            lines.append(f"| `{maze}` | {LABELS[algo]} | {len(solved)}/{len(rs)} | {pct(escape)} "
                         f"| {moves} | {speed} |")
            for r in rs:
                summary.append({
                    "maze": maze, "algo": algo, "seed": r["seed"],
                    "success": r["sampled"]["success_rate"], "greedy_success": r["greedy"]["success_rate"],
                    "moves_when_won": r["sampled"]["moves_when_won"], "steps_to_90": steps_to(r["curve"]),
                    "train_minutes": r["train_minutes"],
                })
    return "\n".join(lines), summary


def plot(runs, path, title):
    mazes = [m for m in MAZES if any(r["maze"] == m for r in runs)]
    cols = 2
    rows = int(np.ceil(len(mazes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.75 * rows + 0.5),
                             constrained_layout=True, squeeze=False)
    for ax in axes.flat[len(mazes):]:
        ax.set_visible(False)

    for ax, maze in zip(axes.flat, mazes):
        grid = np.linspace(0, STEPS[maze], 120)
        x = grid / 1e6
        ends = []
        for algo in ALGOS:
            rs = [r for r in runs if r["algo"] == algo and r["maze"] == maze]
            if not rs:
                continue
            ys = np.array([np.interp(grid, [p["env_steps"] for p in r["curve"]],
                                     [p["success"] for p in r["curve"]]) for r in rs])
            for y in ys:  # thin line for every seed, so a stuck seed is visible
                ax.plot(x, y, color=COLORS[algo], linewidth=0.8, alpha=0.35)
            ax.plot(x, ys.mean(0), color=COLORS[algo], linewidth=2, label=LABELS[algo])
            ends.append([ys.mean(0)[-1], LABELS[algo]])

        # line labels at the right end, pushed apart when the lines finish at the same value
        ends.sort(reverse=True)
        for i in range(1, len(ends)):
            ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.07)
        for y, label in ends:
            ax.annotate(label, (x[-1], y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color="#191919")
        ax.set_title(maze, loc="left", fontsize=11, color="#191919")
        ax.set_xlim(0, x[-1] * 1.2)  # room for the line labels
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel("training steps (millions)", color="#666666", fontsize=9)
        ax.set_ylabel("escape rate", color="#666666", fontsize=9)
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.tick_params(colors="#666666", labelsize=9)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#cccccc")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color="#191919")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def report(rewards):
    RESULTS.mkdir(exist_ok=True)
    folder = runs_dir(rewards)
    runs = load_runs(folder)
    n_seeds = len({r["seed"] for r in runs})
    suffix = "" if rewards == "shaped" else f"_{rewards}"

    md, summary = table(runs)
    (RESULTS / f"results{suffix}.md").write_text(md + "\n")
    with open(RESULTS / f"summary{suffix}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    title = "Escape rate during training" + (" with minimal rewards" if rewards == "minimal" else "")
    title += f"  (thin lines: each of the {n_seeds} seeds, thick line: average)"
    plot(runs, RESULTS / f"learning_curves{suffix}.png", title)

    # learning curves of every run are small, keep them in the repo
    curves = RESULTS / "curves" / rewards
    curves.mkdir(parents=True, exist_ok=True)
    for path in folder.glob("*/curve.csv"):
        shutil.copy(path, curves / f"{path.parent.name}.csv")

    # and the seed-0 model of every algo/maze for the main experiment
    if rewards == "shaped":
        models = Path("saved-models")
        models.mkdir(exist_ok=True)
        for r in runs:
            if r["seed"] == 0:
                name = f"{r['algo']}-{r['maze']}-s0"
                shutil.copy(folder / name / "model.pt", models / f"{r['algo']}_{r['maze']}.pt")
    print(md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--workers", type=int, default=8)
    p_run.add_argument("--seeds", type=int, default=5)
    p_run.add_argument("--rewards", choices=["shaped", "minimal"], default="shaped")
    p_run.add_argument("--mazes", nargs="+", choices=list(MAZES), default=list(MAZES))
    p_report = sub.add_parser("report")
    p_report.add_argument("--rewards", choices=["shaped", "minimal"], default="shaped")
    args = parser.parse_args()

    if args.cmd == "run":
        run(args.workers, args.seeds, args.rewards, args.mazes)
    else:
        report(args.rewards)
