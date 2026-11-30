"""
Train one model and save it together with its training log.

    python train.py --algo mappo --maze hard --seed 0
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from escape_env import MAZES
from evaluate import evaluate
from ppo import ALGOS, Config, MultiAgentPPO

# default training budget per maze, in env steps (moves of both agents)
STEPS = {"easy": 5e6, "random_gate": 8e6, "switched": 12e6, "hard": 20e6}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def train(algo, maze, seed=0, steps=None, out_dir="runs", config=None, verbose=True):
    torch.set_num_threads(1)  # tiny networks, one thread is faster and lets us run many seeds in parallel
    steps = int(steps or STEPS[maze])
    model = MultiAgentPPO(algo, maze, config, seed)
    out = Path(out_dir) / f"{algo}-{maze}-s{seed}"
    out.mkdir(parents=True, exist_ok=True)

    log, curve = [], []
    eval_every = steps // 60   # about 60 points on the learning curve
    next_eval = 0
    start = time.time()
    while model.env_steps < steps:
        if model.env_steps >= next_eval:
            # same protocol as the final evaluation, just fewer episodes
            sampled = evaluate(model, episodes=200)
            greedy = evaluate(model, episodes=200, greedy=True)
            curve.append({"env_steps": model.env_steps, "success": sampled["success_rate"],
                          "greedy_success": greedy["success_rate"]})
            next_eval += eval_every

        # linear learning rate decay, without it the policy sometimes falls apart late in training
        model.set_lr(model.cfg.lr * (1 - model.env_steps / steps))
        row = model.train_iteration()
        log.append(row)
        if verbose and row["iteration"] % 20 == 0:
            print(f"[{algo} {maze} s{seed}] iter {row['iteration']:4d}  steps {row['env_steps']:8d}  "
                  f"train success {row['success_rate']:.2f}  eval success {curve[-1]['success']:.2f}  "
                  f"moves {row['moves']:6.1f}  entropy {row['entropy']:.2f}", flush=True)

    results = {
        "algo": algo, "maze": maze, "seed": seed,
        "env_steps": model.env_steps,
        "train_minutes": round((time.time() - start) / 60, 2),
        "sampled": evaluate(model),
        "greedy": evaluate(model, greedy=True),
    }
    curve.append({"env_steps": model.env_steps, "success": results["sampled"]["success_rate"],
                  "greedy_success": results["greedy"]["success_rate"]})

    write_csv(out / "log.csv", log)
    write_csv(out / "curve.csv", curve)
    model.save(out / "model.pt")
    with open(out / "eval.json", "w") as f:
        json.dump(results, f, indent=2)
    if verbose:
        print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGOS, default="mappo")
    parser.add_argument("--maze", choices=list(MAZES), default="hard")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=float, help="env steps to train for, default depends on the maze")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--entropy", type=float, default=Config.entropy_coef)
    parser.add_argument("--max-moves", type=int, default=Config.max_moves)
    parser.add_argument("--rewards", choices=["shaped", "minimal"], default="shaped")
    args = parser.parse_args()

    cfg = Config(lr=args.lr, entropy_coef=args.entropy, max_moves=args.max_moves, rewards=args.rewards)
    train(args.algo, args.maze, args.seed, args.steps, args.out, cfg)
