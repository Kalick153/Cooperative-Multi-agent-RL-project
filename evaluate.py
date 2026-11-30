"""
Evaluate a trained model, watch it play or save a GIF.

    python evaluate.py saved-models/mappo_hard.pt
    python evaluate.py saved-models/mappo_hard.pt --watch
    python evaluate.py saved-models/mappo_hard.pt --gif agents.gif
"""

import argparse

import numpy as np
import torch
from PIL import Image

from escape_env import make_env
from ppo import AGENTS, MultiAgentPPO


def evaluate(model, maze=None, episodes=1000, greedy=False, max_moves=100, seed=12345):
    """
    Plays `episodes` games and reports how often the agents escape. Uses the
    same seeds every time, so all models are tested on the same door positions.
    """
    rng = torch.Generator().manual_seed(seed)
    envs = [make_env(maze or model.maze, max_moves=max_moves) for _ in range(episodes)]
    for k, env in enumerate(envs):
        env.reset(seed=seed + k)

    # all games are played at once, the same way as during training (see collect() in ppo.py)
    active = list(range(episodes))
    tick = 0
    while active:
        agent = AGENTS[tick % 2]
        obs = np.stack([envs[i].observe(agent) for i in active])
        for i, action in zip(active, model.act(obs, agent, greedy, rng)):
            envs[i].step(int(action))
        active = [i for i in active if not (envs[i].terminations[agent] or envs[i].truncations[agent])]
        tick += 1

    won = np.array([env.terminations["agent_1"] for env in envs])
    moves = np.array([env.num_moves for env in envs])
    door = [env.door_opened_at for env in envs if env.door_opened_at is not None]
    return {
        "success_rate": float(won.mean()),
        "moves_when_won": float(moves[won].mean()) if won.any() else None,
        "door_rate": len(door) / episodes,
        "door_opened_at": float(np.mean(door)) if door else None,
    }


def play(model, render_mode, seed=0, greedy=False, max_moves=100):
    """One episode with rendering. Returns the frames for rgb_array mode."""
    rng = torch.Generator().manual_seed(seed)
    env = make_env(model.maze, max_moves=max_moves, render_mode=render_mode)
    env.reset(seed=seed)
    frames = [env.render()]
    while not (any(env.terminations.values()) or any(env.truncations.values())):
        agent = env.agent_selection
        action = model.act(env.observe(agent)[None], agent, greedy, rng)[0]
        env.step(int(action))
        frames.append(env.render())
    won = all(env.terminations.values())
    env.close()
    return frames, won


def save_gif(model, path, seeds=(0, 1, 2), frame_ms=180, greedy=False):
    frames = []
    for seed in seeds:
        ep_frames, _ = play(model, "rgb_array", seed=seed, greedy=greedy)
        frames += ep_frames + [ep_frames[-1]] * 4   # little pause at the end of each episode
    images = [Image.fromarray(f) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=frame_ms, loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--greedy", action="store_true", help="always take the most likely action")
    parser.add_argument("--watch", action="store_true", help="open a window and watch a few episodes")
    parser.add_argument("--gif", help="save a GIF of a few episodes to this path")
    parser.add_argument("--episodes", type=int, default=1000)
    args = parser.parse_args()

    model = MultiAgentPPO.load(args.model)
    if args.watch:
        for ep in range(5):
            _, won = play(model, "human", seed=ep, greedy=args.greedy)
            print(f"episode {ep}: {'escaped' if won else 'stuck'}")
    elif args.gif:
        save_gif(model, args.gif, greedy=args.greedy)
        print("saved", args.gif)
    else:
        print(evaluate(model, episodes=args.episodes, greedy=args.greedy))
