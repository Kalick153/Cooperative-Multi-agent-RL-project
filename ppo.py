"""
PPO for the two-agent Escape env, in three flavours:

    ippo   - independent PPO. Each agent has its own actor and critic and
             learns only from its own reward.
    shared - like ippo, but both agents use the same actor and the same critic
             (parameter sharing). The agent id is added to the input.
    mappo  - shared actor plus a centralised critic: the critic gets the global
             state and is trained on the team reward (Yu et al., 2022).

Everything else (GAE, clipping, network sizes, learning rate...) is the same
for all three, so the comparison is only about these choices.
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from escape_env import GRID, REWARDS, make_env

AGENTS = ["agent_1", "agent_2"]
ALGOS = ["ippo", "shared", "mappo"]
OBS_DIM, STATE_DIM, N_ACTIONS = 9, 10, 5


@dataclass
class Config:
    episodes_per_iter: int = 128   # games played in parallel for every update
    # Episode limit during training. Long episodes give the agents time to
    # stumble into the exits early on, with 200 they often never find them.
    max_moves: int = 500
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 5
    minibatches: int = 4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 0.01     # rewards go up to 500, the critic is happier with small numbers
    hidden: int = 128
    rewards: str = "shaped"        # "shaped" or "minimal", see escape_env.py


def mlp(in_dim, out_dim, hidden, last_gain=1.0):
    net = nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, np.sqrt(2))
            nn.init.zeros_(layer.bias)
    # the actors use a small last_gain, so they start close to a uniform policy
    nn.init.orthogonal_(net[-1].weight, last_gain)
    return net


def to_input(x):
    # observations are grid coordinates from 0 to 7, the networks get them scaled to [0, 1]
    return torch.as_tensor(x, dtype=torch.float32) / (GRID - 1)


class MultiAgentPPO:
    def __init__(self, algo="ippo", maze="hard", config=None, seed=0):
        assert algo in ALGOS, f"unknown algo {algo}"
        self.algo = algo
        self.maze = maze
        self.cfg = config or Config()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        h = self.cfg.hidden
        if algo == "ippo":
            self.nets = nn.ModuleDict({
                "actor_1": mlp(OBS_DIM, N_ACTIONS, h, 0.01), "critic_1": mlp(OBS_DIM, 1, h),
                "actor_2": mlp(OBS_DIM, N_ACTIONS, h, 0.01), "critic_2": mlp(OBS_DIM, 1, h),
            })
        else:
            critic_in = STATE_DIM if algo == "mappo" else OBS_DIM
            self.nets = nn.ModuleDict({
                "actor": mlp(OBS_DIM + 2, N_ACTIONS, h, 0.01),
                "critic": mlp(critic_in + 2, 1, h),
            })
        self.optimizer = torch.optim.Adam(self.nets.parameters(), lr=self.cfg.lr, eps=1e-5)

        # mappo learns from the team reward, the other two from individual rewards
        self.envs = [make_env(maze, max_moves=self.cfg.max_moves, team_reward=(algo == "mappo"),
                              rewards=REWARDS[self.cfg.rewards])
                     for _ in range(self.cfg.episodes_per_iter)]
        self.env_steps = 0
        self.iteration = 0

    def _run(self, name, x, agent_ids, out_dim):
        """Runs the actor or the critic. agent_ids (0 or 1) says which agent each row belongs to."""
        agent_ids = torch.as_tensor(agent_ids)
        if self.algo == "ippo":
            out = torch.zeros(len(x), out_dim)
            for i in (0, 1):
                mask = agent_ids == i
                if mask.any():
                    out[mask] = self.nets[f"{name}_{i + 1}"](x[mask])
            return out
        # a shared network also gets the agent id, so it knows which of the two agents it is playing
        return self.nets[name](torch.cat([x, F.one_hot(agent_ids, 2).float()], -1))

    def _logits(self, obs, agent_ids):
        return self._run("actor", to_input(obs), agent_ids, N_ACTIONS)

    def _values(self, obs, state, agent_ids):
        x = state if self.algo == "mappo" else obs
        return self._run("critic", to_input(x), agent_ids, 1).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, agent, greedy=False, generator=None):
        """Actions for a batch of observations that all belong to the same agent."""
        logits = self._logits(obs, np.full(len(obs), AGENTS.index(agent)))
        if greedy:
            return logits.argmax(-1).numpy()
        # separate generator, so testing in the middle of training doesn't change the training randomness
        return torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(-1).numpy()

    @torch.no_grad()
    def collect(self):
        """
        Plays one episode in every env at the same time. All envs start
        together and agents alternate, so at each tick the same agent acts
        in every env that is still running. That lets us run the network once
        per tick for the whole batch instead of once per env.
        """
        for env in self.envs:
            env.reset(seed=int(self.rng.integers(2**31)))

        buf = {k: [] for k in ["obs", "state", "agent", "action", "logp", "value", "reward"]}
        # indices of each agent's transitions in the current episode, per env
        steps = [{a: [] for a in AGENTS} for _ in self.envs]
        segments = []   # (transition indices, terminated, env, agent) for every agent in every episode
        episodes = []
        active = list(range(len(self.envs)))
        tick = 0

        while active:
            aid = tick % 2
            agent = AGENTS[aid]
            obs = np.stack([self.envs[i].observe(agent) for i in active])
            state = np.stack([self.envs[i].state() for i in active])
            ids = np.full(len(active), aid)
            dist = Categorical(logits=self._logits(obs, ids))
            values = self._values(obs, state, ids)
            actions = dist.sample()
            logps = dist.log_prob(actions)

            still_running = []
            for k, i in enumerate(active):
                env = self.envs[i]
                assert env.agent_selection == agent
                idx = len(buf["reward"])
                buf["obs"].append(obs[k])
                buf["state"].append(state[k])
                buf["agent"].append(aid)
                buf["action"].append(int(actions[k]))
                buf["logp"].append(float(logps[k]))
                buf["value"].append(float(values[k]))
                buf["reward"].append(0.0)
                steps[i][agent].append(idx)

                env.step(int(actions[k]))

                # A reward that the *other* agent got on this move (door bonus,
                # escape, team share) is the result of its previous action, so
                # it goes to its last transition.
                for a in AGENTS:
                    if env.rewards[a] and steps[i][a]:
                        buf["reward"][steps[i][a][-1]] += env.rewards[a]

                if env.terminations[agent] or env.truncations[agent]:
                    terminated = env.terminations[agent]
                    for a in AGENTS:
                        segments.append((steps[i][a], terminated, i, a))
                    episodes.append({
                        "success": terminated,
                        "moves": env.num_moves,
                        "door_opened_at": env.door_opened_at,
                    })
                    steps[i] = {a: [] for a in AGENTS}
                else:
                    still_running.append(i)
            active = still_running
            tick += 1

        batch = {k: np.array(v) for k, v in buf.items()}
        batch["reward"] = batch["reward"] * self.cfg.reward_scale
        batch["adv"], batch["ret"] = self._gae(batch, segments)
        self.env_steps += len(batch["reward"])
        return batch, episodes

    def _gae(self, batch, segments):
        # for cut-off episodes, bootstrap from the critic's value of the last state
        cut = [(idx, i, a) for idx, terminated, i, a in segments if not terminated and idx]
        last_values = {}
        if cut:
            obs = np.stack([self.envs[i].observe(a) for _, i, a in cut])
            state = np.stack([self.envs[i].state() for _, i, a in cut])
            ids = np.array([AGENTS.index(a) for _, _, a in cut])
            with torch.no_grad():
                v = self._values(obs, state, ids)
            last_values = {(i, a): float(x) for (_, i, a), x in zip(cut, v)}

        # GAE, going backwards through each agent's own moves in each episode
        g, lam = self.cfg.gamma, self.cfg.gae_lambda
        rewards, values = batch["reward"], batch["value"]
        adv = np.zeros_like(rewards)
        for idx, terminated, i, a in segments:
            next_value = 0.0 if terminated else last_values.get((i, a), 0.0)
            running = 0.0
            for j in reversed(idx):
                delta = rewards[j] + g * next_value - values[j]
                running = delta + g * lam * running
                adv[j] = running
                next_value = values[j]
        return adv, adv + values

    def update(self, batch):
        t = {k: torch.as_tensor(v) for k, v in batch.items()}
        n = len(batch["reward"])
        mb_size = int(np.ceil(n / self.cfg.minibatches))
        clip = self.cfg.clip
        stats = []

        for _ in range(self.cfg.epochs):
            order = torch.as_tensor(self.rng.permutation(n))
            for start in range(0, n, mb_size):
                mb = order[start:start + mb_size]
                dist = Categorical(logits=self._logits(t["obs"][mb], t["agent"][mb]))
                values = self._values(t["obs"][mb], t["state"][mb], t["agent"][mb])
                ratio = torch.exp(dist.log_prob(t["action"][mb]) - t["logp"][mb].float())

                adv = t["adv"][mb].float()
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
                value_loss = F.mse_loss(values, t["ret"][mb].float())
                entropy = dist.entropy().mean()
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.nets.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
                stats.append((policy_loss.item(), value_loss.item(), entropy.item()))

        p, v, e = np.mean(stats, axis=0)
        return {"policy_loss": p, "value_loss": v, "entropy": e}

    def set_lr(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def train_iteration(self):
        batch, episodes = self.collect()
        losses = self.update(batch)
        self.iteration += 1
        door = [e["door_opened_at"] for e in episodes if e["door_opened_at"] is not None]
        wins = [e["moves"] for e in episodes if e["success"]]
        return {
            "iteration": self.iteration,
            "env_steps": self.env_steps,
            "success_rate": np.mean([e["success"] for e in episodes]),
            "door_rate": len(door) / len(episodes),
            "moves": np.mean([e["moves"] for e in episodes]),
            "moves_when_won": np.mean(wins) if wins else np.nan,
            "door_opened_at": np.mean(door) if door else np.nan,
            # average return of one agent in one episode, before scaling
            "return": batch["reward"].sum() / self.cfg.reward_scale / len(episodes) / 2,
            **losses,
        }

    def save(self, path):
        torch.save({"algo": self.algo, "maze": self.maze, "seed": self.seed,
                    "config": asdict(self.cfg), "nets": self.nets.state_dict()}, path)

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, weights_only=False)
        model = cls(ckpt["algo"], ckpt["maze"], Config(**ckpt["config"]), ckpt["seed"])
        model.nets.load_state_dict(ckpt["nets"])
        return model
