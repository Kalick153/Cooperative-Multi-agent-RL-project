"""
Escape: a small cooperative maze for two agents.

Both agents start in the bottom corners of an 8x8 grid. A wall with a closed
two-cell door splits the grid in two. The door opens only when both agents
stand right in front of it and one of them pushes (the wait action). After
that each agent has to reach its own exit in the top row, and the episode is
won only when both of them are on their exits at the same time.

Agents move in turns, so in PettingZoo terms this is an AEC environment.
"""

import functools

import numpy as np
import pygame
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils import AgentSelector

GRID = 8
WALL_ROW = 5         # the wall with the door in it
EXTRA_WALL_ROW = 3   # optional second wall, open only at the two edges

UP, RIGHT, DOWN, LEFT, WAIT = range(5)
MOVES = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}

# Reward shaping from the original project. Most of these numbers were found
# by trial and error until the agents stopped doing silly things.
DEFAULT_REWARDS = {
    "step": 0,               # flat cost for every move, only used in the minimal setup below
    "step_per_row": -0.05,   # small cost for every move, grows with distance from the top
    "illegal": -1,           # walking into a wall or out of the grid
    "bump": -3,              # extra penalty for walking into the other agent
    "door_closed": -3,       # paid on every move while the door is still closed
    "pointless_wait": -3,
    "wait_on_exit": 0.35,    # standing on your own exit and waiting for the partner is fine
    "revisit": -0.5,
    "door_open": 300,        # both agents get it
    "escape": 500,           # both agents get it
}

# Only a time penalty and the two real goals, none of the hints above. Used to
# check how much the agents actually depend on the hand-made shaping.
MINIMAL_REWARDS = {**{k: 0 for k in DEFAULT_REWARDS}, "step": -1, "door_open": 300, "escape": 500}
REWARDS = {"shaped": DEFAULT_REWARDS, "minimal": MINIMAL_REWARDS}

# The four setups from the project, from easiest to hardest.
MAZES = {
    "easy": dict(random_gate=False, switched_finish=False, additional_wall=False),
    "random_gate": dict(random_gate=True, switched_finish=False, additional_wall=False),
    "switched": dict(random_gate=True, switched_finish=True, additional_wall=False),
    "hard": dict(random_gate=True, switched_finish=True, additional_wall=True),
}

COLORS = {
    "free": (255, 255, 255),
    "wall": (65, 65, 65),
    "door": (165, 42, 42),
    "agent_1": (32, 178, 160),
    "agent_2": (255, 69, 0),
    "exit_1": (178, 232, 225),   # light version of the agent's color, so you can see whose exit it is
    "exit_2": (255, 204, 184),
}


def make_env(maze="hard", **kwargs):
    return EscapeEnv(**MAZES[maze], **kwargs)


class EscapeEnv(AECEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "name": "escape", "render_fps": 6}

    def __init__(self, random_gate=True, switched_finish=False, additional_wall=False,
                 max_moves=100, team_reward=False, rewards=None, render_mode=None):
        """
        random_gate     - door position changes every episode (otherwise it's always in the middle)
        switched_finish - each agent's exit is in the opposite corner, so their paths cross
        additional_wall - second wall that you can only pass along the edges
        max_moves       - episode is cut after this many moves (both agents' moves count)
        team_reward     - every agent gets the average reward of the team instead of its own
        """
        super().__init__()
        self.random_gate = random_gate
        self.switched_finish = switched_finish
        self.additional_wall = additional_wall
        self.max_moves = max_moves
        self.team_reward = team_reward
        self.reward_rates = {**DEFAULT_REWARDS, **(rewards or {})}
        self.render_mode = render_mode

        self.possible_agents = ["agent_1", "agent_2"]
        self.state_space = spaces.MultiDiscrete([GRID] * 6 + [2, GRID, GRID, 2])
        self.rng = np.random.default_rng()
        self.window = None
        self.clock = None

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        # me (row, col), other agent (row, col), door cells, door open, my exit column, extra wall
        return spaces.MultiDiscrete([GRID] * 6 + [2, GRID, 2])

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(5)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.agents = self.possible_agents[:]
        self.pos = {"agent_1": (7, 0), "agent_2": (7, 7)}
        # the door is two cells wide, so the two agents can stand in front of it side by side
        gate = int(self.rng.integers(0, GRID - 1)) if self.random_gate else 3
        self.door = (gate, gate + 1)
        self.door_open = False
        if self.switched_finish:
            self.exit = {"agent_1": (0, GRID - 1), "agent_2": (0, 0)}
        else:
            self.exit = {"agent_1": (0, 0), "agent_2": (0, GRID - 1)}

        self.visited = {a: {self.pos[a]} for a in self.agents}
        self.num_moves = 0
        self.door_opened_at = None

        self.rewards = {a: 0.0 for a in self.agents}
        self._cumulative_rewards = {a: 0.0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self._agent_selector = AgentSelector(self.agents)
        self.agent_selection = self._agent_selector.next()

        if self.render_mode == "human":
            self.render()

    def observe(self, agent):
        other = self._other(agent)
        return np.array([*self.pos[agent], *self.pos[other], *self.door, int(self.door_open),
                         self.exit[agent][1], int(self.additional_wall)], dtype=np.int64)

    def state(self):
        # global view for the MAPPO critic, almost the same as one agent's observation
        return np.array([*self.pos["agent_1"], *self.pos["agent_2"], *self.door, int(self.door_open),
                         self.exit["agent_1"][1], self.exit["agent_2"][1], int(self.additional_wall)],
                        dtype=np.int64)

    def step(self, action):
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return

        other = self._other(agent)
        r = self.reward_rates
        # PettingZoo bookkeeping: self.rewards holds the rewards of this move only,
        # _cumulative_rewards what each agent collected since its own last move
        self._cumulative_rewards[agent] = 0
        self._clear_rewards()
        reward = 0.0

        if action == WAIT:
            if not self.door_open and self._both_at_door():
                self.door_open = True
                self.door_opened_at = self.num_moves
                reward += r["door_open"]
                self.rewards[other] += r["door_open"]
            elif self.pos[agent] == self.exit[agent]:
                reward += r["wait_on_exit"]
            else:
                reward += r["pointless_wait"]
        else:
            dr, dc = MOVES[action]
            target = (self.pos[agent][0] + dr, self.pos[agent][1] + dc)
            if target == self.pos[other]:
                reward += r["illegal"] + r["bump"]
            elif self._blocked(target):
                reward += r["illegal"]
            else:
                self.pos[agent] = target

        # Waiting for the partner on your own exit, or in front of the door, is
        # free. In front of the door only while it's closed, otherwise the agents
        # learn to walk back and forth there instead of looking for the exits.
        here = self.pos[agent]
        free_spot = here == self.exit[agent] or (not self.door_open and here in self._door_front())
        if here in self.visited[agent] and not free_spot:
            reward += r["revisit"]
        self.visited[agent].add(here)

        reward += r["step"] + r["step_per_row"] * here[0]
        if not self.door_open:
            reward += r["door_closed"]
        self.rewards[agent] += reward
        self.num_moves += 1

        if all(self.pos[a] == self.exit[a] for a in self.agents):
            for a in self.agents:
                self.rewards[a] += r["escape"]
                self.terminations[a] = True
        elif self.num_moves >= self.max_moves:
            for a in self.agents:
                self.truncations[a] = True

        if self.team_reward:
            team = sum(self.rewards.values()) / len(self.agents)
            for a in self.agents:
                self.rewards[a] = team

        self.agent_selection = self._agent_selector.next()
        self._accumulate_rewards()

        if self.render_mode == "human":
            self.render()

    def _other(self, agent):
        return "agent_2" if agent == "agent_1" else "agent_1"

    def _door_front(self):
        return [(WALL_ROW + 1, c) for c in self.door]

    def _both_at_door(self):
        # one agent in front of each door cell, it doesn't matter which one where
        return sorted(self.pos.values()) == self._door_front()

    def _blocked(self, cell):
        row, col = cell
        if not (0 <= row < GRID and 0 <= col < GRID):
            return True
        if row == WALL_ROW:
            return not (self.door_open and col in self.door)
        if self.additional_wall and row == EXTRA_WALL_ROW and 0 < col < GRID - 1:
            return True
        return False

    def render(self, cell_size=60):
        if self.render_mode is None:
            return None

        size = GRID * cell_size
        canvas = pygame.Surface((size, size))
        canvas.fill(COLORS["free"])

        def paint(cell, color):
            row, col = cell
            pygame.draw.rect(canvas, color, (col * cell_size, row * cell_size, cell_size, cell_size))

        paint(self.exit["agent_1"], COLORS["exit_1"])
        paint(self.exit["agent_2"], COLORS["exit_2"])
        for col in range(GRID):
            if col in self.door:
                if not self.door_open:
                    paint((WALL_ROW, col), COLORS["door"])
            else:
                paint((WALL_ROW, col), COLORS["wall"])
            if self.additional_wall and 0 < col < GRID - 1:
                paint((EXTRA_WALL_ROW, col), COLORS["wall"])
        paint(self.pos["agent_1"], COLORS["agent_1"])
        paint(self.pos["agent_2"], COLORS["agent_2"])
        for i in range(GRID + 1):
            pygame.draw.line(canvas, (0, 0, 0), (0, i * cell_size), (size, i * cell_size))
            pygame.draw.line(canvas, (0, 0, 0), (i * cell_size, 0), (i * cell_size, size))

        if self.render_mode == "rgb_array":
            return np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))

        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((size, size))
            pygame.display.set_caption("Escape")
            self.clock = pygame.time.Clock()
        pygame.event.pump()
        self.window.blit(canvas, (0, 0))
        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])
        return None

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None
