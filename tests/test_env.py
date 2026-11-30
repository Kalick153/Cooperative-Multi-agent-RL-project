import pytest
from pettingzoo.test import api_test

from escape_env import DEFAULT_REWARDS as R
from escape_env import DOWN, MINIMAL_REWARDS, RIGHT, UP, WAIT, EscapeEnv, make_env


def fresh_env(**kwargs):
    env = EscapeEnv(random_gate=False, **kwargs)  # door is always at columns 3 and 4
    env.reset(seed=0)
    return env


def test_pettingzoo_api():
    for maze in ["easy", "hard"]:
        api_test(make_env(maze), num_cycles=300)


def test_walking_into_the_other_agent_is_penalised():
    env = fresh_env()
    env.pos = {"agent_1": (6, 3), "agent_2": (6, 4)}
    env.step(RIGHT)
    assert env.pos["agent_1"] == (6, 3)
    expected = R["illegal"] + R["bump"] + R["step_per_row"] * 6 + R["door_closed"]
    assert env.rewards["agent_1"] == pytest.approx(expected)


def test_closed_door_blocks_the_way():
    env = fresh_env()
    env.pos = {"agent_1": (6, 3), "agent_2": (7, 7)}
    env.step(UP)
    assert env.pos["agent_1"] == (6, 3)


def test_door_opens_when_both_agents_push():
    env = fresh_env()
    env.pos = {"agent_1": (6, 3), "agent_2": (6, 4)}
    env.step(WAIT)
    assert env.door_open
    assert env.rewards["agent_2"] == R["door_open"]
    env.step(UP)  # agent_2 walks through the door
    assert env.pos["agent_2"] == (5, 4)


def test_door_cells_are_not_free_after_the_door_is_open():
    env = fresh_env()
    env.door_open = True
    env.pos = {"agent_1": (6, 3), "agent_2": (0, 7)}
    env.visited["agent_1"] |= {(6, 3), (6, 4)}
    env.step(RIGHT)
    assert env.rewards["agent_1"] == pytest.approx(R["revisit"] + R["step_per_row"] * 6)


def test_waiting_alone_at_the_door_does_nothing():
    env = fresh_env()
    env.pos = {"agent_1": (6, 3), "agent_2": (7, 7)}
    env.step(WAIT)
    assert not env.door_open


def test_escape_needs_both_agents_on_their_exits():
    env = fresh_env()
    env.door_open = True
    env.pos = {"agent_1": (1, 0), "agent_2": (0, 6)}
    env.step(UP)  # agent_1 reaches its exit, agent_2 is not there yet
    assert not any(env.terminations.values())
    env.step(RIGHT)
    assert all(env.terminations.values())
    assert env.rewards == {"agent_1": R["escape"], "agent_2": R["escape"]}  # both get the bonus


def test_team_reward_is_the_same_for_both():
    env = fresh_env(team_reward=True)
    env.step(DOWN)  # illegal, only agent_1 is at fault
    assert env.rewards["agent_1"] == env.rewards["agent_2"] < 0


def test_episode_is_cut_after_max_moves():
    env = fresh_env(max_moves=4)
    for _ in range(4):
        env.step(WAIT)
    assert all(env.truncations.values())


def test_minimal_rewards_have_no_hints():
    env = fresh_env(rewards=MINIMAL_REWARDS)
    env.step(DOWN)  # illegal move, would cost extra with the shaped rewards
    assert env.rewards["agent_1"] == -1
    env.pos = {"agent_1": (6, 3), "agent_2": (6, 4)}
    env.step(WAIT)  # agent_2 pushes the door
    assert env.rewards["agent_2"] == 300 - 1
