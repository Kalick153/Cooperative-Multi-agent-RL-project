# Cooperative Multi-Agent Maze Escape

Two agents have to escape a maze together. A door blocks the way, and it opens only when both agents stand
in front of it and one of them pushes. After that, each agent has to reach its own exit. The game is won when
both agents are on their exits at the same time.

![Two agents escaping the hard maze](escape.gif)

The agents are trained with PPO. I compare three ways of training them (independent agents, one shared
network, and MAPPO) on four mazes of increasing difficulty.

## Main results

- All three methods learn to solve all four mazes, including the hardest one, in about 35 moves.
- Independent PPO, the simplest method, learns the fastest: up to 1.8x less training. It is also the only
  one that never got stuck (26 out of 26 training runs).
- MAPPO's centralised critic doesn't help here. Each agent already sees almost the whole maze, so the critic
  gets no extra information.
- Most of the hand-made reward hints are not needed. With only a time penalty, a door bonus and an escape
  bonus, independent PPO learns just as fast.

## The environment

- 8x8 grid. The two agents start in the bottom corners and take turns.
- Actions: up, right, down, left, wait/push.
- Each agent sees its own position, the other agent's position, the door, whether the door is open, and
  which corner is its exit.
- Written as a [PettingZoo](https://pettingzoo.farama.org/) environment.

| Maze | What's different |
|---|---|
| `easy` | The door is always in the middle. |
| `random_gate` | The door is in a random place in every game. |
| `switched` | Random door, and the exits are swapped, so the agents have to cross paths. |
| `hard` | Like `switched`, plus a second wall that can only be passed at the edges. |

**Rewards.** Both agents get +300 when the door opens and +500 when they escape. There are also small
penalties for walking into walls or into each other, going back to cells already visited, waiting for no
reason, and for every move while the door is still closed. The exact numbers are in the table
[below](#training-without-reward-hints).

## Methods

All three methods use the same PPO code and settings. They only differ in what the agents share:

| Method | Policy network | Value network (critic) | Reward |
|---|---|---|---|
| IPPO | one per agent | one per agent, sees the agent's own view | own |
| Shared PPO | one for both agents | one for both agents, sees the agent's own view | own |
| MAPPO | one for both agents | one for both agents, sees the whole state | team average |

Each method is trained on each maze 5 times, with different random seeds.

## Results

After training, each model plays 1000 test games. A game is lost if the agents haven't escaped after 100 moves.

- **Seeds solved**: how many of the trained models win at least 90% of the test games.
- **Escape rate**: the share of test games won, averaged over all models.
- **Moves to escape**: the average length of a won game.
- **Training steps to 90%**: how many moves were played in training before the escape rate reached 90%.

| Maze | Method | Seeds solved | Escape rate | Moves to escape | Training steps to 90% |
|---|---|---|---|---|---|
| `easy` | IPPO | 5/5 | 100% | 27 | 0.9M |
| `easy` | Shared PPO | 5/5 | 100% | 27 | 1.6M |
| `easy` | MAPPO | 5/5 | 100% | 27 | 1.6M |
| `random_gate` | IPPO | 5/5 | 99.9% | 33 | 1.3M |
| `random_gate` | Shared PPO | 4/5 | 80% | 33 | 1.8M |
| `random_gate` | MAPPO | 4/5 | 80% | 33 | 1.8M |
| `switched` | IPPO | 5/5 | 100% | 35 | 1.2M |
| `switched` | Shared PPO | 5/5 | 100% | 36 | 1.8M |
| `switched` | MAPPO | 5/5 | 100% | 35 | 1.8M |
| `hard` | IPPO | 5/5 | 100% | 35 | 4.0M |
| `hard` | Shared PPO | 5/5 | 100% | 37 | 4.3M |
| `hard` | MAPPO | 5/5 | 99.9% | 36 | 4.3M |

![Escape rate during training](results/learning_curves.png)

- IPPO reached 90% first on every maze, with every seed. A likely reason: the two agents have different
  jobs (different start corners and exits). A shared network has to learn both jobs at once, separate
  networks don't.
- Shared PPO and MAPPO give the same results, so the centralised critic and the team reward make no
  difference here.
- 2 of the 60 runs got stuck: the agents learned to open the door but never found the exits.
- The trained models also win every test game when they always take their most likely move, instead of
  picking moves at random from their policy.

### Training without reward hints

All the results above use the full rewards, which have several hand-made hints on top of the two real
goals. To check if the hints are needed, I also trained with minimal rewards: only a cost for every move and
the two goals. This was done on `easy` and `hard`, 3 seeds each.

| What happens | Full rewards | Minimal rewards |
|---|---|---|
| The door opens | +300 to both agents | +300 to both agents |
| Both agents are on their exits | +500 to both agents | +500 to both agents |
| Any move | -0.05 x row (0 in the top row, -0.35 in the bottom row) | -1 |
| Any move while the door is closed | -3 | - |
| Walking into a wall | -1 | - |
| Walking into the other agent | -4 | - |
| Going back to a cell already visited | -0.5 | - |
| Waiting when it does nothing | -3 | - |
| Waiting on your own exit | +0.35 | - |

Results with the minimal rewards:

| Maze | Method | Seeds solved | Escape rate | Moves to escape | Training steps to 90% |
|---|---|---|---|---|---|
| `easy` | IPPO | 3/3 | 100% | 27 | 0.9M |
| `easy` | Shared PPO | 1/3 | 33.3% | 27 | 1.6M |
| `easy` | MAPPO | 2/3 | 66.7% | 27 | 1.5M |
| `hard` | IPPO | 3/3 | 100% | 36 | 4.0M |
| `hard` | Shared PPO | 3/3 | 100% | 35 | 4.7M |
| `hard` | MAPPO | 3/3 | 99.9% | 36 | 4.7M |

![Escape rate during training with minimal rewards](results/learning_curves_minimal.png)

- IPPO learns just as fast as with the full rewards, so most of the hints are not needed.
- Shared PPO and MAPPO got stuck in 3 of their 6 runs on `easy`.
- In both experiments, all the stuck runs were Shared PPO or MAPPO on a maze without the second wall. The
  second wall seems to help: it leads the agents to the edges, right below the exits.

## Run it yourself

```bash
pip install -r requirements.txt

python train.py --algo ippo --maze hard                # train one model, about 10 minutes
python evaluate.py saved-models/ippo_hard.pt           # test it on 1000 games
python evaluate.py saved-models/ippo_hard.pt --watch   # watch it play

python experiments.py run --workers 12                 # all 60 runs, about 35 minutes on an M4 Pro
python experiments.py report                           # tables and charts in results/

pytest                                                 # tests for the environment
```

## Files

- [escape_env.py](escape_env.py) - the environment
- [ppo.py](ppo.py) - PPO and the three methods
- [train.py](train.py) - trains one model
- [evaluate.py](evaluate.py) - testing, watching, GIFs
- [experiments.py](experiments.py) - runs all experiments and makes the tables and charts
- [results/](results/) - tables, charts and the learning curves of every run
- [saved-models/](saved-models/) - one trained model for every method and maze
- [tests/](tests/) - tests for the environment rules
- [v1/](v1/) - the original course project

## Version 1: the original course project

The project started as a course project ([notebook](v1/AI%20models%20project.ipynb),
[report](v1/AI_models_project_Valiev.pdf)). In that version both agents used independent PPO and were
trained one maze at a time in a notebook.

| Maze | Training | Escape rate | Moves to escape |
|---|---|---|---|
| `easy` | 50 rounds | 100% | 30 |
| `random_gate` | 50 rounds | 100% | 35 |
| `switched` | 60 rounds | 85% | 38 |
| `hard` | 120 rounds with changes to the rewards and learning rate, then 50 rounds of fine-tuning | 100% | 36 |

100 test games per maze, with the agents always taking their most likely move. One round is 128 training games.

![Version 1 agents escaping the hard maze](v1/fast_gif.gif)

What changed in version 2:

- Fixed two reward bugs: the penalty for walking into the other agent never worked, and the agents could
  walk back and forth in front of the open door without any penalty.
- Rewrote the environment with the standard PettingZoo API, and added tests.
- Rewrote PPO (GAE, minibatches, learning rate decay). One set of settings now works for all mazes, without
  manual tuning.
- Added the comparison of three methods, the minimal-reward experiment, and several seeds per setup.
- 128 games are played in parallel, so a training run on the hard maze takes about 10 minutes on a laptop.

I used [Claude Code](https://claude.com/claude-code) to help polish the code and the comments in version 2.

## Sources

[OpenAI Spinning Up](https://spinningup.openai.com/en/latest/index.html)  
[PettingZoo documentation and tutorials](https://pettingzoo.farama.org/)  
[PPO algorithm explanation on YouTube](https://www.youtube.com/watch?v=5P7I-xPq8u8)  
[DQN RL Paper Explained](https://www.youtube.com/watch?v=H1NRNGiS8YU&t=2342s) (Initially I spent a lot of time with DQN before switching to PPO)  
[Big research paper on optimal parameters for PPO](https://arxiv.org/abs/2006.05990)  
[The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955) (MAPPO)  
[Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?](https://arxiv.org/abs/2011.09533) (IPPO)
