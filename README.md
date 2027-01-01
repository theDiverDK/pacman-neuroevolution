# Neuroevolution Pac-Man

Pac-Man in pygame where 50 games run side by side and the computer learns to play. There are two
engines to switch between: one evolves small neural networks, the other plans ahead and trains a
network with backpropagation. Each game has one life; clearing a level starts a new one and the
score keeps counting.

```
pip install -r requirements.txt
python pacman_ai.py                 # watch it train
python pacman_ai.py --headless 100  # train without a window
python pacman_ai.py --engine 2      # start with engine 2 (look-ahead)
python pacman_ai.py --engine 2 --watch   # one big game while all games train
python pacman_ai.py --play          # watch engine 2's saved network, no learning
python pacman_ai.py --resume        # go on from the saved brain (works with both engines)
```

Controls: `1`-`5` speed, `SPACE` pause, `E` switch engine, `V` one/all games, `N` next generation, `S` save best brain, `ESC` quit.

## Two engines
| | Engine 1 (default) | Engine 2 |
|---|---|---|
| Learns by | evolution | backpropagation |
| Chooses a move by | scoring the four directions | trying out routes 24 steps ahead |
| Network | one per Pac-Man, 857 weights | one shared by all games, 14,209 weights |
| When a game is lost | waits for the next generation | starts again from level 1 at once |
| Saved in | `best_brain.npy` | `best_lookahead.npz` |

`E` switches while the game runs; each engine keeps its progress until you quit.

`V` shows one big game at a speed you can follow (`1`-`5`), while all 50 games train at full speed in
the background. It is an extra game, played by engine 2's network as it is being trained, or by
engine 1's best brain so far.

## Engine 2: look-ahead + backpropagation
**Planning.** An exact copy of the game rules in numpy advances thousands of positions at once, so
many routes can be tried before each move (only blue ghosts are random). Clearing the level beats
surviving, which beats dying late. Routes that are equal on that are compared by what they collect
plus the value of the position where they end. The longer Pac-Man has gone without food, the more the
distance to the nearest dot counts, so that the last dots of a level get eaten in time.

The games are shared out among 8 processes (fewer on a computer with fewer cores; `--workers N` to
change it), which makes this 3-4 times as fast. The plans are the same as with one process.

**The network** (45 -> 128 -> 64 -> 1, ReLU) predicts that value: the reward still to come. It sees
5 numbers per ghost and 25 about the rest, such as safe cells, dots left, timers and level. It is
trained with hand-written backpropagation (TD(lambda)) on the games it plays.
Rewards: dot 0.01, cleared level 1, ghosts 0.1 per 1000 points, death -2.

**On screen.** *Levels cleared* and *deaths* are totals for all games since the start, *level now* is
the average level of the 50 running games, and *top level* is the highest level a single game has
reached. A round is 64 steps of all games followed by some learning.

**Steady training.** The learning rate falls the longer the network has been trained, and the games
are played by a moving average of the trained network. Without this, a round of learning now and then
made the network worse for a while, and many games were lost at once. Continuing from four trained
networks for 110 rounds gave 13 deaths in 3,954 levels with it and 44 in 3,941 without.

**Saving.** The averaged network is saved every 10 rounds, and only replaces one that was trained for
a shorter time. `--play` shows the saved network without changing it.

**Results.** Four networks trained from scratch for 330 rounds (13-14 minutes each, before the steadier
training and the extra processes were added) then played 96 games from level 1 without learning: 91 of them (95 %) cleared the
first 50 levels on one life, with an average score of about 137,000. The other five were lost on
levels 6-11. A saved brain of engine 1 got to level 1.4 and about 4,100 points on average over 200
games. From level 21 on the ghosts never turn blue, so everything is predictable.

Most of the strength comes from planning; the network adds to it. Deaths per level, each measured
in one short run on levels 1-18 with an early version:

| Steps ahead | Handwritten evaluation | Network |
|---|---|---|
| 10 | 41 % | 23 % |
| 14 | 19 % | 12 % |
| 20 | 5.5 % | 3.4 % (only 2 deaths) |

## The brain of engine 1
One shared MLP (12 -> 24 -> 16 -> 8 -> 1, tanh, 857 weights) scores each of the four
directions; the best open one is taken. Inputs per direction: open, on the path to the nearest
pellet, closeness of pellet / dangerous ghost / edible ghost / power pellet, last move, room to
run before a ghost arrives, pellets in that room; plus frightened timer, danger at the current
tile and fraction of dots left.

## Evolution (engine 1)
Each generation: the best brain is kept unchanged, one copy of it gets a little mutation, and
the other 48 are bred by neuron-wise crossover of the top 12 with coarse/medium/fine mutation.
Fitness = score + 3 per step survived + 200 per blue ghost eaten + 500 per cleared level.

## The ghosts
They follow the arcade rules: each ghost's own targeting (including Inky's use of Blinky and the
"facing up" bug), scatter/chase timing, speeds per level, slow tunnels, Blinky speeding up near
the end of a level, dot-counted release from the house and eaten ghosts returning as eyes.
Dot limits are scaled to this smaller maze.

## Files
- `pacman_ai.py`: window, both engines and evolution
- `game.py`: maze, game rules and the inputs of engine 1
- `lookahead.py`: fast copy of the rules, planning and the inputs of engine 2
- `backprop.py`: the network of engine 2 and its training
