# Neuroevolution Pac-Man

Pac-Man in pygame where 50 games run side by side, each played by its own small neural
network. Pac-Men that get caught by a ghost stop; when all are dead, the best brains are
copied, crossed over and mutated into the next generation. Clearing a level starts a new
one and the score keeps counting.

```
pip install -r requirements.txt
python pacman_ai.py                 # watch it train
python pacman_ai.py --headless 100  # train without a window
python pacman_ai.py --engine 2      # start with engine 2 (look-ahead)
python pacman_ai.py --resume        # go on from the saved brain
```

Controls: `1`-`5` speed, `SPACE` pause, `E` switch engine, `N` next generation, `S` save best brain, `ESC` quit.

## Two engines
- **Engine 1, evolution** (default): 50 small brains per generation, described below.
  Saved in `best_brain.npy`.
- **Engine 2, look-ahead + backpropagation**: plans its route before it moves, and one network
  trained with gradients judges the plans. Saved in `best_lookahead.npz`.

`E` switches while the game runs; each engine keeps its progress until you quit.

Engine 2 tries out thousands of routes 24 steps ahead with an exact copy of the game rules that
runs in numpy (`lookahead.py`; only blue ghosts are random). Clearing the level beats surviving,
which beats dying late. Routes that are equal on that are compared by what they collect plus the
value of the position where they end. That value comes from a network (45 -> 128 -> 64 -> 1, ReLU)
trained with hand-written backpropagation (`backprop.py`, TD(lambda)) on the games it plays.
Rewards: dot 0.01, cleared level 1, ghosts 0.1 per 1000 points, death -2.
The network is saved every 10 rounds, and only replaces one that was trained for a shorter time.

The game rules are in `game.py`.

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
