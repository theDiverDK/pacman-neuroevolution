# Neuroevolution Pac-Man

Pac-Man in pygame where 50 games run side by side, each played by its own small neural
network. Pac-Men that get caught by a ghost stop; when all are dead, the best brains are
copied, crossed over and mutated into the next generation. Clearing a level starts a new
one and the score keeps counting.

```
pip install -r requirements.txt
python pacman_ai.py                 # watch it train
python pacman_ai.py --headless 100  # train without a window
python pacman_ai.py --engine 2      # start with engine 2 (backpropagation)
python pacman_ai.py --resume        # go on from the saved brain
```

Controls: `1`-`5` speed, `SPACE` pause, `E` switch engine, `N` next generation, `S` save best brain, `ESC` quit.

## Two engines
- **Engine 1, evolution** (default): 50 small brains per generation, described below.
  Saved in `best_brain.npy`.
- **Engine 2, backpropagation**: one larger network plays all 50 games and is trained with
  gradients. Saved in `best_backprop.npz`.

`E` switches while the game runs; each engine keeps its progress until you quit.

Engine 2 is reinforcement learning (PPO) written in plain numpy in `backprop.py`. A policy network
(57 -> 256 -> 128 -> 1, ReLU) scores each direction and a value network (228 -> 256 -> 128 -> 1)
predicts the future score. Every round of steps, moves that turned out better than predicted are
made more likely. Besides engine 1's inputs it sees each ghost separately, the ghosts' timers, and
which cells can be reached ahead of the ghosts, knowing that they do not turn round.
Its record is the average of 200 games in a row, engine 1's is the best single game.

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
