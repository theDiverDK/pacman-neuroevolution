"""
Neuroevolution Pac-Man
======================
50 Pac-Man games run side by side, every Pac-Man driven by its own deep neural
network.  The network (12 -> 24 -> 16 -> 8 -> 1, tanh) is a "direction scorer": it is
applied to each of the four directions (up/down/left/right) and Pac-Man takes the
best-scoring open one.  A Pac-Man that is caught by a ghost is stopped.  There is no
time limit: clearing all pellets starts a fresh level (score is kept) and the game
goes on until the Pac-Man is caught.  When every Pac-Man is dead the best brains are
crossed over and slightly mutated to form the next generation.

That is engine 1.  Engine 2 plays the same game with a bigger network that is trained by
backpropagation instead (reinforcement learning, see backprop.py): all 50 games share one
network, and a game that ends is replaced by a new one at once.

Controls
    1 2 3 4 5   speed 1x / 2x / 5x / 20x / MAX
    SPACE       pause
    N           end the current generation now (engine 1)
    E           switch between engine 1 (evolution) and engine 2 (backpropagation)
    S           save the best brain seen so far
    ESC / Q     quit

Run:   python pacman_ai.py            (add --resume to go on from the saved brain)
       python pacman_ai.py --engine 2      (start with engine 2)
       python pacman_ai.py --headless 30   (train 30 generations/rounds, no window)
"""
import argparse
import os
import random
import sys
import time
from collections import deque

import numpy as np

from backprop import PPO

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
POP = 50                    # games / Pac-Men simulated at once
STEP_HZ = 10                # game steps per second (1 step = 1 tile for Pac-Man)
STARVE_STEPS = 150          # no pellet eaten for this long -> Pac-Man gives up (0 = off)

# The brain is one small network applied to every direction: its 12 inputs describe a single
# direction (9 numbers) plus 3 global numbers, its output is that direction's score.
N_IN = 39                                # numbers produced by Game.features() per step
LAYERS = [12, 24, 16, 8, 1]              # input, 3 hidden layers, output score
FIT_TIME = 3.0                           # fitness reward per step survived (on top of score)
FIT_GHOST = 200.0                        # extra fitness per blue ghost eaten (on top of its 200-1600 points)
FIT_LEVEL = 500.0                        # extra fitness per cleared level

# Next generation: [0] best brain unchanged, [1] best brain with a little mutation, rest bred
CLONE_MUTATION = (0.03, 0.03)   # (rate, sigma) for the mutated copy of the best brain
PARENT_POOL = 12            # children are bred from this many top brains
# (rate, sigma) of the mutation: children cycle through coarse, medium and fine settings
MUTATIONS = [(0.10, 0.30), (0.05, 0.10), (0.03, 0.03)]

# Ghost rules of the arcade original.  A step is one Pac-Man tile, so its duration in game
# seconds depends on Pac-Man's current speed; all ghost timers below are in game seconds.
FULL_SPEED = 75.75 / 8      # tiles per second at "100 %" speed
EYES_SPEED = 1.5            # eaten ghost on its way home
LEAVE_SPEED = 0.5           # ghost coming out of the house
FLASH_SECS = 2.0            # blue ghosts flash this long before they recover
# blue time per level (from level 19 on: ghosts only turn around)
FRIGHT_SECS = [6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1, 0, 1]
ARCADE_DOTS = 244           # dot counts below are for the arcade maze and get scaled to this one


def level_rules(level):
    """Arcade difficulty table: speeds (fraction of FULL_SPEED), timers and dot limits."""
    if level == 1:
        r = dict(pac=.80, pac_eat=.71, ghost=.75, tunnel=.40, elroy=(.80, .85),
                 pac_fr=.90, pac_fr_eat=.79, ghost_fr=.50)
        modes = [7, 20, 7, 20, 5, 20, 5]
    elif level <= 4:
        r = dict(pac=.90, pac_eat=.79, ghost=.85, tunnel=.45, elroy=(.90, .95),
                 pac_fr=.95, pac_fr_eat=.83, ghost_fr=.55)
        modes = [7, 20, 7, 20, 5, 1033, 1 / 60]
    else:
        r = dict(pac=1.0, pac_eat=.87, ghost=.95, tunnel=.50, elroy=(1.0, 1.05),
                 pac_fr=1.0, pac_fr_eat=.87, ghost_fr=.60)
        if level >= 21:
            r.update(pac=.90, pac_eat=.79)
        modes = [5, 20, 5, 20, 5, 1037, 1 / 60]
    r["modes"] = modes + [float("inf")]                 # scatter, chase, scatter, ... chase forever
    r["fright"] = FRIGHT_SECS[level - 1] if level <= len(FRIGHT_SECS) else 0
    # Blinky speeds up ("Cruise Elroy") when this many dots are left, and again at half of it
    for last, dots in ((1, 20), (2, 30), (5, 40), (8, 50), (11, 60), (14, 80), (18, 100), (10 ** 9, 120)):
        if level <= last:
            r["elroy_dots"] = dots
            break
    # dots eaten before Pinky, Inky and Clyde leave; or no dot eaten for release_secs
    r["release"] = {1: (0, 0, 30, 60), 2: (0, 0, 0, 50)}.get(level, (0, 0, 0, 0))
    r["release_secs"] = 4 if level <= 4 else 3
    return r


SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_brain.npy")

# Engine 2 (backpropagation)
PPO_FILE = os.path.join(os.path.dirname(SAVE_FILE), "best_backprop.npz")
LEVEL_REWARD = 500.0        # in points, on top of the score
DEATH_REWARD = -500.0
RECORD_GAMES = 200          # its record is the average score of this many games in a row

# --------------------------------------------------------------------------
# Maze
# --------------------------------------------------------------------------
LAYOUT = [
    "###################",
    "#........#........#",
    "#O##.###.#.###.##O#",
    "#.................#",
    "#.##.#.#####.#.##.#",
    "#....#...#...#....#",
    "####.###.#.###.####",
    "   #.#.......#.#   ",
    "####.#.##-##.#.####",
    "      .#GGG#.      ",
    "####.#.#####.#.####",
    "   #.#.......#.#   ",
    "####.###.#.###.####",
    "#........#........#",
    "#.##.###.#.###.##.#",
    "#O.#.....P.....#.O#",
    "##.#.#.#####.#.#.##",
    "#....#...#...#....#",
    "#.######.#.######.#",
    "#.................#",
    "###################",
]
W, H = len(LAYOUT[0]), len(LAYOUT)
assert all(len(r) == W for r in LAYOUT), "maze rows must all have the same width"

PAC_DIRS = [(0, -1), (0, 1), (-1, 0), (1, 0)]        # action order: up, down, left, right
GHOST_DIRS = [(0, -1), (-1, 0), (0, 1), (1, 0)]      # classic tie-break order
BIG = 1000.0


def _build_maze():
    wall = [[c == "#" for c in row] for row in LAYOUT]
    house, door, start = set(), None, None
    for y, row in enumerate(LAYOUT):
        for x, c in enumerate(row):
            if c == "G":
                house.add((x, y))
            elif c == "-":
                door = (x, y)
            elif c == "P":
                start = (x, y)

    def walkable(x, y):
        return not wall[y][x] and (x, y) not in house and (x, y) != door

    # flood fill from Pac-Man's start; anything unreachable becomes wall
    reach, todo = {start}, deque([start])
    while todo:
        x, y = todo.popleft()
        for dx, dy in PAC_DIRS:
            nx, ny = (x + dx) % W, y + dy
            if 0 <= ny < H and walkable(nx, ny) and (nx, ny) not in reach:
                reach.add((nx, ny))
                todo.append((nx, ny))
    for y in range(H):
        for x in range(W):
            if (x, y) not in reach and (x, y) not in house and (x, y) != door:
                wall[y][x] = True

    cells = sorted(reach, key=lambda p: (p[1], p[0]))
    cid = [[-1] * W for _ in range(H)]
    for i, (x, y) in enumerate(cells):
        cid[y][x] = i
    n = len(cells)

    nbr = np.full((n, 4), -1, dtype=np.int64)
    for i, (x, y) in enumerate(cells):
        for a, (dx, dy) in enumerate(PAC_DIRS):
            nx, ny = (x + dx) % W, y + dy
            if 0 <= ny < H and cid[ny][nx] >= 0:
                nbr[i, a] = cid[ny][nx]

    # all-pairs walking distance (BFS from every cell)
    dist = np.full((n, n), 999.0, dtype=np.float32)
    for s in range(n):
        dist[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nbr[u]:
                if v >= 0 and dist[s, v] == 999.0:
                    dist[s, v] = dist[s, u] + 1
                    q.append(int(v))

    ghost_nbrs = {}
    for (x, y) in cells:
        ghost_nbrs[(x, y)] = []
        for dx, dy in GHOST_DIRS:
            nx, ny = (x + dx) % W, y + dy
            if 0 <= ny < H and cid[ny][nx] >= 0:
                ghost_nbrs[(x, y)].append((nx, ny, dx, dy))

    pen_dot = np.full(n, BIG, dtype=np.float32)
    pen_pow = np.full(n, BIG, dtype=np.float32)
    for i, (x, y) in enumerate(cells):
        if LAYOUT[y][x] == ".":
            pen_dot[i] = 0
        elif LAYOUT[y][x] == "O":
            pen_pow[i] = 0

    return dict(wall=wall, house=house, door=door, start=start, cells=cells, cid=cid, nbr=nbr,
                dist=dist, ghost_nbrs=ghost_nbrs, pen_dot=pen_dot, pen_pow=pen_pow)


_M = _build_maze()
WALL = _M["wall"]
HOUSE = _M["house"]
DOOR = _M["door"]
START = _M["start"]
CELLS = _M["cells"]
CID = _M["cid"]
NBR = _M["nbr"]
DIST = _M["dist"]
GNBR = _M["ghost_nbrs"]
PEN_DOT0 = _M["pen_dot"]
PEN_POW0 = _M["pen_pow"]
N_DOTS = int((PEN_DOT0 == 0).sum() + (PEN_POW0 == 0).sum())     # power pellets count too
DOT_SCALE = N_DOTS / ARCADE_DOTS
START_CID = CID[START[1]][START[0]]
HOUSE_Y = next(iter(HOUSE))[1]
DOOR_X, DOOR_Y = DOOR
EXIT_Y = DOOR_Y - 1

# --------------------------------------------------------------------------
# Game
# --------------------------------------------------------------------------
G_HOUSE, G_LEAVING, G_OUT, G_EYES = 0, 1, 2, 3
BLINKY, PINKY, INKY, CLYDE = 0, 1, 2, 3
GHOST_CORNERS = [(W - 3, -3), (2, -3), (W - 1, H + 1), (0, H + 1)]   # outside the maze, so they circle
TUNNEL = {(x, HOUSE_Y) for x in range(W) if x < 4 or x >= W - 4}    # ghosts are slow in here
NO_UP = {(x, y) for x in (DOOR_X - 1, DOOR_X + 1) for y in (EXIT_Y, START[1])}   # no turning up here
GHOST_START = [(DOOR_X, EXIT_Y), (DOOR_X, HOUSE_Y), (DOOR_X - 1, HOUSE_Y), (DOOR_X + 1, HOUSE_Y)]



class Ghost:
    __slots__ = ("kind", "x", "y", "px", "py", "dx", "dy", "state", "dots", "fright", "acc", "rev")

    def __init__(self, kind):
        self.kind = kind
        self.x, self.y = GHOST_START[kind]
        self.px, self.py = self.x, self.y
        self.dx, self.dy = -1, 0
        self.state = G_OUT if kind == 0 else G_HOUSE
        self.dots = 0                   # dots eaten while first in line to leave the house
        self.fright = False
        self.acc = 0.0
        self.rev = False


class Game:
    """One Pac-Man maze.  Pac-Man makes one tile move per step."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.cell = START_CID
        self.x, self.y = START
        self.dir = (-1, 0)
        self.pen_dot = PEN_DOT0.copy()
        self.pen_pow = PEN_POW0.copy()
        self.dots_left = N_DOTS
        self.score = 0
        self.t = 0
        self.alive = True
        self.cause = None
        self.since_eat = 0
        self.fright_t = 0
        self.combo = 0
        self.level = 1
        self._reset_actors()
        self.pellets_eaten = 0
        self.ghosts_eaten = 0
        self.last_action = -1
        self.eaten = []         # cells cleared since the renderer last looked
        self.refilled = False

    def _reset_actors(self):
        """Pac-Man and the ghosts back to their starting positions (new game or new level)."""
        self.cell = START_CID
        self.x, self.y = START
        self.pprev = START
        self.dir = (-1, 0)
        self.fright_t = 0
        self.combo = 0
        self.since_eat = 0
        self.mode_i = 0
        self.rules = level_rules(self.level)
        self.mode_t = self.rules["modes"][0]
        self.scatter = True
        self.no_dot_t = 0.0
        self.ghosts = [Ghost(k) for k in range(4)]
        self.last_action = -1

    # -- brain inputs ------------------------------------------------------
    def features(self):
        c = self.cell
        nb = NBR[c]
        legal = nb >= 0
        nbc = np.where(legal, nb, c)
        dn = DIST[nbc]                                  # (4, N) distances from each neighbour cell

        danger, edible = [], []
        for g in self.ghosts:
            if g.state in (G_HOUSE, G_EYES):
                continue
            gc = CID[g.y][g.x]
            if gc >= 0:
                (edible if g.fright else danger).append(gc)

        f = np.zeros(N_IN, dtype=np.float32)
        f[0:4] = legal

        food = self.pen_dot if self.pen_dot.min() == 0 else self.pen_pow   # only power pellets left?
        dp = np.where(legal, (dn + food).min(axis=1), BIG)
        m = dp.min()
        if m < BIG / 2:
            f[4:8] = dp == m                            # step that leads to nearest pellet
        f[8:12] = np.where(legal, 1.0 / (1.0 + dp), 0.0)

        if danger:
            f[12:16] = np.where(legal, 1.0 / (1.0 + dn[:, danger].min(axis=1)), 0.0)
            f[25] = 1.0 / (1.0 + DIST[c, danger].min())
        if edible:
            f[16:20] = np.where(legal, 1.0 / (1.0 + dn[:, edible].min(axis=1)), 0.0)
        f[20:24] = np.where(legal, 1.0 / (1.0 + (dn + self.pen_pow).min(axis=1)), 0.0)

        f[24] = self.fright_t / FRIGHT_SECS[0]
        f[26] = self.dots_left / N_DOTS

        if self.last_action >= 0:
            f[27 + self.last_action] = 1.0                      # what I did last step
        # room to run: cells whose shortest path from here starts with this step, limited to
        # cells Pac-Man reaches before any dangerous ghost does (and how many pellets are in it)
        reach = (dn + 1.0) == DIST[c][None, :]
        if danger:
            reach &= (dn + 1.0) < DIST[danger].min(axis=0)[None, :]
        reach &= legal[:, None]
        f[31:35] = reach.sum(axis=1) / 60.0
        f[35:39] = (reach & (self.pen_dot == 0)[None, :]).sum(axis=1) / 20.0
        return f

    # -- simulation --------------------------------------------------------
    def step(self, action):
        self.t += 1
        self.last_action = action
        for g in self.ghosts:
            g.px, g.py = g.x, g.y
        self.pprev = (self.x, self.y)

        nb = NBR[self.cell, action]
        if nb >= 0:
            self.cell = int(nb)
            self.x, self.y = CELLS[self.cell]
            self.dir = PAC_DIRS[action]
        ate = self._eat()

        self._collide()
        if not self.alive:
            return

        r = self.rules
        blue = self.fright_t > 0
        pac_speed = r[("pac_fr_eat" if ate else "pac_fr") if blue else ("pac_eat" if ate else "pac")]
        dt = 1.0 / (FULL_SPEED * pac_speed)             # game seconds this step took
        if blue:                                        # the scatter/chase clock stands still
            self.fright_t -= dt
            if self.fright_t <= 0:
                self.fright_t = 0
                for g in self.ghosts:
                    g.fright = False
        else:
            self.mode_t -= dt
            if self.mode_t <= 0:
                self.mode_i += 1
                self.scatter = self.mode_i % 2 == 0
                self.mode_t += r["modes"][self.mode_i]
                self._turn_ghosts()
        self._release_ghosts(0.0 if ate else dt)

        for g in self.ghosts:
            g.acc += FULL_SPEED * self._ghost_speed(g) * dt
            while g.acc >= 1.0:
                g.acc -= 1.0
                self._move_ghost(g)
                self._collide()
                if not self.alive:
                    return

        if STARVE_STEPS and self.since_eat > STARVE_STEPS:
            self.alive, self.cause = False, "starved"

    def _turn_ghosts(self):
        for g in self.ghosts:
            if g.state != G_EYES:
                g.rev = True

    def _release_ghosts(self, dt):
        """Only the first ghost in line counts dots; a pause in the eating also lets it out."""
        self.no_dot_t = self.no_dot_t + dt if dt else 0.0
        for g in self.ghosts:
            if g.state != G_HOUSE:
                continue
            if g.dots < self.rules["release"][g.kind] * DOT_SCALE:
                if self.no_dot_t < self.rules["release_secs"]:
                    return
                self.no_dot_t = 0.0
            g.state = G_LEAVING

    def _ghost_speed(self, g):
        r = self.rules
        if g.state == G_EYES:
            return EYES_SPEED
        if g.state != G_OUT:
            return LEAVE_SPEED
        if (g.x, g.y) in TUNNEL:
            return r["tunnel"]
        if g.fright:
            return r["ghost_fr"]
        if g.kind == BLINKY:
            limit = r["elroy_dots"] * DOT_SCALE
            if self.dots_left <= limit:
                return r["elroy"][self.dots_left <= limit / 2]
        return r["ghost"]

    def _eat(self):
        """Eat what is on this cell; True if there was anything."""
        c = self.cell
        self.since_eat += 1
        if self.pen_dot[c] == 0:
            self.pen_dot[c] = BIG
            self.pellets_eaten += 1
            self.score += 10
            self.since_eat = 0
            self.eaten.append(c)
        elif self.pen_pow[c] == 0:
            self.pen_pow[c] = BIG
            self.score += 50
            self.since_eat = 0
            self.eaten.append(c)
            self.fright_t = self.rules["fright"]
            self.combo = 0
            self._turn_ghosts()
            for g in self.ghosts:
                if g.state != G_EYES:
                    g.fright = self.fright_t > 0
        else:
            return False
        self.dots_left -= 1
        for g in self.ghosts:
            if g.state == G_HOUSE:
                g.dots += 1
                break
        if self.dots_left == 0:                         # level cleared: fresh maze, score is kept
            self.pen_dot = PEN_DOT0.copy()
            self.pen_pow = PEN_POW0.copy()
            self.dots_left = N_DOTS
            self.level += 1
            self.refilled = True
            self.eaten.clear()
            self._reset_actors()
        return True

    def _collide(self):
        px, py = self.x, self.y
        for g in self.ghosts:
            if g.state in (G_HOUSE, G_EYES):
                continue
            hit = (g.x == px and g.y == py) or \
                  ((g.x, g.y) == self.pprev and (g.px, g.py) == (px, py))
            if not hit:
                continue
            if g.fright:
                self.score += 200 * (2 ** self.combo)
                self.combo += 1
                self.ghosts_eaten += 1
                g.state, g.fright, g.rev = G_EYES, False, False
            else:
                self.alive, self.cause = False, "caught"
                return

    def _move_ghost(self, g):
        if g.state == G_HOUSE:
            return
        if g.state == G_EYES:                           # shortest way home, then in through the door
            if g.x == DOOR_X and EXIT_Y <= g.y <= HOUSE_Y:
                g.y += 1
                if g.y >= HOUSE_Y:
                    g.y = HOUSE_Y
                    g.state = G_HOUSE
            else:
                home = CID[EXIT_Y][DOOR_X]
                self._go(g, min(GNBR[(g.x, g.y)], key=lambda o: DIST[CID[o[1]][o[0]], home]))
            return
        if g.state == G_LEAVING:
            if g.y == HOUSE_Y and g.x != DOOR_X:
                g.x += 1 if g.x < DOOR_X else -1
            else:
                g.y -= 1
                if g.y <= EXIT_Y:
                    g.y = EXIT_Y
                    g.state = G_OUT
                    g.dx, g.dy = (1 if g.rev else -1), 0    # goes left, or right if told to turn
                    g.rev = False
            return

        allopts = GNBR[(g.x, g.y)]
        if g.rev:
            g.rev = False
            back = [o for o in allopts if o[2] == -g.dx and o[3] == -g.dy]
            if back:
                self._go(g, back[0])
                return
        opts = [o for o in allopts if not (o[2] == -g.dx and o[3] == -g.dy)] or allopts
        if g.fright:                                    # random direction, else first open one
            d = self.rng.choice(GHOST_DIRS)
            self._go(g, next((o for o in opts if o[2:] == d), opts[0]))
            return
        if (g.x, g.y) in NO_UP:
            opts = [o for o in opts if o[3] != -1] or opts
        tx, ty = self._target(g)
        best, bd = opts[0], 1e9
        for o in opts:
            d = (o[0] - tx) ** 2 + (o[1] - ty) ** 2
            if d < bd:
                best, bd = o, d
        self._go(g, best)

    @staticmethod
    def _go(g, o):
        g.x, g.y, g.dx, g.dy = o

    def _target(self, g):
        elroy = g.kind == BLINKY and self.dots_left <= self.rules["elroy_dots"] * DOT_SCALE
        if self.scatter and not elroy:
            return GHOST_CORNERS[g.kind]
        if g.kind == PINKY:
            return self._ahead(4)
        if g.kind == INKY:                              # Blinky -> 2 ahead of Pac-Man, doubled
            ax, ay = self._ahead(2)
            b = self.ghosts[BLINKY]
            return 2 * ax - b.x, 2 * ay - b.y
        if g.kind == CLYDE and (g.x - self.x) ** 2 + (g.y - self.y) ** 2 < 64:
            return GHOST_CORNERS[CLYDE]
        return self.x, self.y

    def _ahead(self, n):
        """The cell n tiles ahead of Pac-Man, including the arcade bug: up is also n to the left."""
        dx, dy = self.dir
        return self.x + n * (dx - (dy == -1)), self.y + n * dy

    @property
    def fitness(self):
        return (self.score + FIT_TIME * self.t + FIT_GHOST * self.ghosts_eaten
                + FIT_LEVEL * (self.level - 1))


# --------------------------------------------------------------------------
# Inputs for engine 2
# --------------------------------------------------------------------------
def _ghost_distances():
    """Steps from (cell, heading) to every cell for a ghost, which never turns round."""
    n = len(CELLS)
    d = np.full((n, 4, n), 99.0, dtype=np.float32)
    d[np.arange(n), :, np.arange(n)] = 0
    while True:
        new = d.copy()
        for heading in range(4):
            for a in range(4):
                if a != BACK[heading]:
                    ok = NBR[:, a] >= 0
                    new[ok, heading] = np.minimum(new[ok, heading], 1 + d[NBR[ok, a], a])
        if (new == d).all():
            return d
        d = new


BACK = [1, 0, 3, 2]                                     # opposite of each action
GHOST_DIST = _ghost_distances()
JUNCTION = (NBR >= 0).sum(axis=1) > 2
NBR_PAD = np.where(NBR >= 0, NBR, len(CELLS))           # walls point to an extra cell, always False
Q_IN = 57
LOOKAHEAD = 30                                          # steps


def _inputs(g, X, legal):
    """Fill X (4, Q_IN), one row per direction, except for the escape inputs (see net_inputs).
    Returns the cell each direction leads to and when a ghost can be at each cell, in steps."""
    f = g.features()
    nb = NBR[g.cell]
    legal[:] = nb >= 0
    to = np.where(legal, nb, g.cell)
    dn = DIST[to]
    for k, o in enumerate((0, 4, 8, 12, 16, 20, 27, 31, 35)):
        X[:, k] = f[o:o + 4]                            # the inputs of engine 1
    X[:, 9:12] = f[24:27]

    r = g.rules
    pac = (r["pac"] + r["pac_eat"]) / 2
    arrival = np.full(len(CELLS), 99.0, dtype=np.float32)
    danger, blue = [], []
    for k, h in enumerate(g.ghosts):
        if h.state not in (G_OUT, G_LEAVING):
            continue
        cell = CID[h.y][h.x]
        if cell >= 0:
            d = dn[:, cell]
            (blue if h.fright else danger).append(cell)
            X[:, (16 if h.fright else 12) + k] = 1 / (1 + d)
            nx, ny = (h.x + h.dx) % W, h.y + h.dy
            ahead = CID[ny][nx] if 0 <= ny < H else -1
            if ahead >= 0:
                X[:, 20 + k] = (d - DIST[ahead, to]) / (1 + d / 4)     # coming closer or leaving
        if h.fright:
            continue
        if h.state == G_LEAVING:
            t = GHOST_DIST[CID[EXIT_Y][DOOR_X], 2] + h.y - EXIT_Y
            speed = r["ghost"]
        else:
            heading = PAC_DIRS.index((h.dx, h.dy))
            t = GHOST_DIST[cell, BACK[heading] if h.rev else heading]
            speed = r["ghost"] if (h.x, h.y) in TUNNEL else g._ghost_speed(h)
        t = (t - h.acc / 2) * (pac / speed)
        np.minimum(arrival, t, out=arrival)
        X[:, 24 + k] = 1 / (1 + np.maximum(t[to], 0))

    dots, power = g.pen_dot == 0, g.pen_pow == 0
    X[:, 28] = ((dn < 4) & dots).sum(axis=1) / 8
    X[:, 29] = ((dn < 10) & dots).sum(axis=1) / 30
    if blue:                                            # can a blue ghost be reached in time?
        t = g.fright_t * FULL_SPEED * r["pac_fr"]
        X[:, 30] = np.clip((t - dn[:, blue].min(axis=1)) / 20, -1, 1)
        X[:, 31] = g.combo / 4
    X[:, 32] = len(blue) / 4
    X[:, 33] = sum(h.state not in (G_OUT, G_LEAVING) for h in g.ghosts) / 4
    X[:, 34] = g.scatter
    X[:, 35] = min(g.mode_t, 20) / 20
    X[:, 36] = min(g.mode_t, 2) / 2                     # the ghosts are about to turn round
    X[:, 37] = r["fright"] / 6
    X[:, 38] = power.sum() / 4
    X[:, 39] = g.since_eat / 150
    X[:, 40] = min(g.level, 6) / 6
    X[:, 41] = r["ghost"] / r["pac"]
    X[:, 42] = g.dots_left <= r["elroy_dots"] * DOT_SCALE
    X[:, 43] = g.x / W
    X[:, 44] = g.y / H
    X[:2, 45] = 1                                       # vertical
    return to, arrival, dots, power


def net_inputs(games):
    """Inputs (games, 4, Q_IN) and legal moves (games, 4) for the networks of engine 2."""
    n, nc = len(games), len(CELLS)
    X = np.zeros((n, 4, Q_IN), dtype=np.float32)
    legal = np.zeros((n, 4), dtype=bool)
    to, arrival, dots, power = (np.stack(c) for c in
                                zip(*(_inputs(g, X[i], legal[i]) for i, g in enumerate(games))))

    # escape routes: every cell Pac-Man can get to, starting in each direction, while staying
    # ahead of all ghosts on the whole way there
    limit = np.concatenate([arrival, np.full((n, 1), -1, np.float32)], axis=1)
    edge = np.zeros((n, 4, nc + 1), dtype=bool)
    gi, di = np.arange(n)[:, None], np.arange(4)[None]
    edge[gi, di, to] = legal & (limit[gi, to] > 1)
    seen = edge.copy()
    when = np.where(edge, 1, 99).astype(np.float32)
    longest = edge.any(axis=2).astype(np.float32)
    for t in range(2, LOOKAHEAD + 1):
        new = np.zeros_like(edge)
        new[:, :, :nc] = (edge[:, :, NBR_PAD[:, 0]] | edge[:, :, NBR_PAD[:, 1]] |
                          edge[:, :, NBR_PAD[:, 2]] | edge[:, :, NBR_PAD[:, 3]])
        new &= ~seen & (limit > t)[:, None]
        if not new.any():
            break
        seen |= new
        when[new] = t
        longest[new.any(axis=2)] = t
        edge = new
    safe, when, dots, power = seen[:, :, :nc], when[:, :, :nc], dots[:, None], power[:, None]
    lead = np.where(safe, np.minimum(arrival[:, None], 40) - when, 0)       # steps ahead of the ghosts
    X[:, :, 46] = safe.sum(axis=2) / 80
    X[:, :, 47] = longest / LOOKAHEAD
    X[:, :, 48] = (safe & dots).sum(axis=2) / 40
    first_dot = np.where(dots, when, 99).min(axis=2)
    X[:, :, 49] = 1 / (1 + first_dot)
    X[:, :, 50] = 1 / (1 + np.where(power, when, 99).min(axis=2))
    X[:, :, 51] = (safe & JUNCTION).sum(axis=2) / 20
    X[:, :, 52] = lead.max(axis=2) / 20
    X[:, :, 53] = np.where(JUNCTION, lead, 0).max(axis=2) / 20
    X[:, :, 54] = np.where(dots, lead, 0).max(axis=2) / 20
    X[:, :, 55] = (first_dot == first_dot.min(axis=1, keepdims=True)) & (first_dot < 99)
    X[:, :, 56] = safe.any(axis=2)
    return X, legal


# --------------------------------------------------------------------------
# Neural networks & evolution
# --------------------------------------------------------------------------
def _layout_genes():
    """Offsets of every layer inside the flat genome, plus a neuron id for each gene
    (so crossover can swap whole neurons instead of scattering single weights)."""
    layers, neuron_of, off, nid = [], [], 0, 0
    for i in range(len(LAYERS) - 1):
        n_in, n_out = LAYERS[i], LAYERS[i + 1]
        layers.append((off, off + n_in * n_out, off + n_in * n_out + n_out, n_in, n_out))
        neuron_of.append(np.tile(np.arange(nid, nid + n_out), n_in))    # weights, row-major (in, out)
        neuron_of.append(np.arange(nid, nid + n_out))                   # biases
        off += n_in * n_out + n_out
        nid += n_out
    return layers, np.concatenate(neuron_of), off, nid


LAYER_SLICES, NEURON_OF_GENE, N_GENES, N_NEURONS = _layout_genes()


def random_population(rng, n=POP):
    pop = np.zeros((n, N_GENES), dtype=np.float32)
    for w0, w1, b1, n_in, n_out in LAYER_SLICES:
        pop[:, w0:w1] = rng.normal(0, 1.0 / np.sqrt(n_in) * 1.5, (n, n_in * n_out))
    return pop


def unpack(pop):
    """Batched weight views: [(W (P,in,out), b (P,out)), ...]"""
    out = []
    for w0, w1, b1, n_in, n_out in LAYER_SLICES:
        out.append((pop[:, w0:w1].reshape(len(pop), n_in, n_out), pop[:, w1:b1]))
    return out


def evolve(pop, fitness, rng):
    order = np.argsort(-fitness)
    ranked = pop[order]
    new = np.empty_like(pop)
    new[0] = ranked[0]                                  # the best, untouched
    rate, sigma = CLONE_MUTATION
    new[1] = ranked[0] + (rng.random(N_GENES) < rate) * rng.normal(0, sigma, N_GENES)   # best + a little mutation
    weights = np.arange(PARENT_POOL, 0, -1, dtype=np.float64)
    weights /= weights.sum()
    for i in range(2, len(pop)):
        a, b = rng.choice(PARENT_POOL, 2, replace=False, p=weights)
        take_b = rng.random(N_NEURONS) < 0.5
        child = np.where(take_b[NEURON_OF_GENE], ranked[b], ranked[a])
        rate, sigma = MUTATIONS[i % len(MUTATIONS)]
        mutate = rng.random(N_GENES) < rate
        child = child + mutate * rng.normal(0, sigma, N_GENES)
        new[i] = child
    return new.astype(np.float32)


class Generation:
    def __init__(self, pop, seed):
        self.pop = pop
        self.seed = seed
        self.games = [Game(seed) for _ in range(len(pop))]    # same ghost luck for everybody
        self.layers = unpack(pop)
        self.t = 0

    @property
    def alive_count(self):
        return sum(g.alive for g in self.games)

    @property
    def done(self):
        return self.alive_count == 0

    def step(self):
        idx = [i for i, g in enumerate(self.games) if g.alive]
        if not idx:
            return
        ia = np.array(idx)
        x = np.stack([self.games[i].features() for i in idx])
        # the same network scores each of the 4 directions: (A,4,12) = 9 per-direction + 3 global inputs
        d = np.arange(4)
        per_dir = np.stack([x[:, 0 + d], x[:, 4 + d], x[:, 8 + d], x[:, 12 + d], x[:, 16 + d],
                            x[:, 20 + d], x[:, 27 + d], x[:, 31 + d], x[:, 35 + d]], axis=2)
        glob = np.repeat(x[:, None, [24, 25, 26]], 4, axis=1)
        h = np.concatenate([per_dir, glob], axis=2)
        last = len(self.layers) - 1
        for li, (w, b) in enumerate(self.layers):
            h = np.matmul(h, w[ia]) + b[ia][:, None, :]
            if li < last:
                h = np.tanh(h)
        scores = h[:, :, 0]
        out = np.where(x[:, 0:4] > 0, scores, -1e9)            # never pick a wall
        for i, a in zip(idx, out.argmax(axis=1)):
            self.games[i].step(int(a))
        self.t += 1

    def fitness(self):
        return np.array([g.fitness for g in self.games])


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
class Renderer:
    COLS, ROWS, GAP, HUD = 10, 5, 6, 74
    GHOST_COLORS = [(255, 40, 40), (255, 184, 255), (0, 235, 235), (255, 184, 82)]

    def __init__(self, pg, cell=None):
        self.pg = pg
        info = pg.display.Info()
        if cell is None:
            cw = (info.current_w - 40 - self.GAP * (self.COLS + 1)) / (self.COLS * W)
            ch = (info.current_h - 110 - self.HUD - self.GAP * (self.ROWS + 1)) / (self.ROWS * H)
            cell = max(4, min(10, int(min(cw, ch))))
        self.cell = cell
        self.bw, self.bh = W * cell, H * cell
        self.width = self.COLS * (self.bw + self.GAP) + self.GAP
        self.height = self.HUD + self.ROWS * (self.bh + self.GAP) + self.GAP
        self.screen = pg.display.set_mode((self.width, self.height))
        pg.display.set_caption("Neuroevolution Pac-Man")
        self.font = pg.font.SysFont("consolas,dejavusansmono,couriernew", 15)
        self.small = pg.font.SysFont("consolas,dejavusansmono,couriernew", max(9, cell + 2))
        self.base = self._build_base()
        self.views = []
        self.text_cache = {}

    def _build_base(self):
        pg, c = self.pg, self.cell
        s = pg.Surface((self.bw, self.bh))
        s.fill((0, 0, 0))
        fill, edge = (14, 14, 80), (70, 90, 255)
        for y in range(H):
            for x in range(W):
                if not WALL[y][x]:
                    continue
                s.fill(fill, (x * c, y * c, c, c))
        for y in range(H):
            for x in range(W):
                if not WALL[y][x]:
                    continue
                for dx, dy in PAC_DIRS:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < W and 0 <= ny < H and not WALL[ny][nx]:
                        px, py = x * c, y * c
                        if dx == 1:
                            pg.draw.line(s, edge, (px + c - 1, py), (px + c - 1, py + c - 1))
                        elif dx == -1:
                            pg.draw.line(s, edge, (px, py), (px, py + c - 1))
                        elif dy == 1:
                            pg.draw.line(s, edge, (px, py + c - 1), (px + c - 1, py + c - 1))
                        else:
                            pg.draw.line(s, edge, (px, py), (px + c - 1, py))
        pg.draw.line(s, (255, 150, 200), (DOOR_X * c, DOOR_Y * c + c // 2),
                     (DOOR_X * c + c - 1, DOOR_Y * c + c // 2), 2)
        return s

    def new_generation(self, gen):
        pg, c = self.pg, self.cell
        self.views = []
        for _ in gen.games:
            surf = self.base.copy()
            self.views.append({"surf": surf, "dead": False})
        for g, v in zip(gen.games, self.views):
            self._draw_pellets(v["surf"], g)

    def _draw_pellets(self, surf, g):
        pg, c = self.pg, self.cell
        for i, (x, y) in enumerate(CELLS):
            if g.pen_dot[i] == 0:
                pg.draw.circle(surf, (255, 220, 190), (x * c + c // 2, y * c + c // 2), max(1, c // 6))
            elif g.pen_pow[i] == 0:
                pg.draw.circle(surf, (255, 255, 255), (x * c + c // 2, y * c + c // 2), max(2, int(c * 0.38)))

    def _text(self, key, txt, font, color):
        k = (key, txt, color)
        s = self.text_cache.get(k)
        if s is None:
            if len(self.text_cache) > 2000:
                self.text_cache.clear()
            s = self.text_cache[k] = font.render(txt, True, color)
        return s

    def draw(self, gen, info):
        pg, c = self.pg, self.cell
        scr = self.screen
        scr.fill((8, 8, 14))

        leader, lead_score = -1, -1
        for i, g in enumerate(gen.games):
            if g.alive and g.score > lead_score:
                leader, lead_score = i, g.score

        for i, (g, v) in enumerate(zip(gen.games, self.views)):
            surf = v["surf"]
            if g.refilled:
                g.refilled = False
                surf.blit(self.base, (0, 0))
                self._draw_pellets(surf, g)
            if g.eaten:
                for cid in g.eaten:
                    x, y = CELLS[cid]
                    surf.fill((0, 0, 0), (x * c, y * c, c, c))
                g.eaten.clear()
            if not g.alive and not v["dead"]:
                v["dead"] = True
                surf.fill((85, 85, 85), special_flags=pg.BLEND_RGB_MULT)
                col = (255, 60, 60) if g.cause == "caught" else (255, 170, 40)
                x0, y0 = g.x * c, g.y * c
                pg.draw.line(surf, col, (x0, y0), (x0 + c, y0 + c), 2)
                pg.draw.line(surf, col, (x0 + c, y0), (x0, y0 + c), 2)

            ox = self.GAP + (i % self.COLS) * (self.bw + self.GAP)
            oy = self.HUD + self.GAP + (i // self.COLS) * (self.bh + self.GAP)
            scr.blit(surf, (ox, oy))

            if g.alive:
                self._draw_actors(g, ox, oy)
            scr.blit(self._text("s", str(g.score) if g.level == 1 else f"L{g.level} {g.score}", self.small, (255, 255, 255) if g.alive else (150, 150, 150)),
                     (ox + 2, oy))
            if i == leader:
                pg.draw.rect(scr, (255, 215, 0), (ox - 2, oy - 2, self.bw + 4, self.bh + 4), 2)

        self._draw_hud(gen, info)

    def _draw_actors(self, g, ox, oy):
        pg, c = self.pg, self.cell
        r = c / 2 - 0.5
        for gh in g.ghosts:
            cx, cy = ox + gh.x * c + c / 2, oy + gh.y * c + c / 2
            if gh.state == G_EYES:
                for ex in (cx - r / 2, cx + r / 2):
                    pg.draw.circle(self.screen, (245, 245, 245), (ex, cy), max(1.5, r / 2.5))
                continue
            if gh.fright:
                col = (245, 245, 245) if (g.fright_t <= FLASH_SECS and g.t % 2) else (40, 60, 255)
            else:
                col = self.GHOST_COLORS[gh.kind]
            pg.draw.rect(self.screen, col, (cx - r, cy - r, 2 * r, 2 * r + 0.5),
                         border_top_left_radius=int(r), border_top_right_radius=int(r))
        cx, cy = ox + g.x * c + c / 2, oy + g.y * c + c / 2
        pg.draw.circle(self.screen, (255, 235, 0), (cx, cy), r)
        if g.t % 2 == 0:
            dx, dy = g.dir
            px, py = -dy, dx
            pg.draw.polygon(self.screen, (0, 0, 0), [
                (cx, cy),
                (cx + dx * (r + 1) + px * r * 0.9, cy + dy * (r + 1) + py * r * 0.9),
                (cx + dx * (r + 1) - px * r * 0.9, cy + dy * (r + 1) - py * r * 0.9)])

    def _draw_hud(self, gen, info):
        pg, scr = self.pg, self.screen
        l1, l2 = gen.hud()
        l1 += f"   speed {info['speed_label']}{'  [PAUSED]' if info['paused'] else ''}"
        l3 = "1-5 speed | SPACE pause | E switch engine | N next generation | S save best brain | ESC quit"
        for i, (t, col) in enumerate([(l1, (255, 235, 0)), (l2, (220, 220, 220)), (l3, (120, 130, 150))]):
            scr.blit(self._text("h%d" % i, t, self.font, col), (10, 6 + i * 20))

        hist = gen.history
        gx, gy, gw, gh_ = self.width - 330, 8, 316, 56
        pg.draw.rect(scr, (20, 22, 34), (gx, gy, gw, gh_))
        if len(hist) >= 2:
            top = max(max(b for b, _ in hist), 1.0)
            n = len(hist)
            for k, col in ((0, (255, 235, 0)), (1, (0, 200, 230))):
                pts = [(gx + 4 + (gw - 8) * i / (n - 1), gy + gh_ - 4 - (gh_ - 8) * h[k] / top)
                       for i, h in enumerate(hist)]
                pg.draw.lines(scr, col, False, pts, 2)
        scr.blit(self._text("gl", "best", self.small, (255, 235, 0)), (gx + 4, gy + 1))
        scr.blit(self._text("ga", "avg", self.small, (0, 200, 230)), (gx + 44, gy + 1))


# --------------------------------------------------------------------------
# Main loops
# --------------------------------------------------------------------------
def save_brain(genome, fitness):
    """The file holds the genome followed by the fitness it reached."""
    np.save(SAVE_FILE, np.append(genome, np.float32(fitness)))


def load_brain():
    """(genome, fitness) of the saved brain, or (None, 0) if there is none."""
    if not os.path.exists(SAVE_FILE):
        return None, 0.0
    data = np.load(SAVE_FILE).astype(np.float32)
    return data[:N_GENES], float(data[N_GENES]) if len(data) > N_GENES else 0.0


def initial_population(rng, resume):
    pop = random_population(rng)
    best, _ = load_brain()
    if resume and best is not None:
        pop[0] = best
        for i in range(1, len(pop)):
            pop[i] = best + (rng.random(N_GENES) < 0.05) * rng.normal(0, 0.1, N_GENES)
        print("resumed from", SAVE_FILE)
    return pop


class EvolutionEngine:
    """Engine 1: generations of 50 small brains, bred from the best ones."""

    def __init__(self, resume):
        self.rng = np.random.default_rng()
        self.best_genome, self.record = load_brain()    # only a better brain replaces the saved one
        self.history = []                               # (best, average) fitness of each generation
        self.round = 1
        self._start(initial_population(self.rng, resume))

    def _start(self, pop):
        self.gen = Generation(pop, random.randrange(1 << 30))
        self.fresh = True                               # all games are new: redraw everything

    @property
    def games(self):
        return self.gen.games

    def step(self):
        """One step of all games.  True if it ended the generation."""
        if self.gen.done:
            self.next_round()
            return True
        self.gen.step()
        return False

    def next_round(self):
        fit = self.gen.fitness()
        b = int(fit.argmax())
        if fit[b] > self.record:
            self.record, self.best_genome = float(fit[b]), self.gen.pop[b].copy()
            self.save()
        best = self.games[b]
        self.summary = (f"gen {self.round:3d}  best {fit.max():7.1f}  avg {fit.mean():6.1f}  "
                        f"pellets {best.pellets_eaten:3d} ghosts {best.ghosts_eaten}  steps {self.gen.t:3d}")
        self.history.append((float(fit.max()), float(fit.mean())))
        self.round += 1
        self._start(evolve(self.gen.pop, fit, self.rng))

    def save(self):
        if self.best_genome is not None:
            save_brain(self.best_genome, self.record)

    def hud(self):
        fits = self.gen.fitness()
        last = self.history[-1] if self.history else (0, 0)
        return (f"Engine 1: evolution   generation {self.round:<4d} time {self.gen.t / STEP_HZ:5.1f}s   "
                f"alive {self.gen.alive_count:2d}/{len(self.games)}   top level {max(g.level for g in self.games)}",
                f"best now {fits.max():7.1f}   avg now {fits.mean():7.1f}   "
                f"last gen best/avg {last[0]:7.1f}/{last[1]:7.1f}   all-time best {self.record:7.1f}")


class BackpropEngine:
    """Engine 2: one network plays all games and learns from them by backpropagation."""

    def __init__(self, resume):
        self.rng = np.random.default_rng()
        self.ppo = PPO(Q_IN, 4, self.rng)
        self.record, self.best_params = 0.0, None
        if os.path.exists(PPO_FILE):
            with np.load(PPO_FILE) as data:
                self.record = float(data["record"])
                self.best_params = [data[f"p{i}"] for i in range(len(self.ppo.params))]
            if resume:
                for p, q in zip(self.ppo.params, self.best_params):
                    p[...] = q
                print("resumed from", PPO_FILE)
        self.history = []                               # (best, average) score of each round
        self.round = 1
        self.finished = deque(maxlen=RECORD_GAMES)      # scores of the latest games
        self.round_scores = []
        self.n_finished = 0
        self.games = [self._new_game() for _ in range(POP)]
        self.fresh = True
        self.inputs = net_inputs(self.games)
        self.learning = None

    def _new_game(self):
        g = Game(int(self.rng.integers(1 << 30)))
        g.refilled = True                               # tells the renderer to draw the whole maze
        return g

    def step(self):
        """One step of all games (False), or a bit of learning (None; True when that is done)."""
        if self.learning is not None:
            for _ in self.learning:
                return None
            self.learning = None
            self._end_round()
            return True
        x, legal = self.inputs
        actions, logp = self.ppo.act(x, legal)
        reward = np.zeros(len(self.games), dtype=np.float32)
        done = np.zeros(len(self.games), dtype=bool)
        for i, g in enumerate(self.games):
            score, level = g.score, g.level
            g.step(int(actions[i]))
            reward[i] = g.score - score + LEVEL_REWARD * (g.level - level)
            if not g.alive:
                reward[i] += DEATH_REWARD
                done[i] = True
                self.finished.append(g.score)
                self.round_scores.append(g.score)
                self.n_finished += 1
                self.games[i] = self._new_game()
        self.inputs = net_inputs(self.games)
        if self.ppo.remember(x, legal, actions, logp, reward / 1000, done):
            self.learning = self.ppo.learn(self.inputs[0])
        return False

    def _end_round(self):
        avg = self.average
        if len(self.finished) == RECORD_GAMES and avg > self.record:
            self.record, self.best_params = avg, [p.copy() for p in self.ppo.params]
            self.save()
        if self.round_scores:
            self.history.append((float(max(self.round_scores)), float(np.mean(self.round_scores))))
        last = self.history[-1] if self.history else (0, 0)
        self.summary = (f"round {self.round:4d}  best {last[0]:7.0f}  avg {last[1]:6.0f}  "
                        f"avg of last {len(self.finished)} games {avg:6.0f}  games {self.n_finished}")
        self.round_scores = []
        self.round += 1

    @property
    def average(self):
        return float(np.mean(self.finished)) if self.finished else 0.0

    def next_round(self):
        pass                                            # rounds have a fixed length here

    def save(self):
        if self.best_params is not None:
            np.savez(PPO_FILE, record=self.record, **{f"p{i}": p for i, p in enumerate(self.best_params)})

    def hud(self):
        last = self.history[-1] if self.history else (0, 0)
        return (f"Engine 2: backpropagation   round {self.round:<4d} games played {self.n_finished:5d}   "
                f"top level {max(g.level for g in self.games)}{'   learning' if self.learning else ''}",
                f"avg of last {len(self.finished)} games {self.average:7.1f}   "
                f"last round best/avg {last[0]:7.1f}/{last[1]:7.1f}   best average {self.record:7.1f}")


ENGINES = {1: EvolutionEngine, 2: BackpropEngine}


def run_headless(rounds, resume, engine):
    eng = ENGINES[engine](resume)
    for _ in range(rounds):
        t0 = time.perf_counter()
        while not eng.step():
            pass
        print(f"{eng.summary}  {time.perf_counter() - t0:4.1f}s", flush=True)


def run_gui(resume, engine):
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
    import pygame as pg
    pg.init()
    ren = Renderer(pg)
    clock = pg.time.Clock()

    engines = {engine: ENGINES[engine](resume)}         # the other one is made when first needed
    eng = engines[engine]

    speeds = {pg.K_1: 1, pg.K_2: 2, pg.K_3: 5, pg.K_4: 20, pg.K_5: None}
    speed = 1
    paused = False
    step_dt = 1.0 / STEP_HZ
    accum = 0.0
    info = {}

    running = True
    while running:
        frame_dt = clock.tick(0 if speed is None and not paused else 60) / 1000.0      # MAX: no waiting
        for e in pg.event.get():
            if e.type == pg.QUIT:
                running = False
            elif e.type == pg.KEYDOWN:
                if e.key in (pg.K_ESCAPE, pg.K_q):
                    running = False
                elif e.key in speeds:
                    speed = speeds[e.key]
                elif e.key == pg.K_SPACE:
                    paused = not paused
                elif e.key == pg.K_e:
                    engine = 3 - engine
                    if engine not in engines:
                        engines[engine] = ENGINES[engine](resume)
                    eng = engines[engine]
                    eng.fresh = True
                elif e.key == pg.K_n:
                    eng.next_round()
                elif e.key == pg.K_s:
                    eng.save()

        info["speed_label"] = "MAX" if speed is None else f"{speed}x"
        info["paused"] = paused

        if not paused:
            t0 = time.perf_counter()
            if speed is None:
                budget = 0.035
                n_steps = 10 ** 9
            else:
                accum += min(frame_dt, 0.1) * speed
                n_steps = int(accum / step_dt)
                accum -= n_steps * step_dt
                budget = 0.045
            while n_steps > 0:
                result = eng.step()
                if result is not None:                  # None: learned a bit, the games stood still
                    n_steps -= 1
                if result or time.perf_counter() - t0 > budget:
                    break

        if eng.fresh:
            ren.new_generation(eng)
            eng.fresh = False
        ren.draw(eng, info)
        pg.display.flip()
    pg.quit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Neuroevolution Pac-Man")
    ap.add_argument("--resume", action="store_true", help="go on from the saved brain")
    ap.add_argument("--engine", type=int, choices=(1, 2), default=1,
                    help="1 = evolution (default), 2 = backpropagation")
    ap.add_argument("--headless", type=int, metavar="ROUNDS",
                    help="train without a window for this many generations (engine 2: rounds)")
    args = ap.parse_args()
    if args.headless:
        run_headless(args.headless, args.resume, args.engine)
    else:
        run_gui(args.resume, args.engine)
