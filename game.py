"""The Pac-Man game itself: maze, arcade ghost rules and the inputs for engine 1."""
import random
from collections import deque

import numpy as np

STARVE_STEPS = 150          # no pellet eaten for this long -> Pac-Man gives up (0 = off)
N_IN = 39                                # numbers produced by Game.features() per step
FIT_TIME = 3.0                           # fitness reward per step survived (on top of score)
FIT_GHOST = 200.0                        # extra fitness per blue ghost eaten (on top of its 200-1600 points)
FIT_LEVEL = 500.0                        # extra fitness per cleared level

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


