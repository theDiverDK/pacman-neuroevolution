"""
Looking ahead: a copy of the game rules that advances thousands of positions at once (numpy),
and a search that uses it to try out routes.  Only blue ghosts move at random, the rest is exact.
"""
import multiprocessing as mp
import os
import signal

import numpy as np

import game as p
from backprop import Network

DEPTH = 24                  # steps to look ahead
WIDTH = 30                  # positions kept per game and step
COMMIT = 4                  # steps to take before thinking again
HUNGRY_AFTER = 30           # steps without food before it becomes urgent
HUNGER = 0.0005             # penalty per step of hunger and step of distance to food

# what counts, for the plans and for the network
REWARD_DOT = 0.01
REWARD_GHOST = 0.1 / 1000   # per point
REWARD_LEVEL = 1.0
REWARD_DEATH = -2.0
GAMMA = 0.99

NC = len(p.CELLS)
DOOR, MID, LEFT, RIGHT = NC, NC + 1, NC + 2, NC + 3                 # ghost positions inside the house
XY = np.array(p.CELLS + [(p.DOOR_X, p.DOOR_Y), (p.DOOR_X, p.HOUSE_Y),
                         (p.DOOR_X - 1, p.HOUSE_Y), (p.DOOR_X + 1, p.HOUSE_Y)], dtype=np.int32)
POS = {tuple(xy): i for i, xy in enumerate(XY.tolist())}
EXIT = POS[(p.DOOR_X, p.EXIT_Y)]
OUTWARD = np.zeros(NC + 4, dtype=np.int64)
OUTWARD[[LEFT, RIGHT, MID, DOOR]] = MID, MID, DOOR, EXIT
REV = np.array([1, 0, 3, 2])
PREF = np.array([0, 2, 1, 3])                                       # ghosts' tie-break: up left down right
NBR = np.concatenate([p.NBR, np.full((4, 4), -1)])
HOMEWARD = np.zeros(NC + 4, dtype=np.int64)
HOME_DIR = np.zeros(NC + 4, dtype=np.int64)
for c in range(NC):
    a = min((a for a in PREF if p.NBR[c, a] >= 0), key=lambda a: p.DIST[p.NBR[c, a], EXIT])
    HOMEWARD[c], HOME_DIR[c] = p.NBR[c, a], a
HOMEWARD[EXIT], HOMEWARD[DOOR], HOMEWARD[MID] = DOOR, MID, MID


def _ghost_distances():
    """Steps from (cell, heading) to every cell for a ghost, which never turns round."""
    d = np.full((NC, 4, NC), 99.0, dtype=np.float32)
    d[np.arange(NC), :, np.arange(NC)] = 0
    while True:
        new = d.copy()
        for heading in range(4):
            for a in range(4):
                if a != REV[heading]:
                    ok = p.NBR[:, a] >= 0
                    new[ok, heading] = np.minimum(new[ok, heading], 1 + d[p.NBR[ok, a], a])
        if (new == d).all():
            return d
        d = new


GHOST_DIST = _ghost_distances()
EXITS = (p.NBR >= 0).sum(axis=1)
IN_TUNNEL = np.array([tuple(xy) in p.TUNNEL for xy in XY.tolist()])
NO_UP = np.array([tuple(xy) in p.NO_UP for xy in XY.tolist()])
CORNER = np.array(p.GHOST_CORNERS)
DXY = np.array(p.PAC_DIRS)
_R = [p.level_rules(max(l, 1)) for l in range(22)]                  # level 21 and up are alike
R = {k: np.array([r[k] for r in _R], dtype=np.float64) for k in
     ("pac", "pac_eat", "ghost", "tunnel", "pac_fr", "pac_fr_eat", "ghost_fr", "fright", "elroy_dots", "release_secs")}
R["elroy_dots"] = R["elroy_dots"] * p.DOT_SCALE
ELROY = np.array([r["elroy"] for r in _R])
RELEASE = np.array([r["release"] for r in _R]) * p.DOT_SCALE
MODES = np.array([r["modes"] for r in _R])
HOUSE, LEAVING, OUT, EYES = p.G_HOUSE, p.G_LEAVING, p.G_OUT, p.G_EYES


class Sim:
    """Many positions, one per row."""
    FIELDS = ("cell", "dir", "dots", "power", "left", "fright_t", "mode_i", "mode_t", "no_dot", "combo", "level",
              "since", "points", "alive", "cleared", "gp", "gh", "gs", "gf", "ga", "gr", "gd")

    @classmethod
    def of(cls, games):
        s = cls()
        G = [g.ghosts for g in games]
        f = lambda fn, t: np.array([fn(g) for g in games], dtype=t)
        h = lambda fn, t: np.array([[fn(x) for x in gs] for gs in G], dtype=t)
        s.cell = f(lambda g: g.cell, np.int64); s.dir = f(lambda g: p.PAC_DIRS.index(g.dir), np.int64)
        s.dots = np.stack([g.pen_dot == 0 for g in games]); s.power = np.stack([g.pen_pow == 0 for g in games])
        s.left = f(lambda g: g.dots_left, np.int64); s.fright_t = f(lambda g: g.fright_t, float)
        s.mode_i = f(lambda g: g.mode_i, np.int64); s.mode_t = f(lambda g: g.mode_t, float)
        s.no_dot = f(lambda g: g.no_dot_t, float); s.combo = f(lambda g: g.combo, np.int64)
        s.level = f(lambda g: min(g.level, 21), np.int64); s.since = f(lambda g: g.since_eat, np.int64)
        s.points = np.zeros(len(games)); s.alive = f(lambda g: g.alive, bool); s.cleared = np.zeros(len(games), bool)
        s.gp = h(lambda x: POS[(x.x, x.y)], np.int64); s.gh = h(lambda x: p.PAC_DIRS.index((x.dx, x.dy)), np.int64)
        s.gs = h(lambda x: x.state, np.int8); s.gf = h(lambda x: x.fright, bool); s.ga = h(lambda x: x.acc, float)
        s.gr = h(lambda x: x.rev, bool); s.gd = h(lambda x: x.dots, np.int64)
        return s

    def take(self, i):
        s = Sim()
        for k in self.FIELDS:
            setattr(s, k, getattr(self, k)[i])
        return s

    def step(self, action, rng):
        s, n = self, len(self.cell)
        I = np.arange(n)
        to = NBR[s.cell, action]
        go = to >= 0
        s.cell = np.where(go, to, s.cell)
        s.dir = np.where(go, action, s.dir)
        # eat
        dot, pw = s.dots[I, s.cell], s.power[I, s.cell]
        ate = dot | pw
        s.dots[I, s.cell] = False
        s.power[I, s.cell] = False
        s.points = s.points + 10 * dot + 50 * pw
        s.since = np.where(ate, 0, s.since + 1)
        s.left = s.left - ate
        if pw.any():
            s.fright_t = np.where(pw, R["fright"][s.level], s.fright_t)
            s.combo = np.where(pw, 0, s.combo)
            m = pw[:, None] & (s.gs != EYES)
            s.gr = s.gr | m
            s.gf = np.where(m, (s.fright_t > 0)[:, None], s.gf)
        inside = s.gs == HOUSE
        first = inside & (inside.cumsum(axis=1) == 1)
        s.gd = s.gd + (first & ate[:, None])
        s.cleared = s.cleared | (s.left == 0)
        for k in range(4):
            self._collide(k)
        # clocks
        L = s.level
        blue = s.fright_t > 0
        speed = np.where(blue, np.where(ate, R["pac_fr_eat"][L], R["pac_fr"][L]), np.where(ate, R["pac_eat"][L], R["pac"][L]))
        dt = 1.0 / (p.FULL_SPEED * speed)
        s.fright_t = np.where(blue, np.maximum(s.fright_t - dt, 0), 0.0)
        s.gf = s.gf & (s.fright_t > 0)[:, None]
        s.mode_t = np.where(blue, s.mode_t, s.mode_t - dt)
        flip = s.mode_t <= 0
        if flip.any():
            s.mode_i = s.mode_i + flip
            s.mode_t = np.where(flip, s.mode_t + MODES[L, np.minimum(s.mode_i, 7)], s.mode_t)
            s.gr = s.gr | (flip[:, None] & (s.gs != EYES))
        s.no_dot = np.where(ate, 0.0, s.no_dot + dt)
        if inside.any():
            blocked = np.zeros(n, bool)
            for k in range(4):
                here = (s.gs[:, k] == HOUSE) & ~blocked
                short = here & (s.gd[:, k] < RELEASE[L, k])
                stay = short & (s.no_dot < R["release_secs"][L])
                s.no_dot = np.where(short & ~stay, 0.0, s.no_dot)
                blocked |= stay
                s.gs[:, k] = np.where(here & ~stay, LEAVING, s.gs[:, k])
        for k in range(4):
            gs = s.gs[:, k]
            v = np.where(s.gf[:, k], R["ghost_fr"][L], R["ghost"][L])
            if k == 0:
                e = (s.left <= R["elroy_dots"][L]) & ~s.gf[:, 0]
                v = np.where(e, ELROY[L, (s.left <= R["elroy_dots"][L] / 2).astype(int)], v)
            v = np.where(IN_TUNNEL[s.gp[:, k]], R["tunnel"][L], v)
            v = np.where(gs == EYES, p.EYES_SPEED, np.where(gs == OUT, v, p.LEAVE_SPEED))
            s.ga[:, k] += p.FULL_SPEED * v * dt
            while True:
                i = np.flatnonzero((s.ga[:, k] >= 1.0) & s.alive & ~s.cleared)
                if not len(i):
                    break
                s.ga[i, k] -= 1.0
                self._move(k, i, rng)
                self._collide(k)
        s.alive = s.alive & (s.cleared | (s.since <= p.STARVE_STEPS))

    def _collide(self, k):
        s = self
        hit = (s.gp[:, k] == s.cell) & ((s.gs[:, k] == OUT) | (s.gs[:, k] == LEAVING)) & s.alive & ~s.cleared
        if not hit.any():
            return
        eat = hit & s.gf[:, k]
        s.alive = s.alive & ~(hit & ~eat)
        if eat.any():
            s.points = s.points + np.where(eat, 200.0 * 2 ** s.combo, 0)
            s.combo = s.combo + eat
            s.gs[eat, k] = EYES
            s.gf[eat, k] = False
            s.gr[eat, k] = False

    def _move(self, k, i, rng):
        s = self
        st, pos = s.gs[i, k], s.gp[i, k]
        m = st == LEAVING
        if m.any():
            j = i[m]
            new = OUTWARD[pos[m]]
            s.gp[j, k] = new
            o = j[new == EXIT]
            s.gs[o, k] = OUT
            s.gh[o, k] = np.where(s.gr[o, k], 3, 2)
            s.gr[o, k] = False
        m = st == EYES
        if m.any():
            j = i[m]
            s.gh[j, k] = np.where((pos[m] < NC) & (pos[m] != EXIT), HOME_DIR[pos[m]], s.gh[j, k])
            new = HOMEWARD[pos[m]]
            s.gp[j, k] = new
            s.gs[j[new == MID], k] = HOUSE
        m = st == OUT
        if not m.any():
            return
        i, pos = i[m], pos[m]
        n = np.arange(len(i))
        head = s.gh[i, k]
        opts = NBR[pos]                                             # (n, 4) in action order
        ok = opts >= 0
        back = REV[head]
        turn = s.gr[i, k] & ok[n, back]
        s.gr[i, k] = False
        fwd = ok.copy()
        fwd[n, back] = False
        fwd = np.where(fwd.any(axis=1)[:, None], fwd, ok)
        gf = s.gf[i, k]
        chase = fwd.copy()
        chase[:, 0] &= ~NO_UP[pos]
        chase = np.where(chase.any(axis=1)[:, None], chase, fwd)
        t = self._target(k, i)
        d = ((XY[opts] - t[:, None]) ** 2).sum(axis=2)
        pick = PREF[np.where(chase, d, 10 ** 9)[:, PREF].argmin(axis=1)]
        if gf.any():
            r = rng.integers(0, 4, len(i))
            r = np.where(fwd[n, r], r, PREF[fwd[:, PREF].argmax(axis=1)])
            pick = np.where(gf, r, pick)
        pick = np.where(turn, back, pick)
        s.gp[i, k] = opts[n, pick]
        s.gh[i, k] = pick

    def _target(self, k, i):
        s = self
        pac, d = XY[s.cell[i]], s.dir[i]
        if k == 0:
            t = pac
        elif k == 3:
            far = ((XY[s.gp[i, 3]] - pac) ** 2).sum(axis=1) >= 64
            t = np.where(far[:, None], pac, CORNER[3])
        else:
            a = DXY[d].copy()
            a[:, 0] -= d == 0
            t = pac + 4 * a if k == 1 else 2 * (pac + 2 * a) - XY[s.gp[i, 0]]
        scatter = s.mode_i[i] % 2 == 0
        if k == 0:
            scatter = scatter & (s.left[i] > R["elroy_dots"][s.level[i]])
        return np.where(scatter[:, None], CORNER[k], t)


def reward(points, levels):
    """Reward for what one step brought in; the points tell what was eaten."""
    return REWARD_DOT * (points % 200 == 10) + REWARD_GHOST * (points - points % 200) + REWARD_LEVEL * levels


def inputs(games):
    return position_inputs(Sim.of(games))


def position_inputs(s):
    """What the network sees of each position: (positions, N_INPUTS)."""
    n, L = len(s.cell), s.level
    dn = p.DIST[s.cell]
    leaving = s.gs == LEAVING
    active = (s.gs == OUT) | leaving
    gp = np.where(leaving, EXIT, np.minimum(s.gp, NC - 1))
    t = GHOST_DIST[gp, np.where(leaving, 2, s.gh)]                  # (n, 4, NC)
    to_me = t[np.arange(n)[:, None], np.arange(4)[None], s.cell[:, None]]
    apart = dn[np.arange(n)[:, None], gp]
    bad, blue = active & ~s.gf, active & s.gf
    per_ghost = [np.where(bad, 1 / (1 + to_me / 4), 0), np.where(bad, 1 / (1 + apart / 4), 0),
                 np.where(blue, 1 / (1 + apart / 4), 0), active, s.gs == EYES]
    # cells that Pac-Man reaches before any dangerous ghost
    arrival = np.where(bad[:, :, None], t * (R["pac"][L] / R["ghost"][L])[:, None, None], 99).min(axis=1)
    safe = dn < arrival
    dots, near = s.dots, np.where(s.dots, dn, 40)
    rest = [safe.sum(axis=1) / 100, (safe & (EXITS > 2)).sum(axis=1) / 40, (safe & dots).sum(axis=1) / 80,
            np.where(safe, np.minimum(arrival, 40) - dn, 0).max(axis=1) / 30,
            s.left / p.N_DOTS, np.minimum(s.left, 20) / 20, near.min(axis=1) / 20,
            (np.minimum(dn, 40) * dots).sum(axis=1) / np.maximum(dots.sum(axis=1), 1) / 20,
            ((dn < 6) & dots).sum(axis=1) / 12,
            s.power.sum(axis=1) / 4, 1 / (1 + np.where(s.power, dn, 99).min(axis=1) / 3), (s.power & safe).any(axis=1),
            s.fright_t / 6, s.mode_i % 2 == 0, np.minimum(s.mode_t, 20) / 20, np.minimum(s.mode_t, 2) / 2,
            s.since / 150, R["fright"][L] / 6, R["ghost"][L] / R["pac"][L], s.left <= R["elroy_dots"][L],
            s.combo / 4, EXITS[s.cell] / 4, XY[s.cell, 0] / p.W, XY[s.cell, 1] / p.H, L / 21]
    return np.concatenate(per_ghost + [np.stack(rest, axis=1)], axis=1).astype(np.float32)


N_INPUTS = 5 * 4 + 25


def _food_distance(s):
    """Steps to the nearest dot, or to the nearest power pellet when only those are left."""
    food = np.where((s.left == s.power.sum(axis=1))[:, None], s.power, s.dots)
    return np.where(food, p.DIST[s.cell], 99).min(axis=1)


def _hunger(s):
    """Penalty for being far from food, growing with the time since the last bite."""
    return HUNGER * np.maximum(s.since - HUNGRY_AFTER, 0) * _food_distance(s)


def _hint(s):
    """Rough worth of a position, to choose which ones to follow: near food, away from ghosts."""
    ghost = GHOST_DIST[np.minimum(s.gp, NC - 1), s.gh, s.cell[:, None]]
    ghost = np.where((s.gs == OUT) & ~s.gf, ghost, 12).min(axis=1)
    return 0.001 * np.minimum(ghost, 12) - 0.002 * _food_distance(s)


def _first_of_each(key, value):
    """Index of the highest value for each distinct key."""
    order = np.lexsort((-value, key))
    k = key[order]
    return order[np.r_[True, k[1:] != k[:-1]]]


class Planner:
    def __init__(self, net, rng, depth=DEPTH, width=WIDTH):
        self.net, self.rng, self.depth, self.width = net, rng, depth, width

    def plan(self, games, plans, use_net=True):
        """Refill the empty plans (lists of actions)."""
        todo = [i for i, plan in enumerate(plans) if not plan]
        if not todo:
            return
        paths, lengths = self.search(Sim.of([games[i] for i in todo]), use_net)
        for i, path, n in zip(todo, paths, lengths):
            commit = 1 if any(g.fright for g in games[i].ghosts) else COMMIT    # blue ghosts: less certain
            plans[i] = [int(a) for a in path[:max(1, min(commit, n))]]

    def net_changed(self):
        pass                                            # see ParallelPlanner

    def search(self, s, use_net):
        """Best route for every game: (actions, number of steps).  Clearing the level beats
        surviving, which beats dying late; equal ones are compared by reward + network."""
        n = len(s.cell)
        game, got = np.arange(n), np.zeros(n)           # of each position: its game, reward so far
        path = np.zeros((n, self.depth), np.int8)
        best, best_path, best_len = np.full(n, -1e18), path.copy(), np.zeros(n, int)
        for t in range(self.depth):
            row, a = np.nonzero(NBR[s.cell] >= 0)       # every move from every position
            s, game, path, got = s.take(row), game[row], path[row], got[row]
            path[:, t] = a
            left, power, points = s.left.copy(), s.power.sum(axis=1), s.points.copy()
            s.step(a, self.rng)
            pills = power - s.power.sum(axis=1)
            dots = left - s.left - pills
            ghosts = s.points - points - 50 * pills - 10 * dots
            got = got + (REWARD_DOT * dots + REWARD_GHOST * ghosts + REWARD_LEVEL * s.cleared) * GAMMA ** t

            going, last = s.alive & ~s.cleared, t == self.depth - 1
            if not last or not use_net:
                worth = _hint(s)
            else:
                worth = np.zeros(len(a))
                if going.any():
                    worth[going] = self.net.forward(position_inputs(s.take(going))) * GAMMA ** self.depth
            value = np.where(s.cleared, 1e4 + got - 0.02 * t, np.where(s.alive, 1e3 + got + worth - _hunger(s), -1e6 + 100 * t))
            top = _first_of_each(game, value)
            g = game[top]                               # a longer survival replaces a shorter one
            top = top[np.where(going[top], best[g] < 5e3, value[top] > best[g])]
            g = game[top]
            best[g], best_path[g], best_len[g] = value[top], path[top], t + 1

            keep = np.flatnonzero(going)
            if last or not len(keep):
                break
            # one position per game, cell and direction, then the best few of each game
            keep = keep[_first_of_each((game[keep] * NC + s.cell[keep]) * 4 + s.dir[keep], value[keep])]
            keep = keep[np.lexsort((-value[keep], game[keep]))]
            idx = np.arange(len(keep))
            start = np.r_[True, game[keep][1:] != game[keep][:-1]]
            keep = keep[idx - np.maximum.accumulate(np.where(start, idx, 0)) < self.width]
            s, game, path, got = s.take(keep), game[keep], path[keep], got[keep]
        return best_path, best_len


def _worker(pipe, sizes, seed, depth, width):
    """A process that searches routes for the positions it is sent."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # Ctrl-C is handled by the main process
    rng = np.random.default_rng(seed)
    planner = Planner(Network(sizes, rng), rng, depth, width)
    try:
        while True:
            params, sim, use_net = pipe.recv()
            if params is not None:
                planner.net.params = params
            pipe.send(planner.search(sim, use_net))
    except (EOFError, BrokenPipeError):                 # the main process is gone
        pass


class ParallelPlanner(Planner):
    """Shares the games out among several processes, as the games do not affect each other."""

    def __init__(self, net, rng, workers, depth=DEPTH, width=WIDTH):
        super().__init__(net, rng, depth, width)
        ctx = mp.get_context("spawn")
        name = "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"
        before = {k: os.environ.get(k) for k in name}
        os.environ.update({k: "1" for k in name})       # one thread per process is enough
        self.pipes = []
        for seed in rng.integers(1 << 30, size=workers):
            pipe, end = ctx.Pipe()
            ctx.Process(target=_worker, args=(end, net.sizes, int(seed), depth, width), daemon=True).start()
            end.close()
            self.pipes.append(pipe)
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})
        self.net_changed()

    def net_changed(self):
        """Call this when the network has learned: the workers have their own copies."""
        self.outdated = set(range(len(self.pipes)))

    def search(self, s, use_net):
        parts = np.array_split(np.arange(len(s.cell)), min(len(self.pipes), len(s.cell)))
        for w, part in enumerate(parts):
            self.pipes[w].send((self.net.params if w in self.outdated else None, s.take(part), use_net))
            self.outdated.discard(w)
        answers = [self.pipes[w].recv() for w in range(len(parts))]
        return tuple(np.concatenate(a) for a in zip(*answers))
