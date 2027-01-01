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

That is engine 1.  Engine 2 thinks before it moves: it tries out routes about 24 steps ahead with
the real ghost rules (lookahead.py), and a network trained by backpropagation (backprop.py)
judges where each route ends.  A game that is lost is replaced by a new one at once.

Controls
    1 2 3 4 5   speed 1x / 2x / 5x / 20x / MAX
    SPACE       pause
    N           end the current generation now (engine 1)
    E           switch between engine 1 (evolution) and engine 2 (look-ahead)
    V           show one big game (always the newest brain) while all games train at full speed
    S           save the best brain seen so far
    ESC / Q     quit

Run:   python pacman_ai.py            (add --resume to go on from the saved brain)
       python pacman_ai.py --engine 2      (start with engine 2)
       python pacman_ai.py --play          (watch the saved network of engine 2, no learning)
       python pacman_ai.py --engine 2 --watch   (start with one big game, see V)
       python pacman_ai.py --headless 30   (train 30 generations/rounds, no window)
"""
import argparse
import os
import random
import sys
import time

import numpy as np

from backprop import Network, ValueLearner
from game import (CELLS, DOOR_X, DOOR_Y, FLASH_SECS, G_EYES, H, PAC_DIRS, W, WALL, Game)
from lookahead import N_INPUTS, REWARD_DEATH, ParallelPlanner, Planner, inputs, reward

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
POP = 50                    # games / Pac-Men simulated at once
STEP_HZ = 10                # game steps per second (1 step = 1 tile for Pac-Man)

# The brain is one small network applied to every direction: its 12 inputs describe a single
# direction (9 numbers) plus 3 global numbers, its output is that direction's score.
LAYERS = [12, 24, 16, 8, 1]              # input, 3 hidden layers, output score

# Next generation: [0] best brain unchanged, [1] best brain with a little mutation, rest bred
CLONE_MUTATION = (0.03, 0.03)   # (rate, sigma) for the mutated copy of the best brain
PARENT_POOL = 12            # children are bred from this many top brains
# (rate, sigma) of the mutation: children cycle through coarse, medium and fine settings
MUTATIONS = [(0.10, 0.30), (0.05, 0.10), (0.03, 0.03)]

SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_brain.npy")

# Engine 2 (looking ahead + backpropagation)
NET_FILE = os.path.join(os.path.dirname(SAVE_FILE), "best_lookahead.npz")
ROUND_STEPS = 64            # steps of all games between two rounds of learning
LEARNING_RATE = 1e-3
LR_HALF = 50                # rounds after which the learning rate is halved (then a third, ...)
AVERAGE = 0.05              # the games are played by a moving average of the trained network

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
        self.base = self._build_base(cell)
        self.big = max(cell, min((self.height - self.HUD - 2 * self.GAP) // H, self.width // W))
        self.big_base = self._build_base(self.big)
        self.large = pg.font.SysFont("consolas,dejavusansmono,couriernew", 26)
        self.views = []
        self.text_cache = {}

    def _build_base(self, c):
        pg = self.pg
        s = pg.Surface((W * c, H * c))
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
            self._draw_pellets(v["surf"], g, self.cell)

    def _draw_pellets(self, surf, g, c):
        pg = self.pg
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
                self._draw_pellets(surf, g, c)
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
                self._draw_actors(g, ox, oy, c)
            scr.blit(self._text("s", str(g.score) if g.level == 1 else f"L{g.level} {g.score}", self.small, (255, 255, 255) if g.alive else (150, 150, 150)),
                     (ox + 2, oy))
            if i == leader:
                pg.draw.rect(scr, (255, 215, 0), (ox - 2, oy - 2, self.bw + 4, self.bh + 4), 2)

        self._draw_hud(gen, info)

    def draw_one(self, eng, demo, info, part):
        """One big game.  part: how far (0-1) the figures are on their way to their new places."""
        pg, scr, c, g = self.pg, self.screen, self.big, demo.game
        scr.fill((8, 8, 14))
        surf = self.big_base.copy()
        self._draw_pellets(surf, g, c)
        ox, oy = (self.width - W * c) // 2, self.HUD + self.GAP
        scr.blit(surf, (ox, oy))
        scr.set_clip((ox, oy, W * c, H * c))
        self._draw_actors(g, ox, oy, c, part if g.alive else 1.0)
        scr.set_clip(None)
        if not g.alive:
            x0, y0 = ox + g.x * c, oy + g.y * c
            pg.draw.line(scr, (255, 60, 60), (x0, y0), (x0 + c, y0 + c), 5)
            pg.draw.line(scr, (255, 60, 60), (x0 + c, y0), (x0, y0 + c), 5)
        for i, (t, col) in enumerate([(f"Level {g.level}", (255, 235, 0)), (f"{g.score}", (255, 255, 255)),
                                      (f"best level {info['shown_best']}", (120, 130, 150))]):
            scr.blit(self._text("big", t, self.large, col), (24, oy + 12 + i * 36))
        self._draw_hud(eng, info)

    def _draw_actors(self, g, ox, oy, c, part=1.0):
        pg = self.pg

        def place(x, y, px, py):
            """Pixel centre between the previous and the new cell (no gliding through the tunnel)."""
            if abs(x - px) + abs(y - py) <= 2:
                x, y = px + (x - px) * part, py + (y - py) * part
            return ox + x * c + c / 2, oy + y * c + c / 2

        r = c / 2 - 0.5
        for gh in g.ghosts:
            cx, cy = place(gh.x, gh.y, gh.px, gh.py)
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
        cx, cy = place(g.x, g.y, *g.pprev)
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
        l3 = "1-5 speed | SPACE pause | E switch engine | V one/all games | N next generation | S save best brain | ESC quit"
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


class EvolutionDemo(Generation):
    @property
    def game(self):
        return self.games[0]


class LookaheadDemo:
    def __init__(self, net, rng):
        self.planner = Planner(net, rng)
        self.game = Game(int(rng.integers(1 << 30)))
        self.plans = [[]]

    def step(self):
        g = self.game
        self.planner.plan([g], self.plans)
        before = g.level, g.fright_t > 0
        g.step(self.plans[0].pop(0))
        if (g.level, g.fright_t > 0) != before:
            self.plans = [[]]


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

    def demo(self):
        """A game to show, played by the best brain so far."""
        best = self.gen.pop[0] if self.best_genome is None else self.best_genome
        return EvolutionDemo(best[None], random.randrange(1 << 30))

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


class LookaheadEngine:
    """Engine 2: plans ahead with the real game rules.  A network trained by backpropagation
    judges where each plan ends."""

    def __init__(self, resume, play=False, workers=1):
        self.play = play                                # only play, with the saved network
        self.rng = np.random.default_rng()
        self.learner = ValueLearner(N_INPUTS, POP, self.rng, lr=LEARNING_RATE)
        self.steady = Network(self.learner.net.sizes, self.rng)     # the average, which plays
        self.planner = (ParallelPlanner(self.steady, self.rng, workers) if workers > 1
                        else Planner(self.steady, self.rng))
        self.saved_rounds = 0                           # how long the saved network has been trained
        self.trained = 0
        if os.path.exists(NET_FILE):
            with np.load(NET_FILE) as data:
                self.saved_rounds = int(data["rounds"])
                if resume or play:
                    self.trained = self.saved_rounds
                    for i, p in enumerate(self.learner.net.params):
                        p[...] = data[f"p{i}"]
                    print("loaded", NET_FILE)
        self.steady.copy_from(self.learner.net)
        self.history = []                               # (best, average) score after each round
        self.round = 1
        self.deaths = self.cleared = 0
        self.top_level = 1
        self.games = [self._new_game() for _ in range(POP)]
        self.plans = [[] for _ in self.games]
        self.fresh = True
        self.x = inputs(self.games)
        self.learning = None
        self.played = 0                                 # steps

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
            self.trained += 1
            rate = max(AVERAGE, 1 / self.trained)       # a plain average at first
            for p, q in zip(self.steady.params, self.learner.net.params):
                p += rate * (q - p)
            self.planner.net_changed()
            if self.trained % 10 == 0:
                self.save()
            self._end_round()
            return True
        self.planner.plan(self.games, self.plans, use_net=self.trained > 0)
        rewards = np.zeros(len(self.games), dtype=np.float32)
        dead = np.zeros(len(self.games), dtype=bool)
        for i, g in enumerate(self.games):
            before = g.score, g.level, g.dots_left, g.fright_t > 0
            g.step(self.plans[i].pop(0))
            levels = g.level - before[1]
            rewards[i] = reward(g.score - before[0], levels)
            self.cleared += levels
            self.top_level = max(self.top_level, g.level)
            if levels or (g.fright_t > 0) != before[3]:
                self.plans[i] = []                      # things changed: think again
            if not g.alive:
                rewards[i] += REWARD_DEATH
                dead[i] = True
                self.deaths += 1
                self.games[i], self.plans[i] = self._new_game(), []
        self.played += 1
        if self.play:
            if self.played % ROUND_STEPS:
                return False
            self._end_round()
            return True
        x, self.x = self.x, inputs(self.games)
        if self.learner.remember(x, rewards, dead) >= ROUND_STEPS:
            self.learner.opt.lr = LEARNING_RATE / (1 + self.trained / LR_HALF)
            self.learning = self.learner.learn(self.x)
        return False

    def _end_round(self):
        scores = [g.score for g in self.games]
        self.history.append((float(max(scores)), float(np.mean(scores))))
        self.summary = (f"round {self.round:4d}  level now {self.level:5.2f}  top {self.top_level:3d}  "
                        f"levels cleared {self.cleared:5d}  deaths {self.deaths:4d}")
        self.round += 1

    @property
    def level(self):
        return float(np.mean([g.level for g in self.games]))

    def next_round(self):
        pass                                            # rounds have a fixed length here

    def demo(self):
        """A game to show, played by the network as it is being trained."""
        return LookaheadDemo(self.steady, self.rng)

    def save(self):
        """Only a longer trained network replaces the saved one."""
        if self.trained > self.saved_rounds:
            self.saved_rounds = self.trained
            np.savez(NET_FILE, rounds=self.trained, **{f"p{i}": p for i, p in enumerate(self.steady.params)})

    def hud(self):
        scores = [g.score for g in self.games]
        return (f"Engine 2: look-ahead {'(playing only)' if self.play else '+ backpropagation'}   round {self.round:<4d} "
                f"level now {self.level:5.2f}   top level {self.top_level}{'   learning' if self.learning else ''}",
                f"levels cleared {self.cleared:5d}   deaths {self.deaths:4d}   "
                f"score now best/avg {max(scores):7d}/{np.mean(scores):9.1f}   trained {self.trained} rounds")


def run_headless(rounds, eng):
    for _ in range(rounds):
        t0 = time.perf_counter()
        while not eng.step():
            pass
        print(f"{eng.summary}  {time.perf_counter() - t0:4.1f}s", flush=True)


def run_gui(resume, engine, play=False, workers=1, watch=False):
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
    import pygame as pg
    pg.init()
    ren = Renderer(pg)
    clock = pg.time.Clock()

    def make(n):
        return LookaheadEngine(resume, play, workers) if n == 2 else EvolutionEngine(resume)

    engines = {engine: make(engine)}                    # the other one is made when first needed
    eng = engines[engine]

    speeds = {pg.K_1: 1, pg.K_2: 2, pg.K_3: 5, pg.K_4: 20, pg.K_5: None}
    speed = 1
    paused = False
    step_dt = 1.0 / STEP_HZ
    accum = 0.0
    info = {"shown_best": 1}
    demo, demo_accum, dead_for = None, 0.0, 0.0         # the one big game (V)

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
                        engines[engine] = make(engine)
                    eng = engines[engine]
                    eng.fresh = True
                    demo, info["shown_best"] = None, 1
                elif e.key == pg.K_v:
                    watch = not watch
                    eng.fresh = True
                elif e.key == pg.K_n:
                    eng.next_round()
                elif e.key == pg.K_s:
                    eng.save()

        info["speed_label"] = "MAX" if speed is None else f"{speed}x"
        info["paused"] = paused

        if watch and demo is None:
            demo, demo_accum, dead_for = eng.demo(), 0.0, 0.0
        if watch and not paused:
            if demo.game.alive:
                demo_accum += min(frame_dt, 0.1) * (speed or 50)
                while demo_accum >= step_dt and demo.game.alive:
                    demo_accum -= step_dt
                    demo.step()
                info["shown_best"] = max(info["shown_best"], demo.game.level)
            else:
                dead_for += frame_dt
                if dead_for > 1.5:                      # seconds
                    demo, demo_accum, dead_for = eng.demo(), 0.0, 0.0

        if not paused:
            t0 = time.perf_counter()
            if watch:                                   # train as fast as the picture allows
                budget = 0.012
                n_steps = 10 ** 9
            elif speed is None:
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

        if watch:
            ren.draw_one(eng, demo, info, min(demo_accum / step_dt, 1.0))
        else:
            if eng.fresh:
                ren.new_generation(eng)
                eng.fresh = False
            ren.draw(eng, info)
        pg.display.flip()
    pg.quit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Neuroevolution Pac-Man")
    ap.add_argument("--resume", action="store_true", help="go on from the saved brain")
    ap.add_argument("--engine", type=int, choices=(1, 2),
                    help="1 = evolution (default), 2 = look-ahead with a network trained by backpropagation")
    ap.add_argument("--play", action="store_true", help="engine 2: only play, with the saved network")
    ap.add_argument("--watch", action="store_true",
                    help="show one big game while all games train at full speed (V switches)")
    ap.add_argument("--headless", type=int, metavar="ROUNDS",
                    help="train without a window for this many generations (engine 2: rounds)")
    ap.add_argument("--workers", type=int, metavar="N", default=max(1, min(8, (os.cpu_count() or 1) - 2)),
                    help="engine 2: processes that plan routes (default here: %(default)s)")
    args = ap.parse_args()
    if args.play and args.engine == 1:
        ap.error("--play works with engine 2 only")
    if args.play and not os.path.exists(NET_FILE):
        ap.error("there is no saved network yet: train one first with --engine 2")
    number = args.engine or (2 if args.play else 1)
    if args.headless:
        run_headless(args.headless, LookaheadEngine(args.resume, args.play, args.workers) if number == 2
                     else EvolutionEngine(args.resume))
    else:
        run_gui(args.resume, number, args.play, args.workers, args.watch)
