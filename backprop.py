"""
A neural network trained with hand-written backpropagation, in plain numpy.

The network learns the value of a position: the reward still to come.  Knows nothing about Pac-Man.
"""
import numpy as np


class Network:
    """Fully connected network with ReLU hidden layers and one linear output."""

    def __init__(self, sizes, rng):
        self.sizes = list(sizes)
        self.params = []                                # [W1, b1, W2, b2, ...]
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            self.params.append((rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out))).astype(np.float32))
            self.params.append(np.zeros(n_out, dtype=np.float32))
        self.params[-2] *= 0.1                          # start with Q values near zero

    def forward(self, x):
        for i in range(0, len(self.params) - 2, 2):
            x = np.maximum(x @ self.params[i] + self.params[i + 1], 0.0)
        return (x @ self.params[-2] + self.params[-1])[..., 0]

    def gradients(self, x, dloss):
        """Backpropagation.  x: (B, n_in); dloss(output) gives dLoss/dOutput, shape (B,).
        Returns (output, gradient for every parameter)."""
        acts = [x]                                      # forward, remembering each layer's input
        last = len(self.params) - 2
        for i in range(0, last, 2):
            acts.append(np.maximum(acts[-1] @ self.params[i] + self.params[i + 1], 0.0))
        out = (acts[-1] @ self.params[last] + self.params[last + 1])[:, 0]

        grads = [None] * len(self.params)
        delta = dloss(out)[:, None]                     # dLoss/d(output before activation)
        for i in range(last, -1, -2):
            a = acts[i // 2]
            grads[i] = a.T @ delta
            grads[i + 1] = delta.sum(axis=0)
            if i:
                delta = (delta @ self.params[i].T) * (a > 0)    # chain rule through the ReLU
        return out, grads

    def copy_from(self, other):
        for p, q in zip(self.params, other.params):
            p[...] = q


class Adam:
    def __init__(self, params, lr):
        self.params, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, max_norm=10.0):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        lr = self.lr * np.sqrt(1 - 0.999 ** self.t) / (1 - 0.9 ** self.t)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            g = g * scale
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= (lr * m / (np.sqrt(v) + 1e-8)).astype(np.float32)


class ValueLearner:
    """Learns from many games played side by side, by comparing predictions with what happened."""

    def __init__(self, n_in, n_games, rng, hidden=(128, 64), lr=1e-3, gamma=0.99, lam=0.95,
                 rounds_kept=30, batch=512, updates=60):
        self.rng, self.gamma, self.lam = rng, gamma, lam
        self.batch, self.updates, self.rounds_kept = batch, updates, rounds_kept
        self.net = Network([n_in, *hidden, 1], rng)
        self.opt = Adam(self.net.params, lr)
        self.steps = []                                 # this round: (inputs, rewards, game over)
        self.memory = []                                # earlier rounds: (inputs, target values)

    def remember(self, x, reward, done):
        self.steps.append((x, reward, done))
        return len(self.steps)

    def learn(self, x_next):
        """A generator doing one small gradient step per iteration, so that a window can stay
        responsive in between."""
        x, reward, done = (np.stack(c) for c in zip(*self.steps))
        self.steps = []
        v = self.net.forward(np.concatenate([x, x_next[None]]))
        target, run = np.zeros_like(reward), v[-1]
        for t in range(len(x) - 1, -1, -1):             # TD(lambda): rewards seen + value predicted
            run = reward[t] + self.gamma * ~done[t] * ((1 - self.lam) * v[t + 1] + self.lam * run)
            target[t] = run
        self.memory = self.memory[1 - self.rounds_kept:] + [(x.reshape(-1, x.shape[-1]), target.ravel())]
        for _ in range(self.updates):
            part = self.rng.integers(0, len(self.memory), 8)
            pick = [self.rng.integers(0, len(self.memory[0][0]), self.batch // 8) for _ in part]
            xb = np.concatenate([self.memory[m][0][i] for m, i in zip(part, pick)])
            yb = np.concatenate([self.memory[m][1][i] for m, i in zip(part, pick)])
            _, grads = self.net.gradients(xb, lambda q: (q - yb) / len(yb))     # squared error
            self.opt.step(grads, 1.0)
            yield
