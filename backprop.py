"""
Reinforcement learning with hand-written backpropagation, in plain numpy (PPO).

Knows nothing about Pac-Man: a state is a table with one row of inputs per possible action.
The policy network scores each row, and softmax turns the scores into probabilities.  The value
network looks at the whole table and predicts the future reward; actions that turned out better
than it predicted are made more likely, the others less likely.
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


def probabilities(scores, legal):
    z = np.where(legal, scores, -1e9)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


class PPO:
    """Proximal policy optimisation for many games played side by side."""

    def __init__(self, n_in, n_actions, rng, policy=(256, 128), value=(256, 128), lr=5e-4, gamma=0.99,
                 lam=0.95, steps=128, epochs=4, batch=800, clip=0.2, entropy=0.005):
        self.rng, self.gamma, self.lam, self.steps, self.epochs = rng, gamma, lam, steps, epochs
        self.batch, self.clip, self.entropy = batch, clip, entropy
        self.policy = Network([n_in, *policy, 1], rng)
        self.value = Network([n_in * n_actions, *value, 1], rng)
        self.opt_policy, self.opt_value = Adam(self.policy.params, lr), Adam(self.value.params, lr)
        self.memory = []

    @property
    def params(self):
        return self.policy.params + self.value.params

    def act(self, x, legal):
        """Draw an action for every game.  Returns (actions, log probability of each)."""
        p = probabilities(self.policy.forward(x), legal)
        k = np.arange(len(x))
        a = np.minimum((p.cumsum(axis=1) < self.rng.random((len(x), 1))).sum(axis=1), p.shape[1] - 1)
        a = np.where(legal[k, a], a, p.argmax(axis=1))
        return a, np.log(p[k, a] + 1e-9)

    def remember(self, x, legal, a, logp, reward, done):
        """Store one step of all games; True when there is enough to learn from."""
        self.memory.append((x, legal, a, logp, reward, done))
        return len(self.memory) >= self.steps

    def learn(self, x_next):
        """Learn from the stored steps and forget them.  A generator doing one small gradient
        step per iteration, so that a window can stay responsive in between."""
        x, legal, a, logp, reward, done = (np.stack(c) for c in zip(*self.memory))
        self.memory = []
        T, N, A, F = x.shape
        v = self.value.forward(x.reshape(T, N, -1))
        v_next = self.value.forward(x_next.reshape(N, -1))
        adv, run = np.zeros((T, N), np.float32), 0.0
        for t in range(T - 1, -1, -1):                  # how much better than predicted (GAE)
            going = ~done[t]
            run = reward[t] + self.gamma * v_next * going - v[t] + self.gamma * self.lam * going * run
            adv[t], v_next = run, v[t]
        goal = (adv + v).ravel()
        x, legal = x.reshape(T * N, A, F), legal.reshape(T * N, A)
        a, logp, adv = a.ravel(), logp.ravel(), adv.ravel()
        for _ in range(self.epochs):
            order = self.rng.permutation(T * N)
            for i in range(0, T * N, self.batch):
                b = order[i:i + self.batch]
                self._update(x[b], legal[b], a[b], logp[b], adv[b], goal[b])
                yield

    def _update(self, x, legal, a, logp, adv, goal):
        B, A, F = x.shape
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        def dloss(scores):
            return self.policy_gradient(scores.reshape(B, A), legal, a, logp, adv).ravel()

        _, grads = self.policy.gradients(x.reshape(B * A, F), dloss)
        self.opt_policy.step(grads, 0.5)
        _, grads = self.value.gradients(x.reshape(B, -1), lambda v: (v - goal) / B)     # squared error
        self.opt_value.step(grads, 0.5)

    def policy_gradient(self, scores, legal, a, logp, adv):
        """Derivative of the PPO loss with respect to the action scores."""
        k = np.arange(len(a))
        p = probabilities(scores, legal)
        logs = np.log(p + 1e-9)
        ratio = np.exp(logs[k, a] - logp)
        clipped = ((ratio > 1 + self.clip) & (adv > 0)) | ((ratio < 1 - self.clip) & (adv < 0))
        g = p.copy()                                    # d(-log p[a]) / d(scores) = p - onehot(a)
        g[k, a] -= 1.0
        g *= (~clipped * ratio * adv)[:, None]
        mean_log = (p * logs).sum(axis=1, keepdims=True)
        g += self.entropy * p * (logs - mean_log)       # bonus for staying curious
        return (g / len(a)).astype(np.float32)
