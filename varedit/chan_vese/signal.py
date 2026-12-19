"""Two-phase segmentation of a 1-D signal, where the labels can be found exactly."""
import numpy as np


def viterbi_two_phase(f, c1, c2, gamma):
    """Global minimizer over binary labels of sum_k (f_k - c_{l_k})^2 + gamma * #jumps
    by dynamic programming. Returns (labels, energy); True means level c1."""
    n = len(f)
    cost = np.stack([(f - c2) ** 2, (f - c1) ** 2], axis=1)
    D = np.zeros((n, 2))
    back = np.zeros((n, 2), dtype=int)
    D[0] = cost[0]
    for k in range(1, n):
        stay = D[k - 1]
        switch = D[k - 1][::-1] + gamma
        back[k] = np.where(stay <= switch, [0, 1], [1, 0])  # ties keep the label
        D[k] = cost[k] + np.minimum(stay, switch)
    labels = np.zeros(n, dtype=int)
    labels[-1] = int(np.argmin(D[-1]))
    for k in range(n - 1, 0, -1):
        labels[k - 1] = back[k, labels[k]]
    return labels.astype(bool), float(D[-1].min())


def two_phase_1d(f, gamma, max_rounds=100):
    """Alternate exact labels and region means. Returns (labels, c1, c2, energy)."""
    c1, c2 = f.max(), f.min()
    for _ in range(max_rounds):
        labels, energy = viterbi_two_phase(f, c1, c2, gamma)
        n1 = f[labels].mean() if labels.any() else c1
        n2 = f[~labels].mean() if (~labels).any() else c2
        if abs(n1 - c1) + abs(n2 - c2) < 1e-12:
            break
        c1, c2 = n1, n2
    return labels, c1, c2, energy
