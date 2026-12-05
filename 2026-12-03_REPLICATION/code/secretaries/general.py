"""The best response over all history-dependent rules, by exact dynamic programming.

Against an opponent who plays a threshold rule u, an employer's own information at position k is
the relative ranking of the first k candidates, and only two features of it matter: the position w
of the best of the first k, and whether position k itself holds it. The reason is that the opponent
is active at position k if and only if the best of the first k-1 sits before u, so the employer
knows, at every record, whether stopping there would collide.

Write V(k, w) for the value of having passed position k without stopping, with the best of the
first k at w. The next record is at position j with probability k/(j(j-1)), and conditional on a
record at j the best of the first j-1 is still at w, since the best of the first j-1 lies in the
first k exactly when there has been no record in between. Hence

    V(k, w) = sum_{j>k} k/(j(j-1)) max( G(j, w), V(j, j) ),       V(n, w) = 0,
    G(j, w) = (j/n) 1{ not (w < u <= j) },

G being the value of stopping at a record at j: the candidate there is the overall best with
probability j/n, and the employer collects only if the opponent is not taking the same candidate.
Stopping at a candidate who is not a record is never worth anything and is left out: it wins
nothing, since the candidate is not the overall best, and it does not disturb the opponent.

The DP therefore ranges over every deterministic history-dependent rule, and the comparison with
max_t A[t, u] says whether threshold rules are enough.
"""
import numpy as np


def best_general_response(n, u):
    """(value, policy) of the best history-dependent response to the threshold rule u.

    policy[(j, w)] is True where the optimal rule stops at a record at position j whose predecessor
    record pattern has its best at w; w = 0 means position 1.
    """
    V = np.zeros((n + 1, n + 1))

    def G(j, w):
        return 0.0 if (w < u <= j) else j / n

    for k in range(n - 1, 0, -1):
        for w in range(1, k + 1):
            tot = 0.0
            for j in range(k + 1, n + 1):
                tot += (k / (j * (j - 1))) * max(G(j, w), V[j, j])
            V[k, w] = tot
    policy = {}
    for j in range(1, n + 1):
        for w in range(0, j):
            if j == 1 and w != 0:
                continue
            policy[(j, w)] = G(j, w) >= V[j, j] - 1e-15 and G(j, w) > 0.0
    value = max(G(1, 0), V[1, 1])
    return value, policy, V


def policy_is_threshold(n, u, V, binding):
    """Is some optimal policy of threshold form?

    Only nodes where stopping and continuing are not payoff-equivalent constrain the answer: at a
    node where the two are worth the same, either decision is optimal, and a threshold rule is free
    to do as it likes. `binding` lists the nodes (j, w) at which the optimal decision is strict,
    together with that decision.
    """
    for t in range(1, n + 1):
        if all(stop == (j >= t) for (j, w), stop in binding):
            return t
    return None
