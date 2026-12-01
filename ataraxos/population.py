"""Empirical zero-sum equilibrium on mutually evaluated historical policies."""
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import expit


def bradley_terry(wins, games):
    """Fit all players jointly, with a weak prior for otherwise unbeaten entries."""
    n = len(games)
    a, b = np.triu_indices(n, 1)
    counts = games[a, b]
    played = counts > 0
    a, b, counts = a[played], b[played], counts[played]
    actual = wins[a, b]

    def loss(weights):
        diff = weights[a] - weights[b]
        residual = counts * expit(diff) - actual
        grad = weights.copy()
        np.add.at(grad, a, residual)
        np.add.at(grad, b, -residual)
        return np.dot(counts, np.logaddexp(0., diff)) - np.dot(actual, diff) + .5*np.dot(weights, weights), grad

    fit = minimize(loss, np.zeros(n), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Bradley–Terry fit failed: {fit.message}")
    return 1000 + 400/np.log(10)*fit.x


def solve(payoff):
    n = len(payoff)
    # Against every row policy, choose column weights minimizing the largest payoff.
    constraints = np.column_stack((payoff, -np.ones(n)))
    result = linprog(np.r_[np.zeros(n), 1.], A_ub=constraints, b_ub=np.zeros(n),
                     A_eq=np.r_[np.ones(n), 0.][None], b_eq=[1.],
                     bounds=[(0., 1.)]*n+[(None, None)], method="highs")
    if not result.success:
        raise RuntimeError(f"Population equilibrium failed: {result.message}")
    weights = result.x[:-1]
    return weights, float((payoff @ weights).max())


def empirical(evaluations, max_size=4):
    """Use the largest recent complete subgroup that includes the latest EMA."""
    current = evaluations[-1]["update"]
    members = [current]
    scores = {}
    for row in evaluations:
        for previous, outcomes in row["historical"].items():
            scores[(row["update"], int(previous))] = float(np.mean(outcomes)-.5)
    for row in reversed(evaluations[:-1]):
        other = row["update"]
        if all((key, other) in scores for key in members):
            members.append(other)
            if len(members) >= max_size:
                break
    members.reverse()
    if len(members) < 2:
        return None
    matrix = np.zeros((len(members), len(members)))
    for i, key in enumerate(members):
        for j, other in enumerate(members[:i]):
            matrix[i,j] = scores[(key,other)]
            matrix[j,i] = -matrix[i,j]
    weights, gap = solve(matrix)
    return dict(updates=members, payoff=matrix.tolist(), weights=weights.tolist(), restricted_gap=gap,
                last_ema_best_response_advantage=float(matrix[:, -1].max()))
