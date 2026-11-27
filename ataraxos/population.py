"""Empirical zero-sum equilibrium on mutually evaluated historical policies."""
import numpy as np
from scipy.optimize import linprog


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
