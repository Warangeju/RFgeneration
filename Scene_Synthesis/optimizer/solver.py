import numpy as np
from scipy.optimize import NonlinearConstraint, differential_evolution


def rank(positions, room, objective, in_bounds, no_overlap, tolerance=1e-6):
    """Rank a layout by hard feasibility before its remaining constraint cost."""
    oob = float(in_bounds(positions, room))
    oor = float(no_overlap(positions, room))
    cost = float(objective(positions, room))
    if not np.isfinite(oob):
        oob = 1e12
    if not np.isfinite(oor):
        oor = 1e12
    if not np.isfinite(cost):
        cost = 1e12
    violation_count = int(oob > tolerance) + int(oor > tolerance)
    geometry_cost = 0.0 if violation_count == 0 else oob + oor
    return violation_count, geometry_cost, cost


def solve(
    objective,
    room,
    bounds,
    in_bounds,
    no_overlap,
    x0=None,
    runs=3,
    maxiter=35,
    popsize=5,
    seed=0,
    tolerance=1e-6,
):
    """Establish physical feasibility before refining semantic consistency."""
    candidates = []
    if x0 is not None:
        initial = np.asarray(x0, dtype=float)
        candidates.append(
            (rank(initial, room, objective, in_bounds, no_overlap, tolerance), initial)
        )

    def geometry_cost(positions):
        return float(in_bounds(positions, room)) + float(no_overlap(positions, room))

    for phase in range(3):
        if any(rank[0] == 0 for rank, _ in candidates):
            break
        for run_index in range(int(runs)):
            result = differential_evolution(
                geometry_cost,
                bounds=bounds,
                strategy="best1bin",
                maxiter=int(maxiter) * (phase + 1),
                popsize=int(popsize),
                mutation=(0.5, 1.0),
                recombination=0.7,
                polish=False,
                seed=int(seed) + phase * int(runs) + run_index,
            )
            positions = np.asarray(result.x, dtype=float)
            candidates.append(
                (
                    rank(
                        positions,
                        room,
                        objective,
                        in_bounds,
                        no_overlap,
                        tolerance,
                    ),
                    positions,
                )
            )

    feasible_candidates = [item for item in candidates if item[0][0] == 0]
    if not feasible_candidates:
        best_rank, _ = min(candidates, key=lambda item: item[0])
        raise RuntimeError(
            "No feasible layout satisfies the room bounds and non-overlap constraints: "
            f"OOB/OOR penalty={best_rank[1]:.12f}"
        )

    _, feasible_start = min(feasible_candidates, key=lambda item: item[0][2])
    geometry_constraint = NonlinearConstraint(
        lambda positions: np.array(
            [
                float(in_bounds(positions, room)),
                float(no_overlap(positions, room)),
            ]
        ),
        -np.inf,
        tolerance,
    )

    for run_index in range(int(runs)):
        result = differential_evolution(
            lambda positions: float(objective(positions, room)),
            bounds=bounds,
            constraints=(geometry_constraint,),
            strategy="best1bin",
            maxiter=int(maxiter),
            popsize=int(popsize),
            mutation=(0.5, 1.0),
            recombination=0.7,
            polish=False,
            seed=int(seed) + 1000 + run_index,
            x0=feasible_start,
        )
        positions = np.asarray(result.x, dtype=float)
        candidates.append(
            (
                rank(
                    positions,
                    room,
                    objective,
                    in_bounds,
                    no_overlap,
                    tolerance,
                ),
                positions,
            )
        )

    best_rank, best_positions = min(candidates, key=lambda item: item[0])
    return best_positions, best_rank
