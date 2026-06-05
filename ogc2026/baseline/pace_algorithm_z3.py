"""
PACE-Z3 -- bay-preference-focused variant.

This is an experimental alternate algorithm. It keeps the challenge return
format and feasibility checks, but selects feasible portfolio candidates by
lower Z3 first rather than by official weighted objective.
"""

from __future__ import annotations

import time

import baseline_greedy
import pace_algorithm as core
from utils import check_feasibility


def _better_z3(candidate: dict, incumbent: dict | None) -> bool:
    if incumbent is None:
        return True
    if candidate["feasible"] and not incumbent["feasible"]:
        return True
    if not candidate["feasible"]:
        return False
    if candidate["obj3"] != incumbent["obj3"]:
        return candidate["obj3"] < incumbent["obj3"]
    if candidate["objective"] != incumbent["objective"]:
        return candidate["objective"] < incumbent["objective"]
    return candidate["obj2"] < incumbent["obj2"]


def pace_algorithm_z3(prob_info: dict, timelimit: float = 60) -> dict:
    overall_start = time.time()
    timelimit = max(float(timelimit or 1.0), 1.0)
    blocks_data = prob_info["blocks"]

    all_trials = core._trial_orders(blocks_data)
    preference_trials = [trial for trial in all_trials if trial[3] == "preference"]
    objective_trials = [trial for trial in all_trials if trial[3] == "objective"]
    trials = preference_trials + objective_trials
    if timelimit < 12:
        trials = trials[:3]
    elif timelimit < 60:
        trials = trials[:5]

    print(f"[PACE-Z3] Instance : {prob_info.get('name', '?')}")
    print(f"[PACE-Z3] Trials   : {len(trials)}  |  Timelimit : {timelimit:.1f}s")

    best_solution, best_result = core._empty_bay_incumbent(prob_info)
    for trial_idx, (label, key, repair_mode, score_mode) in enumerate(trials, start=1):
        remaining = timelimit - (time.time() - overall_start)
        if remaining < max(2.0, timelimit * 0.08):
            break

        order = sorted(range(len(blocks_data)), key=key)
        remaining_trials = max(1, len(trials) - trial_idx + 1)
        trial_budget = max(2.0, min(remaining * 0.75, remaining / remaining_trials * 1.4))
        print(
            f"[PACE-Z3] Trial {trial_idx}/{len(trials)}: {label} "
            f"mode={score_mode} budget={trial_budget:.1f}s"
        )

        try:
            solution, result = core._run_trial(prob_info, order, repair_mode, trial_budget, score_mode)
        except Exception as exc:
            print(f"[PACE-Z3] Trial {label} failed: {exc}")
            continue

        if result["feasible"]:
            print(
                f"[PACE-Z3]   feasible obj={result['objective']:.0f} "
                f"(z1={result['obj1']:.1f}, z2={result['obj2']:.1f}, z3={result['obj3']:.1f})"
            )
        else:
            print(f"[PACE-Z3]   infeasible stage={result['stage']} violations={len(result['violations'])}")

        if _better_z3(result, best_result):
            best_solution = solution
            best_result = result

    if best_solution is None:
        remaining = max(1.0, timelimit - (time.time() - overall_start))
        return baseline_greedy.greedyalgorithm(prob_info, remaining)

    final = check_feasibility(prob_info, best_solution)
    status = "feasible" if final["feasible"] else f"infeasible stage={final['stage']}"
    obj = f" obj={final['objective']:.0f} z3={final['obj3']:.0f}" if final["feasible"] else ""
    print(f"[PACE-Z3] Selected {status}{obj}")
    return best_solution


def algorithm(prob_info, timelimit=60):
    return pace_algorithm_z3(prob_info, timelimit)

