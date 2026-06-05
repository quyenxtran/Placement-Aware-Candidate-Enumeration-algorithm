"""
PACE -- Placement-Aware Candidate Enumeration.

This solver keeps the official challenge interface simple: myalgorithm.py calls
pace_algorithm(prob_info, timelimit), and the function returns the required
{"operations": ...} dictionary.

PACE is deliberately dependency-light. It reuses the provided geometry and
feasibility utilities, builds several candidate-enumeration schedules with
different block orderings, repairs them with the baseline feasibility repair
loop, and returns the best feasible solution found before the time guard.
"""

from __future__ import annotations

import time
import math
from typing import Callable

import baseline_greedy
from utils import Bay, Block, check_entry, check_exit, check_feasibility


OrderKey = Callable[[int], tuple]
TrialSpec = tuple[str, OrderKey, str, str]


def _bay_weights(bays: list[Bay]) -> list[float]:
    areas = [bay.width * bay.height for bay in bays]
    avg_area = sum(areas) / len(areas)
    return [avg_area / area for area in areas]


def _preference_regret(prefs: list[float]) -> float:
    ordered = sorted(prefs, reverse=True)
    if len(ordered) < 2:
        return ordered[0] if ordered else 0.0
    return ordered[0] - ordered[1]


def _footprint_area_proxy(block_data: dict) -> float:
    """Cheap area proxy from the smallest orientation bounding box."""
    best = float("inf")
    for orient_idx in range(len(block_data["shape"])):
        x0, y0, x1, y1 = baseline_greedy._block_bbox(block_data, orient_idx)
        best = min(best, max(1.0, (x1 - x0) * (y1 - y0)))
    return best if best < float("inf") else 1.0


def _trial_orders(blocks_data: list[dict]) -> list[TrialSpec]:
    def slack(i: int) -> float:
        b = blocks_data[i]
        return b["due_date"] - b["release_time"] - b["processing_time"]

    def pref_regret(i: int) -> float:
        return _preference_regret(blocks_data[i]["bay_preferences"])

    def density(i: int) -> float:
        b = blocks_data[i]
        return b["workload"] / _footprint_area_proxy(b)

    specs: list[TrialSpec] = [
        ("release_then_due", lambda i: (blocks_data[i]["release_time"], blocks_data[i]["due_date"], i), "greedy", "objective"),
        ("edd", lambda i: (blocks_data[i]["due_date"], blocks_data[i]["processing_time"], i), "greedy", "objective"),
        ("least_slack", lambda i: (slack(i), blocks_data[i]["due_date"], i), "greedy", "objective"),
        ("preference_regret", lambda i: (-pref_regret(i), blocks_data[i]["due_date"], i), "greedy", "objective"),
        ("large_workload_balance", lambda i: (-blocks_data[i]["workload"], blocks_data[i]["due_date"], i), "simple", "balance"),
        ("dense_balance", lambda i: (-density(i), blocks_data[i]["due_date"], i), "simple", "balance"),
        ("preference_edd", lambda i: (blocks_data[i]["due_date"], -pref_regret(i), i), "simple", "preference"),
    ]

    unique: list[TrialSpec] = []
    seen: set[tuple[tuple[int, ...], str]] = set()
    for label, key, repair_mode, score_mode in specs:
        signature = (tuple(sorted(range(len(blocks_data)), key=key)), score_mode)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append((label, key, repair_mode, score_mode))
    return unique


def _search_limits(n_blocks: int, n_bays: int, trial_timelimit: float) -> tuple[int, int, int]:
    """Return caps for bays, orientations, and positions per block."""
    if n_blocks <= 100:
        return n_bays, 5, 18
    if n_blocks <= 150 and trial_timelimit >= 4:
        return n_bays, 5, 16
    if n_blocks >= 250 and trial_timelimit >= 10:
        return min(n_bays, 3), 4, 12
    if trial_timelimit < 8 or n_blocks >= 250:
        return min(n_bays, 2), 3, 8
    if trial_timelimit < 20 or n_blocks >= 150:
        return min(n_bays, 3), 4, 12
    return n_bays, 5, 18


def _orientation_order(block_data: dict, bay: Bay, limit: int) -> list[int]:
    fitting: list[tuple[float, int]] = []
    fallback: list[tuple[float, int]] = []
    for orient_idx in range(len(block_data["shape"])):
        x0, y0, x1, y1 = baseline_greedy._block_bbox(block_data, orient_idx)
        area = max(1.0, (x1 - x0) * (y1 - y0))
        row = (area, orient_idx)
        if x1 - x0 <= bay.width + 1e-6 and y1 - y0 <= bay.height + 1e-6:
            fitting.append(row)
        fallback.append(row)
    ordered = fitting or fallback
    return [orient_idx for _, orient_idx in sorted(ordered)[:limit]]


def _pace_place_blocks(
    order: list[int],
    blocks_data: list[dict],
    bays: list[Bay],
    w1: float,
    w2: float,
    w3: float,
    trial_timelimit: float,
    t_start: float,
    score_mode: str = "objective",
) -> dict[int, dict]:
    n_bays = len(bays)
    max_bays, max_orients, max_positions = _search_limits(len(blocks_data), n_bays, trial_timelimit)
    bay_weights = _bay_weights(bays)

    bay_placed: list[list[Block]] = [[] for _ in bays]
    bay_schedule: list[list[tuple[int, int]]] = [[] for _ in bays]
    bay_loads: list[float] = [0.0] * n_bays
    assignments: dict[int, dict] = {}

    soft_deadline = t_start + max(1.0, trial_timelimit * 0.88)

    for block_id in order:
        block_data = blocks_data[block_id]
        prefs = block_data["bay_preferences"]
        best_score = float("inf")
        best_placement = None

        if time.time() < soft_deadline:
            if score_mode == "balance":
                bay_order = sorted(
                    range(n_bays),
                    key=lambda j: (bay_weights[j] * bay_loads[j], -prefs[j], j),
                )[:max_bays]
            else:
                bay_order = sorted(range(n_bays), key=lambda j: prefs[j], reverse=True)[:max_bays]
            for bay_id in bay_order:
                bay = bays[bay_id]
                active_in_bay = [
                    b for b, (_, exit_time) in zip(bay_placed[bay_id], bay_schedule[bay_id])
                    if exit_time > block_data["release_time"]
                ]
                entry_floor = max(
                    [block_data["release_time"]]
                    + [entry_time for entry_time, _ in bay_schedule[bay_id]]
                )

                for orient_idx in _orientation_order(block_data, bay, max_orients):
                    if time.time() >= soft_deadline:
                        break

                    bbox = baseline_greedy._block_bbox(block_data, orient_idx)
                    if bbox[2] - bbox[0] > bay.width + 1e-6 or bbox[3] - bbox[1] > bay.height + 1e-6:
                        continue

                    candidates = baseline_greedy._candidate_positions(
                        bay.width,
                        bay.height,
                        active_in_bay,
                        bbox,
                    )[:max_positions]

                    for x, y in candidates:
                        new_block = Block(block_id=block_id, block_data=block_data, x=x, y=y, orient_idx=orient_idx)
                        if not bay.contains_block(new_block):
                            continue

                        entry, exit_time = baseline_greedy._find_earliest_slot(
                            new_block,
                            bay,
                            bay_placed[bay_id],
                            bay_schedule[bay_id],
                            entry_floor,
                            block_data["processing_time"],
                        )
                        if entry is None:
                            continue

                        blocks_existing_exits = False
                        for existing_block, (_, existing_exit) in zip(bay_placed[bay_id], bay_schedule[bay_id]):
                            if not (entry < existing_exit < exit_time):
                                continue
                            present = [
                                b for b, (old_entry, old_exit) in zip(bay_placed[bay_id], bay_schedule[bay_id])
                                if old_entry < existing_exit < old_exit
                            ]
                            present.append(new_block)
                            if check_exit(bay, present, existing_block, fast=True):
                                blocks_existing_exits = True
                                break
                        if blocks_existing_exits:
                            continue

                        tardiness = max(0.0, exit_time - block_data["due_date"])
                        if score_mode == "balance":
                            eff_w2 = max(w2 * 30.0, 250.0)
                            eff_w3 = w3
                        elif score_mode == "preference":
                            eff_w2 = w2
                            eff_w3 = max(w3 * 4.0, 650.0)
                        else:
                            eff_w2 = w2
                            eff_w3 = w3

                        score = baseline_greedy._placement_score(
                            tardiness,
                            block_data["workload"],
                            bay_loads,
                            bay_id,
                            max(prefs) - prefs[bay_id],
                            bay_weights,
                            w1,
                            eff_w2,
                            eff_w3,
                            top_y=y + bbox[3],
                        )
                        if score < best_score:
                            best_score = score
                            best_placement = (bay_id, x, y, orient_idx, entry, exit_time)

        if best_placement is None:
            best_placement = _safe_force_place(block_id, blocks_data, bays, bay_schedule, prefs)

        bay_id, x, y, orient_idx, entry, exit_time = best_placement
        bay_placed[bay_id].append(Block(block_id=block_id, block_data=block_data, x=x, y=y, orient_idx=orient_idx))
        bay_schedule[bay_id].append((entry, exit_time))
        bay_loads[bay_id] += block_data["workload"]
        assignments[block_id] = {
            "block_id": block_id,
            "bay_id": bay_id,
            "x": int(round(x)),
            "y": int(round(y)),
            "orient_idx": orient_idx,
            "entry_time": int(round(entry)),
            "exit_time": int(round(exit_time)),
        }

    return assignments


def _safe_force_place(
    block_id: int,
    blocks_data: list[dict],
    bays: list[Bay],
    bay_schedule: list[list[tuple[int, int]]],
    prefs: list[float],
) -> tuple[int, int, int, int, int, int]:
    """Empty-window placement that verifies exact bay containment."""
    block_data = blocks_data[block_id]
    r_time = block_data["release_time"]
    proc = block_data["processing_time"]

    for bay_id in sorted(range(len(bays)), key=lambda j: prefs[j], reverse=True):
        bay = bays[bay_id]
        for orient_idx in range(len(block_data["shape"])):
            x0, y0, x1, y1 = baseline_greedy._block_bbox(block_data, orient_idx)
            if x1 - x0 > bay.width + 1e-6 or y1 - y0 > bay.height + 1e-6:
                continue

            xs = sorted({
                max(0, math.ceil(-x0)),
                max(0, math.floor(bay.width - x1)),
            })
            ys = sorted({
                max(0, math.ceil(-y0)),
                max(0, math.floor(bay.height - y1)),
            })
            for x in xs:
                for y in ys:
                    block = Block(block_id=block_id, block_data=block_data, x=x, y=y, orient_idx=orient_idx)
                    if not bay.contains_block(block):
                        continue
                    entry = baseline_greedy._empty_bay_entry(bay_schedule[bay_id], r_time, proc)
                    return (bay_id, int(x), int(y), orient_idx, int(entry), int(entry + proc))

    return baseline_greedy._force_place(block_id, blocks_data, bays, bay_schedule, prefs)


def _run_trial(
    prob_info: dict,
    order: list[int],
    repair_mode: str,
    trial_timelimit: float,
    score_mode: str = "objective",
) -> tuple[dict, dict]:
    t_start = time.time()

    bays_data = prob_info["bays"]
    blocks_data = prob_info["blocks"]
    bays = [Bay.from_dict(data, idx) for idx, data in enumerate(bays_data)]

    w1 = prob_info.get("weights", {}).get("w1", 1.0)
    w2 = prob_info.get("weights", {}).get("w2", 1.0)
    w3 = prob_info.get("weights", {}).get("w3", 1.0)

    assignments = _pace_place_blocks(
        order,
        blocks_data,
        bays,
        w1,
        w2,
        w3,
        trial_timelimit,
        t_start=t_start,
        score_mode=score_mode,
    )

    solution = _build_ordered_solution(prob_info, assignments)
    result = check_feasibility(prob_info, solution)
    if not result["feasible"] and time.time() - t_start < max(1.0, trial_timelimit * 0.45):
        assignments = baseline_greedy._repair(
            prob_info,
            solution,
            assignments,
            bays,
            blocks_data,
            w1,
            w2,
            w3,
            t_start,
            trial_timelimit,
            max_passes=6,
            repair_mode=repair_mode,
        )
        solution = _build_ordered_solution(prob_info, assignments)

    return solution, check_feasibility(prob_info, solution)


def _build_ordered_solution(prob_info: dict, assignments: dict[int, dict]) -> dict:
    bays = [Bay.from_dict(data, idx) for idx, data in enumerate(prob_info["bays"])]
    blocks_data = prob_info["blocks"]
    placed_blocks = {
        block_id: Block(
            block_id=block_id,
            block_data=blocks_data[block_id],
            x=int(assignment["x"]),
            y=int(assignment["y"]),
            orient_idx=assignment["orient_idx"],
        )
        for block_id, assignment in assignments.items()
    }

    by_time: dict[int, dict[str, list[int]]] = {}
    for block_id, assignment in assignments.items():
        by_time.setdefault(int(assignment["exit_time"]), {"EXIT": [], "ENTRY": []})["EXIT"].append(block_id)
        by_time.setdefault(int(assignment["entry_time"]), {"EXIT": [], "ENTRY": []})["ENTRY"].append(block_id)

    bay_present: list[set[int]] = [set() for _ in bays]
    operations: dict[str, list[dict]] = {}

    for t in sorted(by_time):
        day_ops: list[dict] = []

        pending_exits = sorted(by_time[t]["EXIT"])
        while pending_exits:
            chosen = None
            for block_id in pending_exits:
                bay_id = assignments[block_id]["bay_id"]
                if block_id not in bay_present[bay_id]:
                    continue
                present = [placed_blocks[i] for i in bay_present[bay_id]]
                if not check_exit(bays[bay_id], present, placed_blocks[block_id], fast=True):
                    chosen = block_id
                    break
            if chosen is None:
                chosen = pending_exits[0]
            pending_exits.remove(chosen)
            bay_id = assignments[chosen]["bay_id"]
            day_ops.append({"type": "EXIT", "block_id": chosen, "bay_id": bay_id})
            bay_present[bay_id].discard(chosen)

        pending_entries = sorted(by_time[t]["ENTRY"])
        while pending_entries:
            choices: list[tuple[int, int]] = []
            for block_id in pending_entries:
                bay_id = assignments[block_id]["bay_id"]
                present = [placed_blocks[i] for i in bay_present[bay_id]]
                if check_entry(bays[bay_id], present, placed_blocks[block_id], fast=True):
                    continue

                obstruction_count = 0
                present_after = present + [placed_blocks[block_id]]
                for other_id in pending_entries:
                    if other_id == block_id or assignments[other_id]["bay_id"] != bay_id:
                        continue
                    if check_entry(bays[bay_id], present_after, placed_blocks[other_id], fast=True):
                        obstruction_count += 1
                choices.append((obstruction_count, block_id))

            if choices:
                chosen = min(choices)[1]
            else:
                chosen = pending_entries[0]
            pending_entries.remove(chosen)
            assignment = assignments[chosen]
            bay_id = assignment["bay_id"]
            day_ops.append(
                {
                    "type": "ENTRY",
                    "block_id": chosen,
                    "bay_id": bay_id,
                    "x": assignment["x"],
                    "y": assignment["y"],
                    "orient_idx": assignment["orient_idx"],
                }
            )
            bay_present[bay_id].add(chosen)

        if day_ops:
            operations[str(t)] = day_ops

    return {"operations": operations}


def _assignments_from_solution(solution: dict) -> dict[int, dict]:
    assignments: dict[int, dict] = {}
    for t_str, operations in solution.get("operations", {}).items():
        t = int(float(t_str))
        for op in operations:
            block_id = op["block_id"]
            if op["type"] == "ENTRY":
                assignments[block_id] = {
                    "block_id": block_id,
                    "bay_id": op["bay_id"],
                    "x": int(op["x"]),
                    "y": int(op["y"]),
                    "orient_idx": op["orient_idx"],
                    "entry_time": t,
                    "exit_time": None,
                }
            elif op["type"] == "EXIT" and block_id in assignments:
                assignments[block_id]["exit_time"] = t
    return {bid: data for bid, data in assignments.items() if data["exit_time"] is not None}


def _component_move_score(prob_info: dict, assignments: dict[int, dict]) -> list[int]:
    blocks_data = prob_info["blocks"]
    bays_data = prob_info["bays"]
    n_bays = len(bays_data)
    areas = [bay["width"] * bay["height"] for bay in bays_data]
    avg_area = sum(areas) / n_bays
    weights = [avg_area / area for area in areas]
    loads = [0.0] * n_bays
    for assignment in assignments.values():
        block_id = assignment["block_id"]
        loads[assignment["bay_id"]] += blocks_data[block_id]["workload"]
    weighted_loads = [weights[j] * loads[j] for j in range(n_bays)]
    avg_weighted = sum(weighted_loads) / n_bays

    rows: list[tuple[float, int]] = []
    for block_id, assignment in assignments.items():
        block_data = blocks_data[block_id]
        bay_id = assignment["bay_id"]
        prefs = block_data["bay_preferences"]
        pref_gain = max(prefs) - prefs[bay_id]
        balance_pressure = max(0.0, weighted_loads[bay_id] - avg_weighted)
        score = pref_gain * 2.0 + balance_pressure * block_data["workload"] / 100.0
        rows.append((score, block_id))
    return [block_id for _, block_id in sorted(rows, reverse=True)]


def _candidate_positions_for_move(
    bay: Bay,
    target_block_id: int,
    block_data: dict,
    orient_idx: int,
    target_entry: int,
    target_exit: int,
    assignments: dict[int, dict],
    blocks_data: list[dict],
) -> list[tuple[int, int]]:
    bbox = baseline_greedy._block_bbox(block_data, orient_idx)
    overlapping_blocks: list[Block] = []
    for other_id, assignment in assignments.items():
        if other_id == target_block_id or assignment["bay_id"] != bay.id:
            continue
        if not baseline_greedy._time_overlaps(
            target_entry,
            target_exit,
            assignment["entry_time"],
            assignment["exit_time"],
        ):
            continue
        overlapping_blocks.append(
            Block(
                block_id=other_id,
                block_data=blocks_data[other_id],
                x=int(assignment["x"]),
                y=int(assignment["y"]),
                orient_idx=assignment["orient_idx"],
            )
        )

    candidates = baseline_greedy._candidate_positions(
        bay.width,
        bay.height,
        overlapping_blocks,
        bbox,
    )
    x0, y0, x1, y1 = bbox
    candidates.extend(
        [
            (max(0, math.ceil(-x0)), max(0, math.ceil(-y0))),
            (max(0, math.floor(bay.width - x1)), max(0, math.ceil(-y0))),
            (max(0, math.ceil(-x0)), max(0, math.floor(bay.height - y1))),
        ]
    )
    deduped: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for x, y in candidates:
        item = (int(x), int(y))
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped[:10]


def _improve_components(
    prob_info: dict,
    solution: dict,
    result: dict,
    deadline: float,
) -> tuple[dict, dict]:
    if not result["feasible"] or time.time() >= deadline:
        return solution, result

    blocks_data = prob_info["blocks"]
    bays = [Bay.from_dict(data, idx) for idx, data in enumerate(prob_info["bays"])]
    assignments = _assignments_from_solution(solution)
    if len(assignments) != len(blocks_data):
        return solution, result

    current_solution = solution
    current_result = result

    order = _component_move_score(prob_info, assignments)[: max(20, len(blocks_data) // 3)]
    for block_id in order:
        if time.time() >= deadline:
            break
        assignment = assignments[block_id]
        block_data = blocks_data[block_id]
        prefs = block_data["bay_preferences"]
        current_bay = assignment["bay_id"]

        bay_order = sorted(
            [j for j in range(len(bays)) if j != current_bay],
            key=lambda j: (prefs[j] <= prefs[current_bay], -prefs[j], j),
        )[:3]

        accepted = False
        for bay_id in bay_order:
            if time.time() >= deadline or accepted:
                break
            bay = bays[bay_id]
            for orient_idx in _orientation_order(block_data, bay, 4):
                if time.time() >= deadline or accepted:
                    break
                for x, y in _candidate_positions_for_move(
                    bay,
                    block_id,
                    block_data,
                    orient_idx,
                    assignment["entry_time"],
                    assignment["exit_time"],
                    assignments,
                    blocks_data,
                ):
                    if time.time() >= deadline:
                        break
                    candidate_block = Block(block_id=block_id, block_data=block_data, x=x, y=y, orient_idx=orient_idx)
                    if not bay.contains_block(candidate_block):
                        continue

                    old_assignment = assignments[block_id]
                    assignments[block_id] = dict(
                        old_assignment,
                        bay_id=bay_id,
                        x=int(x),
                        y=int(y),
                        orient_idx=orient_idx,
                    )
                    candidate_solution = _build_ordered_solution(prob_info, assignments)
                    candidate_result = check_feasibility(prob_info, candidate_solution)
                    if candidate_result["feasible"] and _better_result(candidate_result, current_result):
                        current_solution = candidate_solution
                        current_result = candidate_result
                        accepted = True
                        break
                    assignments[block_id] = old_assignment

                if accepted:
                    break

    return current_solution, current_result


def _empty_bay_incumbent(prob_info: dict) -> tuple[dict, dict]:
    """Build a conservative feasible solution using empty bay windows only."""
    bays = [Bay.from_dict(data, idx) for idx, data in enumerate(prob_info["bays"])]
    blocks_data = prob_info["blocks"]
    bay_schedule: list[list[tuple[int, int]]] = [[] for _ in bays]
    assignments: dict[int, dict] = {}

    order = sorted(
        range(len(blocks_data)),
        key=lambda i: (blocks_data[i]["due_date"], blocks_data[i]["release_time"], i),
    )
    for block_id in order:
        block_data = blocks_data[block_id]
        bay_id, x, y, orient_idx, entry, exit_time = _safe_force_place(
            block_id,
            blocks_data,
            bays,
            bay_schedule,
            block_data["bay_preferences"],
        )
        bay_schedule[bay_id].append((entry, exit_time))
        assignments[block_id] = {
            "block_id": block_id,
            "bay_id": bay_id,
            "x": int(round(x)),
            "y": int(round(y)),
            "orient_idx": orient_idx,
            "entry_time": int(round(entry)),
            "exit_time": int(round(exit_time)),
        }

    solution = _build_ordered_solution(prob_info, assignments)
    return solution, check_feasibility(prob_info, solution)


def _better_result(candidate: dict, incumbent: dict | None) -> bool:
    if incumbent is None:
        return True
    if candidate["feasible"] and not incumbent["feasible"]:
        return True
    if not candidate["feasible"]:
        return False
    return candidate["objective"] < incumbent["objective"]


def pace_algorithm(prob_info: dict, timelimit: float = 60) -> dict:
    overall_start = time.time()
    timelimit = max(float(timelimit or 1.0), 1.0)
    blocks_data = prob_info["blocks"]

    trials = [trial for trial in _trial_orders(blocks_data) if trial[3] == "objective"]
    if timelimit < 12:
        trials = trials[:4]
    elif timelimit < 60:
        trials = trials[:4]

    best_solution: dict | None = None
    best_result: dict | None = None

    print(f"[PACE] Instance : {prob_info.get('name', '?')}")
    print(f"[PACE] Trials   : {len(trials)}  |  Timelimit : {timelimit:.1f}s")

    best_solution, best_result = _empty_bay_incumbent(prob_info)
    if best_result["feasible"]:
        print(f"[PACE] Incumbent: empty-bay feasible obj={best_result['objective']:.0f}")
    else:
        print(f"[PACE] Incumbent: empty-bay infeasible stage={best_result['stage']}")

    for trial_idx, (label, key, repair_mode, score_mode) in enumerate(trials, start=1):
        elapsed = time.time() - overall_start
        remaining = timelimit - elapsed
        if remaining < max(2.0, timelimit * 0.08):
            break

        order = sorted(range(len(blocks_data)), key=key)
        if trial_idx == 1:
            first_fraction = 0.82 if len(blocks_data) >= 250 and timelimit >= 12 else 0.70
            trial_budget = max(2.0, remaining * first_fraction)
        else:
            remaining_trials = max(1, len(trials) - trial_idx + 1)
            trial_budget = max(2.0, min(remaining * 0.75, remaining / remaining_trials * 1.35))

        print(
            f"[PACE] Trial {trial_idx}/{len(trials)}: {label} "
            f"mode={score_mode} repair={repair_mode} budget={trial_budget:.1f}s"
        )
        try:
            solution, result = _run_trial(prob_info, order, repair_mode, trial_budget, score_mode)
        except Exception as exc:  # Keep portfolio robust under hidden instances.
            print(f"[PACE] Trial {label} failed: {exc}")
            continue

        if result["feasible"]:
            print(
                f"[PACE]   feasible obj={result['objective']:.0f} "
                f"(z1={result['obj1']:.1f}, z2={result['obj2']:.1f}, z3={result['obj3']:.1f})"
            )
        else:
            print(f"[PACE]   infeasible stage={result['stage']} violations={len(result['violations'])}")

        if result["feasible"] and _better_result(result, best_result):
            best_solution = solution
            best_result = result

    if best_solution is None or best_result is None:
        print("[PACE] No trial completed; using baseline fallback.")
        return baseline_greedy.greedyalgorithm(prob_info, max(1.0, timelimit - (time.time() - overall_start)))

    if not best_result["feasible"] and time.time() - overall_start < timelimit * 0.92:
        print("[PACE] Best portfolio result is infeasible; trying baseline fallback.")
        remaining = max(1.0, timelimit - (time.time() - overall_start))
        fallback = baseline_greedy.greedyalgorithm(prob_info, remaining)
        fallback_result = check_feasibility(prob_info, fallback)
        if _better_result(fallback_result, best_result):
            best_solution = fallback
            best_result = fallback_result

    status = "feasible" if best_result["feasible"] else f"infeasible stage={best_result['stage']}"
    obj = f" obj={best_result['objective']:.0f}" if best_result["feasible"] else ""
    print(f"[PACE] Selected {status}{obj}")
    return best_solution
