import json
import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution

from Class_Structures import *
from Individual import *
from Global_Details import *
from Global import *

from . import repair_replanner


def infer_owner_i_from_primary_call(call):
    import re

    m = re.search(
        r"check_and_call\(\s*['\"]([^'\"]+)['\"]\s*,\s*positions\s*,\s*room\s*,\s*([0-9]+)(?:\s*,\s*([0-9]+))?",
        call,
    )

    if m:
        owner_i = int(m.group(2))
        second_obj = m.group(3)
        related_objects = []

        if second_obj is not None:
            related_objects.append(int(second_obj))

        return owner_i, related_objects

    m = re.search(r"\w+_individual\(\s*positions\s*,\s*room\s*,\s*([0-9]+)", call)

    if m:
        owner_i = int(m.group(1))
        return owner_i, []

    return None, []


def validate_object_level_constraints(
    positions,
    room,
    eps=1e-8,
    primary_function=None,
    eval_globals=None,
    eval_locals=None,
    include_primary_in_total=True,
):
    import re
    import numpy as np

    if eval_globals is None:
        eval_globals = globals()

    if eval_locals is None:
        eval_locals = {}

    report = {}

    for i, obj in enumerate(room.moving_objects):
        report[i] = {
            "object": i,
            "name": getattr(obj, "name", f"object_{i}"),
            "constraints": {
                "in_bounds": 0.0,
                "wall_attraction": 0.0,
                "overlap_objects": 0.0,
                "overlap_windows": 0.0,
                "overlap_doors": 0.0,
            },
            "related_objects": set(),
            "related_windows": set(),
            "related_doors": set(),
            "primary_constraints": [],
            "primary_total": 0.0,
            "total": 0.0,
            "violations": [],
        }

    global_primary_constraints = []

    for i in range(len(room.moving_objects)):
        report[i]["constraints"]["in_bounds"] = float(
            in_bounds_individual(positions, room, i, return_details=False)
        )

        report[i]["constraints"]["wall_attraction"] = float(
            wall_attraction_individual(positions, room, i, return_details=False)
        )

    _, obj_obj_details = no_overlap_objects(positions, room, return_details=True)

    for item in obj_obj_details:
        i = item["obj_a"]
        j = item["obj_b"]
        p = float(item["penalty"])

        report[i]["constraints"]["overlap_objects"] += p
        report[j]["constraints"]["overlap_objects"] += p

        report[i]["related_objects"].add(j)
        report[j]["related_objects"].add(i)

    _, obj_win_details = no_overlap_windows(positions, room, return_details=True)

    for item in obj_win_details:
        i = item["object"]
        w = item["window"]
        p = float(item["penalty"])

        report[i]["constraints"]["overlap_windows"] += p
        report[i]["related_windows"].add(w)

    _, obj_door_details = no_overlap_doors(positions, room, return_details=True)

    for item in obj_door_details:
        i = item["object"]
        d = item["door"]
        p = float(item["penalty"])

        report[i]["constraints"]["overlap_doors"] += p
        report[i]["related_doors"].add(d)

    if primary_function is not None:
        primary_calls = []

        for line in primary_function.splitlines():
            line = line.strip()

            if not line:
                continue

            if line.startswith("#"):
                continue

            m = re.match(r"^output\s*\+=\s*(.+)$", line)

            if m:
                call = m.group(1).strip()
                call = call.split("#")[0].strip()

                if call:
                    primary_calls.append(call)

        for call in primary_calls:
            local_env = {
                "positions": positions,
                "room": room,
            }
            local_env.update(eval_locals)

            try:
                value = eval(call, eval_globals, local_env)
                value = float(value) if np.isfinite(value) else np.nan
            except Exception as e:
                value = np.nan
                print("[EVAL ERROR]", call)
                print("            ", repr(e))

            owner_i, related_objects = infer_owner_i_from_primary_call(call)

            item = {
                "call": call,
                "value": value,
                "owner_i": owner_i,
                "related_objects": related_objects,
            }

            if owner_i is None:
                global_primary_constraints.append(item)
            else:
                if owner_i in report:
                    report[owner_i]["primary_constraints"].append(item)

                    if np.isfinite(value):
                        report[owner_i]["primary_total"] += value

                    for j in related_objects:
                        if j != owner_i:
                            report[owner_i]["related_objects"].add(j)

    for i in report:
        c = report[i]["constraints"]

        base_total = sum(c.values())
        primary_total = report[i]["primary_total"]

        if include_primary_in_total:
            report[i]["total"] = base_total + primary_total
        else:
            report[i]["total"] = base_total

        base_violations = [k for k, v in c.items() if v > eps]

        primary_violations = []

        for item in report[i]["primary_constraints"]:
            v = item["value"]

            if np.isfinite(v) and v > eps:
                primary_violations.append(item["call"])

        report[i]["violations"] = base_violations + primary_violations

        report[i]["related_objects"] = sorted(report[i]["related_objects"])
        report[i]["related_windows"] = sorted(report[i]["related_windows"])
        report[i]["related_doors"] = sorted(report[i]["related_doors"])

    return report, global_primary_constraints


def print_object_level_validation(report, global_primary_constraints=None, eps=1e-8):
    print("\n========== Object-Level Validation ==========")

    for i, info in report.items():
        print(f"\nObject {i}: {info.get('name', f'object_{i}')}")
        print(f"  Total: {info.get('total', 0.0):.12f}")

        print("  Basic constraints:")
        for k, v in info.get("constraints", {}).items():
            try:
                print(f"    {k}: {float(v):.12f}")
            except Exception:
                print(f"    {k}: {v}")

        print(f"  Primary total: {info.get('primary_total', 0.0):.12f}")

        primary_constraints = info.get("primary_constraints", [])

        if primary_constraints:
            print("  Primary constraints:")
            for item in primary_constraints:
                call = item.get("call", "")
                value = item.get("value", np.nan)
                related_objects = item.get("related_objects", [])

                if np.isfinite(value):
                    status = "VIOLATION" if value > eps else "OK"
                    print(f"    [{status}] value={value:.12f}")
                else:
                    print(f"    [NAN] value={value}")

                print(f"      call: {call}")

                if related_objects:
                    print(f"      related_objects: {related_objects}")
        else:
            print("  Primary constraints: None")

        if info.get("related_objects", []):
            print(f"  related_objects: {info['related_objects']}")

        if info.get("related_windows", []):
            print(f"  related_windows: {info['related_windows']}")

        if info.get("related_doors", []):
            print(f"  related_doors: {info['related_doors']}")

        print(f"  Violations: {info.get('violations', [])}")

    if global_primary_constraints is not None:
        print("\nGlobal primary constraints:")

        if len(global_primary_constraints) == 0:
            print("  None")
        else:
            for item in global_primary_constraints:
                call = item.get("call", "")
                value = item.get("value", np.nan)

                if np.isfinite(value):
                    status = "VIOLATION" if value > eps else "OK"
                    print(f"  [{status}] value={value:.12f}")
                else:
                    print(f"  [NAN] value={value}")

                print(f"      call: {call}")

    print("============================================\n")


def select_primary_problem_object(report, eps=1e-8, excluded_objects=None):
    best_obj = None
    best_score = -1.0
    excluded_objects = set(int(x) for x in (excluded_objects or []))

    for obj_idx, info in report.items():
        if int(obj_idx) in excluded_objects:
            continue
        semantic_score = float(info.get("primary_total", 0.0) or 0.0)

        c = info["constraints"]
        hard_score = (
            c.get("in_bounds", 0.0)
            + c.get("overlap_objects", 0.0)
            + c.get("overlap_windows", 0.0)
            + c.get("overlap_doors", 0.0)
        )

        # Geometry is safety-critical and must dominate semantic soft costs.
        # Once this object is repaired its score drops, so the next call selects
        # the worst remaining object rather than repeatedly targeting it.
        score = 10000.0 * hard_score + semantic_score

        if score <= eps:
            continue

        if score > best_score:
            best_score = score
            best_obj = obj_idx

    return best_obj, best_score


def build_repair_constraint_calls(
    report, primary_obj, eps=1e-8, use_wall_attraction=False
):
    if primary_obj is None:
        return []

    info = report[primary_obj]
    repair_constraint_calls = []

    for item in info.get("primary_constraints", []):
        call = item.get("call")
        value = item.get("value", 0.0)

        if call is None:
            continue

        if np.isfinite(value) and value > eps:
            repair_constraint_calls.append(call)

    c = info.get("constraints", {})

    if c.get("in_bounds", 0.0) > eps:
        repair_constraint_calls.append(
            f"in_bounds_individual(positions, room, {primary_obj}, return_details=False)"
        )

    if use_wall_attraction and c.get("wall_attraction", 0.0) > eps:
        repair_constraint_calls.append(
            f"wall_attraction_individual(positions, room, {primary_obj}, return_details=False)"
        )

    if c.get("overlap_objects", 0.0) > eps:
        repair_constraint_calls.append(
            "no_overlap_objects(positions, room, return_details=False)"
        )

    if c.get("overlap_windows", 0.0) > eps:
        repair_constraint_calls.append(
            "no_overlap_windows(positions, room, return_details=False)"
        )

    if c.get("overlap_doors", 0.0) > eps:
        repair_constraint_calls.append(
            "no_overlap_doors(positions, room, return_details=False)"
        )

    seen = set()
    out = []

    for call in repair_constraint_calls:
        if call not in seen:
            out.append(call)
            seen.add(call)

    return out


def get_object_primary_calls_from_report(report, obj_id):
    if obj_id is None:
        return []

    if obj_id not in report:
        return []

    calls = []

    for item in report[obj_id].get("primary_constraints", []):
        call = item.get("call")

        if call:
            calls.append(call)

    seen = set()
    out = []

    for c in calls:
        if c not in seen:
            out.append(c)
            seen.add(c)

    return out


def detect_and_build_repair_calls(
    positions,
    room,
    primary_function,
    global_context=None,
    local_context=None,
    eps=1e-8,
    use_wall_attraction=False,
    verbose=True,
):
    if global_context is None:
        global_context = globals()

    if local_context is None:
        local_context = {}

    eval_globals = {**global_context, **local_context}

    report, global_primary_constraints = validate_object_level_constraints(
        positions,
        room,
        eps=eps,
        primary_function=primary_function,
        eval_globals=eval_globals,
        include_primary_in_total=True,
    )

    if verbose:
        print_object_level_validation(
            report, global_primary_constraints=global_primary_constraints, eps=eps
        )

    primary_obj, primary_score = select_primary_problem_object(report)

    repair_constraint_calls = build_repair_constraint_calls(
        report, primary_obj, eps=eps, use_wall_attraction=use_wall_attraction
    )

    if verbose:
        print("Primary problem object:", primary_obj)
        print("Primary problem score :", primary_score)

        if primary_obj is not None:
            print("Primary object info  :", report[primary_obj])

        print("\nRepair constraint calls:")
        for s in repair_constraint_calls:
            print("  ", s)

    return (
        report,
        global_primary_constraints,
        primary_obj,
        primary_score,
        repair_constraint_calls,
    )


def extract_primary_constraint_calls(primary_function):
    import re

    calls = []

    for line in primary_function.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        m = re.match(r"^output\s*\+=\s*(.+)$", line)

        if m:
            call = m.group(1).strip()
            call = call.split("#")[0].strip()

            if call:
                calls.append(call)

    return calls


def _safe_json_value_for_primary_repair(x):
    """Convert numpy / set / tuple objects into JSON-safe values."""
    if isinstance(x, dict):
        return {str(k): _safe_json_value_for_primary_repair(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_safe_json_value_for_primary_repair(v) for v in x]
    if isinstance(x, tuple):
        return [_safe_json_value_for_primary_repair(v) for v in x]
    if isinstance(x, set):
        return [
            _safe_json_value_for_primary_repair(v)
            for v in sorted(list(x), key=lambda z: str(z))
        ]
    if isinstance(x, np.ndarray):
        return _safe_json_value_for_primary_repair(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    try:
        return str(x)
    except Exception:
        return None


def save_json_safe(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            _safe_json_value_for_primary_repair(obj), f, ensure_ascii=False, indent=2
        )


def compact_constraint_values(values, max_items=20):
    """Keep the largest finite constraint values to reduce LLM input tokens."""
    if not isinstance(values, dict):
        return {}
    finite_items = []
    other_items = []
    for call, value in values.items():
        try:
            v = float(value)
            if np.isfinite(v):
                finite_items.append((call, v))
            else:
                other_items.append((call, None))
        except Exception:
            other_items.append((call, None))
    finite_items = sorted(finite_items, key=lambda x: abs(x[1]), reverse=True)[
        :max_items
    ]
    out = {call: value for call, value in finite_items}
    for call, value in other_items[: max(0, max_items - len(out))]:
        out[call] = value
    return out


def compact_evaluator_result(result):
    """Avoid saving giant prompt/context/raw_text repeatedly inside history."""
    if not isinstance(result, dict):
        return result
    keep_keys = [
        "triggered",
        "trigger_info",
        "plan",
        "change_record",
        "bad_calls",
        "keep_calls",
        "repair_calls",
    ]
    return {k: result.get(k) for k in keep_keys if k in result}


def compact_repair_history_for_llm(history, keep_last_n=2, max_value_items=20):
    """Keep recent repair rounds within the replanner request limit."""
    if not history:
        return []
    compact = []
    for item in list(history)[-keep_last_n:]:
        if not isinstance(item, dict):
            continue
        compact.append(
            {
                "round": item.get("round"),
                "object": item.get("object"),
                "score_before": item.get("score_before"),
                "cost_before": item.get("cost_before"),
                "oob_before": item.get("oob_before"),
                "oor_before": item.get("oor_before"),
                "cost_after": item.get("cost_after"),
                "oob_after": item.get("oob_after"),
                "oor_after": item.get("oor_after"),
                "accepted": item.get("accepted"),
                "bad_calls": item.get("bad_calls", []),
                "keep_calls": item.get("keep_calls", []),
                "bad_calls_original": item.get("bad_calls_original", []),
                "keep_calls_original": item.get("keep_calls_original", []),
                "evaluator_checked": item.get("evaluator_checked", False),
                "evaluator_triggered": item.get("evaluator_triggered", False),
                "before_bad_values": compact_constraint_values(
                    item.get("before_bad_values", {}), max_items=max_value_items
                ),
                "after_bad_values": compact_constraint_values(
                    item.get("after_bad_values", {}), max_items=max_value_items
                ),
                "before_keep_values": compact_constraint_values(
                    item.get("before_keep_values", {}), max_items=max_value_items
                ),
                "after_keep_values": compact_constraint_values(
                    item.get("after_keep_values", {}), max_items=max_value_items
                ),
                "before_all_values": compact_constraint_values(
                    item.get("before_all_values", {}), max_items=max_value_items
                ),
                "after_all_values": compact_constraint_values(
                    item.get("after_all_values", {}), max_items=max_value_items
                ),
                "evaluator_result": compact_evaluator_result(
                    item.get("evaluator_result")
                ),
            }
        )
    return compact


def run_iterative_repair_with_log(
    room,
    x_init,
    primary_function,
    global_context,
    local_context,
    wrapper_func,
    num_regions,
    eps=1e-6,
    max_rounds=20,
    stop_cost_threshold=1.0,
    w_bad=10.0,
    w_keep=1.0,
    de_maxiter=200,
    de_popsize=20,
    de_mutation=(0.5, 1.0),
    de_recombination=0.7,
    de_tol=1e-7,
    de_seed=None,
    de_polish=False,
    use_wall_attraction=False,
    log_root=None,
    enable_evaluator=True,
    min_history_before_llm=3,
    llm_history_rounds=2,
    llm_history_max_value_items=20,
    evaluator_module=None,
    evaluator_client=None,
    evaluator_model="gpt-4o",
    scene_description=None,
    evaluator_temperature=0.0,
    evaluator_max_tokens=800,
    evaluator_max_retries=3,
    evaluator_base_wait=1.0,
    evaluator_url=None,
    evaluator_headers=None,
    joint_polish=True,
    joint_polish_maxiter=18,
    joint_polish_popsize=4,
):
    """Repair one movable object at a time while preserving the full layout."""

    VAR_DIM = 3
    if log_root is None:
        log_root = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "Result_txt", "repair_logs"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(log_root, f"repair_run_{ts}")
    img_dir = os.path.join(run_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    log_file = os.path.join(run_dir, f"{ts}_repair_log.txt")
    history_json_file = os.path.join(run_dir, f"{ts}_repair_history.json")

    eval_globals = {**global_context, **local_context}

    def log(msg):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = f"[{now}] {msg}"
        print(text)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def compact_index_from_obj_id(obj_id):
        """Return the compact-vector index for a moving object."""
        return obj_id - len(room.fm_indices)

    def get_obj_var(layout_vec, compact_j):
        """Return one object's position variables from a compact layout."""
        s = VAR_DIM * compact_j
        return np.array(layout_vec[s : s + VAR_DIM], dtype=float).copy()

    def set_obj_var(layout_vec, compact_j, obj_var):
        """Return a compact layout with one object's variables replaced."""
        out = np.array(layout_vec, dtype=float).copy()
        obj_var = np.array(obj_var, dtype=float).copy()

        obj_var[2] = obj_var[2] % (2 * np.pi)

        s = VAR_DIM * compact_j
        out[s : s + VAR_DIM] = obj_var

        return out

    def update_room_from_x(layout_vec):
        """Write a compact layout vector to the room objects."""
        layout_vec = np.array(layout_vec, dtype=float)

        expected = VAR_DIM * (len(room.moving_objects) - len(room.fm_indices))
        if len(layout_vec) != expected:
            raise ValueError(
                f"layout_vec length mismatch: got {len(layout_vec)}, expected {expected}. "
                f"len(room.moving_objects)={len(room.moving_objects)}, "
                f"len(room.fm_indices)={len(room.fm_indices)}, VAR_DIM={VAR_DIM}."
            )

        for i in range(len(room.fm_indices), len(room.moving_objects)):
            j = i - len(room.fm_indices)
            s = VAR_DIM * j

            room.moving_objects[i].position = (
                float(layout_vec[s]),
                float(layout_vec[s + 1]),
                float(layout_vec[s + 2] % (2 * np.pi)),
            )

        for i in range(num_regions):
            room.regions[i].x = room.moving_objects[i].position[0]
            room.regions[i].y = room.moving_objects[i].position[1]

    def save_room_snapshot(layout_vec, name):
        """Save an image of a compact layout vector."""
        update_room_from_x(layout_vec)

        save_path = os.path.join(img_dir, name)

        plt.figure()
        room.draw()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()

        log(f"Saved room snapshot: {save_path}")
        return save_path

    def log_report(
        report, global_primary_constraints=None, title="Object-Level Validation"
    ):
        log("\n" + "=" * 80)
        log(title)
        log("=" * 80)

        for i, info in report.items():
            log(f"\nObject {i}: {info.get('name', f'object_{i}')}")
            log(f"  Total: {info.get('total', 0.0):.12f}")

            log("  Basic constraints:")
            for k, v in info.get("constraints", {}).items():
                log(f"    {k}: {float(v):.12f}")

            log(f"  Primary total: {info.get('primary_total', 0.0):.12f}")

            primary_constraints = info.get("primary_constraints", [])

            if primary_constraints:
                log("  Primary constraints:")
                for item in primary_constraints:
                    call = item.get("call", "")
                    value = item.get("value", np.nan)
                    related_objects = item.get("related_objects", [])

                    if np.isfinite(value):
                        status = "VIOLATION" if value > eps else "OK"
                        log(f"    [{status}] value={value:.12f}")
                    else:
                        log(f"    [NAN] value={value}")

                    log(f"      call: {call}")

                    if related_objects:
                        log(f"      related_objects: {related_objects}")
            else:
                log("  Primary constraints: None")

            if info.get("related_objects", []):
                log(f"  related_objects: {info['related_objects']}")

            if info.get("related_windows", []):
                log(f"  related_windows: {info['related_windows']}")

            if info.get("related_doors", []):
                log(f"  related_doors: {info['related_doors']}")

            log(f"  Violations: {info.get('violations', [])}")

        if global_primary_constraints is not None:
            log("\nGlobal primary constraints:")

            if len(global_primary_constraints) == 0:
                log("  None")
            else:
                for item in global_primary_constraints:
                    call = item.get("call", "")
                    value = item.get("value", np.nan)

                    if np.isfinite(value):
                        status = "VIOLATION" if value > eps else "OK"
                        log(f"  [{status}] value={value:.12f}")
                    else:
                        log(f"  [NAN] value={value}")

                    log(f"      call: {call}")

    def eval_call_list(calls, layout_vec, room):
        """Evaluate constraint calls against a complete compact layout."""
        values = {}

        update_room_from_x(layout_vec)

        eval_env = {
            "positions": layout_vec,
            "room": room,
        }

        for c in calls:
            try:
                v = eval(c, eval_globals, eval_env)
                values[c] = float(v) if np.isfinite(v) else np.nan
            except Exception as e:
                values[c] = np.nan
                log(f"[EVAL ERROR] {c}")
                log(f"             {repr(e)}")

        return values

    def log_call_values(before_values, after_values, title):
        log("\n" + "=" * 80)
        log(title)
        log("=" * 80)

        all_calls = list(
            dict.fromkeys(list(before_values.keys()) + list(after_values.keys()))
        )

        worse = []
        better = []
        same = []
        nan_items = []

        for idx, call in enumerate(all_calls):
            before = before_values.get(call, np.nan)
            after = after_values.get(call, np.nan)

            if np.isfinite(before) and np.isfinite(after):
                delta = after - before

                if delta > eps:
                    status = "WORSE"
                    worse.append((idx, call, before, after, delta))
                elif delta < -eps:
                    status = "BETTER"
                    better.append((idx, call, before, after, delta))
                else:
                    status = "SAME"
                    same.append((idx, call, before, after, delta))
            else:
                delta = np.nan
                status = "NAN"
                nan_items.append((idx, call, before, after, delta))

            log(f"\n[{idx:03d}] {status}")
            log(f"call   = {call}")

            if np.isfinite(before):
                log(f"before = {before:.12f}")
            else:
                log(f"before = {before}")

            if np.isfinite(after):
                log(f"after  = {after:.12f}")
            else:
                log(f"after  = {after}")

            if np.isfinite(delta):
                log(f"delta  = {delta:+.12f}")
            else:
                log(f"delta  = {delta}")

        log("\n" + "-" * 80)
        log("[SUMMARY]")
        log(f"Better : {len(better)}")
        log(f"Worse  : {len(worse)}")
        log(f"Same   : {len(same)}")
        log(f"NaN    : {len(nan_items)}")

        if worse:
            log("\n[WORSE CONSTRAINTS]")
            for idx, call, before, after, delta in sorted(
                worse,
                key=lambda item: item[-1],
                reverse=True,
            ):
                log(
                    f"[{idx:03d}] +{delta:.12f} | {before:.12f} -> {after:.12f} | {call}"
                )

        if better:
            log("\n[BETTER CONSTRAINTS]")
            for idx, call, before, after, delta in sorted(
                better,
                key=lambda item: item[-1],
            ):
                log(
                    f"[{idx:03d}] {delta:.12f} | {before:.12f} -> {after:.12f} | {call}"
                )

    def maybe_update_local_calls_by_evaluator(
        obj_id,
        bad_calls,
        keep_calls,
        report,
        global_primary_constraints,
        x_vec,
        repair_history,
    ):
        if not enable_evaluator:
            return bad_calls, keep_calls, None

        if evaluator_module is not None:
            mod = evaluator_module
        else:
            mod = repair_replanner

        if mod is None:
            log("\n[Replanner] repair_replanner is not available. Use original calls.")
            return bad_calls, keep_calls, None

        client_for_eval = evaluator_client
        if client_for_eval is None:
            client_for_eval = global_context.get("client", None)
        if client_for_eval is None:
            client_for_eval = local_context.get("client", None)
        if client_for_eval is None:
            client_for_eval = global_context.get("openai_client", None)
        if client_for_eval is None:
            client_for_eval = local_context.get("openai_client", None)

        if not hasattr(mod, "maybe_replan_local_calls_with_llm"):
            log(
                "\n[Replanner] maybe_replan_local_calls_with_llm is unavailable. "
                "Use original bad_calls / keep_calls."
            )
            return bad_calls, keep_calls, None

        log(
            "\n[Evaluator] full history passed for trigger check: "
            f"{len(repair_history)} rounds; "
            f"LLM prompt lookback={int(llm_history_rounds)} rounds."
        )

        result = None
        last_error = None

        for attempt in range(1, int(evaluator_max_retries) + 1):
            try:
                update_room_from_x(x_vec)

                result = mod.maybe_replan_local_calls_with_llm(
                    client=client_for_eval,
                    model=evaluator_model,
                    room=room,
                    primary_function=primary_function,
                    report=report,
                    global_primary_constraints=global_primary_constraints,
                    obj_id=obj_id,
                    repair_history=repair_history,
                    bad_calls=bad_calls,
                    keep_calls=keep_calls,
                    positions=x_vec,
                    scene_description=scene_description,
                    eps=eps,
                    temperature=evaluator_temperature,
                    max_tokens=evaluator_max_tokens,
                    verbose=False,
                    history_lookback_rounds=llm_history_rounds,
                    url=evaluator_url,
                    headers=evaluator_headers,
                    max_retries=evaluator_max_retries,
                    base_wait=evaluator_base_wait,
                )

                last_error = None
                break

            except Exception as e:
                last_error = e

                log(
                    "\n[Evaluator ERROR] "
                    f"attempt {attempt}/{int(evaluator_max_retries)} failed."
                )
                log(repr(e))

                if attempt < int(evaluator_max_retries):
                    wait_s = float(evaluator_base_wait) * (2 ** (attempt - 1))
                    log(f"[Evaluator] wait {wait_s:.2f}s before retry.")
                    time.sleep(wait_s)

        if last_error is not None:
            log(
                "\n[Evaluator ERROR] all retry attempts failed. Use original bad_calls / keep_calls."
            )
            return bad_calls, keep_calls, None

        if not isinstance(result, dict):
            log("\n[Evaluator] invalid result. Use original bad_calls / keep_calls.")
            return bad_calls, keep_calls, result

        log("\n[Evaluator trigger check]")
        log(str(result.get("trigger_info")))
        log(f"triggered = {bool(result.get('triggered', False))}")

        if not result.get("triggered", False):
            return bad_calls, keep_calls, result

        new_bad_calls = result.get("bad_calls", bad_calls)
        new_keep_calls = result.get("keep_calls", keep_calls)

        if new_bad_calls is None:
            new_bad_calls = bad_calls
        if new_keep_calls is None:
            new_keep_calls = keep_calls

        new_bad_calls = list(dict.fromkeys(new_bad_calls))
        new_keep_calls = list(dict.fromkeys(new_keep_calls))

        log("\n[Evaluator replanning applied]")

        log("Modified bad_calls:")
        for c in new_bad_calls:
            log("  " + str(c))

        log("Modified keep_calls:")
        for c in new_keep_calls:
            log("  " + str(c))

        change_record = result.get("change_record", None)
        plan = result.get("plan", None)

        if change_record is not None:
            log("\n[Evaluator change_record]")
            log(str(change_record))

        if plan is not None:
            log("\n[Evaluator plan]")
            log(str(plan))

        return new_bad_calls, new_keep_calls, result

    x_cur = np.array(x_init, dtype=float).copy()
    history = []
    replan_replacements = {}
    replan_removed = set()

    def apply_replanning(calls):
        """Apply persistent replanning changes to a constraint call list."""
        result = []
        for call in calls:
            if call in replan_removed:
                continue
            new_call = call
            seen = set()
            while new_call in replan_replacements and new_call not in seen:
                seen.add(new_call)
                new_call = replan_replacements[new_call]
            if new_call in replan_removed:
                continue
            if new_call not in result:
                result.append(new_call)
        return result

    def remember_replanning(result):
        """Store accepted replanning changes for later repair rounds."""
        if not isinstance(result, dict) or not result.get("triggered", False):
            return
        record = result.get("change_record") or {}
        for key in ("relaxed", "side_changed"):
            for item in record.get(key, []):
                old_call = item.get("old_call")
                new_call = item.get("new_call")
                if old_call and new_call:
                    replan_replacements[old_call] = new_call
        for item in record.get("removed_conflicting", []):
            call = item.get("call")
            if call:
                replan_removed.add(call)

    reject_streak_by_object = {}
    save_json_safe(history, history_json_file)

    # Initial coupled refinement. Coordinate-wise repair is efficient but cannot
    # solve constraints that require two or more objects to move together.
    # A short full-layout DE starts from the best accepted layout and is kept
    # only under strict lexicographic geometry/Cost acceptance.
    if joint_polish and len(x_cur) > 0:
        update_room_from_x(x_cur)
        polish_old_cost = float(wrapper_func(x_cur, room))
        polish_old_oob = float(in_bounds(x_cur, room))
        polish_old_oor = float(no_overlap(x_cur, room))
        polish_old_hard = polish_old_oob + polish_old_oor
        joint_bounds = []
        for _ in range(len(x_cur) // VAR_DIM):
            joint_bounds.extend(
                [
                    (-1.0, float(room.width) + 1.0),
                    (-1.0, float(room.length) + 1.0),
                    (0.0, 2.0 * np.pi),
                ]
            )

        def joint_objective(layout_vec):
            try:
                update_room_from_x(layout_vec)
                hard = float(in_bounds(layout_vec, room)) + float(
                    no_overlap(layout_vec, room)
                )
                cost = float(wrapper_func(layout_vec, room))
                return 10000.0 * hard + cost
            except Exception:
                return 1e12
            finally:
                update_room_from_x(x_cur)

        log("\n[JOINT POLISH] coupled full-layout DE start before coordinate repair")
        try:
            joint_res = differential_evolution(
                joint_objective,
                bounds=joint_bounds,
                maxiter=int(joint_polish_maxiter),
                popsize=int(joint_polish_popsize),
                mutation=(0.5, 1.0),
                recombination=0.7,
                tol=1e-4,
                seed=None if de_seed is None else int(de_seed) + 7919,
                polish=False,
                workers=1,
                updating="immediate",
                x0=x_cur,
                disp=False,
            )
            joint_x = np.asarray(joint_res.x, dtype=float)
            update_room_from_x(joint_x)
            joint_cost = float(wrapper_func(joint_x, room))
            joint_oob = float(in_bounds(joint_x, room))
            joint_oor = float(no_overlap(joint_x, room))
            joint_hard = joint_oob + joint_oor
            geometry_tol = max(float(eps), 1e-5)
            old_rank = (
                int(polish_old_oob > geometry_tol)
                + int(polish_old_oor > geometry_tol),
                0.0 if polish_old_hard <= geometry_tol else polish_old_hard,
                polish_old_cost,
            )
            new_rank = (
                int(joint_oob > geometry_tol) + int(joint_oor > geometry_tol),
                0.0 if joint_hard <= geometry_tol else joint_hard,
                joint_cost,
            )
            joint_accept = new_rank < old_rank
            log(
                f"[JOINT POLISH] cost {polish_old_cost:.12f} -> {joint_cost:.12f}; "
                f"oob {polish_old_oob:.12f} -> {joint_oob:.12f}; "
                f"oor {polish_old_oor:.12f} -> {joint_oor:.12f}; accept={joint_accept}"
            )
            if joint_accept:
                x_cur = joint_x.copy()
                save_room_snapshot(x_cur, "joint_polish_accepted.png")
            else:
                update_room_from_x(x_cur)
        except Exception as exc:
            update_room_from_x(x_cur)
            log(f"[JOINT POLISH WARNING] {type(exc).__name__}: {exc}")

    update_room_from_x(x_cur)

    log("=" * 100)
    log(f"Repair run timestamp: {ts}")
    log("=" * 100)

    log("\n[PRIMARY FUNCTION]")
    log(primary_function)

    update_room_from_x(x_cur)
    log("\n[INITIAL GLOBAL METRICS]")
    log(f"Initial cost = {float(wrapper_func(x_cur, room)):.12f}")
    log(f"Initial oob  = {float(in_bounds(x_cur, room)):.12f}")
    log(f"Initial oor  = {float(no_overlap(x_cur, room)):.12f}")
    log(f"Stop cost threshold = {float(stop_cost_threshold):.12f}")
    log(f"Min history before LLM = {int(min_history_before_llm)}")
    log(f"LLM history rounds = {int(llm_history_rounds)}")
    log(f"History JSON file = {history_json_file}")

    update_room_from_x(x_cur)
    rep0, global_primary_constraints0 = validate_object_level_constraints(
        x_cur,
        room,
        eps=eps,
        primary_function=primary_function,
        eval_globals=eval_globals,
        include_primary_in_total=True,
    )

    log_report(
        rep0,
        global_primary_constraints=global_primary_constraints0,
        title="Initial Object-Level Validation",
    )

    save_room_snapshot(x_cur, "round_00_initial.png")

    for rd in range(max_rounds):
        current_round = rd + 1

        update_room_from_x(x_cur)

        log("\n" + "#" * 100)
        log(f"Repair round {current_round}")
        log("#" * 100)

        update_room_from_x(x_cur)
        rep, global_primary_constraints = validate_object_level_constraints(
            x_cur,
            room,
            eps=eps,
            primary_function=primary_function,
            eval_globals=eval_globals,
            include_primary_in_total=True,
        )

        excluded_objects = [
            int(k) for k, v in reject_streak_by_object.items() if int(v) >= 2
        ]
        obj_id, obj_score = select_primary_problem_object(
            rep, eps=eps, excluded_objects=excluded_objects
        )
        global_bad_calls = [
            item.get("call")
            for item in global_primary_constraints
            if item.get("call")
            and np.isfinite(item.get("value", np.nan))
            and float(item.get("value", 0.0)) > eps
        ]
        # Global constraints (for example aligned/balanced) have no owner.
        # If local violations are exhausted, cycle through movable objects and
        # use total Cost to decide which coordinate update is useful.
        if obj_id is None and global_bad_calls:
            candidates = [
                i
                for i in range(len(room.fm_indices), len(room.moving_objects))
                if i not in set(excluded_objects)
            ]
            if candidates:
                obj_id = candidates[0]
                obj_score = float(
                    sum(
                        float(item.get("value", 0.0))
                        for item in global_primary_constraints
                        if np.isfinite(item.get("value", np.nan))
                    )
                )
        if obj_id is None and excluded_objects:
            # Every remaining object has had two failed proposals. Reset the
            # temporary exclusions so a later DE seed can try them again.
            reject_streak_by_object = {}
            excluded_objects = []
            obj_id, obj_score = select_primary_problem_object(rep, eps=eps)

        update_room_from_x(x_cur)
        cur_cost = float(wrapper_func(x_cur, room))
        cur_oob = float(in_bounds(x_cur, room))
        cur_oor = float(no_overlap(x_cur, room))

        log(f"Current cost = {cur_cost:.12f}")
        log(f"Current oob  = {cur_oob:.12f}")
        log(f"Current oor  = {cur_oor:.12f}")
        log(f"Primary obj  = {obj_id}")
        log(f"Primary score= {obj_score:.12f}")
        log(f"History len  = {len(history)}")

        log_report(
            rep,
            global_primary_constraints=global_primary_constraints,
            title=f"Round {current_round} - Before Repair Validation",
        )

        if cur_cost < stop_cost_threshold and cur_oob <= eps and cur_oor <= eps:
            log(
                f"\nGlobal stop condition reached: "
                f"cost={cur_cost:.12f} < stop_cost_threshold={stop_cost_threshold:.12f}, "
                f"oob={cur_oob:.12f} <= eps={eps:.12f}, "
                f"oor={cur_oor:.12f} <= eps={eps:.12f}. "
                f"Stop repair."
            )
            break

        if obj_id is None:
            log("\nNo problem object found. Stop repair.")
            break

        log("\n[Current object info]")
        log(str(rep[obj_id]))

        bad_calls = build_repair_constraint_calls(
            rep,
            obj_id,
            eps=eps,
            use_wall_attraction=use_wall_attraction,
        )
        bad_calls = list(dict.fromkeys(list(bad_calls) + global_bad_calls))

        obj_calls = get_object_primary_calls_from_report(rep, obj_id)
        keep_calls = [c for c in obj_calls if c not in bad_calls]

        bad_calls = apply_replanning(bad_calls)
        keep_calls = apply_replanning(keep_calls)

        log("\n[bad_calls]")
        for c in bad_calls:
            log("  " + c)

        log("\n[keep_calls]")
        for c in keep_calls:
            log("  " + c)

        bad_calls_original = list(bad_calls)
        keep_calls_original = list(keep_calls)

        evaluator_result = None
        evaluator_checked = False

        if enable_evaluator and len(history) >= min_history_before_llm:
            evaluator_checked = True

            log(
                f"\n[Evaluator] Enable trigger check at round {current_round}. "
                f"history_len={len(history)}, "
                f"required_history={min_history_before_llm}."
            )

            bad_calls, keep_calls, evaluator_result = (
                maybe_update_local_calls_by_evaluator(
                    obj_id=obj_id,
                    bad_calls=bad_calls,
                    keep_calls=keep_calls,
                    report=rep,
                    global_primary_constraints=global_primary_constraints,
                    x_vec=x_cur,
                    repair_history=history,
                )
            )
            remember_replanning(evaluator_result)
        else:
            log(
                f"\n[Evaluator] Skip trigger check at round {current_round}. "
                f"history_len={len(history)}, "
                f"required_history={min_history_before_llm}."
            )

        if isinstance(evaluator_result, dict) and evaluator_result.get(
            "triggered", False
        ):
            log("\n[bad_calls after evaluator]")
            for c in bad_calls:
                log("  " + c)

            log("\n[keep_calls after evaluator]")
            for c in keep_calls:
                log("  " + c)

        if len(bad_calls) == 0:
            log("\nNo bad_calls generated. Stop repair.")
            break

        effective_primary_calls = apply_replanning(
            extract_primary_constraint_calls(primary_function)
        )

        mov = [obj_id]
        fix = [i for i in range(len(room.moving_objects)) if i not in mov]

        log(f"\nmov = {mov}")
        log(f"fix = {fix}")

        if obj_id < len(room.fm_indices):
            log(
                f"\nObject {obj_id} is in fm_indices and cannot move; skip it and continue with the next worst object."
            )
            reject_streak_by_object[int(obj_id)] = 2
            continue

        j = compact_index_from_obj_id(obj_id)

        if j < 0 or j >= (len(x_cur) // VAR_DIM):
            raise ValueError(
                f"Invalid compact index j={j} for obj_id={obj_id}. "
                f"len(x_cur)={len(x_cur)}, VAR_DIM={VAR_DIM}, "
                f"len(room.fm_indices)={len(room.fm_indices)}."
            )

        x_loc = get_obj_var(x_cur, j)

        bds = [
            (-1.0, float(room.width) + 1.0),
            (-1.0, float(room.length) + 1.0),
            (0.0, 2 * np.pi),
        ]

        vals_bad = {}
        vals_keep = {}

        def f_loc(x):
            """Evaluate one object against the complete layout."""
            x = np.array(x, dtype=float).copy()
            x[2] = x[2] % (2 * np.pi)

            xy = set_obj_var(x_cur, j, x)

            update_room_from_x(xy)

            eval_env = {
                "positions": xy,
                "room": room,
            }

            bad_sum = 0.0
            keep_sum = 0.0

            vals_bad.clear()
            vals_keep.clear()

            for c in bad_calls:
                try:
                    v = eval(c, eval_globals, eval_env)
                    vals_bad[c] = float(v) if np.isfinite(v) else np.nan

                    if np.isfinite(v):
                        bad_sum += float(v)

                except Exception as e:
                    vals_bad[c] = np.nan
                    log(f"[BAD EVAL ERROR] {c}")
                    log(f"                 {repr(e)}")

            for c in keep_calls:
                try:
                    v = eval(c, eval_globals, eval_env)
                    vals_keep[c] = float(v) if np.isfinite(v) else np.nan

                    if np.isfinite(v):
                        keep_sum += float(v)

                except Exception as e:
                    vals_keep[c] = np.nan
                    log(f"[KEEP EVAL ERROR] {c}")
                    log(f"                  {repr(e)}")

            update_room_from_x(x_cur)

            # Optimize the selected violations, but always score the complete
            # layout as well.  This prevents a locally "fixed" object from
            # winning by creating worse OOB/OOR or a much larger total cost.
            try:
                global_oob = float(in_bounds(xy, room))
                global_oor = float(no_overlap(xy, room))
            except Exception:
                global_oob, global_oor = 1e6, 1e6

            return (
                w_bad * bad_sum
                + w_keep * keep_sum
                + 10000.0 * (global_oob + global_oor)
            )

        init_local = float(f_loc(x_loc))

        log(f"\nInitial local objective = {init_local:.12f}")
        log("\n[DE input]")
        log(f"obj_id    = {obj_id}")
        log(f"compact_j = {j}")
        log(f"x_loc     = {x_loc}")
        log(f"bounds    = {bds}")

        res2 = differential_evolution(
            func=f_loc,
            bounds=bds,
            maxiter=int(de_maxiter),
            popsize=int(de_popsize),
            mutation=de_mutation,
            recombination=float(de_recombination),
            tol=float(de_tol),
            seed=de_seed,
            polish=bool(de_polish),
            updating="immediate",
            workers=1,
            disp=False,
        )

        if not hasattr(res2, "nit"):
            res2.nit = -1

        x_new = np.array(res2.x, dtype=float).copy()
        x_new[2] = x_new[2] % (2 * np.pi)

        x_try = set_obj_var(x_cur, j, x_new)

        log("\n[DE result]")
        log(f"success = {res2.success}")
        log(f"message = {res2.message}")
        log(f"nit     = {res2.nit}")
        log(f"nfev    = {getattr(res2, 'nfev', -1)}")
        log(f"local   = {float(res2.fun):.12f}")
        log(f"x_loc   = {x_loc}")
        log(f"x_new   = {x_new}")
        log(f"dx      = {x_new - x_loc}")
        log(f"dx_norm = {float(np.linalg.norm(x_new - x_loc)):.12e}")

        all_primary_calls = effective_primary_calls

        update_room_from_x(x_cur)
        before_all_values = eval_call_list(all_primary_calls, x_cur, room)

        old_cost = 0.0
        old_nan_calls = []

        for call, value in before_all_values.items():
            if np.isfinite(value):
                old_cost += float(value)
            else:
                old_nan_calls.append(call)

        old_oob = float(in_bounds(x_cur, room))
        old_oor = float(no_overlap(x_cur, room))

        update_room_from_x(x_try)
        after_all_values = eval_call_list(all_primary_calls, x_try, room)

        new_cost = 0.0
        new_nan_calls = []

        for call, value in after_all_values.items():
            if np.isfinite(value):
                new_cost += float(value)
            else:
                new_nan_calls.append(call)

        new_oob = float(in_bounds(x_try, room))
        new_oor = float(no_overlap(x_try, room))

        update_room_from_x(x_cur)

        log("\n[Raw primary-function cost for acceptance]")
        log("This cost is recomputed from primary_function call list.")
        log("It does NOT use res2.fun and does NOT use w_bad.")
        log(f"old_raw_primary_cost = {old_cost:.12f}")
        log(f"new_raw_primary_cost = {new_cost:.12f}")

        if old_nan_calls:
            log("\n[WARNING] NaN calls in old raw primary cost:")
            for c in old_nan_calls:
                log("  " + str(c))

        if new_nan_calls:
            log("\n[WARNING] NaN calls in new raw primary cost:")
            for c in new_nan_calls:
                log("  " + str(c))

        log("\n[Before]")
        log(f"cost = {old_cost:.12f}")
        log(f"oob  = {old_oob:.12f}")
        log(f"oor  = {old_oor:.12f}")

        log("\n[After]")
        log(f"cost = {new_cost:.12f}")
        log(f"oob  = {new_oob:.12f}")
        log(f"oor  = {new_oor:.12f}")

        before_bad_values = eval_call_list(bad_calls, x_cur, room)
        after_bad_values = eval_call_list(bad_calls, x_try, room)

        log_call_values(
            before_bad_values,
            after_bad_values,
            title=f"Round {current_round} - bad_calls Before vs After",
        )

        before_keep_values = eval_call_list(keep_calls, x_cur, room)
        after_keep_values = eval_call_list(keep_calls, x_try, room)

        log_call_values(
            before_keep_values,
            after_keep_values,
            title=f"Round {current_round} - keep_calls Before vs After",
        )

        log_call_values(
            before_all_values,
            after_all_values,
            title=f"Round {current_round} - ALL Primary Function Constraints Before vs After",
        )

        update_room_from_x(x_try)
        rep_after, global_primary_constraints_after = validate_object_level_constraints(
            x_try,
            room,
            eps=eps,
            primary_function=primary_function,
            eval_globals=eval_globals,
            include_primary_in_total=True,
        )

        log_report(
            rep_after,
            global_primary_constraints=global_primary_constraints_after,
            title=f"Round {current_round} - After Repair Validation",
        )

        update_room_from_x(x_cur)

        old_hard = old_oob + old_oor
        new_hard = new_oob + new_oor
        old_joint = 10000.0 * old_hard + old_cost
        new_joint = 10000.0 * new_hard + new_cost

        after_obj_score = 0.0
        if obj_id in rep_after:
            after_info = rep_after[obj_id]
            after_c = after_info.get("constraints", {})
            after_hard = sum(
                float(after_c.get(k, 0.0) or 0.0)
                for k in (
                    "in_bounds",
                    "overlap_objects",
                    "overlap_windows",
                    "overlap_doors",
                )
            )
            after_obj_score = 10000.0 * after_hard + float(
                after_info.get("primary_total", 0.0) or 0.0
            )

        before_bad_total = sum(
            float(value) for value in before_bad_values.values() if np.isfinite(value)
        )
        after_bad_total = sum(
            float(value) for value in after_bad_values.values() if np.isfinite(value)
        )
        before_keep_total = sum(
            float(value) for value in before_keep_values.values() if np.isfinite(value)
        )
        after_keep_total = sum(
            float(value) for value in after_keep_values.values() if np.isfinite(value)
        )
        lost_keep_values = [
            float(after_keep_values[call])
            for call, value in before_keep_values.items()
            if np.isfinite(value)
            and float(value) <= eps
            and call in after_keep_values
            and np.isfinite(after_keep_values[call])
            and float(after_keep_values[call]) > eps
        ]
        geometry_tol = max(float(eps), 1e-5)
        old_rank = (
            int(old_oob > geometry_tol) + int(old_oor > geometry_tol),
            0.0 if old_hard <= geometry_tol else old_hard,
            0,
            0.0,
            sum(
                np.isfinite(value) and float(value) > eps
                for value in before_bad_values.values()
            ),
            before_bad_total,
            sum(
                np.isfinite(value) and float(value) > eps
                for value in before_keep_values.values()
            ),
            before_keep_total,
            old_cost,
            0.0,
        )
        new_rank = (
            int(new_oob > geometry_tol) + int(new_oor > geometry_tol),
            0.0 if new_hard <= geometry_tol else new_hard,
            len(lost_keep_values),
            sum(lost_keep_values),
            sum(
                np.isfinite(value) and float(value) > eps
                for value in after_bad_values.values()
            ),
            after_bad_total,
            sum(
                np.isfinite(value) and float(value) > eps
                for value in after_keep_values.values()
            ),
            after_keep_total,
            new_cost,
            float(np.linalg.norm(x_new - x_loc)),
        )
        accept = bool(np.isfinite(new_cost) and new_rank < old_rank)
        acceptance_phase = "lexicographic"

        log(f"old_joint = {old_joint:.12f}")
        log(f"new_joint = {new_joint:.12f}")
        log(f"target_score_before = {obj_score:.12f}")
        log(f"target_score_after  = {after_obj_score:.12f}")
        log(f"acceptance_phase    = {acceptance_phase}")
        log(f"old_rank = {old_rank}")
        log(f"new_rank = {new_rank}")

        log(f"\nAccepted = {accept}")

        if "compact_evaluator_result" in globals():
            evaluator_result_compact = compact_evaluator_result(evaluator_result)
        else:
            evaluator_result_compact = evaluator_result

        history_record = {
            "round": current_round,
            "object": obj_id,
            "score_before": obj_score,
            "cost_before": old_cost,
            "oob_before": old_oob,
            "oor_before": old_oor,
            "cost_after": new_cost,
            "oob_after": new_oob,
            "oor_after": new_oor,
            "accepted": bool(accept),
            "rank_before": list(old_rank),
            "rank_after": list(new_rank),
            "bad_calls": bad_calls,
            "keep_calls": keep_calls,
            "bad_calls_original": bad_calls_original,
            "keep_calls_original": keep_calls_original,
            "evaluator_checked": bool(evaluator_checked),
            "evaluator_triggered": bool(evaluator_result.get("triggered", False))
            if isinstance(evaluator_result, dict)
            else False,
            "evaluator_result": evaluator_result_compact,
            "before_bad_values": before_bad_values,
            "after_bad_values": after_bad_values,
            "before_keep_values": before_keep_values,
            "after_keep_values": after_keep_values,
            "before_all_values": before_all_values,
            "after_all_values": after_all_values,
            "x_before": x_cur.tolist(),
            "x_try": x_try.tolist(),
            "x_local_before": x_loc.tolist(),
            "x_local_after": x_new.tolist(),
        }

        if accept:
            x_cur = x_try
            update_room_from_x(x_cur)
            reject_streak_by_object[int(obj_id)] = 0

            history_record["x_after"] = x_cur.tolist()

            save_room_snapshot(
                x_cur,
                f"round_{current_round:02d}_accepted_obj_{obj_id}.png",
            )
        else:
            history_record["x_after"] = x_try.tolist()

            save_room_snapshot(
                x_try,
                f"round_{current_round:02d}_rejected_candidate_obj_{obj_id}.png",
            )

            update_room_from_x(x_cur)
            reject_streak_by_object[int(obj_id)] = (
                int(reject_streak_by_object.get(int(obj_id), 0)) + 1
            )

        history.append(history_record)
        save_json_safe(history, history_json_file)

        log(f"\n[History] appended round {current_round}. history_len={len(history)}")
        log(f"[History] saved to {history_json_file}")

        if not accept:
            log(
                "Repair rejected. Current accepted layout is unchanged; "
                "rejected candidate snapshot has been saved."
            )
            continue

    update_room_from_x(x_cur)

    log("\n" + "=" * 100)
    log("[FINAL RESULT]")
    log("=" * 100)

    update_room_from_x(x_cur)
    log(f"Final cost = {float(wrapper_func(x_cur, room)):.12f}")
    log(f"Final oob  = {float(in_bounds(x_cur, room)):.12f}")
    log(f"Final oor  = {float(no_overlap(x_cur, room)):.12f}")

    update_room_from_x(x_cur)
    rep_final, global_primary_constraints_final = validate_object_level_constraints(
        x_cur,
        room,
        eps=eps,
        primary_function=primary_function,
        eval_globals=eval_globals,
        include_primary_in_total=True,
    )

    log_report(
        rep_final,
        global_primary_constraints=global_primary_constraints_final,
        title="Final Object-Level Validation",
    )

    save_room_snapshot(x_cur, "final_layout.png")
    save_json_safe(history, history_json_file)

    log(f"\nLog file saved to:\n{log_file}")
    log(f"History JSON saved to:\n{history_json_file}")
    log(f"Image directory saved to:\n{img_dir}")

    return x_cur, history, log_file, img_dir
