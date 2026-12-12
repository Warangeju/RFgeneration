import json
import os
import re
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


def save_json_safe(data, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_safe_json_value(data), f, ensure_ascii=False, indent=2)


def _safe_json_value(x):
    if isinstance(x, dict):
        return {str(k): _safe_json_value(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_safe_json_value(v) for v in x]
    if isinstance(x, tuple):
        return [_safe_json_value(v) for v in x]
    if isinstance(x, set):
        return [_safe_json_value(v) for v in sorted(list(x), key=lambda z: str(z))]
    if isinstance(x, np.ndarray):
        return _safe_json_value(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, int):
        return x
    if isinstance(x, str):
        return x
    if x is None:
        return None
    return str(x)


def unique_keep_order(items):
    seen = set()
    out = []
    for x in list(items or []):
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def extract_output_calls(function_text):
    calls = []

    if function_text is None:
        return calls

    for line in str(function_text).splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        m = re.match(r"^output\s*\+=\s*(.+)$", line)
        if not m:
            continue

        call = m.group(1).strip()
        call = call.split("#")[0].strip()

        if call:
            calls.append(call)

    return calls


def infer_owner_i_from_secondary_call(call):
    call = str(call).strip()

    m = re.search(
        r"check_and_call\(\s*['\"]([^'\"]+)['\"]\s*,\s*positions\s*,\s*room\s*,\s*([0-9]+)(?:\s*,\s*([0-9]+))?",
        call,
    )
    if m:
        owner_i = int(m.group(2))
        related = []
        if m.group(3) is not None:
            related.append(int(m.group(3)))
        return owner_i, related

    m = re.search(
        r"\b(?:ind|io)_[A-Za-z0-9_]+\(\s*positions\s*,\s*room\s*,\s*([0-9]+)(?:\s*,\s*([0-9]+))?",
        call,
    )
    if m:
        owner_i = int(m.group(1))
        related = []
        if m.group(2) is not None:
            related.append(int(m.group(2)))
        return owner_i, related

    m = re.search(r"\w+_individual\(\s*positions\s*,\s*room\s*,\s*([0-9]+)", call)
    if m:
        return int(m.group(1)), []

    return None, []


def validate_secondary_object_level_constraints(
    positions,
    room,
    secondary_object_indices,
    eps=1e-8,
    secondary_function=None,
    eval_globals=None,
    eval_locals=None,
    include_secondary_in_total=True,
):
    if eval_globals is None:
        eval_globals = globals()

    if eval_locals is None:
        eval_locals = {}

    positions = np.asarray(positions, dtype=float)
    secondary_set = set(int(x) for x in list(secondary_object_indices or []))

    report = {}

    for i in secondary_set:
        if i < 0 or i >= len(room.moving_objects):
            continue

        obj = room.moving_objects[i]

        report[i] = {
            "object": i,
            "name": getattr(obj, "name", f"object_{i}"),
            "object_type": "secondary",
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
            "secondary_constraints": [],
            "secondary_total": 0.0,
            "total": 0.0,
            "violations": [],
        }

    global_secondary_constraints = []

    for i in report:
        try:
            report[i]["constraints"]["in_bounds"] = float(
                in_bounds_individual(positions, room, i, return_details=False)
            )
        except Exception:
            report[i]["constraints"]["in_bounds"] = np.nan

        try:
            report[i]["constraints"]["wall_attraction"] = float(
                wall_attraction_individual(positions, room, i, return_details=False)
            )
        except Exception:
            report[i]["constraints"]["wall_attraction"] = 0.0

    try:
        _, obj_obj_details = no_overlap_objects(positions, room, return_details=True)

        for item in obj_obj_details:
            i = int(item["obj_a"])
            j = int(item["obj_b"])
            p = float(item["penalty"])

            if i in report:
                report[i]["constraints"]["overlap_objects"] += p
                report[i]["related_objects"].add(j)

            if j in report:
                report[j]["constraints"]["overlap_objects"] += p
                report[j]["related_objects"].add(i)
    except Exception:
        pass

    try:
        _, obj_win_details = no_overlap_windows(positions, room, return_details=True)

        for item in obj_win_details:
            i = int(item["object"])
            w = item["window"]
            p = float(item["penalty"])

            if i in report:
                report[i]["constraints"]["overlap_windows"] += p
                report[i]["related_windows"].add(w)
    except Exception:
        pass

    try:
        _, obj_door_details = no_overlap_doors(positions, room, return_details=True)

        for item in obj_door_details:
            i = int(item["object"])
            d = item["door"]
            p = float(item["penalty"])

            if i in report:
                report[i]["constraints"]["overlap_doors"] += p
                report[i]["related_doors"].add(d)
    except Exception:
        pass

    if secondary_function is not None:
        secondary_calls = extract_output_calls(secondary_function)

        for call in secondary_calls:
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
                print("[SECONDARY EVAL ERROR]", call)
                print("                       ", repr(e))

            owner_i, related_objects = infer_owner_i_from_secondary_call(call)

            item = {
                "call": call,
                "value": value,
                "owner_i": owner_i,
                "related_objects": related_objects,
            }

            if owner_i is None:
                global_secondary_constraints.append(item)
                continue

            if owner_i in report:
                report[owner_i]["secondary_constraints"].append(item)

                if np.isfinite(value):
                    report[owner_i]["secondary_total"] += value

                for j in related_objects:
                    if j != owner_i:
                        report[owner_i]["related_objects"].add(j)

    for i in report:
        c = report[i]["constraints"]

        base_total = 0.0
        for v in c.values():
            if np.isfinite(v):
                base_total += float(v)

        secondary_total = float(report[i]["secondary_total"])

        if include_secondary_in_total:
            report[i]["total"] = base_total + secondary_total
        else:
            report[i]["total"] = base_total

        base_violations = [k for k, v in c.items() if np.isfinite(v) and float(v) > eps]

        secondary_violations = []

        for item in report[i]["secondary_constraints"]:
            v = item["value"]
            if np.isfinite(v) and float(v) > eps:
                secondary_violations.append(item["call"])

        report[i]["violations"] = base_violations + secondary_violations

        report[i]["related_objects"] = sorted(report[i]["related_objects"])
        report[i]["related_windows"] = sorted(report[i]["related_windows"])
        report[i]["related_doors"] = sorted(report[i]["related_doors"])

    return report, global_secondary_constraints


def print_secondary_object_level_validation(
    report, global_secondary_constraints=None, eps=1e-8
):
    print("\n========== Secondary Object-Level Validation ==========")

    for i, info in report.items():
        print(f"\nSecondary Object {i}: {info.get('name', f'object_{i}')}")
        print(f"  Total: {info.get('total', 0.0):.12f}")

        print("  Basic constraints:")
        for k, v in info.get("constraints", {}).items():
            try:
                print(f"    {k}: {float(v):.12f}")
            except Exception:
                print(f"    {k}: {v}")

        print(f"  Secondary total: {info.get('secondary_total', 0.0):.12f}")

        secondary_constraints = info.get("secondary_constraints", [])

        if secondary_constraints:
            print("  Secondary constraints:")
            for item in secondary_constraints:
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
            print("  Secondary constraints: None")

        if info.get("related_objects", []):
            print(f"  related_objects: {info['related_objects']}")

        if info.get("related_windows", []):
            print(f"  related_windows: {info['related_windows']}")

        if info.get("related_doors", []):
            print(f"  related_doors: {info['related_doors']}")

        print(f"  Violations: {info.get('violations', [])}")

    if global_secondary_constraints is not None:
        print("\nGlobal secondary constraints:")

        if len(global_secondary_constraints) == 0:
            print("  None")
        else:
            for item in global_secondary_constraints:
                call = item.get("call", "")
                value = item.get("value", np.nan)

                if np.isfinite(value):
                    status = "VIOLATION" if value > eps else "OK"
                    print(f"  [{status}] value={value:.12f}")
                else:
                    print(f"  [NAN] value={value}")

                print(f"      call: {call}")

    print("======================================================\n")


def compute_secondary_problem_score(info):
    """
    Compute the object-level severity score for a secondary object.

    This intentionally mirrors select_secondary_problem_object: secondary relation
    violations plus hard geometric violations assigned to this object.
    """
    semantic_score = 0.0

    try:
        v = float(info.get("secondary_total", 0.0))
        if np.isfinite(v):
            semantic_score += v
    except Exception:
        pass

    c = info.get("constraints", {}) or {}
    hard_score = 0.0
    for k in ["in_bounds", "overlap_objects", "overlap_windows", "overlap_doors"]:
        try:
            v = float(c.get(k, 0.0))
            if np.isfinite(v):
                hard_score += v
        except Exception:
            pass

    return float(10000.0 * hard_score + semantic_score)


def select_secondary_problem_object(report, eps=1e-8):
    best_obj = None
    best_score = -1.0

    for obj_idx, info in report.items():
        score = compute_secondary_problem_score(info)

        if score > eps and score > best_score:
            best_score = score
            best_obj = obj_idx

    return best_obj, best_score


def select_secondary_problem_object_excluding(report, excluded_objects=None, eps=1e-8):
    """
    Select the most severe secondary object while temporarily excluding objects
    that have already been rejected too many consecutive times.
    """
    excluded_objects = set(int(x) for x in list(excluded_objects or []))

    best_obj = None
    best_score = -1.0

    for obj_idx, info in (report or {}).items():
        obj_idx = int(obj_idx)
        if obj_idx in excluded_objects:
            continue

        score = compute_secondary_problem_score(info)

        if score > eps and score > best_score:
            best_score = score
            best_obj = obj_idx

    return best_obj, best_score


def get_object_secondary_calls_from_report(report, obj_id):
    if obj_id is None:
        return []

    if obj_id not in report:
        return []

    calls = []

    for item in report[obj_id].get("secondary_constraints", []):
        call = item.get("call")
        if call:
            calls.append(call)

    return unique_keep_order(calls)


def build_secondary_repair_constraint_calls(
    report, secondary_obj, eps=1e-8, use_wall_attraction=False
):
    if secondary_obj is None:
        return []

    if secondary_obj not in report:
        return []

    info = report[secondary_obj]
    repair_constraint_calls = []

    for item in info.get("secondary_constraints", []):
        call = item.get("call")
        value = item.get("value", 0.0)

        if call is None:
            continue

        if np.isfinite(value) and float(value) > eps:
            repair_constraint_calls.append(call)

    c = info.get("constraints", {})

    v = c.get("in_bounds", 0.0)
    if np.isfinite(v) and float(v) > eps:
        repair_constraint_calls.append(
            f"in_bounds_individual(positions, room, {secondary_obj}, return_details=False)"
        )

    v = c.get("wall_attraction", 0.0)
    if use_wall_attraction and np.isfinite(v) and float(v) > eps:
        repair_constraint_calls.append(
            f"wall_attraction_individual(positions, room, {secondary_obj}, return_details=False)"
        )

    v = c.get("overlap_objects", 0.0)
    if np.isfinite(v) and float(v) > eps:
        repair_constraint_calls.append(
            "no_overlap_objects(positions, room, return_details=False)"
        )

    v = c.get("overlap_windows", 0.0)
    if np.isfinite(v) and float(v) > eps:
        repair_constraint_calls.append(
            "no_overlap_windows(positions, room, return_details=False)"
        )

    v = c.get("overlap_doors", 0.0)
    if np.isfinite(v) and float(v) > eps:
        repair_constraint_calls.append(
            "no_overlap_doors(positions, room, return_details=False)"
        )

    return unique_keep_order(repair_constraint_calls)


def detect_and_build_secondary_repair_calls(
    positions,
    room,
    secondary_function,
    secondary_object_indices,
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

    report, global_secondary_constraints = validate_secondary_object_level_constraints(
        positions=positions,
        room=room,
        secondary_object_indices=secondary_object_indices,
        eps=eps,
        secondary_function=secondary_function,
        eval_globals=eval_globals,
        eval_locals=local_context,
        include_secondary_in_total=True,
    )

    if verbose:
        print_secondary_object_level_validation(
            report,
            global_secondary_constraints=global_secondary_constraints,
            eps=eps,
        )

    secondary_obj, secondary_score = select_secondary_problem_object(report)

    repair_constraint_calls = build_secondary_repair_constraint_calls(
        report=report,
        secondary_obj=secondary_obj,
        eps=eps,
        use_wall_attraction=use_wall_attraction,
    )

    if verbose:
        print("Secondary problem object:", secondary_obj)
        print("Secondary problem score :", secondary_score)

        if secondary_obj is not None:
            print("Secondary object info  :", report[secondary_obj])

        print("\nSecondary repair constraint calls:")
        for s in repair_constraint_calls:
            print("  ", s)

    return (
        report,
        global_secondary_constraints,
        secondary_obj,
        secondary_score,
        repair_constraint_calls,
    )


def eval_call_values(call_list, positions, room, eval_globals, eval_locals=None):
    if eval_locals is None:
        eval_locals = {}

    values = {}
    local_env = {
        "positions": positions,
        "room": room,
    }
    local_env.update(eval_locals)

    for call in list(call_list or []):
        try:
            v = eval(call, eval_globals, local_env)
            v = float(v) if np.isfinite(v) else np.nan
        except Exception:
            v = np.nan

        values[call] = v

    return values


def summarize_change(before_values, after_values, eps=1e-8):
    better = []
    worse = []

    for call in before_values:
        if call not in after_values:
            continue

        b = before_values.get(call, np.nan)
        a = after_values.get(call, np.nan)

        if not (np.isfinite(b) and np.isfinite(a)):
            continue

        delta = float(a) - float(b)

        if delta < -eps:
            better.append(
                {
                    "call": call,
                    "before": float(b),
                    "after": float(a),
                    "delta": float(delta),
                }
            )
        elif delta > eps:
            worse.append(
                {
                    "call": call,
                    "before": float(b),
                    "after": float(a),
                    "delta": float(delta),
                }
            )

    return {
        "better_count": len(better),
        "worse_count": len(worse),
        "better": better,
        "worse": worse,
    }


def run_iterative_secondary_repair_with_log(
    room,
    x_init,
    secondary_function,
    secondary_object_indices,
    global_context,
    local_context,
    wrapper_func,
    num_regions=0,
    eps=1e-4,
    max_rounds=20,
    stop_cost_threshold=1.0,
    max_reject_streak_per_object=3,
    w_bad=100.0,
    w_keep=1.0,
    de_maxiter=200,
    de_popsize=20,
    de_mutation=(0.5, 1.0),
    de_recombination=0.7,
    use_wall_attraction=False,
    log_root=None,
    enable_evaluator=True,
    min_history_before_llm=3,
    llm_history_rounds=2,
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
):
    VAR_DIM = 3
    if log_root is None:
        log_root = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "Result_txt",
            "secondary_repair_logs",
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(log_root, f"secondary_repair_run_{ts}")
    img_dir = os.path.join(run_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    log_file = os.path.join(run_dir, f"{ts}_secondary_repair_log.txt")
    history_json_file = os.path.join(run_dir, f"{ts}_secondary_repair_history.json")

    eval_globals = {**global_context, **local_context}
    eval_locals = local_context

    def log(msg):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = f"[{now}] {msg}"
        print(text)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def compact_index_from_obj_id(obj_id):
        return int(obj_id) - len(room.fm_indices)

    def get_obj_var(layout_vec, compact_j):
        s = VAR_DIM * compact_j
        return np.array(layout_vec[s : s + VAR_DIM], dtype=float).copy()

    def set_obj_var(layout_vec, compact_j, obj_var):
        out = np.array(layout_vec, dtype=float).copy()
        obj_var = np.array(obj_var, dtype=float).copy()
        obj_var[2] = obj_var[2] % (2 * np.pi)

        s = VAR_DIM * compact_j
        out[s : s + VAR_DIM] = obj_var

        return out

    def update_room_from_x(layout_vec):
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
            if i < len(room.regions) and i < len(room.moving_objects):
                room.regions[i].x = room.moving_objects[i].position[0]
                room.regions[i].y = room.moving_objects[i].position[1]

    def save_room_snapshot(layout_vec, name):
        update_room_from_x(layout_vec)
        save_path = os.path.join(img_dir, name)

        try:
            plt.figure()
            room.draw()
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
            plt.close()
        except Exception as e:
            log(f"[WARNING] save_room_snapshot failed: {repr(e)}")

        return save_path

    def make_local_objective(x_base, obj_id, bad_calls, keep_calls):
        compact_j = compact_index_from_obj_id(obj_id)

        if compact_j < 0:
            raise ValueError(
                f"secondary obj_id={obj_id} is not optimizable because compact_j={compact_j}. "
                f"Check secondary_object_indices and room.fm_indices."
            )

        def f_local(obj_var):
            x_try = set_obj_var(x_base, compact_j, obj_var)

            local_env = {
                "positions": x_try,
                "room": room,
            }
            local_env.update(eval_locals)

            val = 0.0

            for call in bad_calls:
                try:
                    v = eval(call, eval_globals, local_env)
                    v = float(v) if np.isfinite(v) else 1e6
                except Exception:
                    v = 1e6

                val += float(w_bad) * v

            for call in keep_calls:
                try:
                    v = eval(call, eval_globals, local_env)
                    v = float(v) if np.isfinite(v) else 1e6
                except Exception:
                    v = 1e6

                val += float(w_keep) * v

            try:
                global_oob = float(in_bounds(x_try, room))
                global_oor = float(no_overlap(x_try, room))
            except Exception:
                global_oob, global_oor = 1e6, 1e6

            return float(val + 10000.0 * (global_oob + global_oor))

        return f_local

    def maybe_update_secondary_calls_by_evaluator(
        x_vec,
        report,
        global_secondary_constraints,
        obj_id,
        repair_history,
        bad_calls,
        keep_calls,
    ):
        if not enable_evaluator:
            return bad_calls, keep_calls, None

        if evaluator_module is not None:
            mod = evaluator_module
        else:
            mod = repair_replanner

        if mod is None:
            mod = global_context.get("repair_replanner", None)

        if mod is None:
            mod = local_context.get("repair_replanner", None)

        if mod is None:
            log(
                "\n[Secondary Replanner] repair_replanner is unavailable. Use original calls."
            )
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

        if client_for_eval is None:
            log(
                "\n[Secondary Evaluator] OpenAI client is not available. Use original bad_calls / keep_calls."
            )
            return bad_calls, keep_calls, None

        if len(repair_history) < int(min_history_before_llm):
            log(
                "\n[Secondary Evaluator] Skip: "
                f"history_len={len(repair_history)}, required={int(min_history_before_llm)}"
            )
            return bad_calls, keep_calls, None

        log(
            "\n[Secondary Evaluator] full history passed for trigger check: "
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
                    primary_function=secondary_function,
                    report=report,
                    global_primary_constraints=global_secondary_constraints,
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
                    "\n[Secondary Evaluator ERROR] "
                    f"attempt {attempt}/{int(evaluator_max_retries)} failed."
                )
                log(repr(e))

                if attempt < int(evaluator_max_retries):
                    wait_s = float(evaluator_base_wait) * (2 ** (attempt - 1))
                    log(f"[Secondary Evaluator] wait {wait_s:.2f}s before retry.")
                    time.sleep(wait_s)

        if last_error is not None:
            log(
                "\n[Secondary Evaluator ERROR] all retry attempts failed. Use original calls."
            )
            return bad_calls, keep_calls, None

        if not isinstance(result, dict):
            log("\n[Secondary Evaluator] invalid result. Use original calls.")
            return bad_calls, keep_calls, result

        log("\n[Secondary Evaluator trigger check]")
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

        new_bad_calls = unique_keep_order(new_bad_calls)
        new_keep_calls = unique_keep_order(new_keep_calls)

        log("\n[Secondary Evaluator replanning applied]")

        log("Modified bad_calls:")
        for c in new_bad_calls:
            log("  " + str(c))

        log("Modified keep_calls:")
        for c in new_keep_calls:
            log("  " + str(c))

        change_record = result.get("change_record", None)
        plan = result.get("plan", None)

        if change_record is not None:
            log("\n[Secondary Evaluator change_record]")
            log(str(change_record))

        if plan is not None:
            log("\n[Secondary Evaluator plan]")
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

    # Consecutive rejection counter for each secondary object.
    # If one object is rejected max_reject_streak_per_object times in a row,
    # the next round will temporarily skip it and repair the most severe object
    # among the remaining secondary objects.
    reject_streak_by_object = {int(i): 0 for i in list(secondary_object_indices or [])}

    save_json_safe(history, history_json_file)

    log("=" * 100)
    log(f"Secondary repair run timestamp: {ts}")
    log("=" * 100)

    log("\n[SECONDARY FUNCTION]")
    log(secondary_function)

    log("\n[INITIAL SECONDARY GLOBAL METRICS]")
    log(f"Initial secondary cost = {float(wrapper_func(x_cur, room)):.12f}")
    log(f"Initial oob            = {float(in_bounds(x_cur, room)):.12f}")
    log(f"Initial oor            = {float(no_overlap(x_cur, room)):.12f}")
    log(f"Stop cost threshold    = {float(stop_cost_threshold):.12f}")
    log(f"Max reject streak/object = {int(max_reject_streak_per_object)}")
    log(f"Secondary object ids   = {list(secondary_object_indices)}")
    log(f"History JSON file      = {history_json_file}")

    update_room_from_x(x_cur)

    rep0, global_secondary_constraints0 = validate_secondary_object_level_constraints(
        positions=x_cur,
        room=room,
        secondary_object_indices=secondary_object_indices,
        eps=eps,
        secondary_function=secondary_function,
        eval_globals=eval_globals,
        eval_locals=eval_locals,
        include_secondary_in_total=True,
    )

    log("\n[INITIAL SECONDARY OBJECT-LEVEL VALIDATION]")
    log(json.dumps(_safe_json_value(rep0), ensure_ascii=False, indent=2))

    save_room_snapshot(x_cur, "round_00_initial.png")

    for rd in range(max_rounds):
        current_round = rd + 1

        log("\n" + "#" * 100)
        log(f"Secondary repair round {current_round}")
        log("#" * 100)

        update_room_from_x(x_cur)

        rep, global_secondary_constraints = validate_secondary_object_level_constraints(
            positions=x_cur,
            room=room,
            secondary_object_indices=secondary_object_indices,
            eps=eps,
            secondary_function=secondary_function,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
            include_secondary_in_total=True,
        )

        excluded_objects = [
            int(k)
            for k, v in reject_streak_by_object.items()
            if int(v) >= int(max_reject_streak_per_object)
        ]

        obj_id, obj_score = select_secondary_problem_object_excluding(
            rep,
            excluded_objects=excluded_objects,
            eps=eps,
        )
        global_bad_calls = [
            item.get("call")
            for item in global_secondary_constraints
            if item.get("call")
            and np.isfinite(item.get("value", np.nan))
            and float(item.get("value", 0.0)) > eps
        ]
        if obj_id is None and global_bad_calls:
            candidates = [
                int(i)
                for i in list(secondary_object_indices or [])
                if int(i) not in set(excluded_objects)
            ]
            if candidates:
                obj_id = candidates[0]
                obj_score = float(
                    sum(
                        float(item.get("value", 0.0))
                        for item in global_secondary_constraints
                        if np.isfinite(item.get("value", np.nan))
                    )
                )

        # If every secondary object has been temporarily excluded, reset the
        # counters once and retry. This prevents the repair loop from stopping
        # just because all candidates have previously failed.
        if obj_id is None and len(excluded_objects) > 0:
            log(
                "\nAll secondary objects are temporarily excluded by reject streak. "
                "Reset reject streak counters and select again."
            )
            reject_streak_by_object = {
                int(i): 0 for i in list(secondary_object_indices or [])
            }
            excluded_objects = []
            obj_id, obj_score = select_secondary_problem_object_excluding(
                rep,
                excluded_objects=excluded_objects,
                eps=eps,
            )

        cur_cost = float(wrapper_func(x_cur, room))
        cur_oob = float(in_bounds(x_cur, room))
        cur_oor = float(no_overlap(x_cur, room))

        log(f"Current secondary cost = {cur_cost:.12f}")
        log(f"Current oob            = {cur_oob:.12f}")
        log(f"Current oor            = {cur_oor:.12f}")
        log(f"Secondary obj          = {obj_id}")
        log(f"Secondary score        = {obj_score:.12f}")
        log(f"Excluded objects       = {excluded_objects}")
        log(f"Reject streaks         = {reject_streak_by_object}")
        log(f"History len            = {len(history)}")

        if cur_cost < stop_cost_threshold and cur_oob <= eps and cur_oor <= eps:
            log(
                f"\nSecondary stop condition reached: "
                f"cost={cur_cost:.12f} < stop_cost_threshold={stop_cost_threshold:.12f}, "
                f"oob={cur_oob:.12f} <= eps={eps:.12f}, "
                f"oor={cur_oor:.12f} <= eps={eps:.12f}. "
                f"Stop secondary repair."
            )
            break

        if obj_id is None:
            log("\nNo secondary problem object found. Stop repair.")
            break

        log("\n[Current secondary object info]")
        log(json.dumps(_safe_json_value(rep[obj_id]), ensure_ascii=False, indent=2))

        bad_calls = build_secondary_repair_constraint_calls(
            report=rep,
            secondary_obj=obj_id,
            eps=eps,
            use_wall_attraction=use_wall_attraction,
        )
        bad_calls = unique_keep_order(list(bad_calls) + global_bad_calls)

        obj_calls = get_object_secondary_calls_from_report(rep, obj_id)
        keep_calls = [c for c in obj_calls if c not in set(bad_calls)]
        bad_calls = apply_replanning(bad_calls)
        keep_calls = apply_replanning(keep_calls)

        log("\n[Secondary bad_calls]")
        for c in bad_calls:
            log("  " + str(c))

        log("\n[Secondary keep_calls]")
        for c in keep_calls:
            log("  " + str(c))

        bad_calls, keep_calls, evaluator_result = (
            maybe_update_secondary_calls_by_evaluator(
                x_vec=x_cur,
                report=rep,
                global_secondary_constraints=global_secondary_constraints,
                obj_id=obj_id,
                repair_history=history,
                bad_calls=bad_calls,
                keep_calls=keep_calls,
            )
        )
        remember_replanning(evaluator_result)

        if len(bad_calls) == 0:
            log("\nNo bad_calls for selected secondary object. Stop repair.")
            break

        compact_j = compact_index_from_obj_id(obj_id)

        if compact_j < 0:
            log(
                f"\nSelected secondary object obj_id={obj_id} is not represented in compact x. "
                f"compact_j={compact_j}. Stop repair."
            )
            break

        old_obj_var = get_obj_var(x_cur, compact_j)

        all_local_calls = unique_keep_order(list(bad_calls) + list(keep_calls))

        before_bad_values = eval_call_values(
            bad_calls,
            x_cur,
            room,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
        )

        before_keep_values = eval_call_values(
            keep_calls,
            x_cur,
            room,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
        )

        before_all_values = eval_call_values(
            all_local_calls,
            x_cur,
            room,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
        )

        old_cost = sum(
            float(value) for value in before_all_values.values() if np.isfinite(value)
        )
        old_oob = float(in_bounds(x_cur, room))
        old_oor = float(no_overlap(x_cur, room))

        f_local = make_local_objective(
            x_base=x_cur,
            obj_id=obj_id,
            bad_calls=bad_calls,
            keep_calls=keep_calls,
        )

        bounds = [
            (-1.0, float(room.width) + 1.0),
            (-1.0, float(room.length) + 1.0),
            (0.0, 2.0 * np.pi),
        ]

        log("\n[Secondary DE local repair]")
        log(
            f"Optimizing obj_id={obj_id}, compact_j={compact_j}, old_obj_var={old_obj_var}"
        )

        res = differential_evolution(
            f_local,
            bounds=bounds,
            maxiter=de_maxiter,
            popsize=de_popsize,
            mutation=de_mutation,
            recombination=de_recombination,
            polish=False,
            workers=1,
            updating="immediate",
        )

        x_try = set_obj_var(x_cur, compact_j, res.x)

        after_bad_values = eval_call_values(
            bad_calls,
            x_try,
            room,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
        )

        after_keep_values = eval_call_values(
            keep_calls,
            x_try,
            room,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
        )

        after_all_values = eval_call_values(
            all_local_calls,
            x_try,
            room,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
        )

        new_cost = sum(
            float(value) for value in after_all_values.values() if np.isfinite(value)
        )
        new_oob = float(in_bounds(x_try, room))
        new_oor = float(no_overlap(x_try, room))

        old_hard = old_oob + old_oor
        new_hard = new_oob + new_oor

        old_joint = 10000.0 * old_hard + old_cost
        new_joint = 10000.0 * new_hard + new_cost

        # Revalidate the selected object.  A round is useful only when the
        # target actually becomes less severe (or geometry is already clean
        # and total Cost decreases).  Equal geometry alone is not acceptance.
        candidate_report, _candidate_globals = (
            validate_secondary_object_level_constraints(
                positions=x_try,
                room=room,
                secondary_object_indices=secondary_object_indices,
                eps=eps,
                secondary_function=secondary_function,
                eval_globals=eval_globals,
                eval_locals=eval_locals,
                include_secondary_in_total=True,
            )
        )
        after_obj_score = compute_secondary_problem_score(
            candidate_report.get(obj_id, {})
        )
        geometry_tol = max(float(eps), 1e-5)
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
            float(np.linalg.norm(np.asarray(res.x, dtype=float) - old_obj_var)),
        )
        accept = bool(np.isfinite(new_cost) and new_rank < old_rank)
        acceptance_phase = "lexicographic"

        all_change_summary = summarize_change(
            before_all_values,
            after_all_values,
            eps=eps,
        )

        record = {
            "round": current_round,
            "object": int(obj_id),
            "secondary_obj": int(obj_id),
            "compact_j": int(compact_j),
            "cost_before": old_cost,
            "cost_after": new_cost,
            "oob_before": old_oob,
            "oob_after": new_oob,
            "oor_before": old_oor,
            "oor_after": new_oor,
            "old_hard": old_hard,
            "new_hard": new_hard,
            "reject_streak_before": int(reject_streak_by_object.get(int(obj_id), 0)),
            "excluded_objects_before_selection": list(excluded_objects),
            "accepted": bool(accept),
            "rank_before": list(old_rank),
            "rank_after": list(new_rank),
            "de_success": bool(res.success),
            "de_message": str(res.message),
            "de_fun": float(res.fun),
            "de_nit": int(res.nit),
            "bad_calls": list(bad_calls),
            "keep_calls": list(keep_calls),
            "before_bad_values": before_bad_values,
            "after_bad_values": after_bad_values,
            "before_keep_values": before_keep_values,
            "after_keep_values": after_keep_values,
            "before_all_values": before_all_values,
            "after_all_values": after_all_values,
            "all_change_summary": all_change_summary,
            "evaluator_result": evaluator_result,
            "old_obj_var": old_obj_var.tolist(),
            "new_obj_var": np.asarray(res.x, dtype=float).tolist(),
        }

        log("\n[Secondary repair result]")
        log(f"DE success   = {res.success}")
        log(f"DE fun       = {float(res.fun):.12f}")
        log(f"old cost     = {old_cost:.12f}")
        log(f"new cost     = {new_cost:.12f}")
        log(f"old oob      = {old_oob:.12f}")
        log(f"new oob      = {new_oob:.12f}")
        log(f"old oor      = {old_oor:.12f}")
        log(f"new oor      = {new_oor:.12f}")
        log(f"old joint    = {old_joint:.12f}")
        log(f"new joint    = {new_joint:.12f}")
        log(f"target before= {obj_score:.12f}")
        log(f"target after = {after_obj_score:.12f}")
        log(f"phase        = {acceptance_phase}")
        log(f"accept       = {accept}")

        if accept:
            x_cur = x_try.copy()
            update_room_from_x(x_cur)
            save_room_snapshot(x_cur, f"round_{current_round:02d}_accepted.png")

            # Accepted repair: this object is no longer considered stuck.
            reject_streak_by_object[int(obj_id)] = 0
            log("Accepted secondary local repair.")
        else:
            save_room_snapshot(
                x_try, f"round_{current_round:02d}_rejected_candidate.png"
            )

            # Rejected repair: increase consecutive reject count.
            reject_streak_by_object[int(obj_id)] = (
                int(reject_streak_by_object.get(int(obj_id), 0)) + 1
            )
            log(
                "Rejected secondary local repair. "
                f"reject_streak[{int(obj_id)}]="
                f"{int(reject_streak_by_object[int(obj_id)])}/"
                f"{int(max_reject_streak_per_object)}"
            )

            if int(reject_streak_by_object[int(obj_id)]) >= int(
                max_reject_streak_per_object
            ):
                log(
                    f"Object {int(obj_id)} has been rejected "
                    f"{int(reject_streak_by_object[int(obj_id)])} consecutive times. "
                    "It will be temporarily skipped in the next selection round."
                )

        record["reject_streak_after"] = int(reject_streak_by_object.get(int(obj_id), 0))
        history.append(_safe_json_value(record))
        save_json_safe(history, history_json_file)

    update_room_from_x(x_cur)

    log("\n" + "=" * 100)
    log("[FINAL SECONDARY REPAIR RESULT]")
    log("=" * 100)
    log(f"Final secondary cost = {float(wrapper_func(x_cur, room)):.12f}")
    log(f"Final oob            = {float(in_bounds(x_cur, room)):.12f}")
    log(f"Final oor            = {float(no_overlap(x_cur, room)):.12f}")

    final_report, final_global_secondary_constraints = (
        validate_secondary_object_level_constraints(
            positions=x_cur,
            room=room,
            secondary_object_indices=secondary_object_indices,
            eps=eps,
            secondary_function=secondary_function,
            eval_globals=eval_globals,
            eval_locals=eval_locals,
            include_secondary_in_total=True,
        )
    )

    log("\n[FINAL SECONDARY OBJECT-LEVEL VALIDATION]")
    log(json.dumps(_safe_json_value(final_report), ensure_ascii=False, indent=2))

    save_room_snapshot(x_cur, "final_secondary_repair.png")
    save_json_safe(history, history_json_file)

    return x_cur, history, log_file, img_dir
