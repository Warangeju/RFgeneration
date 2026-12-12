import json
import re
import time

import requests
import numpy as np
from scipy.optimize import differential_evolution


def _to_float_or_nan(x):
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return np.nan
    except Exception:
        return np.nan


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

    if isinstance(x, (np.integer,)):
        return int(x)

    if isinstance(x, (np.floating,)):
        v = float(x)
        if np.isfinite(v):
            return v
        return None

    if isinstance(x, float):
        if np.isfinite(x):
            return x
        return None

    if isinstance(x, int):
        return x

    if isinstance(x, str):
        return x

    if x is None:
        return None

    try:
        return str(x)
    except Exception:
        return None


def strip_code_fence(text):
    if text is None:
        return ""

    text = str(text).strip()

    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_+-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    return text.strip()


def summarize_constraint_value_changes(before_values, after_values, eps=1e-6, top_k=12):
    before_values = before_values or {}
    after_values = after_values or {}

    all_calls = list(
        dict.fromkeys(list(before_values.keys()) + list(after_values.keys()))
    )

    better = []
    worse = []
    same = []
    nan_items = []

    for call in all_calls:
        before = _to_float_or_nan(before_values.get(call, np.nan))
        after = _to_float_or_nan(after_values.get(call, np.nan))

        if np.isfinite(before) and np.isfinite(after):
            delta = float(after) - float(before)

            item = {
                "call": call,
                "before": float(before),
                "after": float(after),
                "delta": float(delta),
            }

            if delta < -eps:
                better.append(item)
            elif delta > eps:
                worse.append(item)
            else:
                same.append(item)
        else:
            nan_items.append(
                {
                    "call": call,
                    "before": None if not np.isfinite(before) else float(before),
                    "after": None if not np.isfinite(after) else float(after),
                    "delta": None,
                }
            )

    better = sorted(better, key=lambda x: x["delta"])
    worse = sorted(worse, key=lambda x: x["delta"], reverse=True)

    return {
        "num_constraints": len(all_calls),
        "better": better[:top_k],
        "worse": worse[:top_k],
        "same_count": len(same),
        "nan_count": len(nan_items),
        "better_count": len(better),
        "worse_count": len(worse),
        "total_improvement": float(sum(-x["delta"] for x in better)),
        "total_worsening": float(sum(x["delta"] for x in worse)),
    }


def detect_metric_tradeoff_pattern(
    before_metrics,
    after_metrics,
    improve_eps=1e-6,
    worse_eps=1e-6,
):
    before_metrics = before_metrics or {}
    after_metrics = after_metrics or {}

    all_keys = list(
        dict.fromkeys(list(before_metrics.keys()) + list(after_metrics.keys()))
    )

    improved = []
    worsened = []
    unchanged = []

    for key in all_keys:
        before = _to_float_or_nan(before_metrics.get(key, np.nan))
        after = _to_float_or_nan(after_metrics.get(key, np.nan))

        if not (np.isfinite(before) and np.isfinite(after)):
            continue

        delta = float(after) - float(before)

        item = {
            "name": key,
            "before": float(before),
            "after": float(after),
            "delta": float(delta),
        }

        if delta < -improve_eps:
            improved.append(item)
        elif delta > worse_eps:
            worsened.append(item)
        else:
            unchanged.append(item)

    improved = sorted(improved, key=lambda x: x["delta"])
    worsened = sorted(worsened, key=lambda x: x["delta"], reverse=True)

    return {
        "has_tradeoff": bool(len(improved) > 0 and len(worsened) > 0),
        "improved": improved,
        "worsened": worsened,
        "unchanged": unchanged,
        "num_improved": len(improved),
        "num_worsened": len(worsened),
        "total_improvement": float(sum(-x["delta"] for x in improved)),
        "total_worsening": float(sum(x["delta"] for x in worsened)),
    }


def detect_constraint_tradeoff_pattern(
    before_values,
    after_values,
    target_calls,
    protected_calls=None,
    improve_eps=1e-6,
    worse_eps=1e-6,
    worse_to_improve_ratio=0.5,
):
    before_values = before_values or {}
    after_values = after_values or {}
    target_calls = set(target_calls or [])
    protected_calls = set(protected_calls or [])

    target_improved = []
    target_worsened = []
    protected_worsened = []
    other_worsened = []
    other_improved = []

    all_calls = list(
        dict.fromkeys(list(before_values.keys()) + list(after_values.keys()))
    )

    for call in all_calls:
        before = _to_float_or_nan(before_values.get(call, np.nan))
        after = _to_float_or_nan(after_values.get(call, np.nan))

        if not (np.isfinite(before) and np.isfinite(after)):
            continue

        delta = float(after) - float(before)

        item = {
            "call": call,
            "before": float(before),
            "after": float(after),
            "delta": float(delta),
        }

        if call in target_calls:
            if delta < -improve_eps:
                target_improved.append(item)
            elif delta > worse_eps:
                target_worsened.append(item)

        elif call in protected_calls:
            if delta > worse_eps:
                protected_worsened.append(item)

        else:
            if delta > worse_eps:
                other_worsened.append(item)
            elif delta < -improve_eps:
                other_improved.append(item)

    target_improvement = float(sum(-x["delta"] for x in target_improved))
    non_target_worsening = float(
        sum(x["delta"] for x in protected_worsened)
        + sum(x["delta"] for x in other_worsened)
    )

    has_tradeoff = bool(
        target_improvement > improve_eps
        and non_target_worsening > target_improvement * worse_to_improve_ratio
    )

    stagnant = bool(target_improvement <= improve_eps and len(target_worsened) == 0)

    return {
        "has_tradeoff": has_tradeoff,
        "stagnant": stagnant,
        "target_improvement": target_improvement,
        "non_target_worsening": non_target_worsening,
        "target_improved": sorted(target_improved, key=lambda x: x["delta"]),
        "target_worsened": sorted(
            target_worsened, key=lambda x: x["delta"], reverse=True
        ),
        "protected_worsened": sorted(
            protected_worsened, key=lambda x: x["delta"], reverse=True
        ),
        "other_worsened": sorted(
            other_worsened, key=lambda x: x["delta"], reverse=True
        ),
        "other_improved": sorted(other_improved, key=lambda x: x["delta"]),
    }


def get_recent_constraint_values_from_history_item(history_item):
    if history_item is None:
        return None, None

    key_pairs = [
        ("before_all_values", "after_all_values"),
        ("all_before_values", "all_after_values"),
        ("primary_before_values", "primary_after_values"),
        ("before_values", "after_values"),
    ]

    for before_key, after_key in key_pairs:
        if before_key in history_item and after_key in history_item:
            return history_item.get(before_key), history_item.get(after_key)

    return None, None


def should_trigger_llm_replanning(
    repair_history,
    min_rounds=3,
    hard_improve_eps=1e-4,
    same_object_rounds=3,
    use_constraint_tradeoff=True,
    worse_to_improve_ratio=0.5,
):
    if repair_history is None or len(repair_history) == 0:
        return False, {
            "trigger": False,
            "reason": "empty_history",
        }

    if len(repair_history) < min_rounds:
        return False, {
            "trigger": False,
            "reason": "not_enough_rounds",
            "num_rounds": len(repair_history),
            "required": min_rounds,
        }

    recent = repair_history[-min_rounds:]

    hard_improvements = []
    metric_tradeoffs = []
    constraint_tradeoffs = []

    for item in recent:
        old_oob = float(item.get("oob_before", item.get("old_oob", 0.0)))
        new_oob = float(item.get("oob_after", item.get("new_oob", old_oob)))
        old_oor = float(item.get("oor_before", item.get("old_oor", 0.0)))
        new_oor = float(item.get("oor_after", item.get("new_oor", old_oor)))
        old_cost = float(item.get("cost_before", item.get("old_cost", 0.0)))
        new_cost = float(item.get("cost_after", item.get("new_cost", old_cost)))

        hard_before = old_oob + old_oor
        hard_after = new_oob + new_oor
        hard_improvements.append(float(hard_before - hard_after))

        metric_tradeoff = detect_metric_tradeoff_pattern(
            before_metrics={
                "cost": old_cost,
                "oob": old_oob,
                "oor": old_oor,
            },
            after_metrics={
                "cost": new_cost,
                "oob": new_oob,
                "oor": new_oor,
            },
            improve_eps=1e-6,
            worse_eps=1e-6,
        )
        metric_tradeoffs.append(metric_tradeoff)

        if use_constraint_tradeoff:
            before_values, after_values = (
                get_recent_constraint_values_from_history_item(item)
            )
            bad_calls = item.get("bad_calls", [])
            keep_calls = item.get("keep_calls", [])

            if before_values is not None and after_values is not None:
                constraint_tradeoff = detect_constraint_tradeoff_pattern(
                    before_values=before_values,
                    after_values=after_values,
                    target_calls=bad_calls,
                    protected_calls=keep_calls,
                    improve_eps=1e-6,
                    worse_eps=1e-6,
                    worse_to_improve_ratio=worse_to_improve_ratio,
                )
                constraint_tradeoffs.append(constraint_tradeoff)

    stagnant = all(abs(x) < hard_improve_eps for x in hard_improvements)

    recent_objects = [
        item.get("object", item.get("primary_obj", None))
        for item in repair_history[-same_object_rounds:]
    ]

    same_object_repeated = (
        len(recent_objects) >= same_object_rounds
        and len(set(recent_objects)) == 1
        and recent_objects[0] is not None
    )

    has_metric_tradeoff = any(x.get("has_tradeoff", False) for x in metric_tradeoffs)
    has_constraint_tradeoff = any(
        x.get("has_tradeoff", False) for x in constraint_tradeoffs
    )
    has_constraint_stagnant = any(
        x.get("stagnant", False) for x in constraint_tradeoffs
    )

    trigger = bool(
        stagnant
        or same_object_repeated
        or has_constraint_tradeoff
        or (has_constraint_stagnant and has_metric_tradeoff)
    )

    reason_flags = {
        "stagnant": bool(stagnant),
        "same_object_repeated": bool(same_object_repeated),
        "has_metric_tradeoff": bool(has_metric_tradeoff),
        "has_constraint_tradeoff": bool(has_constraint_tradeoff),
        "has_constraint_stagnant": bool(has_constraint_stagnant),
        "hard_improvements": hard_improvements,
        "recent_objects": recent_objects,
        "metric_tradeoffs": metric_tradeoffs,
        "constraint_tradeoffs": constraint_tradeoffs,
    }

    return trigger, {
        "trigger": trigger,
        "reason_flags": _safe_json_value(reason_flags),
    }


def eval_call_list(
    call_list,
    positions,
    room,
    global_context=None,
    local_context=None,
    penalty_nan=np.nan,
):
    global_context = global_context or {}
    local_context = local_context or {}

    eval_globals = {**global_context, **local_context}
    eval_env = {
        "positions": positions,
        "room": room,
    }

    values = {}

    for call in call_list:
        try:
            v = eval(call, eval_globals, eval_env)
            v = float(v)

            if np.isfinite(v):
                values[call] = v
            else:
                values[call] = penalty_nan
        except Exception:
            values[call] = penalty_nan

    return values


def make_single_object_local_objective(
    x_cur,
    room,
    obj_id,
    bad_calls,
    keep_calls,
    global_context,
    local_context,
    w_bad=10.0,
    w_keep=1.0,
    penalty_nan=1e6,
):
    x_cur = np.asarray(x_cur, dtype=float).copy()
    eval_globals = {**global_context, **local_context}

    active_bad_calls = list(bad_calls or [])
    active_keep_calls = list(keep_calls or [])

    def f_loc(x_local):
        pos = x_cur.copy()
        pos[3 * obj_id : 3 * obj_id + 3] = np.asarray(x_local, dtype=float)

        eval_env = {
            "positions": pos,
            "room": room,
        }

        bad_sum = 0.0
        keep_sum = 0.0

        for call in active_bad_calls:
            try:
                v = float(eval(call, eval_globals, eval_env))
                bad_sum += v if np.isfinite(v) else penalty_nan
            except Exception:
                bad_sum += penalty_nan

        for call in active_keep_calls:
            try:
                v = float(eval(call, eval_globals, eval_env))
                keep_sum += v if np.isfinite(v) else penalty_nan
            except Exception:
                keep_sum += penalty_nan

        return float(w_bad * bad_sum + w_keep * keep_sum)

    return f_loc


def make_single_object_bounds(x_cur, room, obj_id, margin=1.0):
    width = float(getattr(room, "width", 0.0))
    length = float(getattr(room, "length", 0.0))

    return [
        (-margin, width + margin),
        (-margin, length + margin),
        (0.0, 2.0 * np.pi),
    ]


def run_single_object_de_repair_once(
    x_cur,
    room,
    obj_id,
    bad_calls,
    keep_calls,
    global_context,
    local_context,
    wrapper_func,
    in_bounds_func,
    no_overlap_func,
    w_bad=10.0,
    w_keep=1.0,
    de_maxiter=200,
    de_popsize=15,
    de_mutation=(0.5, 1.0),
    de_recombination=0.7,
    accept_mode="hard_then_cost",
    eps=1e-6,
    seed=None,
):
    x_cur = np.asarray(x_cur, dtype=float).copy()

    all_local_calls = list(
        dict.fromkeys(list(bad_calls or []) + list(keep_calls or []))
    )

    before_bad_values = eval_call_list(
        bad_calls,
        x_cur,
        room,
        global_context=global_context,
        local_context=local_context,
    )

    before_keep_values = eval_call_list(
        keep_calls,
        x_cur,
        room,
        global_context=global_context,
        local_context=local_context,
    )

    before_all_values = eval_call_list(
        all_local_calls,
        x_cur,
        room,
        global_context=global_context,
        local_context=local_context,
    )

    old_cost = float(wrapper_func(x_cur, room))
    old_oob = float(in_bounds_func(x_cur, room))
    old_oor = float(no_overlap_func(x_cur, room))

    f_loc = make_single_object_local_objective(
        x_cur=x_cur,
        room=room,
        obj_id=obj_id,
        bad_calls=bad_calls,
        keep_calls=keep_calls,
        global_context=global_context,
        local_context=local_context,
        w_bad=w_bad,
        w_keep=w_keep,
    )

    bounds = make_single_object_bounds(x_cur, room, obj_id)

    res = differential_evolution(
        f_loc,
        bounds=bounds,
        maxiter=de_maxiter,
        popsize=de_popsize,
        mutation=de_mutation,
        recombination=de_recombination,
        polish=True,
        seed=seed,
        updating="immediate",
        workers=1,
    )

    x_try = x_cur.copy()
    x_try[3 * obj_id : 3 * obj_id + 3] = np.asarray(res.x, dtype=float)

    after_bad_values = eval_call_list(
        bad_calls,
        x_try,
        room,
        global_context=global_context,
        local_context=local_context,
    )

    after_keep_values = eval_call_list(
        keep_calls,
        x_try,
        room,
        global_context=global_context,
        local_context=local_context,
    )

    after_all_values = eval_call_list(
        all_local_calls,
        x_try,
        room,
        global_context=global_context,
        local_context=local_context,
    )

    new_cost = float(wrapper_func(x_try, room))
    new_oob = float(in_bounds_func(x_try, room))
    new_oor = float(no_overlap_func(x_try, room))

    old_hard = old_oob + old_oor
    new_hard = new_oob + new_oor

    if accept_mode == "cost":
        accepted = new_cost <= old_cost + eps
    elif accept_mode == "hard":
        accepted = new_hard <= old_hard + eps
    else:
        accepted = new_hard < old_hard - eps or (
            abs(new_hard - old_hard) <= eps and new_cost <= old_cost + eps
        )

    x_next = x_try if accepted else x_cur

    metric_tradeoff = detect_metric_tradeoff_pattern(
        before_metrics={
            "cost": old_cost,
            "oob": old_oob,
            "oor": old_oor,
        },
        after_metrics={
            "cost": new_cost,
            "oob": new_oob,
            "oor": new_oor,
        },
    )

    constraint_tradeoff = detect_constraint_tradeoff_pattern(
        before_values=before_all_values,
        after_values=after_all_values,
        target_calls=bad_calls,
        protected_calls=keep_calls,
        worse_to_improve_ratio=0.5,
    )

    record = {
        "object": int(obj_id),
        "cost_before": old_cost,
        "oob_before": old_oob,
        "oor_before": old_oor,
        "cost_after": new_cost,
        "oob_after": new_oob,
        "oor_after": new_oor,
        "old_hard": float(old_hard),
        "new_hard": float(new_hard),
        "accepted": bool(accepted),
        "bad_calls": list(bad_calls or []),
        "keep_calls": list(keep_calls or []),
        "before_bad_values": before_bad_values,
        "after_bad_values": after_bad_values,
        "before_keep_values": before_keep_values,
        "after_keep_values": after_keep_values,
        "before_all_values": before_all_values,
        "after_all_values": after_all_values,
        "bad_change_summary": summarize_constraint_value_changes(
            before_bad_values, after_bad_values
        ),
        "keep_change_summary": summarize_constraint_value_changes(
            before_keep_values, after_keep_values
        ),
        "all_change_summary": summarize_constraint_value_changes(
            before_all_values, after_all_values
        ),
        "metric_tradeoff": metric_tradeoff,
        "constraint_tradeoff": constraint_tradeoff,
        "de_success": bool(res.success),
        "de_nit": int(res.nit),
        "de_local_fun": float(res.fun),
        "x_local_result": np.asarray(res.x, dtype=float).tolist(),
    }

    return x_next, _safe_json_value(record), res


def extract_problem_object_context(report, obj_id, eps=1e-6, top_k=10):
    if report is None:
        return None

    if obj_id is None or obj_id not in report:
        return None

    info = report[obj_id]

    primary_constraints = info.get("primary_constraints", [])
    sorted_primary = sorted(
        primary_constraints,
        key=lambda x: _to_float_or_nan(x.get("value", 0.0)),
        reverse=True,
    )

    violated_primary = []
    ok_primary = []

    for item in sorted_primary:
        value = _to_float_or_nan(item.get("value", np.nan))
        call = item.get("call", "")

        if np.isfinite(value) and float(value) > eps:
            violated_primary.append(
                {
                    "call": call,
                    "value": float(value),
                    "related_objects": item.get("related_objects", []),
                }
            )
        else:
            ok_primary.append(
                {
                    "call": call,
                    "value": float(value) if np.isfinite(value) else None,
                    "related_objects": item.get("related_objects", []),
                }
            )

    basic_constraints = {}

    for k, v in info.get("constraints", {}).items():
        fv = _to_float_or_nan(v)
        basic_constraints[k] = float(fv) if np.isfinite(fv) else None

    total = _to_float_or_nan(info.get("total", 0.0))
    primary_total = _to_float_or_nan(info.get("primary_total", 0.0))

    return {
        "object_id": obj_id,
        "object_name": info.get("name", f"object_{obj_id}"),
        "total": float(total) if np.isfinite(total) else None,
        "primary_total": float(primary_total) if np.isfinite(primary_total) else None,
        "basic_constraints": basic_constraints,
        "violations": info.get("violations", []),
        "related_objects": info.get("related_objects", []),
        "related_windows": info.get("related_windows", []),
        "related_doors": info.get("related_doors", []),
        "violated_primary_constraints": violated_primary[:top_k],
        "ok_primary_constraints": ok_primary[:top_k],
    }


def extract_editable_parameters_from_call(call):
    params = {}

    for name in ["min_dist", "max_dist", "distance", "threshold"]:
        m = re.search(rf"{name}\s*=\s*([0-9.]+)", call)
        if m:
            params[name] = float(m.group(1))

    side_match = re.search(r"side\s*=\s*['\"]([^'\"]+)['\"]", call)
    if side_match:
        params["side"] = side_match.group(1)

    sides_match = re.search(r"sides\s*=\s*\[([^\]]*)\]", call)
    if sides_match:
        raw = sides_match.group(1)
        sides = re.findall(r"['\"]([^'\"]+)['\"]", raw)
        params["sides"] = sides

    fixed_type_match = re.search(r"fixed_object_type\s*=\s*['\"]([^'\"]+)['\"]", call)
    if fixed_type_match:
        params["fixed_object_type"] = fixed_type_match.group(1)

    region_match = re.search(r"region_name\s*=\s*['\"]([^'\"]+)['\"]", call)
    if region_match:
        params["region_name"] = region_match.group(1)

    return params


def extract_editable_constraint_candidates(calls, max_candidates=30):
    calls = calls or []
    candidates = []
    seen = set()

    for call in calls:
        if call in seen:
            continue

        seen.add(call)
        params = extract_editable_parameters_from_call(call)

        if len(params) == 0:
            continue

        candidates.append(
            {
                "call": call,
                "editable_parameters": params,
            }
        )

        if len(candidates) >= max_candidates:
            break

    return candidates


def compact_constraint_values(values, top_k=12, eps=1e-6):
    """Keep the largest nonzero constraint values for the replanning prompt."""
    if not isinstance(values, dict):
        return {}
    items = []
    for call, value in values.items():
        fv = _to_float_or_nan(value)
        if np.isfinite(fv) and abs(float(fv)) > eps:
            items.append((str(call), float(fv)))
    items = sorted(items, key=lambda x: abs(x[1]), reverse=True)
    return {call: value for call, value in items[:top_k]}


def compact_repair_history_item(item, top_k_values=12, eps=1e-6):
    """Return one compact repair-history item for the replanning prompt."""
    if not isinstance(item, dict):
        return {}

    compact = {
        "round": item.get("round", item.get("round_id", item.get("iter", None))),
        "object": item.get("object", item.get("primary_obj", None)),
        "accepted": bool(item.get("accepted", False)),
        "cost_before": item.get("cost_before", item.get("old_cost", None)),
        "cost_after": item.get("cost_after", item.get("new_cost", None)),
        "oob_before": item.get("oob_before", item.get("old_oob", None)),
        "oob_after": item.get("oob_after", item.get("new_oob", None)),
        "oor_before": item.get("oor_before", item.get("old_oor", None)),
        "oor_after": item.get("oor_after", item.get("new_oor", None)),
        "bad_calls": list(item.get("bad_calls", []) or []),
        "keep_calls": list(item.get("keep_calls", []) or []),
    }

    before_all_values = item.get("before_all_values", {})
    after_all_values = item.get("after_all_values", {})
    compact["before_all_values_top"] = compact_constraint_values(
        before_all_values, top_k=top_k_values, eps=eps
    )
    compact["after_all_values_top"] = compact_constraint_values(
        after_all_values, top_k=top_k_values, eps=eps
    )

    summary = item.get("all_change_summary", None)
    if isinstance(summary, dict):
        compact["all_change_summary"] = {
            "better_count": summary.get("better_count"),
            "worse_count": summary.get("worse_count"),
            "total_improvement": summary.get("total_improvement"),
            "total_worsening": summary.get("total_worsening"),
            "better": list(summary.get("better", []) or [])[:5],
            "worse": list(summary.get("worse", []) or [])[:5],
        }

    tradeoff = item.get("constraint_tradeoff", None)
    if isinstance(tradeoff, dict):
        compact["constraint_tradeoff"] = {
            "has_tradeoff": tradeoff.get("has_tradeoff"),
            "stagnant": tradeoff.get("stagnant"),
            "target_improvement": tradeoff.get("target_improvement"),
            "non_target_worsening": tradeoff.get("non_target_worsening"),
        }

    metric_tradeoff = item.get("metric_tradeoff", None)
    if isinstance(metric_tradeoff, dict):
        compact["metric_tradeoff"] = {
            "has_tradeoff": metric_tradeoff.get("has_tradeoff"),
            "num_improved": metric_tradeoff.get("num_improved"),
            "num_worsened": metric_tradeoff.get("num_worsened"),
            "total_improvement": metric_tradeoff.get("total_improvement"),
            "total_worsening": metric_tradeoff.get("total_worsening"),
        }

    return _safe_json_value(compact)


def get_recent_compact_repair_history(
    repair_history, lookback_rounds=2, top_k_values=12, eps=1e-6
):
    """Return compact entries from the most recent repair rounds."""
    return [
        compact_repair_history_item(item, top_k_values=top_k_values, eps=eps)
        for item in list(repair_history or [])[-lookback_rounds:]
    ]


def compact_global_primary_constraints(
    global_primary_constraints, eps=1e-6, max_items=12
):
    """Return summaries of currently violated global constraints."""
    compact = []
    for item in list(global_primary_constraints or []):
        if not isinstance(item, dict):
            continue
        call = item.get("call", "")
        value = _to_float_or_nan(item.get("value", 0.0))
        if np.isfinite(value) and float(value) > eps:
            compact.append({"call": str(call), "value": float(value)})
        if len(compact) >= max_items:
            break
    return _safe_json_value(compact)


def build_room_context(room, positions=None, obj_id=None, max_objects=20):
    """Return the problem object and a small set of surrounding objects."""
    objects = []
    moving_objects = getattr(room, "moving_objects", [])

    selected_ids = []

    if obj_id is not None:
        try:
            selected_ids.append(int(obj_id))
        except Exception:
            pass

    for i in range(len(moving_objects)):
        if i not in selected_ids:
            selected_ids.append(i)
        if len(selected_ids) >= max_objects:
            break

    for i in selected_ids:
        if i < 0 or i >= len(moving_objects):
            continue

        obj = moving_objects[i]

        if positions is not None and len(positions) >= 3 * i + 3:
            pos = [
                float(positions[3 * i]),
                float(positions[3 * i + 1]),
                float(positions[3 * i + 2]),
            ]
        else:
            raw_pos = getattr(obj, "position", (0.0, 0.0, 0.0))

            try:
                if len(raw_pos) == 2:
                    pos = [float(raw_pos[0]), float(raw_pos[1]), 0.0]
                else:
                    pos = [float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2])]
            except Exception:
                pos = [0.0, 0.0, 0.0]

        objects.append(
            {
                "id": int(i),
                "name": getattr(obj, "name", f"object_{i}"),
                "width": float(getattr(obj, "width", 0.0)),
                "length": float(getattr(obj, "length", 0.0)),
                "position": pos,
                "is_problem_object": bool(obj_id is not None and i == int(obj_id)),
            }
        )

    return {
        "width": float(getattr(room, "width", 0.0)),
        "length": float(getattr(room, "length", 0.0)),
        "num_moving_objects": len(moving_objects),
        "objects": objects,
    }


def build_llm_replanning_context(
    room,
    primary_function,
    report,
    global_primary_constraints,
    obj_id,
    repair_history,
    bad_calls,
    keep_calls,
    before_all_values=None,
    after_all_values=None,
    scene_description=None,
    positions=None,
    eps=1e-6,
    top_k_changes=10,
    max_function_chars=0,
    history_lookback_rounds=2,
    recent_compact_history=None,
):
    """Build the context used by the local constraint replanner."""
    bad_calls = list(bad_calls or [])
    keep_calls = list(keep_calls or [])

    obj_context = extract_problem_object_context(
        report=report,
        obj_id=obj_id,
        eps=eps,
        top_k=10,
    )

    if before_all_values is None or after_all_values is None:
        if repair_history:
            before_all_values, after_all_values = (
                get_recent_constraint_values_from_history_item(repair_history[-1])
            )

    if before_all_values is not None and after_all_values is not None:
        change_summary = summarize_constraint_value_changes(
            before_values=before_all_values,
            after_values=after_all_values,
            eps=eps,
            top_k=top_k_changes,
        )

        constraint_tradeoff = detect_constraint_tradeoff_pattern(
            before_values=before_all_values,
            after_values=after_all_values,
            target_calls=bad_calls,
            protected_calls=keep_calls,
            improve_eps=eps,
            worse_eps=eps,
            worse_to_improve_ratio=0.5,
        )
    else:
        change_summary = None
        constraint_tradeoff = None

    modifiable_calls = list(dict.fromkeys(bad_calls + keep_calls))

    if recent_compact_history is None:
        recent_compact_history = get_recent_compact_repair_history(
            repair_history=repair_history,
            lookback_rounds=history_lookback_rounds,
            top_k_values=12,
            eps=eps,
        )

    context = {
        "task": "LLM-guided replanning for single-object local constraint repair",
        "optimization_scope": "single_object_local_constraints_only",
        "scene_description": str(scene_description or "")[:800],
        "room": build_room_context(
            room,
            positions=positions,
            obj_id=obj_id,
            max_objects=20,
        ),
        "problem_object": obj_context,
        "primary_function_reference_only": (
            primary_function[:max_function_chars]
            if primary_function and max_function_chars and max_function_chars > 0
            else ""
        ),
        "do_not_modify_primary_function": True,
        "global_primary_constraints_reference_only": compact_global_primary_constraints(
            global_primary_constraints,
            eps=eps,
            max_items=12,
        ),
        "bad_calls": bad_calls,
        "keep_calls": keep_calls,
        "modifiable_calls": modifiable_calls,
        "editable_constraint_candidates": extract_editable_constraint_candidates(
            modifiable_calls,
            max_candidates=30,
        ),
        "recent_repair_history": recent_compact_history,
        "last_round_change_summary": change_summary,
        "last_round_constraint_tradeoff": constraint_tradeoff,
        "allowed_actions": [
            "relax_parameter",
            "change_side",
            "remove_conflicting_constraint",
            "keep_constraint",
        ],
        "policy": {
            "do_not_generate_coordinates": True,
            "do_not_delete_objects": True,
            "do_not_rewrite_primary_function": True,
            "only_modify_bad_calls_or_keep_calls": True,
            "prefer_single_object_repair": True,
            "prefer_minimal_constraint_change": True,
            "prefer_relaxing_distance_to_0_6_if_distance_conflict": True,
            "no_priority_based_reasoning": True,
        },
    }

    return _safe_json_value(context)


def build_llm_replanning_prompt_for_call_list(context):
    return f"""
You are a local constraint replanning module for single-object layout repair.

The optimizer only moves ONE object.
Do not generate coordinates.
Do not rewrite primary_function.
Only modify calls from modifiable_calls.

There is NO explicit constraint priority.
Do not use low-priority or high-priority reasoning.
Decide only from repair_history, bad_calls, keep_calls, and conflict/tradeoff evidence.

Allowed action types:
- relax_parameter
- change_side
- remove_conflicting_constraint
- keep_constraint

Output valid JSON only. No markdown.

Required JSON format:
{{
  "status": "replan_required" or "no_change",
  "reason": "short reason",
  "actions": [
    {{
      "type": "relax_parameter | change_side | remove_conflicting_constraint | keep_constraint",
      "old_call": "required only for relax_parameter/change_side",
      "new_call": "required only for relax_parameter/change_side",
      "call": "required only for remove_conflicting_constraint/keep_constraint",
      "reason": "short reason",
      "semantic_loss": "none | low | medium | high"
    }}
  ]
}}

Field rules:
1. For relax_parameter and change_side, output old_call and new_call.
2. For remove_conflicting_constraint and keep_constraint, output call.
3. old_call or call must exactly match one item in modifiable_calls.
4. new_call must be a complete Python call string in the same format as old_call.
5. new_call must keep positions, room, function name, and object indices unchanged.
6. relax_parameter may only change numeric parameters, such as min_dist or max_dist.
7. change_side may only change side-like arguments, such as side, sides, direction, or orientation.
8. remove_conflicting_constraint is allowed only when history/tradeoff shows repeated conflict and relaxation/side change is not suitable.
9. If uncertain, use keep_constraint.
10. Do not invent function names, object indices, keyword arguments, or incomplete calls.
11. Do not output weight.
12. Do not use the key "action"; use "type".

Examples:
{{
  "status": "replan_required",
  "reason": "The distance constraint repeatedly conflicts with local repair.",
  "actions": [
    {{
      "type": "relax_parameter",
      "old_call": "check_and_call('io_away_from', positions, room, 0, 2, min_dist=1.0)",
      "new_call": "check_and_call('io_away_from', positions, room, 0, 2, min_dist=0.6)",
      "reason": "Relaxing min_dist may reduce the conflict.",
      "semantic_loss": "low"
    }}
  ]
}}

If no safe change is possible:
{{
  "status": "no_change",
  "reason": "No safe local constraint modification is supported by the history.",
  "actions": [
    {{
      "type": "keep_constraint",
      "call": "COPY_ONE_CALL_FROM_modifiable_calls_EXACTLY",
      "reason": "No safe modification.",
      "semantic_loss": "none"
    }}
  ]
}}

Context:
{json.dumps(context, ensure_ascii=False, separators=(",", ":"))}
""".strip()


def parse_llm_replanning_plan(raw_text):
    text = strip_code_fence(raw_text)

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError("Failed to parse LLM replanning plan as JSON.")


def validate_llm_replanning_plan(plan, allowed_calls=None):
    """
    Validate LLM replanning plan.

    This version is matched with the new prompt.

    Supported action types:
    - relax_parameter
    - change_side
    - remove_conflicting_constraint
    - keep_constraint

    Removed old unsupported logic:
    - downgrade_weight
    - remove_low_priority_constraint
    - weight checking
    """

    if isinstance(plan, str):
        plan = parse_llm_replanning_plan(plan)

    if not isinstance(plan, dict):
        return False, "plan is not a dict"

    if "actions" not in plan:
        return False, "missing actions"

    if not isinstance(plan["actions"], list):
        return False, "actions is not a list"

    allowed_types = {
        "relax_parameter",
        "change_side",
        "remove_conflicting_constraint",
        "keep_constraint",
    }

    allowed_semantic_loss = {
        "none",
        "low",
        "medium",
        "high",
    }

    allowed_call_set = set(allowed_calls or [])

    for idx, action in enumerate(plan["actions"]):
        if not isinstance(action, dict):
            return False, f"action {idx} is not a dict"

        action_type = action.get("type", None)

        if action_type not in allowed_types:
            return False, f"invalid action type: {action_type}"

        if "reason" not in action or str(action.get("reason", "")).strip() == "":
            return False, f"action {idx} missing reason"

        if "semantic_loss" not in action:
            return False, f"action {idx} missing semantic_loss"

        semantic_loss = action.get("semantic_loss")

        if semantic_loss not in allowed_semantic_loss:
            return False, f"action {idx} has invalid semantic_loss: {semantic_loss}"

        if action_type in {"relax_parameter", "change_side"}:
            if "old_call" not in action or "new_call" not in action:
                return False, f"action {idx} missing old_call or new_call"

            old_call = action.get("old_call")
            new_call = action.get("new_call")

            if not isinstance(old_call, str) or old_call.strip() == "":
                return False, f"action {idx} old_call is empty or not a string"

            if not isinstance(new_call, str) or new_call.strip() == "":
                return False, f"action {idx} new_call is empty or not a string"

            if allowed_call_set and old_call not in allowed_call_set:
                return False, f"action {idx} old_call is not in local call lists"

            if "positions" not in new_call or "room" not in new_call:
                return False, f"action {idx} new_call must preserve positions and room"

            if action_type == "relax_parameter":
                if "(" not in new_call or ")" not in new_call:
                    return False, f"action {idx} new_call is not a complete call"

            if action_type == "change_side":
                if "(" not in new_call or ")" not in new_call:
                    return False, f"action {idx} new_call is not a complete call"

        elif action_type in {"remove_conflicting_constraint", "keep_constraint"}:
            if "call" not in action:
                return False, f"action {idx} missing call"

            call = action.get("call")

            if not isinstance(call, str) or call.strip() == "":
                return False, f"action {idx} call is empty or not a string"

            if allowed_call_set and call not in allowed_call_set:
                return False, f"action {idx} call is not in local call lists"

    return True, "ok"


def apply_llm_replanning_plan_to_call_lists(
    bad_calls,
    keep_calls,
    plan,
    preserve_order=True,
    strict_validate=True,
):
    """
    Apply LLM replanning plan to local bad_calls / keep_calls.

    This version is matched with the new prompt.

    Supported action types:
    - relax_parameter
    - change_side
    - remove_conflicting_constraint
    - keep_constraint

    Removed old unsupported logic:
    - downgrade_weight
    - remove_low_priority_constraint
    - per-call weight modification

    Important:
    This function does not use priority labels.
    A constraint can only be removed when the LLM returns
    remove_conflicting_constraint.
    """

    if isinstance(plan, str):
        plan = parse_llm_replanning_plan(plan)

    bad_calls = list(bad_calls or [])
    keep_calls = list(keep_calls or [])
    allowed_calls = list(dict.fromkeys(bad_calls + keep_calls))

    if strict_validate:
        ok, msg = validate_llm_replanning_plan(
            plan,
            allowed_calls=allowed_calls,
        )
    else:
        ok, msg = validate_llm_replanning_plan(
            plan,
            allowed_calls=None,
        )

    if not ok:
        raise ValueError(f"Invalid LLM replanning plan: {msg}")

    modified_bad_calls = list(bad_calls)
    modified_keep_calls = list(keep_calls)

    kept = []
    relaxed = []
    side_changed = []
    removed_conflicting = []
    failed = []

    def replace_call_in_list(call_list, old_call, new_call):
        found = False
        out = []

        for c in call_list:
            if c == old_call:
                out.append(new_call)
                found = True
            else:
                out.append(c)

        return out, found

    def remove_call_from_list(call_list, target_call):
        found = False
        out = []

        for c in call_list:
            if c == target_call:
                found = True
                continue
            out.append(c)

        return out, found

    for action in plan.get("actions", []):
        action_type = action.get("type")

        if action_type == "relax_parameter":
            old_call = action["old_call"]
            new_call = action["new_call"]

            modified_bad_calls, found_bad = replace_call_in_list(
                modified_bad_calls,
                old_call,
                new_call,
            )

            modified_keep_calls, found_keep = replace_call_in_list(
                modified_keep_calls,
                old_call,
                new_call,
            )

            if found_bad or found_keep:
                relaxed.append(
                    {
                        "type": action_type,
                        "old_call": old_call,
                        "new_call": new_call,
                        "in_bad_calls": found_bad,
                        "in_keep_calls": found_keep,
                        "reason": action.get("reason", ""),
                        "semantic_loss": action.get("semantic_loss", ""),
                    }
                )
            else:
                failed.append(
                    {
                        "type": action_type,
                        "call": old_call,
                        "reason": "old_call not found in local call lists",
                    }
                )

        elif action_type == "change_side":
            old_call = action["old_call"]
            new_call = action["new_call"]

            modified_bad_calls, found_bad = replace_call_in_list(
                modified_bad_calls,
                old_call,
                new_call,
            )

            modified_keep_calls, found_keep = replace_call_in_list(
                modified_keep_calls,
                old_call,
                new_call,
            )

            if found_bad or found_keep:
                side_changed.append(
                    {
                        "type": action_type,
                        "old_call": old_call,
                        "new_call": new_call,
                        "in_bad_calls": found_bad,
                        "in_keep_calls": found_keep,
                        "reason": action.get("reason", ""),
                        "semantic_loss": action.get("semantic_loss", ""),
                    }
                )
            else:
                failed.append(
                    {
                        "type": action_type,
                        "call": old_call,
                        "reason": "old_call not found in local call lists",
                    }
                )

        elif action_type == "remove_conflicting_constraint":
            call = action["call"]

            modified_bad_calls, found_bad = remove_call_from_list(
                modified_bad_calls,
                call,
            )

            modified_keep_calls, found_keep = remove_call_from_list(
                modified_keep_calls,
                call,
            )

            if found_bad or found_keep:
                removed_conflicting.append(
                    {
                        "type": action_type,
                        "call": call,
                        "in_bad_calls": found_bad,
                        "in_keep_calls": found_keep,
                        "reason": action.get("reason", ""),
                        "semantic_loss": action.get("semantic_loss", ""),
                    }
                )
            else:
                failed.append(
                    {
                        "type": action_type,
                        "call": call,
                        "reason": "call not found in local call lists",
                    }
                )

        elif action_type == "keep_constraint":
            kept.append(
                {
                    "type": action_type,
                    "call": action.get("call", ""),
                    "reason": action.get("reason", ""),
                    "semantic_loss": action.get("semantic_loss", ""),
                }
            )

        else:
            failed.append(
                {
                    "type": action_type,
                    "action": action,
                    "reason": "unsupported action type",
                }
            )

    modified_bad_calls = list(dict.fromkeys(modified_bad_calls))
    modified_keep_calls = list(dict.fromkeys(modified_keep_calls))

    if preserve_order:
        modified_repair_calls = []
        seen = set()

        for c in modified_bad_calls + modified_keep_calls:
            if c not in seen:
                modified_repair_calls.append(c)
                seen.add(c)
    else:
        modified_repair_calls = modified_bad_calls + modified_keep_calls

    change_record = {
        "original_bad_calls": bad_calls,
        "original_keep_calls": keep_calls,
        "modified_bad_calls": modified_bad_calls,
        "modified_keep_calls": modified_keep_calls,
        "modified_repair_calls": modified_repair_calls,
        "kept": kept,
        "relaxed": relaxed,
        "side_changed": side_changed,
        "removed_conflicting": removed_conflicting,
        "failed": failed,
        "raw_plan": plan,
    }

    return (
        modified_bad_calls,
        modified_keep_calls,
        modified_repair_calls,
        _safe_json_value(change_record),
    )


def post_chat_with_retry(
    url,
    headers,
    messages,
    model,
    temperature=0.0,
    max_tokens=1200,
    max_retries=6,
    base_wait=1.0,
    verbose=True,
):
    """Request an OpenAI-compatible chat completion with retries."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_error = None

    for attempt in range(max_retries):
        try:
            response = requests.post(
                url=url,
                headers=headers,
                json=payload,
                timeout=120,
            )

            if response.status_code == 200:
                return response.json()

            last_error = RuntimeError(response.text)

            if response.status_code in [429, 500, 502, 503, 504]:
                wait = min(base_wait * (2**attempt), 60.0)

                if verbose:
                    print(
                        f"[post_chat_with_retry] status={response.status_code}, "
                        f"attempt={attempt + 1}/{max_retries}, wait={wait:.1f}s"
                    )
                    print(response.text[:1000])

                time.sleep(wait)
                continue

            raise RuntimeError(
                f"Chat request failed: status={response.status_code}, body={response.text}"
            )

        except Exception as e:
            last_error = e
            wait = min(base_wait * (2**attempt), 60.0)

            if verbose:
                print(
                    f"[post_chat_with_retry] exception attempt={attempt + 1}/{max_retries}, "
                    f"wait={wait:.1f}s"
                )
                print(repr(e))

            time.sleep(wait)

    raise RuntimeError(
        f"post_chat_with_retry failed after {max_retries} retries: {repr(last_error)}"
    )


def call_llm_replanner(
    client,
    model,
    context,
    temperature=0.0,
    max_tokens=1200,
    url=None,
    headers=None,
    max_retries=6,
    base_wait=1.0,
    verbose=True,
):
    """Call the replanner through an SDK client or HTTP endpoint."""
    prompt = build_llm_replanning_prompt_for_call_list(context)

    if url is not None and headers is not None:
        response = post_chat_with_retry(
            url=url,
            headers=headers,
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            base_wait=base_wait,
            verbose=verbose,
        )
        raw_text = response["choices"][0]["message"]["content"]
    else:
        if client is None:
            raise ValueError("Either client or url/headers must be provided.")

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        raw_text = response.choices[0].message.content

    plan = parse_llm_replanning_plan(raw_text)
    return plan, raw_text, prompt


def maybe_replan_local_calls_with_llm(
    client,
    model,
    room,
    primary_function,
    report,
    global_primary_constraints,
    obj_id,
    repair_history,
    bad_calls,
    keep_calls,
    positions,
    scene_description=None,
    eps=1e-6,
    temperature=0.0,
    max_tokens=1200,
    verbose=True,
    history_lookback_rounds=2,
    url=None,
    headers=None,
    max_retries=6,
    base_wait=1.0,
):
    """Replan local constraint calls when repeated repair attempts stall."""
    trigger, trigger_info = should_trigger_llm_replanning(
        repair_history=repair_history,
        min_rounds=3,
        hard_improve_eps=1e-4,
        same_object_rounds=3,
        use_constraint_tradeoff=True,
        worse_to_improve_ratio=0.5,
    )

    if verbose:
        print("\n========== LLM Replanning Trigger Check ==========")
        print(json.dumps(trigger_info, ensure_ascii=False, indent=2))
        print("trigger =", trigger)
        print("==================================================\n")

    if not trigger:
        return {
            "triggered": False,
            "bad_calls": bad_calls,
            "keep_calls": keep_calls,
            "repair_calls": list(
                dict.fromkeys(list(bad_calls or []) + list(keep_calls or []))
            ),
            "trigger_info": trigger_info,
            "context": None,
            "plan": None,
            "raw_text": None,
            "prompt": None,
            "change_record": None,
        }

    before_all_values, after_all_values = None, None

    if repair_history:
        before_all_values, after_all_values = (
            get_recent_constraint_values_from_history_item(repair_history[-1])
        )

    recent_compact_history = get_recent_compact_repair_history(
        repair_history=repair_history,
        lookback_rounds=history_lookback_rounds,
        top_k_values=12,
        eps=eps,
    )

    context = build_llm_replanning_context(
        room=room,
        primary_function=primary_function,
        report=report,
        global_primary_constraints=global_primary_constraints,
        obj_id=obj_id,
        repair_history=repair_history,
        bad_calls=bad_calls,
        keep_calls=keep_calls,
        before_all_values=before_all_values,
        after_all_values=after_all_values,
        scene_description=scene_description,
        positions=positions,
        eps=eps,
        max_function_chars=0,
        history_lookback_rounds=history_lookback_rounds,
        recent_compact_history=recent_compact_history,
    )

    plan, raw_text, prompt = call_llm_replanner(
        client=client,
        model=model,
        context=context,
        temperature=temperature,
        max_tokens=max_tokens,
        url=url,
        headers=headers,
        max_retries=max_retries,
        base_wait=base_wait,
        verbose=verbose,
    )

    modified_bad_calls, modified_keep_calls, modified_repair_calls, change_record = (
        apply_llm_replanning_plan_to_call_lists(
            bad_calls=bad_calls,
            keep_calls=keep_calls,
            plan=plan,
            preserve_order=True,
            strict_validate=True,
        )
    )

    if verbose:
        print("\n========== LLM Replanning Plan ==========")
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        print("\n========== Modified Local Calls ==========")
        for c in modified_repair_calls:
            print(c)
        print("=========================================\n")

    return {
        "triggered": True,
        "bad_calls": modified_bad_calls,
        "keep_calls": modified_keep_calls,
        "repair_calls": modified_repair_calls,
        "trigger_info": trigger_info,
        "context": context,
        "plan": plan,
        "raw_text": raw_text,
        "prompt": prompt,
        "change_record": change_record,
    }


def save_repair_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_safe_json_value(obj), f, ensure_ascii=False, indent=2)
