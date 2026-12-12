import json
import re
from typing import Any, Dict, List, Optional


def unique_keep_order(items: List[str]) -> List[str]:
    """
    Remove duplicates while preserving order.
    """
    out: List[str] = []
    seen = set()
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def load_constraint_metadata(json_path: str) -> Dict[str, Dict[str, Any]]:
    """
    Load the unified constraint metadata json file.

    Args:
        json_path: path to constraint_metadata.json

    Returns:
        dict of function metadata
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_function_name_from_call(call_str: str) -> Optional[str]:
    """
    Extract function name from a call string.

    Examples:
        "ind_accessible(positions, room, 0, sides=['left'])"
            -> "ind_accessible"

        "check_and_call('io_near', positions, room, 1, 0)"
            -> "io_near"

        "10*balanced(positions, room)"
            -> "balanced"
    """
    if not call_str:
        return None

    call_str = call_str.strip()

    # check_and_call('xxx', ...)
    m_check = re.search(r"check_and_call\(\s*['\"]([^'\"]+)['\"]", call_str)
    if m_check:
        return m_check.group(1)

    # weighted direct function call: 10*balanced(...)
    m_weighted = re.match(
        r"^\s*(\d+(?:\.\d+)?)\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", call_str
    )
    if m_weighted:
        return m_weighted.group(2)

    # direct function call: xxx(...)
    m_direct = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", call_str)
    if m_direct:
        return m_direct.group(1)

    return None


def extract_function_names_from_calls(candidate_calls: List[str]) -> List[str]:
    """
    Extract unique function names from a list of call strings, preserving order.
    """
    fn_names: List[str] = []
    seen = set()

    for call in candidate_calls:
        fn = extract_function_name_from_call(call)
        if fn and fn not in seen:
            fn_names.append(fn)
            seen.add(fn)

    return fn_names


def get_relevant_constraint_entries(
    candidate_calls: List[str], constraint_metadata: Dict[str, Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """
    Select only the metadata entries relevant to the current scene's candidate calls.
    """
    fn_names = extract_function_names_from_calls(candidate_calls)

    relevant: Dict[str, Dict[str, Any]] = {}
    for fn in fn_names:
        if fn in constraint_metadata:
            relevant[fn] = constraint_metadata[fn]

    return relevant


def compress_relevant_metadata_for_prompt(
    relevant_metadata: Dict[str, Dict[str, Any]],
) -> str:
    """
    Convert relevant metadata into a compact readable string.
    This is kept mainly for debugging / inspection.
    """
    lines: List[str] = []

    for fn, meta in relevant_metadata.items():
        line = (
            f"{fn} | "
            f"priority={meta.get('priority', 'unknown')} | "
            f"relaxable={meta.get('relaxable', 'unknown')}"
        )

        if meta.get("type"):
            line += f" | type={meta['type']}"
        if meta.get("category"):
            line += f" | category={meta['category']}"
        if meta.get("note"):
            line += f" | note={meta['note']}"

        lines.append(line)

    return "\n".join(lines)


def _get_priority(meta: Dict[str, Any]) -> str:
    return str(meta.get("priority", "")).strip().lower()


def _get_relaxable(meta: Dict[str, Any]) -> str:
    return str(meta.get("relaxable", "")).strip().lower()


def _is_hard_constraint(meta: Dict[str, Any]) -> bool:
    """
    Hard constraints are determined only by real metadata fields.
    """
    priority = _get_priority(meta)
    relaxable = _get_relaxable(meta)

    if priority == "highest":
        return True

    if priority == "high" and relaxable == "no":
        return True

    return False


def _is_preference_constraint(meta: Dict[str, Any]) -> bool:
    """
    Preference constraints are the lower-priority ones.
    """
    priority = _get_priority(meta)
    relaxable = _get_relaxable(meta)

    if priority == "low":
        return True

    if priority == "low_to_medium" and relaxable == "yes":
        return True

    return False


def decompose_constraints_by_metadata(
    candidate_calls: List[str], relevant_metadata: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Decompose current scene constraints into three phases using metadata only.

    Returns:
        {
            "hard_locked_constraints": [...],
            "phases": [
                {... feasibility ...},
                {... functional ...},
                {... preference ...}
            ],
            "global_notes": "..."
        }
    """
    hard_locked_constraints: List[str] = []

    phase1 = {
        "phase_name": "feasibility",
        "objective": "Satisfy the highest-priority non-relaxable constraints first.",
        "constraints": [],
        "relaxable_constraints": [],
        "acceptance_rules": [
            "Phase-1 constraints must be preserved in all later stages."
        ],
    }

    phase2 = {
        "phase_name": "functional",
        "objective": "Satisfy medium/high-priority functional constraints without breaking phase 1.",
        "constraints": [],
        "relaxable_constraints": [],
        "acceptance_rules": [
            "Phase-2 constraints must not violate phase-1 constraints."
        ],
    }

    phase3 = {
        "phase_name": "preference",
        "objective": "Optimize low-priority or relaxable constraints after the core layout is stable.",
        "constraints": [],
        "relaxable_constraints": [],
        "acceptance_rules": [
            "Phase-3 constraints must not violate phase-1 or critical phase-2 constraints."
        ],
    }

    for call in candidate_calls:
        fn = extract_function_name_from_call(call)
        meta = relevant_metadata.get(fn)

        # Unknown functions default to functional
        if meta is None:
            phase2["constraints"].append(call)
            continue

        relaxable = _get_relaxable(meta)

        if _is_hard_constraint(meta):
            hard_locked_constraints.append(call)
            phase1["constraints"].append(call)

        elif _is_preference_constraint(meta):
            phase3["constraints"].append(call)
            if relaxable in {"yes", "sometimes"}:
                phase3["relaxable_constraints"].append(call)

        else:
            phase2["constraints"].append(call)
            if relaxable in {"yes", "sometimes"}:
                phase2["relaxable_constraints"].append(call)

    return {
        "hard_locked_constraints": unique_keep_order(hard_locked_constraints),
        "phases": [phase1, phase2, phase3],
        "global_notes": "Priority plan derived directly from metadata priority and relaxable fields.",
    }


def get_background_global_calls(
    include_wall_attraction: bool = True,
    include_in_bounds: bool = True,
    include_no_overlap: bool = True,
    include_aligned: bool = True,
    include_balanced: bool = True,
    balanced_weight: float = 10.0,
) -> List[str]:
    """
    Build the background global constraints explicitly.

    Default behavior matches your current primary optimization style.
    """
    calls: List[str] = []

    if include_wall_attraction:
        calls.append("wall_attraction(positions, room)")
    if include_in_bounds:
        calls.append("in_bounds(positions, room)")
    if include_no_overlap:
        calls.append("no_overlap(positions, room)")
    if include_aligned:
        calls.append("aligned(positions, room)")
    if include_balanced:
        if balanced_weight == 1 or balanced_weight == 1.0:
            calls.append("balanced(positions, room)")
        else:
            calls.append(f"{balanced_weight}*balanced(positions, room)")

    return calls


def rewrite_call_as_check_and_call(call: str) -> str:
    """
    Rewrite direct ind_/io_ calls to check_and_call(...).
    Global calls remain unchanged.
    """
    fn = extract_function_name_from_call(call)
    if fn is None:
        return call

    if fn.startswith("ind_") or fn.startswith("io_"):
        args = call.split("(", 1)[1].rsplit(")", 1)[0]
        return f"check_and_call('{fn}', {args})"

    return call


def build_phase_function_code(
    phase_name: str,
    phase_calls: List[str],
    background_global_calls: Optional[List[str]] = None,
    add_return: bool = True,
    prefix: str = "optimize_primary",
) -> str:
    """
    Build a single phase optimization function code string.

    Objective structure:
        output = 0
        + background_global_calls
        + phase_calls
    """
    func_name = f"{prefix}_{phase_name}"
    background_global_calls = background_global_calls or []

    all_calls = unique_keep_order(background_global_calls + phase_calls)

    lines: List[str] = []
    lines.append(f"def {func_name}(positions, room):")
    lines.append("    output = 0")

    for call in all_calls:
        rewritten = rewrite_call_as_check_and_call(call)
        lines.append(f"    output += {rewritten}")

    if add_return:
        lines.append("    return output")

    return "\n".join(lines)


def build_progressive_functions_from_plan(
    priority_plan: Dict[str, Any],
    background_global_calls: Optional[List[str]] = None,
    prefix: str = "optimize_primary",
) -> Dict[str, str]:
    """
    Build non-cumulative phase functions.

    feasibility  -> background + phase1
    functional   -> background + phase2
    preference   -> background + phase3
    """
    phase_code_map: Dict[str, str] = {}
    background_global_calls = background_global_calls or []

    for phase in priority_plan.get("phases", []):
        phase_name = phase["phase_name"]
        phase_calls = phase.get("constraints", [])

        phase_code_map[phase_name] = build_phase_function_code(
            phase_name=phase_name,
            phase_calls=phase_calls,
            background_global_calls=background_global_calls,
            add_return=True,
            prefix=prefix,
        )

    return phase_code_map


def build_cumulative_progressive_functions_from_plan(
    priority_plan: Dict[str, Any],
    background_global_calls: Optional[List[str]] = None,
    prefix: str = "optimize_primary",
) -> Dict[str, str]:
    """
    Build cumulative phase functions.

    feasibility -> background + phase1
    functional  -> background + phase1 + phase2
    preference  -> background + phase1 + phase2 + phase3

    This is usually more suitable for progressive optimization.
    """
    background_global_calls = background_global_calls or []
    phases = priority_plan.get("phases", [])

    cumulative_calls: List[str] = []
    cumulative_code_map: Dict[str, str] = {}

    for phase in phases:
        phase_name = phase["phase_name"]

        for call in phase.get("constraints", []):
            if call not in cumulative_calls:
                cumulative_calls.append(call)

        cumulative_code_map[phase_name] = build_phase_function_code(
            phase_name=phase_name,
            phase_calls=cumulative_calls,
            background_global_calls=background_global_calls,
            add_return=True,
            prefix=prefix,
        )

    return cumulative_code_map


def build_progressive_plan_from_metadata(
    all_calls: List[str],
    constraint_metadata_path: str,
) -> Dict[str, Any]:
    """
    Build the progressive plan directly from:
    - current scene calls
    - constraint metadata json
    """
    constraint_metadata = load_constraint_metadata(constraint_metadata_path)

    relevant_metadata = get_relevant_constraint_entries(
        candidate_calls=all_calls, constraint_metadata=constraint_metadata
    )

    relevant_metadata_text = compress_relevant_metadata_for_prompt(
        relevant_metadata=relevant_metadata
    )

    priority_plan = decompose_constraints_by_metadata(
        candidate_calls=all_calls, relevant_metadata=relevant_metadata
    )

    return {
        "all_calls": all_calls,
        "relevant_metadata": relevant_metadata,
        "relevant_metadata_text": relevant_metadata_text,
        "priority_plan": priority_plan,
    }


def build_primary_progressive_solver_outputs(
    all_calls: List[str],
    constraint_metadata_path: str,
    background_global_calls: Optional[List[str]] = None,
    prefix: str = "optimize_primary",
) -> Dict[str, Any]:
    """
    High-level wrapper for current primary-stage usage.

    Args:
        all_calls:
            Current object-level constraint calls generated by your coding stage.
            Usually these are the ind_/io_ calls before adding global constraints.

        constraint_metadata_path:
            Path to constraint_metadata.json

        background_global_calls:
            Explicitly provided global background constraints.
            If None, use the current default style:
                wall_attraction + in_bounds + no_overlap + aligned + 10*balanced

        prefix:
            Prefix for generated function names

    Returns:
        {
            "all_calls": [...],
            "relevant_metadata": {...},
            "relevant_metadata_text": "...",
            "priority_plan": {...},
            "background_global_calls": [...],
            "phase_functions": {...},
            "cumulative_phase_functions": {...},
        }
    """
    plan_bundle = build_progressive_plan_from_metadata(
        all_calls=all_calls,
        constraint_metadata_path=constraint_metadata_path,
    )

    if background_global_calls is None:
        background_global_calls = get_background_global_calls()

    phase_functions = build_progressive_functions_from_plan(
        priority_plan=plan_bundle["priority_plan"],
        background_global_calls=background_global_calls,
        prefix=prefix,
    )

    cumulative_phase_functions = build_cumulative_progressive_functions_from_plan(
        priority_plan=plan_bundle["priority_plan"],
        background_global_calls=background_global_calls,
        prefix=prefix,
    )

    return {
        "all_calls": plan_bundle["all_calls"],
        "relevant_metadata": plan_bundle["relevant_metadata"],
        "relevant_metadata_text": plan_bundle["relevant_metadata_text"],
        "priority_plan": plan_bundle["priority_plan"],
        "background_global_calls": background_global_calls,
        "phase_functions": phase_functions,
        "cumulative_phase_functions": cumulative_phase_functions,
    }
