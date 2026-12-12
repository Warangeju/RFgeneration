import ast
import copy
import json
import os
import re
import time

import numpy as np
import requests

EMBEDDING_MODEL = "text-embedding-3-large"
client = None


def set_embedding_client(openai_client):
    global client
    client = openai_client


def normalize_text(text):
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def unique_keep_order(items):
    seen = set()
    out = []
    for x in items:
        if isinstance(x, (dict, list)):
            key = json.dumps(x, ensure_ascii=False, sort_keys=True)
        else:
            key = str(x)
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


def strip_code_fence(text):
    if text is None:
        return ""
    text = text.strip()
    if text.startswith("```json"):
        text = text[len("```json") :].strip()
    elif text.startswith("```python"):
        text = text[len("```python") :].strip()
    elif text.startswith("```"):
        text = text[len("```") :].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    return text


def _normalized_identifier(text):
    """Normalize an object label for resolving accidental LLM *_index names."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def sanitize_compiled_constraint_call(
    call,
    current_object_index,
    related_index_by_name=None,
    require_prefix=None,
):
    """Return an executable constraint call or ``None``.

    LLMs occasionally emit placeholders such as ``seating_index`` even though
    the prompt supplies literal indices.  Such a name is evaluated before
    ``check_and_call`` can handle an error and therefore crashes DE.  Resolve a
    placeholder only when its target is unambiguous; otherwise reject the call
    instead of allowing a runtime NameError.
    """
    if not call:
        return None
    text = strip_code_fence(str(call)).strip().rstrip(";")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        print(f"[secondary compiler] dropped invalid Python call: {text}")
        return None
    if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Name):
        print(f"[secondary compiler] dropped non-call output: {text}")
        return None
    function_name = tree.body.func.id
    if require_prefix and not function_name.startswith(require_prefix):
        print(f"[secondary compiler] dropped wrong function family: {text}")
        return None

    name_map = {
        _normalized_identifier(name): int(index)
        for name, index in (related_index_by_name or {}).items()
    }
    unique_related = sorted(set(name_map.values()))
    unresolved = []

    class IndexResolver(ast.NodeTransformer):
        def visit_Call(self, node):
            # The function identifier is code, not a runtime argument name.
            node.args = [self.visit(arg) for arg in node.args]
            for keyword in node.keywords:
                keyword.value = self.visit(keyword.value)
            return node

        def visit_Name(self, node):
            if node.id in {"positions", "room", "True", "False", "None"}:
                return node
            if not node.id.endswith("_index"):
                unresolved.append(node.id)
                return node
            if node.id == "object_index":
                return ast.copy_location(ast.Constant(int(current_object_index)), node)
            stem = _normalized_identifier(node.id[:-6])
            matches = [
                idx
                for name, idx in name_map.items()
                if stem and (stem in name or name in stem)
            ]
            matches = sorted(set(matches))
            if len(matches) == 1:
                return ast.copy_location(ast.Constant(matches[0]), node)
            if len(unique_related) == 1:
                return ast.copy_location(ast.Constant(unique_related[0]), node)
            # An individual call can only refer to its current object.
            if function_name.startswith("ind_"):
                return ast.copy_location(ast.Constant(int(current_object_index)), node)
            unresolved.append(node.id)
            return node

    tree = IndexResolver().visit(tree)
    ast.fix_missing_locations(tree)
    if unresolved:
        print(f"[secondary compiler] dropped unresolved names {unresolved}: {text}")
        return None
    sanitized = ast.unparse(tree.body)
    if sanitized != text:
        print(f"[secondary compiler] normalized: {text} -> {sanitized}")
    return sanitized


def post_chat_with_retry(
    url,
    headers,
    messages,
    model="gpt-4o",
    temperature=0.0,
    max_tokens=300,
    max_retries=6,
    base_wait=1.0,
    verbose=True,
):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for attempt in range(max_retries):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=float(os.environ.get("RFGENERATION_HTTP_TIMEOUT", "180")),
            )
        except requests.exceptions.RequestException as exc:
            wait_time = base_wait * (2**attempt)
            if verbose:
                print(
                    f"Secondary API network error ({type(exc).__name__}); "
                    f"retrying in {wait_time:.1f}s ..."
                )
            if attempt + 1 < max_retries:
                time.sleep(wait_time)
                continue
            if verbose:
                print("Secondary API retries exhausted:", repr(exc))
            return None
        if response.status_code == 200:
            return response
        if response.status_code == 429:
            wait_time = base_wait * (2**attempt)
            if verbose:
                print(f"Rate limit hit, retrying in {wait_time:.1f}s ...")
            time.sleep(wait_time)
            continue
        if verbose:
            print("Request failed:", response.text)
        return None
    if verbose:
        print("Max retries exceeded.")
    return None


def get_embedding(text, model=EMBEDDING_MODEL):
    if client is None:
        raise RuntimeError(
            "OpenAI embedding client is not set. Call set_embedding_client(client) first."
        )
    response = client.embeddings.create(model=model, input=text)
    return response.data[0].embedding


def cosine_similarity(a, b):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def retrieve_top_k_by_embedding(
    query_text, embedded_cards, model=EMBEDDING_MODEL, top_k=5
):
    query_emb = get_embedding(query_text, model=model)
    scored = []
    for card in embedded_cards:
        score = cosine_similarity(query_emb, card["embedding"])
        scored.append((score, card))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:top_k]]


def clean_name(text):
    if text is None:
        return ""
    text = normalize_text(text)
    text = text.replace("(", " ").replace(")", " ")
    text = text.replace(":", " ").replace("/", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9\s_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_distance_m(text):
    txt = normalize_text(text)
    mm = re.search(r"(\d+(?:\.\d+)?)\s*mm\b", txt)
    if mm:
        return float(mm.group(1)) / 1000.0
    cm = re.search(r"(\d+(?:\.\d+)?)\s*cm\b", txt)
    if cm:
        return float(cm.group(1)) / 100.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*m\b", txt)
    if m:
        return float(m.group(1))
    return None


def extract_fixed_object_type(text):
    txt = normalize_text(text)
    alias_map = {
        "power outlet": "socket",
        "outlet": "socket",
        "plug": "socket",
        "socket": "socket",
        "windows": "window",
        "window": "window",
        "doors": "door",
        "door": "door",
        "wall": "wall",
    }
    for k, v in alias_map.items():
        if k in txt:
            return v
    return None


def make_candidate_summary(cards):
    summary = []
    for c in cards:
        summary.append(
            {
                "function": c.get("function"),
                "meaning": c.get("meaning"),
                "phrases": c.get("phrases"),
                "args": c.get("args"),
            }
        )
    return summary


def extract_related_objects_mixed(
    constraint_text,
    current_object_id,
    primary_objects,
    secondary_objects,
    current_object_name=None,
):
    txt = clean_name(constraint_text)
    txt_tokens = set(txt.split())
    all_objects = list(primary_objects) + list(secondary_objects)
    related = []
    for obj in all_objects:
        if not isinstance(obj, dict):
            continue
        obj_name = str(obj.get("object_name", "")).strip()
        obj_id = obj.get("object_id")
        if obj_id == current_object_id:
            continue
        obj_clean = clean_name(obj_name)
        if not obj_clean:
            continue
        if obj_clean in txt:
            related.append({"object_name": obj_name, "object_id": obj_id})
            continue
        obj_tokens = set(obj_clean.split())
        if len(obj_tokens) > 0 and len(obj_tokens & txt_tokens) == len(obj_tokens):
            related.append({"object_name": obj_name, "object_id": obj_id})
    out = []
    seen = set()
    for x in related:
        key = (x["object_name"], x["object_id"])
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


"""
Utilities for extracting secondary-object region constraints and converting them
into layout optimization function-call strings.
"""


def extract_secondary_region_info(object_creations, list_region_names):
    secondary_region_info = []

    for i, region_name in enumerate(list_region_names):
        try:
            block = object_creations[i + 1]
        except Exception:
            print(
                f"Failed to access object_creations[{i + 1}] for region: {region_name}"
            )
            continue

        lines = [
            x.strip() for x in str(block).split("\n") if "create_moving_object" in x
        ]

        for line in lines:
            try:
                obj_index = int(line.split(", ")[-1].split(")")[0])
                secondary_region_info.append((obj_index, region_name))
            except Exception:
                print("Failed to parse secondary region line:", line)

    return secondary_region_info


def build_secondary_region_calls(secondary_region_info):
    calls = []

    for obj_index, region_name in secondary_region_info:
        if region_name is None:
            continue

        calls.append(
            f"ind_in_region(positions, room, {obj_index}, region_name='{region_name}')"
        )

    return calls


def build_secondary_region_calls_from_objects(object_creations, list_region_names):
    secondary_region_info = extract_secondary_region_info(
        object_creations=object_creations, list_region_names=list_region_names
    )

    secondary_region_calls = build_secondary_region_calls(
        secondary_region_info=secondary_region_info
    )

    return secondary_region_info, secondary_region_calls


def build_object_instances(object_names, object_indices):
    return [
        {"object_name": str(name).strip(), "object_id": idx}
        for name, idx in zip(object_names, object_indices)
    ]


def _normalize_object_instances(objects, object_indices=None):
    if not isinstance(objects, list):
        return []

    if len(objects) > 0 and isinstance(objects[0], dict):
        out = []
        for i, obj in enumerate(objects):
            object_name = obj.get("object_name", obj.get("name"))
            object_id = obj.get("object_id", obj.get("id", i))
            if object_name is None:
                continue
            out.append(
                {"object_name": str(object_name).strip(), "object_id": object_id}
            )
        return out

    if object_indices is not None:
        return build_object_instances(objects, object_indices)

    return [
        {"object_name": str(name).strip(), "object_id": i}
        for i, name in enumerate(objects)
    ]


def canonicalize_object_instance(raw_object_name, raw_object_id, object_instances):
    if raw_object_id is not None:
        for obj in object_instances:
            if obj.get("object_id") == raw_object_id:
                return {
                    "object_name": obj["object_name"],
                    "object_id": obj["object_id"],
                }

    if raw_object_name is None:
        return None

    raw_name = str(raw_object_name).strip().lower()
    candidates = []

    for obj in object_instances:
        obj_name = str(obj.get("object_name", "")).strip().lower()
        if obj_name == raw_name:
            candidates.append(obj)

    if len(candidates) == 1:
        return {
            "object_name": candidates[0]["object_name"],
            "object_id": candidates[0]["object_id"],
        }

    return None


def semantic_parse_secondary_ind_constraints(
    raw_text,
    secondary_objects,
    url,
    headers,
    secondary_object_indices=None,
    model="gpt-4o",
    max_tokens=1500,
    max_retries=6,
    verbose=True,
):
    secondary_object_instances = _normalize_object_instances(
        secondary_objects, secondary_object_indices
    )

    prompt = f"""Extract secondary-object individual constraints from the following natural-language description.

Important:
If there are multiple instances of the same object type, they must be treated as different objects.
Use the provided object_id to distinguish them.
Do not assume that identical object types share the same constraints.

Known secondary object instances in the current scene:
{json.dumps(secondary_object_instances, ensure_ascii=False, indent=2)}

Input text:
{raw_text}

Return a JSON array.
Each element should describe one secondary object instance and contain:
- object_name: the corresponding object type from the known secondary object list
- object_id: the exact instance id from the known secondary object list
- constraints: a list of individual constraints for that object instance

Rules:
- Do not invent objects or constraints.
- Map object names and object_id only to the provided secondary object instance list.
- Keep different instances of the same object type separate.
- Group constraints by object instance, not just by object type.
- Keep each constraint as a short clear sentence.
- Remove duplicates.
- Output raw JSON only.
- No markdown fences.
"""

    response = post_chat_with_retry(
        url=url,
        headers=headers,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=max_retries,
        verbose=verbose,
    )

    if response is None:
        print("semantic_parse_secondary_ind_constraints failed after retries.")
        return []

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])

    try:
        data = json.loads(content)
    except Exception as e:
        print("Failed to parse secondary ind JSON:")
        print(content)
        print("Error:", e)
        return []

    if not isinstance(data, list):
        print("Failed to parse secondary ind JSON:")
        print(content)
        print("Error: output is not a JSON array")
        return []

    groups = []
    for item in data:
        if not isinstance(item, dict):
            continue

        raw_object = item.get("object_name")
        raw_object_id = item.get("object_id")
        constraints = item.get("constraints", [])

        obj = canonicalize_object_instance(
            raw_object_name=raw_object,
            raw_object_id=raw_object_id,
            object_instances=secondary_object_instances,
        )
        if obj is None:
            continue

        if not isinstance(constraints, list):
            constraints = [constraints]

        constraints = [str(x).strip() for x in constraints if str(x).strip()]
        constraints = unique_keep_order(constraints)
        if not constraints:
            continue

        groups.append(
            {
                "object_name": obj["object_name"],
                "object_id": obj["object_id"],
                "constraints": constraints,
            }
        )

    merged = {}
    for g in groups:
        key = g["object_id"]
        if key not in merged:
            merged[key] = {
                "object_name": g["object_name"],
                "object_id": g["object_id"],
                "constraints": [],
            }
        merged[key]["constraints"].extend(g["constraints"])

    out = []
    for _, v in merged.items():
        v["constraints"] = unique_keep_order(v["constraints"])
        out.append(v)

    return out


def semantic_parse_secondary_io_constraints(
    raw_text,
    secondary_objects,
    primary_objects,
    url,
    headers,
    secondary_object_indices=None,
    primary_object_indices=None,
    model="gpt-4o",
    max_tokens=1500,
    max_retries=6,
    verbose=True,
):
    secondary_object_instances = _normalize_object_instances(
        secondary_objects, secondary_object_indices
    )
    primary_object_instances = _normalize_object_instances(
        primary_objects, primary_object_indices
    )

    prompt = f"""Extract secondary-object relational constraints from the following natural-language description.

Important:
If there are multiple instances of the same object type, they must be treated as different objects.
Use the provided object_id to distinguish them.
Do not assume that identical object types share the same constraints.

Known secondary object instances in the current scene:
{json.dumps(secondary_object_instances, ensure_ascii=False, indent=2)}

Known primary object instances in the current scene:
{json.dumps(primary_object_instances, ensure_ascii=False, indent=2)}

Input text:
{raw_text}

Return a JSON array.
Each element should contain:
- object_name: the secondary object type that is being constrained
- object_id: the exact instance id from the provided secondary object instance list
- constraints: a list of relational constraints for that object instance

Rules:
- object_name and object_id must map only to the provided secondary object instance list.
- Constraints may mention either primary or secondary objects.
- Do not invent objects or constraints.
- Keep different instances of the same object type separate.
- Group constraints by object instance, not just by object type.
- Keep each constraint as a short clear sentence.
- Remove duplicates.
- Output raw JSON only.
- No markdown fences.
"""

    response = post_chat_with_retry(
        url=url,
        headers=headers,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=max_retries,
        verbose=verbose,
    )

    if response is None:
        print("semantic_parse_secondary_io_constraints failed after retries.")
        return []

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])

    try:
        data = json.loads(content)
    except Exception as e:
        print("Failed to parse secondary io JSON:")
        print(content)
        print("Error:", e)
        return []

    if not isinstance(data, list):
        print("Failed to parse secondary io JSON:")
        print(content)
        print("Error: output is not a JSON array")
        return []

    groups = []
    for item in data:
        if not isinstance(item, dict):
            continue

        raw_object = item.get("object_name")
        raw_object_id = item.get("object_id")
        constraints = item.get("constraints", [])

        obj = canonicalize_object_instance(
            raw_object_name=raw_object,
            raw_object_id=raw_object_id,
            object_instances=secondary_object_instances,
        )
        if obj is None:
            continue

        if not isinstance(constraints, list):
            constraints = [constraints]

        constraints = [str(x).strip() for x in constraints if str(x).strip()]
        constraints = unique_keep_order(constraints)
        if not constraints:
            continue

        groups.append(
            {
                "object_name": obj["object_name"],
                "object_id": obj["object_id"],
                "constraints": constraints,
            }
        )

    merged = {}
    for g in groups:
        key = g["object_id"]
        if key not in merged:
            merged[key] = {
                "object_name": g["object_name"],
                "object_id": g["object_id"],
                "constraints": [],
            }
        merged[key]["constraints"].extend(g["constraints"])

    out = []
    for _, v in merged.items():
        v["constraints"] = unique_keep_order(v["constraints"])
        out.append(v)

    return out


def compile_single_secondary_ind_constraint(
    constraint_text,
    object_name,
    object_index,
    top_candidates,
    room_name,
    secondary_objects,
    secondary_object_indices,
    primary_objects,
    primary_object_indices,
    file_contents2,
    url,
    headers,
    model="gpt-4o",
    max_tokens=120,
    max_retries=6,
):
    candidate_summary = make_candidate_summary(top_candidates)

    secondary_object_instances = _normalize_object_instances(
        secondary_objects, secondary_object_indices
    )
    primary_object_instances = _normalize_object_instances(
        primary_objects, primary_object_indices
    )

    hint_bundle = {
        "object_index": object_index,
        "fixed_object_type": extract_fixed_object_type(constraint_text),
        "distance_m": extract_distance_m(constraint_text),
    }

    prompt = f"""You are compiling one secondary-object individual constraint into exactly one Python function call.

Important:
- Different instances of the same object type are different objects.
- Use object_index as the unique identity of the current object.
- Do not confuse two objects with the same object_name.

Room name: {room_name}

Secondary object instances:
{json.dumps(secondary_object_instances, ensure_ascii=False, indent=2)}

Primary object instances:
{json.dumps(primary_object_instances, ensure_ascii=False, indent=2)}

Current secondary object_name: {object_name}
Current secondary object_index: {object_index}
Constraint: {constraint_text}

Retrieved candidate functions:
{json.dumps(candidate_summary, ensure_ascii=False, indent=2)}

Suggested hints:
{json.dumps(hint_bundle, ensure_ascii=False, indent=2)}

Relevant function script:
{file_contents2}

Instructions:
- Use the retrieved candidate functions as the candidate set.
- This is a secondary-object individual / fixed-object / optional region constraint.
- If the constraint explicitly means the object should belong to a region, you may output ind_in_region(...) if appropriate.
- Otherwise prefer the best matching ind_ function.
- Use the current object_index as the target object identity.
- Every object index in the output must be a literal integer. Never emit a
  variable or placeholder such as object_index, chair_index, or seating_index.
- Use the function docstrings and the constraint meaning to decide the final correct arguments.
- Output exactly one raw function call.
- The function must start with ind_.
- Do not define any function.
- Do not output explanations.
- Output only the function call.
"""

    response = post_chat_with_retry(
        url=url,
        headers=headers,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=max_retries,
        verbose=True,
    )

    if response is None:
        print("compile_single_secondary_ind_constraint failed after retries.")
        return None

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])
    lines = [x.strip() for x in content.split("\n") if x.strip()]
    raw_call = lines[0] if lines else None
    return sanitize_compiled_constraint_call(
        raw_call,
        current_object_index=object_index,
        require_prefix="ind_",
    )


def compile_single_secondary_io_constraint(
    constraint_text,
    object_name,
    object_index,
    related_objects,
    mixed_object_index_map,
    top_candidates,
    room_name,
    region_names,
    secondary_objects,
    secondary_object_indices,
    primary_objects,
    primary_object_indices,
    file_contents3,
    file_contents2,
    url,
    headers,
    model="gpt-4o",
    max_tokens=120,
    max_retries=6,
):
    candidate_summary = make_candidate_summary(top_candidates)
    related_indices = {}
    for obj in related_objects:
        obj_name = str(obj["object_name"]).strip()
        obj_id = obj["object_id"]
        related_indices[f"{obj_name}#{obj_id}"] = mixed_object_index_map.get(
            (obj_name, obj_id), obj_id
        )

    secondary_object_instances = _normalize_object_instances(
        secondary_objects, secondary_object_indices
    )
    primary_object_instances = _normalize_object_instances(
        primary_objects, primary_object_indices
    )

    hint_bundle = {
        "object1_index": object_index,
        "related_objects": related_objects,
        "related_indices": related_indices,
        "distance_m": extract_distance_m(constraint_text),
    }

    prompt = f"""You are compiling one secondary-object relational constraint into exactly one Python function call.

Important:
- Different instances of the same object type are different objects.
- Use object_index as the unique identity of the current object.
- Do not confuse two objects with the same object_name.

Room name: {room_name}
Region names: {region_names}

Secondary object instances:
{json.dumps(secondary_object_instances, ensure_ascii=False, indent=2)}

Primary object instances:
{json.dumps(primary_object_instances, ensure_ascii=False, indent=2)}

Current secondary object_name: {object_name}
Current secondary object_index: {object_index}
Constraint: {constraint_text}

Related objects inferred from the constraint:
{json.dumps(related_objects, ensure_ascii=False, indent=2)}

Retrieved candidate functions:
{json.dumps(candidate_summary, ensure_ascii=False, indent=2)}

Suggested hints:
{json.dumps(hint_bundle, ensure_ascii=False, indent=2)}

Relevant function scripts:
{file_contents3}

{file_contents2}

Instructions:
- Use the retrieved candidate functions as the candidate set.
- This is a secondary-object relational constraint.
- The relation may be between secondary and primary objects, or between two secondary objects.
- Prefer io_ functions if the relation is clearly object-to-object.
- Use the current secondary object as object1_index unless the constraint clearly requires otherwise.
- When selecting another object, use its mapped index from related_indices.
- Every object index in the output must be a literal integer. Never emit a
  variable or placeholder such as object_index, chair_index, or seating_index.
- Use the function docstrings and the constraint meaning to decide the final correct arguments.
- Output exactly one raw function call.
- The function must start with io_.
- Do not define any function.
- Do not output explanations.
- Output only the function call.
"""

    response = post_chat_with_retry(
        url=url,
        headers=headers,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=max_retries,
        verbose=True,
    )

    if response is None:
        print("compile_single_secondary_io_constraint failed after retries.")
        return None

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])
    lines = [x.strip() for x in content.split("\n") if x.strip()]
    raw_call = lines[0] if lines else None
    related_index_by_name = {}
    for item in related_objects:
        name = str(item.get("object_name", "")).strip()
        item_id = item.get("object_id")
        mapped = mixed_object_index_map.get((name, item_id), item_id)
        if mapped is not None:
            related_index_by_name[name] = int(mapped)
    return sanitize_compiled_constraint_call(
        raw_call,
        current_object_index=object_index,
        related_index_by_name=related_index_by_name,
        require_prefix="io_",
    )


def build_secondary_coverage_report(ind_groups, io_groups, ind_calls_map, io_calls_map):
    report = []

    for group in ind_groups:
        obj_name = group["object_name"]
        obj_id = group.get("object_id")
        for cons in group["constraints"]:
            key = ("ind", obj_id, cons)
            report.append(
                {
                    "channel": "s_ind",
                    "object_name": obj_name,
                    "object_id": obj_id,
                    "constraint": cons,
                    "call": ind_calls_map.get(key),
                    "covered": ind_calls_map.get(key) is not None,
                }
            )

    for group in io_groups:
        obj_name = group["object_name"]
        obj_id = group.get("object_id")
        for cons in group["constraints"]:
            key = ("io", obj_id, cons)
            report.append(
                {
                    "channel": "s_io",
                    "object_name": obj_name,
                    "object_id": obj_id,
                    "constraint": cons,
                    "call": io_calls_map.get(key),
                    "covered": io_calls_map.get(key) is not None,
                }
            )

    return report


def analyze_coverage_report(coverage_report, verbose=True):
    detailed_report = coverage_report
    uncovered_items = [x for x in coverage_report if not x["covered"]]

    total_constraints = len(coverage_report)
    covered_constraints = sum(1 for x in coverage_report if x["covered"])
    uncovered_constraints = total_constraints - covered_constraints
    coverage_rate = (
        covered_constraints / total_constraints if total_constraints > 0 else 0.0
    )

    summary = {
        "total_constraints": total_constraints,
        "covered_constraints": covered_constraints,
        "uncovered_constraints": uncovered_constraints,
        "coverage_rate": coverage_rate,
    }

    if verbose:
        print("===== COVERAGE DETAILS =====")
        print(json.dumps(detailed_report, ensure_ascii=False, indent=2))
        print("\n===== COVERAGE SUMMARY =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    return {
        "detailed_report": detailed_report,
        "summary": summary,
        "uncovered_items": uncovered_items,
    }


def get_secondary_function_calls_rag(
    s_ind_cons,
    s_io_cons,
    embedded_fixed_cards,
    embedded_inter_cards,
    room_name,
    region_names,
    primary_objects,
    primary_object_indices,
    secondary_objects,
    secondary_object_indices,
    file_contents2,
    file_contents3,
    url,
    headers,
    top_k=5,
    model="gpt-4o",
    max_tokens=120,
    max_retries=6,
    request_interval=1.0,
    keep_region_call=True,
    verbose=True,
    secondary_region_info=None,
):
    secondary_object_instances = build_object_instances(
        secondary_objects, secondary_object_indices
    )
    primary_object_instances = build_object_instances(
        primary_objects, primary_object_indices
    )

    mixed_object_index_map = {}
    for name, idx in zip(primary_objects, primary_object_indices):
        mixed_object_index_map[(str(name).strip(), idx)] = idx
    for name, idx in zip(secondary_objects, secondary_object_indices):
        mixed_object_index_map[(str(name).strip(), idx)] = idx

    ind_groups = semantic_parse_secondary_ind_constraints(
        raw_text=s_ind_cons,
        secondary_objects=secondary_object_instances,
        url=url,
        headers=headers,
        model=model,
        max_tokens=1500,
        max_retries=max_retries,
        verbose=verbose,
    )

    io_groups = semantic_parse_secondary_io_constraints(
        raw_text=s_io_cons,
        secondary_objects=secondary_object_instances,
        primary_objects=primary_object_instances,
        url=url,
        headers=headers,
        model=model,
        max_tokens=1500,
        max_retries=max_retries,
        verbose=verbose,
    )

    ind_calls = []
    ind_calls_map = {}

    for group in ind_groups:
        obj_name = group["object_name"]
        obj_id = group["object_id"]
        obj_index = obj_id

        for cons in group["constraints"]:
            top_candidates = retrieve_top_k_by_embedding(
                cons, embedded_fixed_cards, top_k=top_k
            )

            call = compile_single_secondary_ind_constraint(
                constraint_text=cons,
                object_name=obj_name,
                object_index=obj_index,
                top_candidates=top_candidates,
                room_name=room_name,
                secondary_objects=secondary_object_instances,
                secondary_object_indices=secondary_object_indices,
                primary_objects=primary_object_instances,
                primary_object_indices=primary_object_indices,
                file_contents2=file_contents2,
                url=url,
                headers=headers,
                model=model,
                max_tokens=max_tokens,
                max_retries=max_retries,
            )

            key = ("ind", obj_id, cons)
            ind_calls_map[key] = call

            if call:
                ind_calls.append(call)

            time.sleep(request_interval)

    io_calls = []
    io_calls_map = {}

    for group in io_groups:
        obj_name = group["object_name"]
        obj_id = group["object_id"]
        obj_index = obj_id

        for cons in group["constraints"]:
            related_objects = extract_related_objects_mixed(
                constraint_text=cons,
                current_object_id=obj_id,
                primary_objects=primary_object_instances,
                secondary_objects=secondary_object_instances,
            )

            top_candidates = retrieve_top_k_by_embedding(
                cons, embedded_inter_cards, top_k=top_k
            )

            call = compile_single_secondary_io_constraint(
                constraint_text=cons,
                object_name=obj_name,
                object_index=obj_index,
                related_objects=related_objects,
                mixed_object_index_map=mixed_object_index_map,
                top_candidates=top_candidates,
                room_name=room_name,
                region_names=region_names,
                secondary_objects=secondary_object_instances,
                secondary_object_indices=secondary_object_indices,
                primary_objects=primary_object_instances,
                primary_object_indices=primary_object_indices,
                file_contents2=file_contents2,
                file_contents3=file_contents3,
                url=url,
                headers=headers,
                model=model,
                max_tokens=max_tokens,
                max_retries=max_retries,
            )

            key = ("io", obj_id, cons)
            io_calls_map[key] = call

            if call:
                io_calls.append(call)

            time.sleep(request_interval)

    region_calls = []
    if secondary_region_info:
        # Region membership is known exactly from the object-creation calls.
        # Do not retain an LLM-invented ind_in_region call (for example
        # "seating area" when the actual region is "reading").  Such a call
        # is evaluated thousands of times by DE and both pollutes stdout and
        # adds a meaningless penalty.  The canonical calls built below cover
        # every secondary object using the room's real region names.
        ind_calls = [call for call in ind_calls if "ind_in_region" not in call]
        region_calls = build_secondary_region_calls(
            secondary_region_info=secondary_region_info
        )

    all_calls = unique_keep_order(ind_calls + io_calls + region_calls)

    lines = []
    lines.append("def optimize_secondary_objects(positions, room):")
    lines.append("    output = 0")

    for call in all_calls:
        if (not keep_region_call) and ("ind_in_region" in call):
            continue
        lines.append(f"    output += {call}")

    lines.append("    output += wall_attraction(positions, room)")
    lines.append("    output += in_bounds(positions, room)")
    lines.append("    output += no_overlap(positions, room)")
    lines.append("    output += aligned(positions, room)")
    lines.append("    output += 10*balanced(positions, room)")
    lines.append("    return output")

    rewritten = []
    for line in lines:
        if "output += ind_" in line or "output += io_" in line:
            fn = line.split("output +=")[1].strip().split("(")[0]
            args = line.split("(", 1)[1].rsplit(")", 1)[0]
            rewritten.append(f"    output += check_and_call('{fn}', {args})")
        else:
            rewritten.append(line)

    secondary_function = "\n".join(rewritten)

    secondary_coverage_report = build_secondary_coverage_report(
        ind_groups, io_groups, ind_calls_map, io_calls_map
    )

    return secondary_function, secondary_coverage_report


class _ConstantNameSubstituter(ast.NodeTransformer):
    def __init__(self, name, value):
        self.name = name
        self.value = value

    def visit_Name(self, node):
        if node.id == self.name and isinstance(node.ctx, ast.Load):
            return ast.copy_location(ast.Constant(value=self.value), node)
        return node


def normalize_generated_optimizer(source):
    """Validate generated optimizer code and expand finite range loops."""
    text = str(source).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:python)?\s*|\s*```$", "", text, flags=re.I)
    tree = ast.parse(text)

    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != "optimize_secondary_objects":
        raise ValueError("Expected exactly one optimize_secondary_objects function")

    function = functions[0]
    normalized_body = []
    for statement in function.body:
        if not isinstance(statement, ast.For):
            normalized_body.append(statement)
            continue
        if not isinstance(statement.target, ast.Name):
            raise ValueError("Generated loop target must be a simple name")
        call = statement.iter
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Name)
            or call.func.id != "range"
        ):
            raise ValueError(
                "Only finite range(...) loops are allowed in generated constraints"
            )
        args = []
        for arg in call.args:
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, int):
                raise ValueError("range(...) arguments must be integer constants")
            args.append(arg.value)
        values = list(range(*args))
        if len(values) > 100:
            raise ValueError("Generated constraint loop is too large")
        for value in values:
            for child in statement.body:
                expanded = copy.deepcopy(child)
                expanded = _ConstantNameSubstituter(statement.target.id, value).visit(
                    expanded
                )
                normalized_body.append(ast.fix_missing_locations(expanded))

    function.body = normalized_body
    normalized = ast.unparse(ast.fix_missing_locations(tree))
    compile(normalized, "<secondary optimizer>", "exec")
    return normalized
