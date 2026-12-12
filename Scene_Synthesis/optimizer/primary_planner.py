import json
import os
import re
import time
from pathlib import Path

import numpy as np
import requests


# Retrieval and constraint compilation.

# Register local constraint functions for check_and_call.

EMBEDDING_MODEL = "text-embedding-3-large"


_HERE = Path(__file__).resolve().parent
_CARDS = _HERE.parent / "BlankConstraints"
FIXED_EMBEDDED_PATH = globals().get(
    "FIXED_EMBEDDED_PATH", str(_CARDS / "fixed_function_cards_embedded.json")
)
INTER_EMBEDDED_PATH = globals().get(
    "INTER_EMBEDDED_PATH", str(_CARDS / "inter_function_cards_embedded.json")
)
FIXED_MAPPING_PATH = globals().get("FIXED_MAPPING_PATH", str(_CARDS / "mapping.json"))
INTER_MAPPING_PATH = globals().get(
    "INTER_MAPPING_PATH", str(_CARDS / "Intermapping.json")
)
client = globals().get("client", None)


def set_embedding_client(client):
    global EMBEDDING_CLIENT
    EMBEDDING_CLIENT = client


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _entries_from_mapping_data(data):
    entries = []

    if isinstance(data, list):
        raw_entries = data
    elif isinstance(data, dict):
        if "function" in data or "func" in data or "name" in data:
            raw_entries = [data]
        else:
            raw_entries = []
            for key, value in data.items():
                if isinstance(value, dict):
                    item = dict(value)
                    item.setdefault("function", key)
                    raw_entries.append(item)
                else:
                    raw_entries.append({"function": key, "meaning": value})
    else:
        raw_entries = []

    for item in raw_entries:
        if not isinstance(item, dict):
            continue

        func = (
            item.get("function")
            or item.get("func")
            or item.get("name")
            or item.get("constraint")
        )
        meaning = (
            item.get("meaning") or item.get("description") or item.get("desc") or ""
        )
        phrases = (
            item.get("phrases")
            or item.get("phrase")
            or item.get("examples")
            or item.get("keywords")
            or []
        )
        args = item.get("args") or item.get("arguments") or item.get("parameters") or {}

        if isinstance(phrases, str):
            phrases = [phrases]
        if phrases is None:
            phrases = []

        entries.append(
            {
                "function": str(func).strip() if func is not None else "",
                "meaning": meaning,
                "phrases": phrases,
                "args": args,
                "raw": item,
            }
        )

    return entries


def _card_text(card):
    parts = [
        f"function: {card.get('function', '')}",
        f"meaning: {card.get('meaning', '')}",
        "phrases: " + "; ".join(map(str, card.get("phrases", []))),
        "args: " + json.dumps(card.get("args", {}), ensure_ascii=False),
    ]
    return "\n".join(parts)


def build_retrieval_cards_from_mapping(mapping_path):
    data = load_json(mapping_path)
    entries = _entries_from_mapping_data(data)
    cards = []

    for idx, entry in enumerate(entries):
        card = {
            "id": idx,
            "function": entry["function"],
            "meaning": entry["meaning"],
            "phrases": entry["phrases"],
            "args": entry["args"],
            "source_path": mapping_path,
            "raw": entry.get("raw", {}),
        }
        card["text"] = _card_text(card)
        cards.append(card)

    return cards


def embed_retrieval_cards(cards, model=EMBEDDING_MODEL, verbose=True):
    embedded = []

    for idx, card in enumerate(cards):
        new_card = dict(card)
        new_card["embedding"] = get_embedding(
            new_card.get("text", _card_text(new_card)), model=model
        )
        embedded.append(new_card)

        if verbose:
            print(f"embedded {idx + 1}/{len(cards)}: {new_card.get('function', '')}")

    return embedded


def build_and_save_retrieval_databases(
    fixed_mapping_path=str(_CARDS / "fixed_function_cards.json"),
    inter_mapping_path=str(_CARDS / "inter_function_cards.json"),
    fixed_embedded_path=str(_CARDS / "fixed_function_cards_embedded.json"),
    inter_embedded_path=str(_CARDS / "inter_function_cards_embedded.json"),
    model=EMBEDDING_MODEL,
    verbose=True,
):
    if fixed_mapping_path is None:
        fixed_mapping_path = FIXED_MAPPING_PATH
    if inter_mapping_path is None:
        inter_mapping_path = INTER_MAPPING_PATH
    if fixed_embedded_path is None:
        fixed_embedded_path = FIXED_EMBEDDED_PATH
    if inter_embedded_path is None:
        inter_embedded_path = INTER_EMBEDDED_PATH

    if verbose:
        print("Building fixed-object retrieval cards from:", fixed_mapping_path)

    fixed_cards = build_retrieval_cards_from_mapping(fixed_mapping_path)
    embedded_fixed_cards = embed_retrieval_cards(
        fixed_cards, model=model, verbose=verbose
    )
    save_json(embedded_fixed_cards, fixed_embedded_path)

    if verbose:
        print("Saved embedded fixed cards to:", fixed_embedded_path)
        print("Building inter-object retrieval cards from:", inter_mapping_path)

    inter_cards = build_retrieval_cards_from_mapping(inter_mapping_path)
    embedded_inter_cards = embed_retrieval_cards(
        inter_cards, model=model, verbose=verbose
    )
    save_json(embedded_inter_cards, inter_embedded_path)

    if verbose:
        print("Saved embedded inter cards to:", inter_embedded_path)
        print("built embedded fixed cards:", len(embedded_fixed_cards))
        print("built embedded inter cards:", len(embedded_inter_cards))

    return embedded_fixed_cards, embedded_inter_cards


def load_or_build_retrieval_databases(
    fixed_embedded_path=str(_CARDS / "fixed_function_cards_embedded.json"),
    inter_embedded_path=str(_CARDS / "inter_function_cards_embedded.json"),
    fixed_mapping_path=str(_CARDS / "fixed_function_cards.json"),
    inter_mapping_path=str(_CARDS / "inter_function_cards.json"),
    use_cache=True,
    build_if_missing=True,
    force_rebuild=False,
    model=EMBEDDING_MODEL,
    verbose=True,
):
    if fixed_embedded_path is None:
        fixed_embedded_path = FIXED_EMBEDDED_PATH
    if inter_embedded_path is None:
        inter_embedded_path = INTER_EMBEDDED_PATH
    if fixed_mapping_path is None:
        fixed_mapping_path = FIXED_MAPPING_PATH
    if inter_mapping_path is None:
        inter_mapping_path = INTER_MAPPING_PATH

    fixed_exists = os.path.exists(fixed_embedded_path)
    inter_exists = os.path.exists(inter_embedded_path)

    if use_cache and (not force_rebuild) and fixed_exists and inter_exists:
        embedded_fixed_cards = load_json(fixed_embedded_path)
        embedded_inter_cards = load_json(inter_embedded_path)

        if verbose:
            print("Loaded existing embedded databases.")
            print("loaded embedded fixed cards:", len(embedded_fixed_cards))
            print("loaded embedded inter cards:", len(embedded_inter_cards))

        return embedded_fixed_cards, embedded_inter_cards

    if not build_if_missing and not force_rebuild:
        missing = []
        if not fixed_exists:
            missing.append(fixed_embedded_path)
        if not inter_exists:
            missing.append(inter_embedded_path)
        raise FileNotFoundError(
            "Embedded databases not found and build_if_missing=False: "
            + ", ".join(missing)
        )

    if verbose:
        if force_rebuild:
            print("force_rebuild=True. Rebuilding embedded databases...")
        else:
            print("Embedded databases not found. Building now...")

    return build_and_save_retrieval_databases(
        fixed_mapping_path=fixed_mapping_path,
        inter_mapping_path=inter_mapping_path,
        fixed_embedded_path=fixed_embedded_path,
        inter_embedded_path=inter_embedded_path,
        model=model,
        verbose=verbose,
    )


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


def clean_name(text):
    if text is None:
        return ""
    text = normalize_text(text)
    text = text.replace("(", " ").replace(")", " ")
    text = text.replace(":", " ")
    text = text.replace("/", " ")
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9\s_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def canonicalize_name(raw_name, allowed_names):
    """Map a raw name to the names allowed by the current scene."""
    if raw_name is None:
        return None

    raw_clean = clean_name(raw_name)
    if not raw_clean:
        return None

    # Match normalized names first.
    for name in allowed_names:
        if clean_name(name) == raw_clean:
            return name

    # Match names by containment.
    candidates = []
    for name in allowed_names:
        name_clean = clean_name(name)
        if raw_clean in name_clean or name_clean in raw_clean:
            candidates.append(name)

    if len(candidates) == 1:
        return candidates[0]

    # Match the largest token overlap.
    raw_tokens = set(raw_clean.split())
    best_name = None
    best_score = 0

    for name in allowed_names:
        name_clean = clean_name(name)
        name_tokens = set(name_clean.split())
        score = len(raw_tokens & name_tokens)
        if score > best_score:
            best_score = score
            best_name = name

    if best_score > 0:
        return best_name

    return None


def post_chat_with_retry(
    url,
    headers,
    messages,
    model="gpt-4o",
    temperature=0.0,
    max_tokens=80,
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
                timeout=180,
            )
        except requests.RequestException as exc:
            wait_time = base_wait * (2**attempt)
            if verbose:
                print(
                    f"Request transport error ({type(exc).__name__}), "
                    f"attempt {attempt + 1}/{max_retries}; "
                    f"retrying in {wait_time:.1f}s ..."
                )
            if attempt + 1 < max_retries:
                time.sleep(wait_time)
                continue
            if verbose:
                print(f"Max retries exceeded: {type(exc).__name__}: {exc}")
            return None

        if response.status_code == 200:
            return response

        if response.status_code == 429:
            wait_time = base_wait * (2**attempt)
            if verbose:
                print(f"Rate limit hit, retrying in {wait_time:.1f}s ...")
            time.sleep(wait_time)
            continue

        if response.status_code in {408, 500, 502, 503, 504}:
            wait_time = base_wait * (2**attempt)
            if verbose:
                print(
                    f"HTTP {response.status_code}, attempt "
                    f"{attempt + 1}/{max_retries}; "
                    f"retrying in {wait_time:.1f}s ..."
                )
            if attempt + 1 < max_retries:
                time.sleep(wait_time)
                continue

        if verbose:
            print("Request failed:", response.text)
        return None

    if verbose:
        print("Max retries exceeded.")
    return None


def get_embedding(text, client=None, model=EMBEDDING_MODEL):
    """
    Unified embedding function.

    Supports:
    1. get_embedding(text, client=client, model=model)
    2. get_embedding(text, client, model=model)
    3. set_embedding_client(client) first, then get_embedding(text, model=model)
    """
    if client is None:
        client = EMBEDDING_CLIENT

    if client is None:
        raise ValueError(
            "Embedding client is None. Please pass client=client or call set_embedding_client(client) first."
        )

    if not isinstance(text, str):
        text = str(text)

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
    query_text, embedded_cards, client=None, model=EMBEDDING_MODEL, top_k=5
):
    query_emb = get_embedding(query_text, client=client, model=model)

    scored = []

    for card in embedded_cards:
        card_emb = card.get("embedding", None)
        if card_emb is None:
            continue

        score = cosine_similarity(query_emb, card_emb)
        scored.append((score, card))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [card for score, card in scored[:top_k]]


def semantic_parse_primary_ind_constraints(
    raw_text,
    primary_objects,
    url,
    headers,
    model="gpt-4o",
    max_tokens=1500,
    max_retries=6,
    verbose=True,
):
    """
    Returns:
    [
      {
        "object_name": "...",
        "constraints": ["...", "..."]
      },
      ...
    ]
    """
    prompt = f"""Extract primary-object individual/fixed-object constraints from the following natural-language description.

Known primary objects in the current scene:
{json.dumps(primary_objects, ensure_ascii=False, indent=2)}

Input text:
{raw_text}

Return a JSON array.
Each element should contain:
- object_name: the corresponding object from the known primary object list
- constraints: a list of individual/fixed-object constraints for that object

Rules:
- The input text has no fixed format.
- Do not invent objects or constraints.
- Map object names only to the provided primary object list.
- Group constraints by object.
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
        print("semantic_parse_primary_ind_constraints failed after retries.")
        return []

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])

    try:
        data = json.loads(content)
    except Exception as e:
        print("Failed to parse primary ind JSON:")
        print(content)
        print("Error:", e)
        return []

    groups = []
    for item in data:
        raw_object = item.get("object_name")
        constraints = item.get("constraints", [])

        object_name = canonicalize_name(raw_object, primary_objects)
        if object_name is None:
            continue

        constraints = [str(x).strip() for x in constraints if str(x).strip()]
        constraints = unique_keep_order(constraints)
        if not constraints:
            continue

        groups.append({"object_name": object_name, "constraints": constraints})

    merged = {}
    for g in groups:
        key = g["object_name"]
        if key not in merged:
            merged[key] = {"object_name": g["object_name"], "constraints": []}
        merged[key]["constraints"].extend(g["constraints"])

    out = []
    for _, v in merged.items():
        v["constraints"] = unique_keep_order(v["constraints"])
        out.append(v)

    return out


def semantic_parse_primary_io_constraints(
    raw_text,
    primary_objects,
    url,
    headers,
    model="gpt-4o",
    max_tokens=1500,
    max_retries=6,
    verbose=True,
):
    """
    Returns:
    [
      {
        "object_name": "...",
        "constraints": ["...", "..."]
      },
      ...
    ]
    """
    prompt = f"""Extract primary-object relational constraints from the following natural-language description.

Known primary objects in the current scene:
{json.dumps(primary_objects, ensure_ascii=False, indent=2)}

Input text:
{raw_text}

Return a JSON array.
Each element should contain:
- object_name: the primary object that is being constrained
- constraints: a list of relational constraints for that object

Rules:
- The input text has no fixed format.
- object_name must map only to the provided primary object list.
- Constraints may mention only objects from the provided primary object list.
- Do not invent objects or constraints.
- Group constraints by object.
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
        print("semantic_parse_primary_io_constraints failed after retries.")
        return []

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])

    try:
        data = json.loads(content)
    except Exception as e:
        print("Failed to parse primary io JSON:")
        print(content)
        print("Error:", e)
        return []

    groups = []
    for item in data:
        raw_object = item.get("object_name")
        constraints = item.get("constraints", [])

        object_name = canonicalize_name(raw_object, primary_objects)
        if object_name is None:
            continue

        constraints = [str(x).strip() for x in constraints if str(x).strip()]
        constraints = unique_keep_order(constraints)
        if not constraints:
            continue

        groups.append({"object_name": object_name, "constraints": constraints})

    merged = {}
    for g in groups:
        key = g["object_name"]
        if key not in merged:
            merged[key] = {"object_name": g["object_name"], "constraints": []}
        merged[key]["constraints"].extend(g["constraints"])

    out = []
    for _, v in merged.items():
        v["constraints"] = unique_keep_order(v["constraints"])
        out.append(v)

    return out


def build_object_index_map(primary_objects, primary_object_indices):
    return {
        primary_objects[i]: primary_object_indices[i]
        for i in range(len(primary_objects))
    }


def get_object_index(obj_name, obj_map):
    if obj_name is None:
        return None

    for k, v in obj_map.items():
        if normalize_text(k) == normalize_text(obj_name):
            return v

    canonical = canonicalize_name(obj_name, list(obj_map.keys()))
    if canonical is not None:
        return obj_map[canonical]

    return None


def extract_related_objects(constraint_text, current_object, object_names):
    """Find related objects in the current primary object list."""
    txt = clean_name(constraint_text)
    related = []

    for obj in object_names:
        if normalize_text(obj) == normalize_text(current_object):
            continue

        obj_clean = clean_name(obj)
        if not obj_clean:
            continue

        if obj_clean in txt:
            related.append(obj)
            continue

        obj_tokens = set(obj_clean.split())
        txt_tokens = set(txt.split())
        if len(obj_tokens) > 0 and len(obj_tokens & txt_tokens) == len(obj_tokens):
            related.append(obj)

    return unique_keep_order(related)


def extract_distance_m(text):
    txt = normalize_text(text)

    mm = re.search(r"(\d+(?:\.\d+)?)\s*mm", txt)
    if mm:
        return float(mm.group(1)) / 1000.0

    cm = re.search(r"(\d+(?:\.\d+)?)\s*cm", txt)
    if cm:
        return float(cm.group(1)) / 100.0

    m = re.search(r"(\d+(?:\.\d+)?)\s*m\b", txt)
    if m:
        return float(m.group(1))

    return None


def extract_fixed_object_type(text):
    txt = normalize_text(text)
    for x in ["window", "door", "socket", "plug", "wall"]:
        if x in txt:
            return x
    return None


def make_candidate_summary(cards):
    summary = []
    for c in cards:
        summary.append(
            {
                "function": c["function"],
                "meaning": c["meaning"],
                "phrases": c["phrases"],
                "args": c["args"],
            }
        )
    return summary


def compile_single_primary_ind_constraint(
    constraint_text,
    object_name,
    object_index,
    top_candidates,
    room_name,
    primary_objects,
    primary_object_indices,
    file_contents2,
    url,
    headers,
    model="gpt-4o",
    max_tokens=80,
    max_retries=6,
):
    candidate_summary = make_candidate_summary(top_candidates)

    hint_bundle = {
        "object_index": object_index,
        "fixed_object_type": extract_fixed_object_type(constraint_text),
        "distance_m": extract_distance_m(constraint_text),
    }

    prompt = f"""You are compiling one cleaned primary-object-to-fixed-object layout constraint into exactly one Python function call.

Room name: {room_name}
Primary objects: {primary_objects}
Primary object indices: {primary_object_indices}

Current primary object: {object_name}
Current object index: {object_index}
Constraint: {constraint_text}

Retrieved candidate functions:
{json.dumps(candidate_summary, ensure_ascii=False, indent=2)}

Suggested hints (may be incomplete or imperfect):
{json.dumps(hint_bundle, ensure_ascii=False, indent=2)}

Relevant function script:
{file_contents2}

Instructions:
- Use the retrieved candidate functions as the candidate set.
- Use the function docstrings and the constraint meaning to decide the final correct arguments.
- The hints are optional and may be incomplete.
- Output exactly one raw function call.
- The function must start with ind_.
- Keep only object indices as positional arguments.
- All semantic or optional arguments must be written as keyword arguments.
- For example:
  - ind_accessible(positions, room, 0, sides=['left', 'right'], min_dist=0.6)
  - ind_in_region(positions, room, 0, region_name='sleeping')
  - output  += check_and_call('ind_not_block_fixed_object', positions, room, 0, 'door')
- Never output unnamed trailing semantic arguments like:
  - ind_accessible(..., ['front'], 0.8)
  - ind_in_region(..., 'sleeping')
- Do not define any function.
- Do not output explanations.
- Output only the function call."""

    response = post_chat_with_retry(
        url=url,
        headers=headers,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=max_retries,
        base_wait=1.0,
        verbose=True,
    )

    if response is None:
        print("compile_single_primary_ind_constraint failed after retries.")
        return None

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])
    lines = [x.strip() for x in content.split("\n") if x.strip()]
    return lines[0] if lines else None


def compile_single_primary_io_constraint(
    constraint_text,
    object_name,
    object_index,
    related_objects,
    object_index_map,
    top_candidates,
    room_name,
    primary_objects,
    primary_object_indices,
    file_contents3,
    file_contents2,
    url,
    headers,
    model="gpt-4o",
    max_tokens=80,
    max_retries=6,
):
    candidate_summary = make_candidate_summary(top_candidates)
    related_indices = {
        obj: get_object_index(obj, object_index_map) for obj in related_objects
    }

    hint_bundle = {
        "object1_index": object_index,
        "related_objects": related_objects,
        "related_indices": related_indices,
        "distance_m": extract_distance_m(constraint_text),
    }

    prompt = f"""You are compiling one cleaned primary-object-to-primary-object layout constraint into exactly one Python function call.

Room name: {room_name}
Primary objects: {primary_objects}
Primary object indices: {primary_object_indices}

Current primary object: {object_name}
Current object index: {object_index}
Constraint: {constraint_text}

Related primary objects inferred from the constraint:
{related_objects}

Retrieved candidate functions:
{json.dumps(candidate_summary, ensure_ascii=False, indent=2)}

Suggested hints (may be incomplete or imperfect):
{json.dumps(hint_bundle, ensure_ascii=False, indent=2)}

Relevant function script:
{file_contents2}and{file_contents3}

Instructions:
- Use the retrieved candidate functions as the candidate set.
- Use the function docstrings and the constraint meaning to decide the final correct arguments.
- The hints are optional and may be incomplete.
- Output exactly one raw function call.
- The function must start with io_.
- Keep only object indices as positional arguments.
- All semantic or optional arguments must be written as keyword arguments.
- For example:
  - For example:
  - io_away_from(positions, room, 0, 1, 0.8)
  - io_next_to(positions, room, 3, 0, 'left', 'right')
  - io_infront(positions, room, 4, 0, 0.1, False)
- Never output unnamed trailing semantic arguments like:
  - io_away_from(..., 0.8)
  - io_next_to(..., 'right', 'left')
- Use the current object as object1_index unless the constraint clearly requires otherwise.
- Do not define any function.
- Do not output explanations.
- Output only the function call."""

    response = post_chat_with_retry(
        url=url,
        headers=headers,
        messages=[{"role": "user", "content": prompt}],
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        max_retries=max_retries,
        base_wait=1.0,
        verbose=True,
    )

    if response is None:
        print("compile_single_primary_io_constraint failed after retries.")
        return None

    content = strip_code_fence(response.json()["choices"][0]["message"]["content"])
    lines = [x.strip() for x in content.split("\n") if x.strip()]
    return lines[0] if lines else None


def build_primary_coverage_report(ind_groups, io_groups, ind_calls_map, io_calls_map):
    report = []

    for group in ind_groups:
        obj_name = group["object_name"]
        for cons in group["constraints"]:
            key = ("ind", obj_name, cons)
            report.append(
                {
                    "channel": "p_ind",
                    "object_name": obj_name,
                    "constraint": cons,
                    "call": ind_calls_map.get(key),
                    "covered": ind_calls_map.get(key) is not None,
                }
            )

    for group in io_groups:
        obj_name = group["object_name"]
        for cons in group["constraints"]:
            key = ("io", obj_name, cons)
            report.append(
                {
                    "channel": "p_io",
                    "object_name": obj_name,
                    "constraint": cons,
                    "call": io_calls_map.get(key),
                    "covered": io_calls_map.get(key) is not None,
                }
            )

    return report


def load_constraint_metadata(path):
    if path is None:
        return []
    if not os.path.exists(path):
        return []
    return load_json(path)


def _extract_fn_name(call):
    if call is None:
        return None
    call = str(call).strip()
    if call.startswith("check_and_call"):
        m = re.search(r"check_and_call\(\s*['\"]([^'\"]+)['\"]", call)
        if m:
            return m.group(1)
    m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", call)
    if m:
        return m.group(1)
    return None


def get_relevant_constraint_entries(calls, constraint_metadata):
    if not constraint_metadata:
        return []
    fn_names = set()
    for call in calls:
        fn = _extract_fn_name(call)
        if fn:
            fn_names.add(fn)
    relevant = []
    if isinstance(constraint_metadata, dict):
        metadata_items = []
        for function_name, item in constraint_metadata.items():
            if isinstance(item, dict):
                item = dict(item)
                item.setdefault("function", function_name)
                metadata_items.append(item)
    else:
        metadata_items = constraint_metadata
    for item in metadata_items:
        if not isinstance(item, dict):
            continue
        candidates = [
            item.get("function"),
            item.get("name"),
            item.get("fn"),
            item.get("constraint"),
        ]
        if any(x in fn_names for x in candidates if x):
            relevant.append(item)
    return relevant


def compress_relevant_metadata_for_prompt(relevant_metadata):
    if not relevant_metadata:
        return "[]"
    compact = []
    for item in relevant_metadata:
        if not isinstance(item, dict):
            continue
        compact.append(
            {
                "function": item.get("function") or item.get("name") or item.get("fn"),
                "priority": item.get("priority"),
                "level": item.get("level"),
                "type": item.get("type"),
                "description": item.get("description") or item.get("meaning"),
            }
        )
    return json.dumps(compact, ensure_ascii=False, indent=2)


def decompose_constraints_by_metadata(calls, relevant_metadata):
    metadata_by_fn = {}
    for item in relevant_metadata or []:
        if isinstance(item, dict):
            fn = item.get("function") or item.get("name") or item.get("fn")
            if fn:
                metadata_by_fn[fn] = item
    plan = []
    for call in calls:
        fn = _extract_fn_name(call)
        meta = metadata_by_fn.get(fn, {})
        plan.append(
            {
                "call": call,
                "function": fn,
                "priority": meta.get("priority", None),
                "level": meta.get("level", None),
                "type": meta.get("type", None),
            }
        )
    return plan


def get_primary_function_calls_rag(
    p_ind_cons,
    p_io_cons,
    embedded_fixed_cards,
    embedded_inter_cards,
    room_name,
    primary_objects,
    primary_object_indices,
    file_contents2,
    file_contents3,
    url,
    headers,
    client,
    constraint_metadata_path,
    top_k=5,
    model="gpt-4o",
    max_tokens=80,
    max_retries=6,
    request_interval=1.0,
    verbose=True,
):
    object_index_map = build_object_index_map(primary_objects, primary_object_indices)

    # ---------- semantic parse p_ind ----------
    ind_groups = semantic_parse_primary_ind_constraints(
        raw_text=p_ind_cons,
        primary_objects=primary_objects,
        url=url,
        headers=headers,
        model=model,
        max_tokens=1500,
        max_retries=max_retries,
        verbose=verbose,
    )

    # ---------- compile p_ind ----------
    ind_calls = []
    ind_calls_map = {}

    for group in ind_groups:
        obj_name = group["object_name"]
        obj_index = get_object_index(obj_name, object_index_map)

        for cons in group["constraints"]:
            top_candidates = retrieve_top_k_by_embedding(
                cons, embedded_fixed_cards, client=client, top_k=top_k
            )

            call = compile_single_primary_ind_constraint(
                constraint_text=cons,
                object_name=obj_name,
                object_index=obj_index,
                top_candidates=top_candidates,
                room_name=room_name,
                primary_objects=primary_objects,
                primary_object_indices=primary_object_indices,
                file_contents2=file_contents2,
                url=url,
                headers=headers,
                model=model,
                max_tokens=max_tokens,
                max_retries=max_retries,
            )

            key = ("ind", obj_name, cons)
            ind_calls_map[key] = call
            if call:
                ind_calls.append(call)

            time.sleep(request_interval)

    # ---------- semantic parse p_io ----------
    io_groups = semantic_parse_primary_io_constraints(
        raw_text=p_io_cons,
        primary_objects=primary_objects,
        url=url,
        headers=headers,
        model=model,
        max_tokens=1500,
        max_retries=max_retries,
        verbose=verbose,
    )

    # ---------- compile p_io ----------
    io_calls = []
    io_calls_map = {}

    for group in io_groups:
        obj_name = group["object_name"]
        obj_index = get_object_index(obj_name, object_index_map)

        for cons in group["constraints"]:
            related_objects = extract_related_objects(cons, obj_name, primary_objects)
            top_candidates = retrieve_top_k_by_embedding(
                cons, embedded_inter_cards, client=client, top_k=top_k
            )

            call = compile_single_primary_io_constraint(
                constraint_text=cons,
                object_name=obj_name,
                object_index=obj_index,
                related_objects=related_objects,
                object_index_map=object_index_map,
                top_candidates=top_candidates,
                room_name=room_name,
                primary_objects=primary_objects,
                primary_object_indices=primary_object_indices,
                file_contents2=file_contents2,
                file_contents3=file_contents3,
                url=url,
                headers=headers,
                model=model,
                max_tokens=max_tokens,
                max_retries=max_retries,
            )

            key = ("io", obj_name, cons)
            io_calls_map[key] = call
            if call:
                io_calls.append(call)

            time.sleep(request_interval)

    # ---------- merge ----------
    all_calls = unique_keep_order(ind_calls + io_calls)

    # ---------- metadata-based decomposition ----------
    constraint_metadata = load_constraint_metadata(constraint_metadata_path)
    relevant_metadata = get_relevant_constraint_entries(all_calls, constraint_metadata)
    relevant_metadata_text = compress_relevant_metadata_for_prompt(relevant_metadata)
    priority_plan = decompose_constraints_by_metadata(all_calls, relevant_metadata)

    # ---------- build optimization code ----------
    lines = []
    lines.append("def optimize_primary_objects(positions, room):")
    lines.append("    output = 0")

    for call in all_calls:
        if "ind_in_region" in call:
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

    primary_function = "\n".join(rewritten)

    coverage_report = build_primary_coverage_report(
        ind_groups, io_groups, ind_calls_map, io_calls_map
    )

    return {
        "primary_function": primary_function,
        "coverage_report": coverage_report,
        "all_calls": all_calls,
        "relevant_metadata": relevant_metadata,
        "relevant_metadata_text": relevant_metadata_text,
        "priority_plan": priority_plan,
    }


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
