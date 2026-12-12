"""Final geometry and naturalness repair for generated layouts."""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt


def metric_tuple(env: Dict[str, Any], room: Any) -> Dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        oor = float(env["OOR"](room))
        oob = float(env["OOB"](room))
        cp = float(env["pathway_cost"](room))
        floor_ratio = float(env["FOR"](room))
    plt.close("all")
    return {"OOR": oor, "OOB": oob, "C_p": cp, "FOR": floor_ratio}


def geometry_metric_tuple(env: Dict[str, Any], room: Any) -> Dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        oor = float(env["OOR"](room))
        oob = float(env["OOB"](room))
    return {"OOR": oor, "OOB": oob, "C_p": 0.0}


def fast_pathway_proxy(room: Any) -> float:
    """Cheap proxy for C_p used inside local search.

    The exact RFgeneration pathway metric builds a Voronoi medial axis and is much
    too expensive for hundreds of optimizer evaluations.  This proxy samples
    common circulation lines through the room and penalizes furniture that
    covers them; exact C_p is still computed for saved outputs.
    """

    try:
        import numpy as np
        from shapely.geometry import Point, Polygon
    except Exception:
        return 0.0

    width = float(room.width)
    length = float(room.length)
    center = np.asarray([width / 2.0, length / 2.0], dtype=float)
    lines = [
        (
            np.asarray([width * 0.12, length / 2.0]),
            np.asarray([width * 0.88, length / 2.0]),
            1.0,
        ),
        (
            np.asarray([width / 2.0, length * 0.12]),
            np.asarray([width / 2.0, length * 0.88]),
            1.0,
        ),
        (
            np.asarray([width * 0.18, length * 0.18]),
            np.asarray([width * 0.82, length * 0.82]),
            0.45,
        ),
        (
            np.asarray([width * 0.18, length * 0.82]),
            np.asarray([width * 0.82, length * 0.18]),
            0.45,
        ),
    ]
    for door in getattr(room, "fixed_objects", []):
        if str(getattr(door, "name", "")).lower() == "door":
            lines.append((np.asarray(door.position[:2], dtype=float), center, 1.6))

    samples = []
    weights = []
    for a, b, weight in lines:
        for t in np.linspace(0.08, 0.92, 15):
            samples.append(a + (b - a) * float(t))
            weights.append(weight)

    score = 0.0
    for obj in getattr(room, "moving_objects", []):
        name = str(getattr(obj, "name", "")).lower()
        if any(k in name for k in ("rug", "mat", "carpet")):
            continue
        try:
            poly = Polygon(obj.corners())
        except Exception:
            continue
        for point_xy, weight in zip(samples, weights):
            point = Point(float(point_xy[0]), float(point_xy[1]))
            if poly.contains(point):
                score += float(weight) * float(poly.exterior.distance(point)) ** 2
    return float(score)


def ranking(metrics: Dict[str, float]) -> Tuple[int, float, float]:
    geometry = float(metrics["OOR"]) + float(metrics["OOB"])
    return (1 if geometry > 1e-6 else 0, geometry, float(metrics["C_p"]))


CARDINAL_ANGLES = (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0)


def wrapped_angle_delta(a: float, b: float) -> float:
    return abs(((float(a) - float(b) + math.pi) % (2.0 * math.pi)) - math.pi)


def nearest_cardinal(theta: float) -> float:
    return min(CARDINAL_ANGLES, key=lambda angle: wrapped_angle_delta(theta, angle))


def object_extents(obj: Any, theta: float) -> Tuple[float, float]:
    half_x = (
        abs(math.cos(theta)) * float(obj.width) / 2.0
        + abs(math.sin(theta)) * float(obj.length) / 2.0
    )
    half_y = (
        abs(math.sin(theta)) * float(obj.width) / 2.0
        + abs(math.cos(theta)) * float(obj.length) / 2.0
    )
    return half_x, half_y


def center_bounds_for_object(
    room: Any, obj: Any, theta: float
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    half_x, half_y = object_extents(obj, theta)
    eps = 1e-4
    if half_x * 2.0 > float(room.width):
        x_bounds = (float(room.width) / 2.0, float(room.width) / 2.0)
    else:
        x_bounds = (half_x + eps, float(room.width) - half_x - eps)
    if half_y * 2.0 > float(room.length):
        y_bounds = (float(room.length) / 2.0, float(room.length) / 2.0)
    else:
        y_bounds = (half_y + eps, float(room.length) - half_y - eps)
    return x_bounds, y_bounds


def wall_affinity_name(name: str) -> bool:
    name = name.lower()
    if any(
        k in name
        for k in ("coffee table", "dining table", "center table", "rug", "ottoman")
    ):
        return False
    return any(
        k in name
        for k in (
            "sofa",
            "loveseat",
            "sectional",
            "tv",
            "media",
            "cabinet",
            "bookshelf",
            "bookcase",
            "shelf",
            "desk",
            "wardrobe",
            "dresser",
            "sideboard",
            "console",
            "bed",
            "nightstand",
            "bedside table",
            "bedside cabinet",
        )
    )


def canonical_name(name: str) -> str:
    return re.sub(r"[_-]+", " ", str(name).lower())


def is_named(obj: Any, keywords: tuple[str, ...]) -> bool:
    name = canonical_name(getattr(obj, "name", ""))
    return any(keyword in name for keyword in keywords)


def moving_matches(room: Any, keywords: tuple[str, ...]) -> list[Any]:
    return [
        obj for obj in getattr(room, "moving_objects", []) if is_named(obj, keywords)
    ]


def distance_xy(a: Any, b: Any) -> float:
    return math.hypot(
        float(a.position[0]) - float(b.position[0]),
        float(a.position[1]) - float(b.position[1]),
    )


def nearest_object(obj: Any, candidates: list[Any]) -> Any | None:
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: distance_xy(obj, candidate))


def local_to_world(anchor: Any, dx: float, dy: float) -> tuple[float, float]:
    theta = float(anchor.position[2]) % (2.0 * math.pi)
    return (
        float(anchor.position[0])
        + float(dx) * math.cos(theta)
        + float(dy) * math.sin(theta),
        float(anchor.position[1])
        + float(dx) * math.sin(theta)
        - float(dy) * math.cos(theta),
    )


def clamp_object_center(
    room: Any, obj: Any, x: float, y: float, theta: float
) -> tuple[float, float, float]:
    theta = nearest_cardinal(theta)
    (x_lo, x_hi), (y_lo, y_hi) = center_bounds_for_object(room, obj, theta)
    return (min(max(float(x), x_lo), x_hi), min(max(float(y), y_lo), y_hi), theta)


def role_groups(room: Any) -> Dict[str, list[Any]]:
    return {
        "beds": [
            obj
            for obj in getattr(room, "moving_objects", [])
            if is_named(obj, ("bed",)) and not is_named(obj, ("bedside",))
        ],
        "nightstands": moving_matches(
            room, ("nightstand", "bedside table", "bedside cabinet")
        ),
        "sofas": moving_matches(room, ("sofa", "sectional", "loveseat", "chaise")),
        "lounge_chairs": [
            obj
            for obj in getattr(room, "moving_objects", [])
            if is_named(obj, ("armchair", "lounge chair", "accent chair"))
            and not is_named(obj, ("dining", "desk"))
        ],
        "coffee_tables": moving_matches(
            room, ("coffee table", "center table", "cocktail table", "ottoman")
        ),
        "media": moving_matches(
            room, ("tv stand", "television stand", "media", "console")
        ),
        "dining_tables": [
            obj
            for obj in getattr(room, "moving_objects", [])
            if is_named(obj, ("dining table",)) or (canonical_name(obj.name) == "table")
        ],
        "dining_chairs": [
            obj
            for obj in getattr(room, "moving_objects", [])
            if is_named(obj, ("dining chair",)) or (canonical_name(obj.name) == "chair")
        ],
        "desks": [
            obj
            for obj in getattr(room, "moving_objects", [])
            if is_named(obj, ("desk", "writing table"))
            and not is_named(obj, ("chair", "lamp"))
        ],
        "desk_chairs": moving_matches(
            room, ("desk chair", "office chair", "task chair")
        ),
        "storage": moving_matches(
            room,
            (
                "bookshelf",
                "bookcase",
                "shelf",
                "cabinet",
                "sideboard",
                "filing cabinet",
            ),
        ),
        "lamps": moving_matches(room, ("floor lamp",)),
    }


def room_cluster_center(
    objects: list[Any], fallback: tuple[float, float]
) -> tuple[float, float]:
    if not objects:
        return fallback
    return (
        sum(float(obj.position[0]) for obj in objects) / len(objects),
        sum(float(obj.position[1]) for obj in objects) / len(objects),
    )


def layout_relationship_penalty(room: Any) -> float:
    """Penalize DE candidates that are metric-clean but visually scattered."""

    groups = role_groups(room)
    width = max(float(room.width), 1e-6)
    length = max(float(room.length), 1e-6)
    diag = math.hypot(width, length)
    penalty = 0.0

    # A pair of nightstands is not merely "near" a bed: their centres must be
    # on opposite local left/right sides and close to the headboard.  The old
    # metric-only repair could put both stands at arbitrary room corners while
    # still improving OOR/OOB/C_p.
    if groups["beds"] and groups["nightstands"]:
        bed = groups["beds"][0]
        bed_theta = float(bed.position[2])
        cos_t, sin_t = math.cos(bed_theta), math.sin(bed_theta)
        stands = sorted(groups["nightstands"], key=lambda obj: distance_xy(obj, bed))[
            :2
        ]
        local_offsets = []
        for stand in stands:
            world_dx = float(stand.position[0]) - float(bed.position[0])
            world_dy = float(stand.position[1]) - float(bed.position[1])
            local_x = world_dx * cos_t + world_dy * sin_t
            local_y = world_dx * sin_t - world_dy * cos_t
            local_offsets.append((local_x, local_y, stand))

            target_x = (float(bed.width) + float(stand.width)) / 2.0 + 0.06
            target_y = (float(bed.length) - float(stand.length)) / 2.0
            penalty += 18.0 * ((abs(local_x) - target_x) / max(width, 1.0)) ** 2
            penalty += 18.0 * ((local_y - target_y) / max(length, 1.0)) ** 2
            penalty += (
                4.0
                * (wrapped_angle_delta(float(stand.position[2]), bed_theta) / math.pi)
                ** 2
            )

        if len(local_offsets) == 2:
            left_right_product = local_offsets[0][0] * local_offsets[1][0]
            if left_right_product >= 0.0:
                penalty += 25.0 + 25.0 * left_right_product / max(width * width, 1.0)

    coffee_anchor = groups["coffee_tables"][0] if groups["coffee_tables"] else None
    if coffee_anchor is not None:
        for sofa in groups["sofas"]:
            dist = distance_xy(sofa, coffee_anchor)
            penalty += 2.4 * (max(0.0, dist - 2.4) / diag) ** 2
            penalty += 1.2 * (max(0.0, 0.65 - dist) / diag) ** 2
        for chair in groups["lounge_chairs"]:
            dist = distance_xy(chair, coffee_anchor)
            penalty += 2.0 * (max(0.0, dist - 2.1) / diag) ** 2
            penalty += 1.2 * (max(0.0, 0.55 - dist) / diag) ** 2

        seating = groups["sofas"] + groups["lounge_chairs"]
        if seating:
            cx, cy = room_cluster_center(seating, coffee_anchor.position[:2])
            penalty += 2.0 * (
                ((float(coffee_anchor.position[0]) - cx) / width) ** 2
                + ((float(coffee_anchor.position[1]) - cy) / length) ** 2
            )

    if groups["sofas"] and groups["media"]:
        for sofa in groups["sofas"]:
            media = nearest_object(sofa, groups["media"])
            if media is None:
                continue
            dx = abs(float(sofa.position[0]) - float(media.position[0]))
            dy = abs(float(sofa.position[1]) - float(media.position[1]))
            axis_alignment = min(dx / width, dy / length)
            dist = distance_xy(sofa, media)
            penalty += 1.6 * max(0.0, axis_alignment - 0.28) ** 2
            penalty += 1.2 * (max(0.0, 1.2 - dist) / diag) ** 2
            penalty += 0.8 * (max(0.0, dist - 0.82 * diag) / diag) ** 2
            # Preserve the living-room viewing axis during metric/C_p repair.
            # In RFgeneration geometry the front direction is (-sin(theta), cos(theta)).
            vx = float(media.position[0]) - float(sofa.position[0])
            vy = float(media.position[1]) - float(sofa.position[1])
            norm = max(math.hypot(vx, vy), 1e-8)
            ux, uy = vx / norm, vy / norm
            sofa_theta = float(sofa.position[2])
            media_theta = float(media.position[2])
            sofa_dot = (-math.sin(sofa_theta)) * ux + math.cos(sofa_theta) * uy
            media_dot = (-math.sin(media_theta)) * (-ux) + math.cos(media_theta) * (-uy)
            penalty += 8.0 * (1.0 - sofa_dot) ** 2
            penalty += 8.0 * (1.0 - media_dot) ** 2

    if groups["dining_tables"]:
        table = groups["dining_tables"][0]
        for chair in groups["dining_chairs"]:
            penalty += 2.0 * (max(0.0, distance_xy(chair, table) - 1.45) / diag) ** 2

    for chair in groups["desk_chairs"]:
        desk = nearest_object(chair, groups["desks"])
        if desk is not None:
            penalty += 2.2 * (max(0.0, distance_xy(chair, desk) - 1.15) / diag) ** 2

    seating_or_tables = (
        groups["sofas"]
        + groups["lounge_chairs"]
        + groups["coffee_tables"]
        + groups["desks"]
    )
    for lamp in groups["lamps"]:
        support = nearest_object(lamp, seating_or_tables)
        if support is not None:
            penalty += 1.0 * (max(0.0, distance_xy(lamp, support) - 1.8) / diag) ** 2

    return float(penalty)


def tertiary_attachment_penalty(room: Any) -> float:
    width = max(float(room.width), 1e-6)
    length = max(float(room.length), 1e-6)
    diag = math.hypot(width, length)
    groups = role_groups(room)
    table_supports = (
        groups["coffee_tables"]
        + groups["dining_tables"]
        + groups["desks"]
        + groups["media"]
        + moving_matches(
            room, ("side table", "nightstand", "cabinet", "bookshelf", "bookcase")
        )
    )
    seating = groups["sofas"] + groups["lounge_chairs"]
    penalty = 0.0

    for obj in getattr(room, "tertiary_objects", []):
        name = canonical_name(getattr(obj, "name", ""))
        placement = str(
            getattr(obj, "tertiary", getattr(obj, "placement_type", ""))
        ).lower()
        if placement == "wall" or any(
            k in name for k in ("painting", "art", "picture", "poster")
        ):
            wall_dist = min(
                float(obj.position[0]),
                width - float(obj.position[0]),
                float(obj.position[1]),
                length - float(obj.position[1]),
            )
            penalty += 3.0 * max(0.0, wall_dist - 0.18) ** 2
        elif any(k in name for k in ("pillow", "cushion", "blanket")):
            support = nearest_object(obj, seating)
            if support is not None:
                penalty += (
                    4.0 * (max(0.0, distance_xy(obj, support) - 0.75) / diag) ** 2
                )
        elif placement == "table" or any(
            k in name for k in ("lamp", "vase", "bowl", "computer", "runner", "book")
        ):
            support = nearest_object(obj, table_supports)
            if support is not None:
                support_radius = (
                    0.55 * math.hypot(float(support.width), float(support.length))
                    + 0.25
                )
                penalty += (
                    4.0
                    * (max(0.0, distance_xy(obj, support) - support_radius) / diag) ** 2
                )
        elif placement == "ceiling" or "chandelier" in name:
            anchors = (
                groups["coffee_tables"]
                + groups["dining_tables"]
                + groups["desks"]
                + groups["sofas"]
            )
            cx, cy = room_cluster_center(anchors, (width / 2.0, length / 2.0))
            penalty += 2.0 * (
                ((float(obj.position[0]) - cx) / width) ** 2
                + ((float(obj.position[1]) - cy) / length) ** 2
            )

    return float(penalty)


def layout_naturalness_penalty(room: Any, original_room: Any | None = None) -> float:
    """Small soft penalty for visually chaotic layouts.

    Hard feasibility still comes from OOR/OOB.  This term only breaks ties and
    prevents the metric repair from accepting arbitrary diagonal rotations or
    large wall furniture floating through the middle of the room.
    """

    penalty = 0.0
    width = max(float(room.width), 1e-6)
    length = max(float(room.length), 1e-6)
    originals = (
        list(getattr(original_room, "moving_objects", []))
        if original_room is not None
        else []
    )

    for idx, obj in enumerate(getattr(room, "moving_objects", [])):
        x, y, theta = obj.position
        theta = float(theta) % (2.0 * math.pi)
        angle_delta = min(
            wrapped_angle_delta(theta, cardinal) for cardinal in CARDINAL_ANGLES
        )
        penalty += 2.0 * (angle_delta / (math.pi / 4.0)) ** 2

        half_x, half_y = object_extents(obj, theta)
        clearance_to_wall = min(
            max(0.0, float(x) - half_x),
            max(0.0, width - (float(x) + half_x)),
            max(0.0, float(y) - half_y),
            max(0.0, length - (float(y) + half_y)),
        )
        if wall_affinity_name(str(obj.name)):
            # These object types encode a back/headboard-to-wall requirement.
            # Use a tight tolerance here because 35 cm still looks visibly
            # detached from the wall in the rendered plan.
            penalty += 12.0 * max(0.0, clearance_to_wall - 0.035) ** 2

        if idx < len(originals):
            original_obj = originals[idx]
            ox, oy, original_theta = original_obj.position
            penalty += 0.06 * (
                ((float(x) - float(ox)) / width) ** 2
                + ((float(y) - float(oy)) / length) ** 2
            )

            # Preserve explicit wall constraints already satisfied by the
            # primary/secondary solver, including uncommon object names that
            # cannot safely be inferred from a category keyword list.
            original_half_x, original_half_y = object_extents(
                original_obj, float(original_theta)
            )
            original_clearances = (
                float(oy) - original_half_y,
                length - (float(oy) + original_half_y),
                float(ox) - original_half_x,
                width - (float(ox) + original_half_x),
            )
            original_wall = min(
                range(4), key=lambda wall_idx: original_clearances[wall_idx]
            )
            if original_clearances[original_wall] <= 0.12:
                current_clearances = (
                    float(y) - half_y,
                    length - (float(y) + half_y),
                    float(x) - half_x,
                    width - (float(x) + half_x),
                )
                penalty += (
                    20.0 * max(0.0, current_clearances[original_wall] - 0.035) ** 2
                )

    penalty += 8.0 * layout_relationship_penalty(room)
    penalty += 10.0 * tertiary_attachment_penalty(room)
    return float(penalty)


def metric_rank_score(
    metrics: Dict[str, float],
    room: Any | None,
    scene: str,
    original_room: Any | None = None,
) -> Tuple[int, float, float, float, float]:
    geometry = float(metrics["OOR"]) + float(metrics["OOB"])
    cp = float(metrics["C_p"])
    natural = (
        layout_naturalness_penalty(room, original_room) if room is not None else 0.0
    )
    return (1 if geometry > 1e-5 else 0, geometry, cp + 0.45 * natural, natural, cp)


def moving_position_vector(room: Any):
    import numpy as np

    values = []
    for obj in room.moving_objects:
        values.extend(
            [
                float(obj.position[0]),
                float(obj.position[1]),
                float(obj.position[2]) % (2.0 * np.pi),
            ]
        )
    return np.asarray(values, dtype=float)


def apply_moving_position_vector(room: Any, x: Any) -> None:
    import numpy as np

    for idx, obj in enumerate(room.moving_objects):
        obj.position = (
            float(x[3 * idx]),
            float(x[3 * idx + 1]),
            float(x[3 * idx + 2]) % (2.0 * np.pi),
        )
    # Keep region centers roughly aligned with the objects assigned to them.
    for region in getattr(room, "regions", []):
        objs = [
            obj
            for obj in room.moving_objects
            if getattr(obj, "region", None) == region.name
        ]
        if objs:
            region.x = float(np.mean([obj.position[0] for obj in objs]))
            region.y = float(np.mean([obj.position[1] for obj in objs]))


def clamp_vector_to_room(room: Any, x: Any):
    import math
    import numpy as np

    out = np.asarray(x, dtype=float).copy()
    for idx, obj in enumerate(room.moving_objects):
        theta = float(out[3 * idx + 2]) % (2.0 * np.pi)
        half_x = (
            abs(math.cos(theta)) * float(obj.width) / 2.0
            + abs(math.sin(theta)) * float(obj.length) / 2.0
        )
        half_y = (
            abs(math.sin(theta)) * float(obj.width) / 2.0
            + abs(math.cos(theta)) * float(obj.length) / 2.0
        )
        if half_x * 2.0 <= float(room.width):
            out[3 * idx] = min(
                max(float(out[3 * idx]), half_x + 1e-4),
                float(room.width) - half_x - 1e-4,
            )
        else:
            out[3 * idx] = float(room.width) / 2.0
        if half_y * 2.0 <= float(room.length):
            out[3 * idx + 1] = min(
                max(float(out[3 * idx + 1]), half_y + 1e-4),
                float(room.length) - half_y - 1e-4,
            )
        else:
            out[3 * idx + 1] = float(room.length) / 2.0
        out[3 * idx + 2] = theta
    return out


def snap_angles_to_cardinal(room: Any, x: Any):
    import numpy as np

    out = np.asarray(x, dtype=float).copy()
    cardinals = np.asarray([0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0], dtype=float)
    for idx, _obj in enumerate(room.moving_objects):
        theta = float(out[3 * idx + 2]) % (2.0 * np.pi)
        wrapped = np.abs(((cardinals - theta + np.pi) % (2.0 * np.pi)) - np.pi)
        out[3 * idx + 2] = float(cardinals[int(np.argmin(wrapped))])
    return clamp_vector_to_room(room, out)


def normalize_room_object_sizes(room: Any) -> None:
    """Keep LLM-generated footprints physically plausible for small rooms."""

    width = float(room.width)
    length = float(room.length)
    small_room = min(width, length) <= 3.25 or (width * length) <= 14.0

    def cap(obj: Any, max_width: float, max_length: float) -> None:
        obj.width = float(min(float(obj.width), max_width))
        obj.length = float(min(float(obj.length), max_length))

    for obj in list(getattr(room, "moving_objects", [])):
        name = str(obj.name).lower()
        if small_room:
            if "sectional" in name:
                cap(obj, min(2.0, width * 0.68), min(1.0, length * 0.28))
            elif "sofa" in name or "loveseat" in name:
                cap(obj, min(1.9, width * 0.72), min(0.95, length * 0.28))
            elif "armchair" in name or "chair" in name:
                cap(obj, min(0.78, width * 0.28), min(0.78, length * 0.22))
            elif "table" in name:
                cap(
                    obj,
                    min(float(obj.width), width * 0.42),
                    min(float(obj.length), length * 0.28),
                )
            elif (
                "cabinet" in name
                or "stand" in name
                or "bookshelf" in name
                or "shelf" in name
            ):
                cap(
                    obj,
                    min(float(obj.width), width * 0.55),
                    min(float(obj.length), length * 0.20),
                )

        cap(obj, max(0.25, width * 0.82), max(0.25, length * 0.58))

    for obj in list(getattr(room, "tertiary_objects", [])):
        name = str(obj.name).lower()
        placement = str(
            getattr(obj, "tertiary", getattr(obj, "placement_type", ""))
        ).lower()
        if small_room and ("rug" in name or placement == "floor"):
            cap(
                obj,
                min(float(obj.width), width * 0.55),
                min(float(obj.length), length * 0.42),
            )


def clamp_extra_objects_to_room(room: Any) -> None:
    import math

    for obj in list(getattr(room, "tertiary_objects", [])):
        theta = float(obj.position[2]) % (2.0 * math.pi)
        half_x = (
            abs(math.cos(theta)) * float(obj.width) / 2.0
            + abs(math.sin(theta)) * float(obj.length) / 2.0
        )
        half_y = (
            abs(math.sin(theta)) * float(obj.width) / 2.0
            + abs(math.cos(theta)) * float(obj.length) / 2.0
        )
        x = float(obj.position[0])
        y = float(obj.position[1])
        if half_x * 2.0 <= float(room.width):
            x = min(max(x, half_x + 1e-4), float(room.width) - half_x - 1e-4)
        else:
            x = float(room.width) / 2.0
        if half_y * 2.0 <= float(room.length):
            y = min(max(y, half_y + 1e-4), float(room.length) - half_y - 1e-4)
        else:
            y = float(room.length) / 2.0
        obj.position = (x, y, theta)


def move_tertiary_away_from_fixed(room: Any) -> None:
    import math
    import numpy as np
    from shapely.geometry import Polygon

    doors = [Polygon(obj.corners()) for obj in room.find_all("door")]
    windows = [Polygon(obj.corners()) for obj in room.find_all("window")]
    room_poly = Polygon(
        [(0, 0), (0, room.length), (room.width, room.length), (room.width, 0)]
    )

    def fixed_overlap(obj: Any) -> float:
        poly = Polygon(obj.corners())
        val = max(0.0, poly.area - poly.intersection(room_poly).area)
        for door in doors:
            val += poly.intersection(door).area
        if str(getattr(obj, "tertiary", "")).lower() == "wall":
            for window in windows:
                val += poly.intersection(window).area
        return float(val)

    def extents(obj: Any, theta: float) -> Tuple[float, float]:
        half_x = (
            abs(math.cos(theta)) * float(obj.width) / 2.0
            + abs(math.sin(theta)) * float(obj.length) / 2.0
        )
        half_y = (
            abs(math.sin(theta)) * float(obj.width) / 2.0
            + abs(math.cos(theta)) * float(obj.length) / 2.0
        )
        return half_x, half_y

    for obj in list(getattr(room, "tertiary_objects", [])):
        if fixed_overlap(obj) <= 1e-8:
            continue
        best_pos = obj.position
        best_score = fixed_overlap(obj)
        angles = [0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0]
        for theta in angles:
            half_x, half_y = extents(obj, theta)
            xs = np.linspace(
                half_x + 1e-4, max(half_x + 1e-4, float(room.width) - half_x - 1e-4), 9
            )
            ys = np.linspace(
                half_y + 1e-4, max(half_y + 1e-4, float(room.length) - half_y - 1e-4), 9
            )
            candidates = []
            candidates += [(float(x), half_y + 1e-4, theta) for x in xs]
            candidates += [
                (float(x), float(room.length) - half_y - 1e-4, theta) for x in xs
            ]
            candidates += [(half_x + 1e-4, float(y), theta) for y in ys]
            candidates += [
                (float(room.width) - half_x - 1e-4, float(y), theta) for y in ys
            ]
            for candidate in candidates:
                old = obj.position
                obj.position = candidate
                score = fixed_overlap(obj)
                if score < best_score:
                    best_score = score
                    best_pos = candidate
                obj.position = old
                if best_score <= 1e-10:
                    break
            if best_score <= 1e-10:
                break
        obj.position = best_pos


def stabilize_tertiary_objects(room: Any) -> None:
    """Attach tertiary objects to plausible supports after moving-object repair."""

    groups = role_groups(room)
    side_tables = moving_matches(room, ("side table", "nightstand", "end table"))
    storage = moving_matches(
        room, ("cabinet", "bookshelf", "bookcase", "shelf", "stand")
    )
    table_supports = (
        groups["coffee_tables"]
        + groups["dining_tables"]
        + groups["desks"]
        + side_tables
        + groups["media"]
        + storage
    )
    seating = groups["sofas"] + groups["lounge_chairs"]
    assignment_counts: Dict[int, int] = {}

    def choose_support(
        obj: Any, candidates: list[Any], spread_weight: float = 1.6
    ) -> Any | None:
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda candidate: distance_xy(obj, candidate)
            + spread_weight * assignment_counts.get(id(candidate), 0),
        )

    def assign_on_support(obj: Any, support: Any | None) -> bool:
        if support is None:
            return False
        idx = assignment_counts.get(id(support), 0)
        assignment_counts[id(support)] = idx + 1
        max_dx = max(0.0, float(support.width) / 2.0 - float(obj.width) / 2.0 - 0.03)
        max_dy = max(0.0, float(support.length) / 2.0 - float(obj.length) / 2.0 - 0.03)
        pattern = (
            (0.0, 0.0),
            (-0.45, 0.30),
            (0.45, -0.30),
            (-0.35, -0.35),
            (0.35, 0.35),
            (0.0, 0.45),
            (0.0, -0.45),
        )
        fx, fy = pattern[idx % len(pattern)]
        x, y = local_to_world(support, fx * max_dx, fy * max_dy)
        obj.position = clamp_object_center(room, obj, x, y, float(support.position[2]))
        return True

    def snap_wall_object(obj: Any) -> None:
        x = float(obj.position[0])
        y = float(obj.position[1])
        distances = {
            "bottom": y,
            "top": float(room.length) - y,
            "left": x,
            "right": float(room.width) - x,
        }
        side = min(distances, key=distances.get)
        theta = {
            "bottom": 0.0,
            "top": math.pi,
            "left": math.pi / 2.0,
            "right": 3.0 * math.pi / 2.0,
        }[side]
        (x_lo, x_hi), (y_lo, y_hi) = center_bounds_for_object(room, obj, theta)
        if side == "bottom":
            obj.position = (min(max(x, x_lo), x_hi), y_lo, theta)
        elif side == "top":
            obj.position = (min(max(x, x_lo), x_hi), y_hi, theta)
        elif side == "left":
            obj.position = (x_lo, min(max(y, y_lo), y_hi), theta)
        else:
            obj.position = (x_hi, min(max(y, y_lo), y_hi), theta)

    def place_floor_rug(obj: Any) -> bool:
        anchors = groups["coffee_tables"] + groups["dining_tables"]
        support = anchors[0] if anchors else None
        if support is not None:
            x, y, theta = (
                float(support.position[0]),
                float(support.position[1]),
                float(support.position[2]),
            )
        else:
            focus = seating + groups["desks"]
            x, y = room_cluster_center(
                focus, (float(room.width) / 2.0, float(room.length) / 2.0)
            )
            theta = 0.0
        obj.position = clamp_object_center(room, obj, x, y, theta)
        return True

    for obj in getattr(room, "tertiary_objects", []):
        name = canonical_name(getattr(obj, "name", ""))
        placement = str(
            getattr(obj, "tertiary", getattr(obj, "placement_type", ""))
        ).lower()

        if placement == "wall" or any(
            k in name for k in ("painting", "art", "picture", "poster", "mirror")
        ):
            snap_wall_object(obj)
        elif placement == "ceiling" or "chandelier" in name:
            anchors = (
                groups["coffee_tables"]
                + groups["dining_tables"]
                + groups["desks"]
                + groups["sofas"]
            )
            x, y = room_cluster_center(
                anchors, (float(room.width) / 2.0, float(room.length) / 2.0)
            )
            obj.position = clamp_object_center(room, obj, x, y, 0.0)
        elif "rug" in name or "carpet" in name:
            place_floor_rug(obj)
        elif any(k in name for k in ("pillow", "cushion", "blanket")):
            if not assign_on_support(
                obj, choose_support(obj, seating, spread_weight=2.4)
            ):
                assign_on_support(
                    obj, choose_support(obj, table_supports, spread_weight=2.0)
                )
        elif any(k in name for k in ("television", "tv")):
            assign_on_support(
                obj, choose_support(obj, groups["media"] + storage, spread_weight=1.0)
            )
        elif any(k in name for k in ("computer", "desk lamp", "pen", "notebook")):
            assign_on_support(
                obj,
                choose_support(
                    obj, groups["desks"] + table_supports, spread_weight=1.2
                ),
            )
        elif placement == "table" or any(
            k in name for k in ("lamp", "vase", "bowl", "runner", "book", "tray")
        ):
            assign_on_support(
                obj, choose_support(obj, table_supports, spread_weight=1.8)
            )
        else:
            obj.position = clamp_object_center(
                room, obj, obj.position[0], obj.position[1], obj.position[2]
            )

    clamp_extra_objects_to_room(room)
    move_tertiary_away_from_fixed(room)


def metric_repair_room(
    room: Any, env: Dict[str, Any], label: str
) -> Tuple[Any, Dict[str, float]]:
    """Repair an infeasible layout without replacing a valid layout."""

    import copy
    import numpy as np
    from scipy.optimize import Bounds, differential_evolution, minimize

    if os.environ.get("RFGENERATION_METRIC_REPAIR", "1") in {"0", "false", "False"}:
        return room, metric_tuple(env, room)

    scene = env["scene_descriptor"]
    original_metrics = metric_tuple(env, room)
    original_geometry = float(original_metrics["OOR"]) + float(original_metrics["OOB"])
    geometry_tolerance = float(os.environ.get("RFGENERATION_METRIC_REPAIR_TOL", "1e-6"))
    if original_geometry <= geometry_tolerance:
        return room, original_metrics

    repaired = copy.deepcopy(room)
    normalize_room_object_sizes(repaired)
    clamp_extra_objects_to_room(repaired)
    move_tertiary_away_from_fixed(repaired)
    stabilize_tertiary_objects(repaired)
    original_for_similarity = copy.deepcopy(repaired)
    if not repaired.moving_objects:
        return repaired, metric_tuple(env, repaired)

    maxiter = int(os.environ.get("RFGENERATION_METRIC_REPAIR_MAXITER", "45"))
    maxfev_total = int(os.environ.get("RFGENERATION_METRIC_REPAIR_MAXFEV", "900"))
    rng = np.random.default_rng(
        int(os.environ.get("RFGENERATION_METRIC_REPAIR_SEED", "1234"))
    )

    def place_in_bounds(
        full_x: Any, idx: int, x: float, y: float, theta: float
    ) -> None:
        obj = repaired.moving_objects[idx]
        theta = nearest_cardinal(theta)
        (x_lo, x_hi), (y_lo, y_hi) = center_bounds_for_object(repaired, obj, theta)
        full_x[3 * idx] = min(max(float(x), x_lo), x_hi)
        full_x[3 * idx + 1] = min(max(float(y), y_lo), y_hi)
        full_x[3 * idx + 2] = theta

    def heuristic_wall_start() -> Any:
        full_x = snap_angles_to_cardinal(repaired, moving_position_vector(repaired))
        width = float(repaired.width)
        length = float(repaired.length)
        chair_idx = 0
        storage_idx = 0
        small_idx = 0
        for idx, obj in enumerate(repaired.moving_objects):
            name = str(obj.name).lower()
            if "coffee table" in name:
                place_in_bounds(full_x, idx, width * 0.50, length * 0.48, 0.0)
            elif "dining table" in name or (name == "table" and "side" not in name):
                place_in_bounds(full_x, idx, width * 0.50, length * 0.50, 0.0)
            elif any(k in name for k in ("sectional", "sofa", "loveseat")):
                place_in_bounds(full_x, idx, width * 0.50, length * 0.78, 0.0)
            elif any(k in name for k in ("tv unit", "media", "tv stand", "television")):
                place_in_bounds(full_x, idx, width * 0.50, length * 0.08, 0.0)
            elif any(
                k in name
                for k in (
                    "bookshelf",
                    "bookcase",
                    "shelf",
                    "cabinet",
                    "sideboard",
                    "console",
                )
            ):
                x = width * (0.08 if storage_idx % 2 == 0 else 0.92)
                y = length * (0.25 + 0.18 * (storage_idx // 2))
                place_in_bounds(full_x, idx, x, y, math.pi / 2.0)
                storage_idx += 1
            elif "desk" in name:
                place_in_bounds(full_x, idx, width * 0.82, length * 0.78, math.pi / 2.0)
            elif "armchair" in name or ("chair" in name and "dining" not in name):
                positions = [
                    (width * 0.23, length * 0.45, math.pi / 2.0),
                    (width * 0.77, length * 0.45, 3.0 * math.pi / 2.0),
                    (width * 0.77, length * 0.72, math.pi),
                    (width * 0.23, length * 0.72, 0.0),
                ]
                place_in_bounds(full_x, idx, *positions[chair_idx % len(positions)])
                chair_idx += 1
            elif "dining chair" in name or name == "chair":
                positions = [
                    (width * 0.50, length * 0.28, 0.0),
                    (width * 0.50, length * 0.72, math.pi),
                    (width * 0.28, length * 0.50, math.pi / 2.0),
                    (width * 0.72, length * 0.50, 3.0 * math.pi / 2.0),
                    (width * 0.32, length * 0.32, 0.0),
                    (width * 0.68, length * 0.68, math.pi),
                ]
                place_in_bounds(full_x, idx, *positions[chair_idx % len(positions)])
                chair_idx += 1
            elif any(
                k in name for k in ("side table", "nightstand", "floor lamp", "lamp")
            ):
                positions = [
                    (width * 0.16, length * 0.16, 0.0),
                    (width * 0.84, length * 0.16, 0.0),
                    (width * 0.16, length * 0.84, 0.0),
                    (width * 0.84, length * 0.84, 0.0),
                ]
                place_in_bounds(full_x, idx, *positions[small_idx % len(positions)])
                small_idx += 1
            else:
                x, y, theta = full_x[3 * idx], full_x[3 * idx + 1], full_x[3 * idx + 2]
                place_in_bounds(full_x, idx, x, y, theta)
        return full_x

    def heuristic_bedroom_start() -> Any:
        """Build a wall-anchored bed with paired stands on opposite sides."""

        full_x = heuristic_wall_start()
        indexed_beds = [
            (idx, obj)
            for idx, obj in enumerate(repaired.moving_objects)
            if is_named(obj, ("bed",)) and not is_named(obj, ("bedside",))
        ]
        indexed_stands = [
            (idx, obj)
            for idx, obj in enumerate(repaired.moving_objects)
            if is_named(obj, ("nightstand", "bedside table", "bedside cabinet"))
        ]
        if not indexed_beds or not indexed_stands:
            return full_x

        bed_idx, bed = indexed_beds[0]
        bed_theta = 0.0
        (_, _), (bed_y_lo, _) = center_bounds_for_object(repaired, bed, bed_theta)
        bed_x = float(repaired.width) / 2.0
        place_in_bounds(full_x, bed_idx, bed_x, bed_y_lo, bed_theta)

        for sign, (stand_idx, stand) in zip((-1.0, 1.0), indexed_stands[:2]):
            stand_theta = bed_theta
            (_, _), (stand_y_lo, _) = center_bounds_for_object(
                repaired, stand, stand_theta
            )
            stand_x = bed_x + sign * (
                (float(bed.width) + float(stand.width)) / 2.0 + 0.06
            )
            place_in_bounds(full_x, stand_idx, stand_x, stand_y_lo, stand_theta)
        return full_x

    def xy_bounds_for_angles(angles: Any) -> Tuple[Bounds, list[Tuple[float, float]]]:
        lower = []
        upper = []
        pairs = []
        for idx, obj in enumerate(repaired.moving_objects):
            (x_lo, x_hi), (y_lo, y_hi) = center_bounds_for_object(
                repaired, obj, float(angles[idx])
            )
            lower.extend([x_lo, y_lo])
            upper.extend([x_hi, y_hi])
            pairs.extend([(x_lo, x_hi), (y_lo, y_hi)])
        return Bounds(lower, upper), pairs

    def full_to_xy(full_x: Any) -> Any:
        values = []
        for idx, _obj in enumerate(repaired.moving_objects):
            values.extend([float(full_x[3 * idx]), float(full_x[3 * idx + 1])])
        return np.asarray(values, dtype=float)

    def xy_to_full(
        xy: Any, angles: Any, bounds_pairs: list[Tuple[float, float]]
    ) -> Any:
        xy = np.asarray(xy, dtype=float).copy()
        for i, (lo, hi) in enumerate(bounds_pairs):
            xy[i] = min(max(float(xy[i]), float(lo)), float(hi))
        full_x = []
        for idx, angle in enumerate(angles):
            full_x.extend([float(xy[2 * idx]), float(xy[2 * idx + 1]), float(angle)])
        return np.asarray(full_x, dtype=float)

    def fast_metrics() -> Dict[str, float]:
        try:
            metrics = geometry_metric_tuple(env, repaired)
            metrics["C_p"] = fast_pathway_proxy(repaired)
            return metrics
        except Exception:
            return {"OOR": 1e6, "OOB": 1e6, "C_p": 1e6}

    def score_from_metrics(metrics: Dict[str, float]) -> float:
        geometry = float(metrics["OOR"]) + float(metrics["OOB"])
        cp = float(metrics["C_p"])
        natural = layout_naturalness_penalty(repaired, original_for_similarity)
        return float(100000.0 * geometry + 14.0 * cp + 1.8 * natural)

    best_x = None
    best_metrics = None
    best_score = float("inf")
    candidates: list[Tuple[float, Any, Dict[str, float]]] = []

    def evaluate_full(full_x: Any) -> Tuple[float, Dict[str, float]]:
        apply_moving_position_vector(repaired, full_x)
        stabilize_tertiary_objects(repaired)
        metrics = fast_metrics()
        return score_from_metrics(metrics), metrics

    def remember_candidate(
        score: float, full_x: Any, metrics: Dict[str, float]
    ) -> None:
        candidates.append(
            (float(score), np.asarray(full_x, dtype=float).copy(), dict(metrics))
        )
        candidates.sort(key=lambda item: item[0])
        del candidates[
            int(os.environ.get("RFGENERATION_METRIC_REPAIR_KEEP_CANDIDATES", "80")) :
        ]

    def wall_candidate_positions(obj: Any) -> list[Tuple[float, float, float]]:
        name = str(getattr(obj, "name", "")).lower()
        sides = ("bottom", "top", "left", "right")
        fracs = (0.12, 0.18, 0.25, 0.33, 0.50, 0.67, 0.75, 0.82, 0.88)

        def place_on_side(side: str, frac: float) -> Tuple[float, float, float]:
            theta = {
                "bottom": 0.0,
                "top": math.pi,
                "left": math.pi / 2.0,
                "right": 3.0 * math.pi / 2.0,
            }[side]
            (x_lo, x_hi), (y_lo, y_hi) = center_bounds_for_object(repaired, obj, theta)
            if side == "bottom":
                return (min(max(float(repaired.width) * frac, x_lo), x_hi), y_lo, theta)
            if side == "top":
                return (min(max(float(repaired.width) * frac, x_lo), x_hi), y_hi, theta)
            if side == "left":
                return (
                    x_lo,
                    min(max(float(repaired.length) * frac, y_lo), y_hi),
                    theta,
                )
            return (x_hi, min(max(float(repaired.length) * frac, y_lo), y_hi), theta)

        positions: list[Tuple[float, float, float]] = []
        for side in sides:
            for frac in fracs:
                positions.append(place_on_side(side, frac))

        if any(
            k in name for k in ("coffee", "dining table", "table", "desk", "ottoman")
        ):
            for theta in (0.0, math.pi / 2.0):
                (x_lo, x_hi), (y_lo, y_hi) = center_bounds_for_object(
                    repaired, obj, theta
                )
                for x_frac, y_frac in (
                    (0.20, 0.20),
                    (0.20, 0.80),
                    (0.80, 0.20),
                    (0.80, 0.80),
                    (0.25, 0.50),
                    (0.75, 0.50),
                    (0.50, 0.25),
                    (0.50, 0.75),
                    (0.50, 0.50),
                ):
                    positions.append(
                        (
                            min(max(float(repaired.width) * x_frac, x_lo), x_hi),
                            min(max(float(repaired.length) * y_frac, y_lo), y_hi),
                            theta,
                        )
                    )

        unique: list[Tuple[float, float, float]] = []
        for pos in positions:
            if not any(
                abs(pos[0] - old[0]) < 1e-5
                and abs(pos[1] - old[1]) < 1e-5
                and abs(pos[2] - old[2]) < 1e-5
                for old in unique
            ):
                unique.append(pos)
        return unique

    def add_random_wall_candidates() -> None:
        sample_count = int(
            os.environ.get("RFGENERATION_METRIC_REPAIR_WALL_SAMPLES", "6000")
        )
        if sample_count <= 0:
            return
        object_candidates = [
            wall_candidate_positions(obj) for obj in repaired.moving_objects
        ]
        if not object_candidates or any(not item for item in object_candidates):
            return
        feasible = 0
        for _ in range(sample_count):
            full_x = []
            for item in object_candidates:
                x, y, theta = item[int(rng.integers(0, len(item)))]
                full_x.extend([x, y, theta])
            score, metrics = evaluate_full(np.asarray(full_x, dtype=float))
            if float(metrics["OOR"]) + float(metrics["OOB"]) <= 1e-6:
                feasible += 1
            remember_candidate(score, full_x, metrics)
        print(
            f"[metric_repair] {label}: sampled {sample_count} wall-grid candidates "
            f"({feasible} geometry-clean)",
            flush=True,
        )

    x0 = moving_position_vector(repaired)
    starts = [
        clamp_vector_to_room(repaired, x0),
        snap_angles_to_cardinal(repaired, x0),
        heuristic_wall_start(),
        heuristic_bedroom_start(),
    ]
    jitter_starts = int(os.environ.get("RFGENERATION_METRIC_REPAIR_JITTER_STARTS", "2"))
    base_for_jitter = starts[-1]
    for _ in range(jitter_starts):
        xj = np.asarray(base_for_jitter, dtype=float).copy()
        for idx, _obj in enumerate(repaired.moving_objects):
            xj[3 * idx] += float(
                rng.normal(0.0, max(0.12, float(repaired.width) * 0.035))
            )
            xj[3 * idx + 1] += float(
                rng.normal(0.0, max(0.12, float(repaired.length) * 0.035))
            )
        starts.append(snap_angles_to_cardinal(repaired, xj))

    add_random_wall_candidates()

    per_start_maxfev = max(80, maxfev_total // max(1, len(starts)))
    for start_idx, start in enumerate(starts):
        start = snap_angles_to_cardinal(repaired, start)
        angles = [
            nearest_cardinal(start[3 * idx + 2])
            for idx, _ in enumerate(repaired.moving_objects)
        ]
        bounds, bounds_pairs = xy_bounds_for_angles(angles)
        start_xy = full_to_xy(start)
        start_full = xy_to_full(start_xy, angles, bounds_pairs)
        score, metrics = evaluate_full(start_full)
        remember_candidate(score, start_full, metrics)
        if score < best_score:
            best_score = score
            best_x = start_full.copy()
            best_metrics = dict(metrics)

        def objective_xy(xy):
            full_x = xy_to_full(xy, angles, bounds_pairs)
            score_value, _metrics = evaluate_full(full_x)
            return float(score_value)

        try:
            res = minimize(
                objective_xy,
                full_to_xy(start_full),
                method="Powell",
                bounds=bounds,
                options={
                    "maxiter": maxiter,
                    "maxfev": per_start_maxfev,
                    "xtol": 1e-4,
                    "ftol": 1e-4,
                    "disp": False,
                },
            )
            candidate_full = xy_to_full(res.x, angles, bounds_pairs)
            score, metrics = evaluate_full(candidate_full)
            remember_candidate(score, candidate_full, metrics)
            if score < best_score:
                best_score = score
                best_x = candidate_full.copy()
                best_metrics = dict(metrics)
        except Exception as exc:
            print(
                f"[metric_repair warning] {label}: start {start_idx}: {type(exc).__name__}: {exc}",
                flush=True,
            )

    geometry = (best_metrics or {"OOR": 1e6, "OOB": 1e6})["OOR"] + (
        best_metrics or {"OOR": 1e6, "OOB": 1e6}
    )["OOB"]
    de_threshold = float(os.environ.get("RFGENERATION_METRIC_REPAIR_DE_THRESHOLD", "0.001"))
    if geometry > de_threshold and best_x is not None:
        angles = [
            nearest_cardinal(best_x[3 * idx + 2])
            for idx, _ in enumerate(repaired.moving_objects)
        ]
        _bounds, bounds_pairs = xy_bounds_for_angles(angles)
        de_bounds = bounds_pairs
        de_maxiter = int(os.environ.get("RFGENERATION_METRIC_REPAIR_DE_MAXITER", "45"))
        de_popsize = int(os.environ.get("RFGENERATION_METRIC_REPAIR_DE_POPSIZE", "5"))
        print(
            f"[metric_repair] {label}: geometry still high ({geometry:.6f}); running controlled DE fallback",
            flush=True,
        )

        def de_objective(xy):
            full_x = xy_to_full(xy, angles, bounds_pairs)
            score_value, _metrics = evaluate_full(full_x)
            return float(score_value)

        try:
            res_de = differential_evolution(
                de_objective,
                bounds=de_bounds,
                strategy="best1bin",
                maxiter=de_maxiter,
                popsize=de_popsize,
                mutation=(0.5, 1.0),
                recombination=0.7,
                polish=False,
                seed=int(os.environ.get("RFGENERATION_METRIC_REPAIR_SEED", "1234")) + 17,
                tol=0.002,
                atol=0.0,
                workers=1,
                updating="immediate",
                disp=False,
            )
            candidate_full = xy_to_full(res_de.x, angles, bounds_pairs)
            score, metrics = evaluate_full(candidate_full)
            remember_candidate(score, candidate_full, metrics)
            if score < best_score:
                best_score = score
                best_x = candidate_full.copy()
                best_metrics = dict(metrics)
        except Exception as exc:
            print(
                f"[metric_repair DE warning] {label}: {type(exc).__name__}: {exc}",
                flush=True,
            )

    if best_x is not None and not candidates:
        candidates.append(
            (
                best_score,
                np.asarray(best_x, dtype=float).copy(),
                dict(best_metrics or {}),
            )
        )

    exact_best_room = None
    exact_best_metrics = None
    exact_best_rank = None
    exact_limit = int(os.environ.get("RFGENERATION_METRIC_REPAIR_EXACT_CANDIDATES", "30"))
    for _score, candidate_x, _fast in candidates[: max(1, exact_limit)]:
        candidate_room = copy.deepcopy(repaired)
        apply_moving_position_vector(candidate_room, candidate_x)
        stabilize_tertiary_objects(candidate_room)
        try:
            exact_metrics = metric_tuple(env, candidate_room)
        except Exception:
            exact_metrics = {"OOR": 1e6, "OOB": 1e6, "C_p": 1e6}
        exact_rank = metric_rank_score(
            exact_metrics, candidate_room, scene, original_for_similarity
        )
        if exact_best_rank is None or exact_rank < exact_best_rank:
            exact_best_rank = exact_rank
            exact_best_room = candidate_room
            exact_best_metrics = exact_metrics

    if exact_best_room is not None:
        repaired = exact_best_room
        final_metrics = exact_best_metrics or metric_tuple(env, repaired)
    else:
        apply_moving_position_vector(repaired, best_x)
        stabilize_tertiary_objects(repaired)
        final_metrics = metric_tuple(env, repaired)

    final_geometry = float(final_metrics["OOR"]) + float(final_metrics["OOB"])
    if final_geometry >= original_geometry - geometry_tolerance:
        return room, original_metrics

    print(
        f"[metric_repair] {label}: OOR={final_metrics['OOR']:.6f} | "
        f"OOB={final_metrics['OOB']:.6f} | C_p={final_metrics['C_p']:.6f}",
        flush=True,
    )
    return repaired, final_metrics
