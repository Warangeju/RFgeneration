## All the Individual Object constraint functions are defined here
from Class_Structures import *
from shapely.geometry import Polygon
from Individual import *
from Individual import safe_execution


def _polygon_penalty(intersection):
    """
    将两个 polygon 的交集转换为惩罚值。
    与原 no_overlap 逻辑保持一致：使用交集边界长度平方和。
    """
    if intersection.is_empty or intersection.area <= 0:
        return 0.0
    if not hasattr(intersection, "exterior"):
        return 0.0

    pts = np.array([[a, b] for a, b in zip(intersection.exterior.xy[0], intersection.exterior.xy[1])])
    if len(pts) < 2:
        return 0.0

    lengths = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(lengths, axis=1)
    return float(np.sum(lengths ** 2))


@safe_execution
def _build_window_polygons(room):
    """
    根据 room 中的 windows 构造 polygon 列表
    """
    windows = room.find_all('window')
    window_polygons = []

    for w_idx, window in enumerate(windows):
        window_corners = []

        if window.position[2] == 0:
            window_corners += [[window.position[0] - window.width / 2, window.position[1]]]
            window_corners += [[window.position[0] + window.width / 2, window.position[1]]]
            window_corners += [[window.position[0] + window.width / 2, window.position[1] + window.width / 2]]
            window_corners += [[window.position[0] - window.width / 2, window.position[1] + window.width / 2]]

        elif window.position[2] == np.pi / 2:
            window_corners += [[window.position[0], window.position[1] - window.width / 2]]
            window_corners += [[window.position[0] - window.width / 2, window.position[1] - window.width / 2]]
            window_corners += [[window.position[0] - window.width / 2, window.position[1] + window.width / 2]]
            window_corners += [[window.position[0], window.position[1] + window.width / 2]]

        elif window.position[2] == np.pi:
            window_corners += [[window.position[0] + window.width / 2, window.position[1]]]
            window_corners += [[window.position[0] + window.width / 2, window.position[1] - window.width / 2]]
            window_corners += [[window.position[0] - window.width / 2, window.position[1] - window.width / 2]]
            window_corners += [[window.position[0] - window.width / 2, window.position[1]]]

        elif window.position[2] == 3 * np.pi / 2:
            window_corners += [[window.position[0], window.position[1] + window.width / 2]]
            window_corners += [[window.position[0] + window.width / 2, window.position[1] + window.width / 2]]
            window_corners += [[window.position[0] + window.width / 2, window.position[1] - window.width / 2]]
            window_corners += [[window.position[0], window.position[1] - window.width / 2]]

        window_polygons.append({
            "window_index": w_idx,
            "polygon": Polygon(window_corners)
        })

    return window_polygons


@safe_execution
def _build_door_polygons(room):
    """
    根据 room 中的 doors 构造 polygon 列表
    """
    doors = room.find_all('door')
    door_polygons = []

    for d_idx, door in enumerate(doors):
        door_corners = []

        if door.position[2] == 0:
            door_corners += [[door.position[0] - door.width, door.position[1]]]
            door_corners += [[door.position[0] + door.width, door.position[1]]]
            door_corners += [[door.position[0] + door.width, door.position[1] + door.width]]
            door_corners += [[door.position[0] - door.width, door.position[1] + door.width]]

        elif door.position[2] == np.pi / 2:
            door_corners += [[door.position[0], door.position[1] - door.width]]
            door_corners += [[door.position[0] - door.width, door.position[1] - door.width]]
            door_corners += [[door.position[0] - door.width, door.position[1] + door.width]]
            door_corners += [[door.position[0], door.position[1] + door.width]]

        elif door.position[2] == np.pi:
            door_corners += [[door.position[0] + door.width, door.position[1]]]
            door_corners += [[door.position[0] + door.width, door.position[1] - door.width]]
            door_corners += [[door.position[0] - door.width, door.position[1] - door.width]]
            door_corners += [[door.position[0] - door.width, door.position[1]]]

        elif door.position[2] == 3 * np.pi / 2:
            door_corners += [[door.position[0], door.position[1] + door.width]]
            door_corners += [[door.position[0] + door.width, door.position[1] + door.width]]
            door_corners += [[door.position[0] + door.width, door.position[1] - door.width]]
            door_corners += [[door.position[0], door.position[1] - door.width]]

        door_polygons.append({
            "door_index": d_idx,
            "polygon": Polygon(door_corners)
        })

    return door_polygons


@safe_execution
def no_overlap_objects(positions, room, weight=5, return_details=False):
    """
    只计算物体-物体重叠惩罚

    return_details=False:
        返回 total penalty
    return_details=True:
        返回 (total penalty, details)
    """
    val = 0.0
    details = []
    objs = room.moving_objects

    for i in range(len(objs)):
        x1, y1, theta1 = get_position(positions, room, i)
        corners1 = corners(x1, y1, theta1, objs[i].width, objs[i].length)
        if nan_check(corners1):
            continue

        poly1 = Polygon(corners1)

        for j in range(i + 1, len(objs)):
            x2, y2, theta2 = get_position(positions, room, j)
            corners2 = corners(x2, y2, theta2, objs[j].width, objs[j].length)
            if nan_check(corners2):
                continue

            poly2 = Polygon(corners2)
            intersection = poly1.intersection(poly2)
            raw_penalty = _polygon_penalty(intersection)

            if raw_penalty > 0:
                val += raw_penalty
                if return_details:
                    details.append({
                        "obj_a": i,
                        "obj_b": j,
                        "penalty": weight * raw_penalty,
                        "raw_penalty": raw_penalty,
                        "intersection_area": float(intersection.area)
                    })

    if return_details:
        return weight * val, details
    return weight * val


@safe_execution
def no_overlap_windows(positions, room, weight=5, return_details=False):
    """
    只计算物体-窗重叠惩罚

    return_details=False:
        返回 total penalty
    return_details=True:
        返回 (total penalty, details)
    """
    val = 0.0
    details = []
    objs = room.moving_objects
    window_polygons = _build_window_polygons(room)

    for i in range(len(objs)):
        x1, y1, theta1 = get_position(positions, room, i)
        corners1 = corners(x1, y1, theta1, objs[i].width, objs[i].length)
        if nan_check(corners1):
            continue

        poly1 = Polygon(corners1)

        for w_info in window_polygons:
            intersection = poly1.intersection(w_info["polygon"])
            raw_penalty = _polygon_penalty(intersection)

            if raw_penalty > 0:
                val += 100 * raw_penalty
                if return_details:
                    details.append({
                        "object": i,
                        "window": w_info["window_index"],
                        "penalty": weight * 100 * raw_penalty,
                        "raw_penalty": raw_penalty,
                        "intersection_area": float(intersection.area)
                    })

    if return_details:
        return weight * val, details
    return weight * val


@safe_execution
def no_overlap_doors(positions, room, weight=5, return_details=False):
    """
    只计算物体-门重叠惩罚

    return_details=False:
        返回 total penalty
    return_details=True:
        返回 (total penalty, details)
    """
    val = 0.0
    details = []
    objs = room.moving_objects
    door_polygons = _build_door_polygons(room)

    for i in range(len(objs)):
        x1, y1, theta1 = get_position(positions, room, i)
        corners1 = corners(x1, y1, theta1, objs[i].width, objs[i].length)
        if nan_check(corners1):
            continue

        poly1 = Polygon(corners1)

        for d_info in door_polygons:
            intersection = poly1.intersection(d_info["polygon"])
            raw_penalty = _polygon_penalty(intersection)

            if raw_penalty > 0:
                val += 100 * raw_penalty
                if return_details:
                    details.append({
                        "object": i,
                        "door": d_info["door_index"],
                        "penalty": weight * 100 * raw_penalty,
                        "raw_penalty": raw_penalty,
                        "intersection_area": float(intersection.area)
                    })

    if return_details:
        return weight * val, details
    return weight * val



@safe_execution
def in_bounds_individual(positions, room, object_index, weight=10, return_details=False):
    """
    只计算单个对象的出界惩罚。

    Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object_index: index of the target object
        weight: penalty weight
        return_details:
            False -> return penalty only
            True  -> return (penalty, details)
    """
    objs = room.moving_objects
    i = object_index

    x, y, theta = get_position(positions, room, i)
    cs = corners(x, y, theta, objs[i].width, objs[i].length)

    val = 0.0
    corner_details = []

    for corner_idx, corner in enumerate(cs):
        right_over = max(0, corner[0] - room.width)
        top_over = max(0, corner[1] - room.length)
        left_over = max(0, -corner[0])
        bottom_over = max(0, -corner[1])

        corner_penalty = (
            right_over ** 2 + top_over ** 2
            + left_over ** 2 + bottom_over ** 2
        )
        val += corner_penalty

        if return_details:
            corner_details.append({
                "corner_index": corner_idx,
                "corner": (float(corner[0]), float(corner[1])),
                "right_over": float(right_over),
                "top_over": float(top_over),
                "left_over": float(left_over),
                "bottom_over": float(bottom_over),
                "corner_penalty": float(weight * corner_penalty)
            })

    total_penalty = weight * val
    if return_details:
            return total_penalty, {
                "object": i,
                "penalty": float(total_penalty),
                "raw_penalty": float(val),
                "position": (float(x), float(y), float(theta)),
                "corners": [(float(c[0]), float(c[1])) for c in cs],
                "corner_details": corner_details
            }

    return total_penalty
@safe_execution
def wall_attraction_individual(positions, room, object_index, weight=50, return_details=False):
    """
    只计算单个对象的 wall attraction 惩罚
    """
    objs = room.moving_objects
    i = object_index

    x, y, theta = get_position(positions, room, i)
    width, length = objs[i].width, objs[i].length
    half_diag = np.sqrt(width ** 2 + length ** 2) / 2

    raw_penalty = 0.05 * ind_near_wall(positions, room, i, half_diag + 0.5)
    total_penalty = weight * raw_penalty

    if return_details:
        return total_penalty, {
            "object": i,
            "penalty": float(total_penalty),
            "raw_penalty": float(raw_penalty),
            "position": (float(x), float(y), float(theta)),
            "width": float(width),
            "length": float(length),
            "half_diag": float(half_diag),
            "target_distance": float(half_diag + 0.5)
        }

    return total_penalty
