import numpy as np 
from Class_Structures import * 
from shapely.geometry import Polygon
from Individual import *
from Global import * 

def _side_geometry(x, y, theta, width, length, side):
    front = np.array([-np.sin(theta), np.cos(theta)])
    right = np.array([np.cos(theta), np.sin(theta)])
    aliases = {'top': 'back', 'bottom': 'front'}
    side = aliases.get(side, side)
    if side == 'front':
        return np.array([x, y]) + front * length / 2, front
    if side == 'back':
        return np.array([x, y]) - front * length / 2, -front
    if side == 'right':
        return np.array([x, y]) + right * width / 2, right
    if side == 'left':
        return np.array([x, y]) - right * width / 2, -right
    raise ValueError(f"Unknown object side: {side}")


@safe_execution
def io_next_to(positions, room, object1_index, object2_index, side1=None, side2=None):
    """Place two object boundaries together with optional front/back/side control."""
    obj1 = room.moving_objects[object1_index]
    obj2 = room.moving_objects[object2_index]
    x1, y1, theta1 = get_position(positions, room, object1_index)
    x2, y2, theta2 = get_position(positions, room, object2_index)
    sides = ('front', 'back', 'left', 'right')

    if side1 is None and side2 is None:
        poly1 = Polygon(corners(x1, y1, theta1, obj1.width, obj1.length))
        poly2 = Polygon(corners(x2, y2, theta2, obj2.width, obj2.length))
        return 2.0 * poly1.distance(poly2) ** 2
    if side1 is None:
        return min(io_next_to(positions, room, object1_index, object2_index, s, side2) for s in sides)
    if side2 is None:
        return min(io_next_to(positions, room, object1_index, object2_index, side1, s) for s in sides)

    midpoint1, normal1 = _side_geometry(x1, y1, theta1, obj1.width, obj1.length, side1)
    midpoint2, normal2 = _side_geometry(x2, y2, theta2, obj2.width, obj2.length, side2)
    contact = np.sum((midpoint1 - midpoint2) ** 2)
    opposed = (1.0 + np.dot(normal1, normal2)) ** 2
    return 2.0 * contact + 2.0 * opposed


@safe_execution
def io_away_from(positions, room, object1_index, object2_index, min_dist = 1.0):
    """ This function ensures that two objects are away from each other in a room.
        For example, a bed should be away from a desk. 
        The bed should not be placed too close to the wardrobe.
        The wardrobe should not be directly adjacent to the bed.
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room
        object2_index: int, index of object2 in the room
        min_dist: float, minimum distance between the two objects. Please write this as a float, e.g. 2.0.

    
       

    """
    obj1 = room.moving_objects[object1_index]
    x1, y1, theta1 = get_position(positions, room, object1_index)
    corners1 = corners(x1, y1, theta1, obj1.width, obj1.length)
    
    if nan_check(corners1):
        return 1e9
        
    poly1 = Polygon(corners1)

    obj2 = room.moving_objects[object2_index]
    x2, y2, theta2 = get_position(positions, room, object2_index)
    corners2 = corners(x2, y2, theta2, obj2.width, obj2.length)
    
    if nan_check(corners2):
        return 1e9
        
    poly2 = Polygon(corners2)
    
    actual_distance = poly1.distance(poly2)

    if actual_distance >= min_dist:
        return 0.0
    else:
        deficit = min_dist - actual_distance
        penalty_multiplier = 100
        return penalty_multiplier * (deficit ** 2)

@safe_execution
def io_near(positions, room, object1_index, object2_index, max_dist = 3.0):
    """ The function next_to ensures that two objects are within a certain distance to each other. 
        They are not necessarily next to each other, but they are close.
        
        Args:
        room: rectangular Room object
        object1_index: Object object
        object2_index: Object object
        max_dist: furthest distance between the two objects. Please write this as a float, e.g. 3.0.

    """

    x1, y1, _ = get_position(positions, room, object1_index)
    x2, y2, _ = get_position(positions, room, object2_index)

    distance = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
    return min(max_dist - distance, 0.0)**2

@safe_execution
def io_parallel(positions, room, object1_index, object2_index):
    """ The function p_parallel ensures that two objects have the same orientation in a room.
        That is, that they are parallel to each other. It does not handle distance, so if 
        proximity is important, please combine this function with p_near, or p_next to, or even p_between. 
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room
        object2_index: int, index of object2 in  roomthe
    """
    _, _, theta1 = get_position(positions, room, object1_index)
    _, _, theta2 = get_position(positions, room, object2_index)
    # Parallel is invariant to a half turn.  Using the raw modulo difference
    # incorrectly treats angles close to 0 and 2*pi as far apart.
    return np.sin(theta1 - theta2) ** 2

@safe_execution
def io_facing(positions, room, object1_index, object2_index, both = False):
    """ The function facing ensures that object1 is facing object2 in a room.
        If both is True, then object2 will also be facing object1.
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room
        object2_index: int, index of object2 in the room
    """
    val = 0.0
    x1, y1, theta1 = get_position(positions, room, object1_index)
    x2, y2, theta2 = get_position(positions, room, object2_index)
    delta = np.array([x2 - x1, y2 - y1], dtype=float)
    distance = np.linalg.norm(delta)
    if distance < 1e-8:
        return 1e4

    target_direction = delta / distance
    front1 = np.array([-np.sin(theta1), np.cos(theta1)])
    val += (1.0 - np.dot(front1, target_direction)) ** 2

    if both:
        front2 = np.array([-np.sin(theta2), np.cos(theta2)])
        val += (1.0 + np.dot(front2, target_direction)) ** 2
        val += np.sin(theta1 - theta2) ** 2
    return 4.0 * val

@safe_execution
def io_under_central(positions, room, object1_index, object2_index):
    """ The function under ensures that object1 (a rug) is underneath object2 (any moving_object) and centered.
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room
        object2_index: int, index of object2 in the room
    """

    ## Under basically means that their positions are the same.
    x1, y1, theta1 = get_position(positions, room, object1_index)
    x2, y2, theta2 = get_position(positions, room, object2_index)

    val = ((x1 - x2)**2 + (y1 - y2)**2  + ((theta1%(2*np.pi)) - (theta2%(2*np.pi)))**2)
    return val 

@safe_execution
def io_on(positions, room, object1_index, object2_index):
    """ The function p_on ensures that object1 is on top of object2 (a rug) but does not ensure that it is centered.
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room
        object2_index: int, index of object2 in the room
    """

    obj2 = room.moving_objects[object2_index]   
 
    ## Under basically means that their positions are the same.
    obj1 = room.moving_objects[object1_index] 
    x1, y1, theta1 = get_position(positions, room, object1_index)
    x2, y2, theta2 = get_position(positions, room, object2_index)
    cs1 = corners(x1, y1, theta1, obj1.width, obj1.length)
    cs2 = corners(x2, y2, theta2, obj2.width, obj2.length)
    poly1 = Polygon(cs1)
    poly2 = Polygon(cs2)

    intersection = poly1.intersection(poly2)
    if intersection.area == poly1.area: 
        return 0.0

    lengths2 = np.roll(np.array(cs1), -1, axis = 0) - np.array(cs1)
    total_lengths = sum(np.linalg.norm(lengths2, axis = 1)**2)
    cs1 = np.array(cs1).reshape(-1, 2)
    cs2 = np.array(cs2).reshape(-1, 2)
    if intersection.area == 0: 
        dists = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                dists[i, j] = np.linalg.norm(cs1[i] - cs2[j])
        return np.min(dists) * total_lengths
    
    else: 
        x = np.array([[i, j] for i, j in zip(intersection.exterior.xy[0], intersection.exterior.xy[1])])
        lengths1 = np.roll(x, -1, axis = 0) - x
        lengths1 = np.linalg.norm(lengths1, axis = 1)
        lengths_on_rug = sum(lengths1**2)
    
        return total_lengths - lengths_on_rug

@safe_execution
def io_infront(positions, room, object1_index, object2_index, dist = 0.8, parallel = False):
    """ The function p_infront ensures that object1 is in front of object2 (both moving_objects i.e. not windows or doors). E.g a coffee table should be in front of a sofa....

        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, Object object
        object2_index: int, Object object
        dist: float, desired distance between two objects. E.g. if its a sofa and a coffee table, the distance should be around 0.8m, 
                                                            if its a sofa and a fireplace, the distance should be around 2m/2.5m.
    """

    ## want object1 position to be in front of object2 position in the frame of object2
    x1, y1, theta1 = get_position(positions, room, object1_index)
    x2, y2, theta2 = get_position(positions, room, object2_index)

    obj1 = room.moving_objects[object1_index]
    obj2 = room.moving_objects[object2_index]

    cs2 = corners(x2, y2, theta2, obj2.width, obj2.length) # TL, TR, BR, BL
    mid_front = np.array([(cs2[2][0] + cs2[3][0])/2, (cs2[2][1] + cs2[3][1])/2])
    mid2front = np.array([mid_front[0] - x2, mid_front[1] - y2])
    mid2front /= np.linalg.norm(mid2front)

    projection = mid_front + (dist + min(obj1.width, obj1.length)/2) * mid2front
    val = (projection[0] - x1)**2 + (projection[1] - y1)**2 
    if parallel == True: 
        val += 3*((theta1%(2*np.pi) - (theta2%(2*np.pi)))**2)
    return 4*val

@safe_execution
def io_perp(positions, room, object1_index, object2_index, center_object_index = None):
    """ The function p_perp ensures that two objects are aligned in a room perpendicularly. 
        If center is given, the objects will be aligned about that point. For example, 
        a sofa and chair might be aligned perpendicularly about a coffee table or a side table. Or a chair at the head of the table 
        might be aligned perpendicularly with the chairs closest to it on the sides of the table. 

        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room
        object2_index: int, index of object2 in the room
        center_object_index: int, index of object in room.moving_objects to be used as the pivot for the alignment (e.g. a coffee table or a table)
    """

    val = 0.0
    obj1, obj2 = room.moving_objects[object1_index], room.moving_objects[object2_index]
    x1, y1, theta1 = get_position(positions, room, object1_index)
    x2, y2, theta2 = get_position(positions, room, object2_index)

    cs1 = np.array(corners(x1, y1, theta1, obj1.width, obj1.length))# TL, TR, BR, BL
    cs2 = np.array(corners(x2, y2, theta2, obj2.width, obj2.length))

    mid_front1 = (cs1[2, :] + cs1[3, :])/2
    mid_front2 = (cs2[2, :] + cs2[3, :])/2

    dir1 = (cs1[3, :] - cs1[0, :])/np.linalg.norm(cs1[3, :] - cs1[0, :])
    dir2 = (cs2[3, :] - cs2[0, :])/np.linalg.norm(cs2[3, :] - cs2[0, :])

    ### Find t1, and t2 (intersection line lengths - want there to be a right angled triangle between each object)
    BA = mid_front2 - mid_front1
    t1 = np.dot(np.array([dir2[1], -dir2[0]]), BA) / np.dot(np.array([dir2[1], -dir2[0]]), dir1)
    t2 = np.dot(np.array([dir1[1], -dir1[0]]), BA) / np.dot(np.array([dir2[1], -dir2[0]]), dir1)
    
    if not center_object_index:
        lim = np.sqrt((0.8*obj1.width)**2 + (0.8*obj2.width)**2)
        val += (np.linalg.norm(BA) - np.sqrt(t1**2 + t2**2))**2 
        val += min(0.0, t1)**2 + min(0.0, t2)**2 # t1 and t2 should be bigger than 0 
        val += min(0.0, lim - np.sqrt(t1**2+ t2**2))**2 # t1 and t2 should not be too big
        val += ((max((theta1%(2*np.pi)), (theta2%(2*np.pi))) - min((theta1%(2*np.pi)), (theta2%(2*np.pi)))) - np.pi/2)**2 ## thetas should be pi/2 apart
    else: 
        center_obj = room.moving_objects[center_object_index]
        lim = np.sqrt((center_obj.width)**2 + (center_obj.length)**2)
        x3, y3, theta3 = positions[3*center_object_index:3*center_object_index + 3]
        val += min(0.0, t1)**2 + min(0.0, t2)**2 # t1 and t2 should be bigger than 0 
        val += (np.linalg.norm(BA) - np.sqrt((t1**2 + t2**2)))**2 ## mid_front1, mid_front2, and intersection point should make a right angled triangle 
        C = np.array([x1, y1]) + t1 * dir1 
        val += (C[0] - x3)**2 + (C[1] - y3)**2 # C should be the center of the center object
        val += min(0.0, lim - np.sqrt(t1**2+ t2**2))**2 # t1 and t2 should not be too big
        val += ((max((theta1%(2*np.pi)), (theta2%(2*np.pi))) - min((theta1%(2*np.pi)), (theta2%(2*np.pi)))) - np.pi/2)**2 ## thetas should be pi/2 apart
    return val

@safe_execution
def io_surround(positions, room, central_object_index, object_indices):
    """ This function ensures that central_object is surrounded by all the objects in object_indices.
        For a table and chairs, the chairs are arranged as a functional cluster along the long sides
        and ends of the table. Other object groups use the original surround arrangement.

        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        central_object_index: int, Object object
        object_indices: list of ints, indices of Object objects
    """

    if not object_indices:
        return 0.0

    center_obj = room.moving_objects[central_object_index]
    center_x, center_y, center_theta = get_position(
        positions, room, central_object_index
    )
    cos_t, sin_t = np.cos(center_theta), np.sin(center_theta)
    val = 0.0
    count = len(object_indices)

    center_name = str(center_obj.name).lower().replace("_", " ").replace("-", " ")
    center_words = center_name.split()
    center_is_table = (
        "table" in center_words
        or "desk" in center_words
        or "workstation" in center_words
    )
    all_are_chairs = all(
        "chair" in str(room.moving_objects[index].name).lower().replace("_", " ").replace("-", " ").split()
        for index in object_indices
    )

    if center_is_table and all_are_chairs:
        gap = 0.05 if ("desk" in center_words or "workstation" in center_words) else 0.15
        half = count // 2
        spacing = min(0.65, center_obj.width / max(half, 1))
        offsets = [(i - (half - 1) / 2.0) * spacing for i in range(half)]
        slots = []

        # Chairs first fill both long sides, then the table ends.
        for local_x in offsets:
            slots.append((local_x, -1.0, "long_side"))
        for local_x in offsets:
            if len(slots) >= count:
                break
            slots.append((local_x, 1.0, "long_side"))
        for side in (-1.0, 1.0):
            if len(slots) >= count:
                break
            slots.append((side, 0.0, "end"))

        for object_index, slot in zip(object_indices, slots):
            obj = room.moving_objects[object_index]
            if slot[2] == "long_side":
                local_x = slot[0]
                local_y = slot[1] * (
                    center_obj.length / 2.0 + obj.length / 2.0 + gap
                )
            else:
                local_x = slot[0] * (
                    center_obj.width / 2.0 + obj.length / 2.0 + gap
                )
                local_y = 0.0

            target_x = center_x + local_x * cos_t - local_y * sin_t
            target_y = center_y + local_x * sin_t + local_y * cos_t
            x, y, _ = get_position(positions, room, object_index)
            val += (x - target_x) ** 2 + (y - target_y) ** 2
            val += io_facing(positions, room, object_index, central_object_index)

        return 3.0 * val + no_overlap(positions, room) + in_bounds(positions, room)

    for slot, object_index in enumerate(object_indices):
        obj = room.moving_objects[object_index]
        angle = 2.0 * np.pi * slot / count
        local_x = np.cos(angle) * (center_obj.width / 2.0 + obj.length / 2.0 + 0.15)
        local_y = np.sin(angle) * (center_obj.length / 2.0 + obj.length / 2.0 + 0.15)
        target_x = center_x + local_x * cos_t + local_y * sin_t
        target_y = center_y + local_x * sin_t - local_y * cos_t
        x, y, _ = get_position(positions, room, object_index)
        val += (x - target_x) ** 2 + (y - target_y) ** 2
        val += io_facing(positions, room, object_index, central_object_index)

    return 3.0 * val + no_overlap(positions, room)


@safe_execution
def io_not_facing(positions, room, object1_index, object2_index):
    """ The function facing ensures that object1 is NOT facing object2 in a room.
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room
        object2_index: int, index of object2 in the room
    """
    val = 0.0

    object1 = room.moving_objects[object1_index]
    x1, y1, theta1 = get_position(positions, room, object1_index)
    x2, y2, theta2 = get_position(positions, room, object2_index)

    cs1 = np.array(corners(x1, y1, theta1, object1.width, object1.length))# TL, TR, BR, BL
    tl1, tr1, br1, bl1 = cs1
    dir1 = np.array([bl1[0] - tl1[0], bl1[1] - tl1[1]])
    dir1 /= np.linalg.norm(dir1)

    ## Line 1 goes from front left corner onward, line 2 goes from front right corner 
    ## distance of object2 from line1
    dist1 = abs((bl1[1] - tl1[1])*x2 - (bl1[0] - tl1[0])*y2 + bl1[0]*tl1[1] - bl1[1]*tl1[0])/np.sqrt((bl1[0] - tl1[0])**2 + (bl1[1] - tl1[1])**2)
    ## distance of object2 from line2
    dist2 = abs((br1[1] - tr1[1])*x2 - (br1[0] - tr1[0])*y2 + br1[0]*tr1[1] - br1[1]*tr1[0])/np.sqrt((br1[0] - tr1[0])**2 + (br1[1] - tr1[1])**2)
    ## distance between the two lines is width, therefore want dist1 + dist2 > width 
    val += min((dist1 + dist2) - object1.width, 0.0)**2
    return val 

@safe_execution
def io_between(positions, room, object1_index, object2_index, object3_index): 
    
    """ The function p_between ensures that object1 is in between the two objects object2 and object3 (specifically 
        between the left and right side of the two objects).  
        This would be used for something like a side table being between two chairs, or a bed being between two nightstands. 
        This is not used for something like a dining table between two chairs, as the chairs are not side by side. It is also 
        not used for a coffee table between a sofa and a tv, as the sofa and tv are not side by side.
        Or even a nightstand going between two beds. This can be used instead of two p_next_to functions, or in conjunction with them.
        
        Args: 
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
        object1_index: int, index of object1 in the room (** this is the object that will go in between the other two objects)
        object2_index: int, index of object2 in the room
        object3_index: int, index of object3 in the room
        sides: list of two strings, either ['left', 'right'] or ['front', 'front']. ['left', 'right'] would be used to place an object in between the 
                left and right sides of the other objects (e.g. a bed between 2 nighstands) and ['front', 'front'] would be used to place an object in between the
                front sides of the other objects (e.g. for a coffee table between a sofa and a tv/fireplace. )
    """


    vali1 = io_next_to(positions, room, object1_index, object2_index, side1 = 'left', side2 = 'right')
    valj1 = io_next_to(positions, room, object1_index, object3_index, side1 = 'right', side2 = 'left')
    val1 = vali1 + valj1

    vali2 = io_next_to(positions, room, object1_index, object2_index, side1 = 'right', side2 = 'left')
    valj2 = io_next_to(positions, room, object1_index, object3_index, side1 = 'left', side2 = 'right')
    val2 = vali2 + valj2

    return min(val1, val2)


