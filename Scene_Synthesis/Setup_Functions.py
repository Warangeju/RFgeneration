import re

import numpy as np
from Class_Structures import Object, Room, Region

def create_room(width, length, height=2.7):
    """ A function that creates an empty room.
        Inputs:
        width: float, width of the room (meters)
        length: float, length of the room (meters)
        height: float, height of the room (meters)
        Outputs:
        room: Room, an empty room with the specified dimensions
    """

    new_room = Room(width, length, height)
    new_room.fixed_objects = []

    return new_room

def create_fixed_object(room, name, width, length, height, wall, position=None):
    """ A function that creates an object.
        Inputs:
        room: Room for the object to be put in
        name: str, name of the object all lowercase. E.g. 'window'
        width: float, width of the object (m)
        length: float, length of the object (m)
        height: float, height of the object (m)
        wall: wall for the object to be put on, one of 'north', 'east', 'south', 'west'
        position: float object (between 0 and 1) that determines where on the wall it is placed. E.g if wall is 'north', 
                  position might be 0.5, which means the object is at position (0.5*room.width, room.length).
    """

    if wall not in ['north', 'east', 'south', 'west']:
        print("Invalid wall entered. Please enter one of 'north', 'east', 'south', 'west'.")
        return 
    
    elif wall == 'north':
        if name == 'door':
            x = width + position*(room.width - width)
            y = room.length
            theta = np.pi
        else: 
            x = width/2 + position*(room.width - width)
            y = room.length
            theta = np.pi
    
    elif wall == 'east':
        
        if name == 'door':
            x = room.width
            y = position*(room.length - width)
            theta = np.pi/2
        else:
            x = room.width
            y = width/2 + position*(room.length - width)
            theta = np.pi/2
    
    elif wall == 'south':

        if name == 'door':
            x = position*(room.width - width)
            y = 0
            theta = 0
        else:
            x = width/2 + position*(room.width - width)
            y = 0
            theta = 0

    else:

        if name == 'door':
            x = 0
            y = width + position*(room.length - width)
            theta = 3*np.pi/2
        else: 
            x = 0
            y = width/2 + position*(room.length - width)
            theta = 3*np.pi/2
    
    obj = Object(name, width, length, height, position=(x, y, theta))
    obj.z = height / 2
    room.fixed_objects += [obj]
    return 


def remove_object(room, obj_index):
    """ A function that removes an object from the room.
        Inputs:
        room: Room, the room from which the object is to be removed
        obj_index: index of object to be removed 
    """

    obj = room.moving_objects[obj_index]
    room.moving_objects.remove(obj)
    return

def region_setup(room, name, index):

    """ A function that initialises the regions in a room randomly.
        Inputs:
        room: Room, the room from which the object is to be removed
        name: str, the name of the region e.g 'sleeping'
        index: int, the index of the region (0, 1, 2, ...). First one must be 0, and the rest must be in order.
    """

    x = np.random.uniform(0, room.width)
    y = np.random.uniform(0, room.length)

    region = Region(name, x, y, index)
    room.regions += [region]

    return

def _valid_object_dimensions(room, name, width, length, placement="floor"):
    """Normalize LLM dimensions before an Object reaches optimization/drawing."""
    label = str(name).strip().lower()
    defaults = {
        "rug": (min(2.4, float(room.width) * 0.55), min(1.8, float(room.length) * 0.35)),
        "painting": (1.0, 0.1), "wall art": (1.0, 0.1),
        "mirror": (0.8, 0.1), "wall clock": (0.4, 0.1),
        "table lamp": (0.3, 0.3), "lamp": (0.3, 0.3),
        "vase": (0.2, 0.2), "decorative vase": (0.2, 0.2),
        "framed photo": (0.3, 0.1), "chandelier": (0.6, 0.6),
    }
    fallback = next((dims for key, dims in defaults.items() if key in label), None)
    if fallback is None:
        fallback = (0.6, 0.6) if placement == "floor" else (0.4, 0.2)
    try:
        w = float(width)
        l = float(length)
    except (TypeError, ValueError):
        w, l = fallback
        print(f"[dimension repair] {name!r}: ({width!r}, {length!r}) -> ({w:.3f}, {l:.3f})")
    if not np.isfinite(w) or w <= 0:
        w = fallback[0]
    if not np.isfinite(l) or l <= 0:
        l = fallback[1]
    # Prevent malformed generations from creating objects larger than the room.
    w = min(w, max(0.1, float(room.width) * 0.9))
    l = min(l, max(0.1, float(room.length) * 0.9))
    return w, l


def create_moving_object(room, name, width, length, height, region_name, index):
    """ A function that creates an object.
        Inputs:
        room: Room for the object to be put in
        name: str, name of the object all lowercase. E.g. 'window'
        width: float, width of the object (m)
        length: float, length of the object (m)
        height: float, height of the object (m)
        region_name: str, name of the region where the object is to be placed
        index: int, index of the object in the room's object list
    """
    
    width, length = _valid_object_dimensions(room, name, width, length, "floor")
    region_index = room.find_region_index(region_name)
    if region_index == None: 
        print("Region not found.")
        new_object = Object(name, width, length, height, position=(room.center[0], room.center[1], 0.0), index=index)
        new_object.z = height / 2
        room.moving_objects += [new_object]
        return 

    ## Give the orientation of the closest wall? 
    def closest_wall(room, x, y):
        wall_distances = np.array([x, room.width - x, y, room.length - y])
        min_arg = np.argmin(wall_distances)
        if min_arg == 0:
            theta = 3*np.pi/2
        elif min_arg == 1:
            theta = np.pi/2
        elif min_arg == 2:
            theta = 0
        else:
            theta = np.pi
        return theta
    
    obj_theta = closest_wall(room, room.regions[region_index].x, room.regions[region_index].y)
    obj_x = np.random.uniform(0, room.width)
    obj_y = np.random.uniform(0, room.length)

    new_object = Object(name, width, length, height, region=region_name, index=index, position=(obj_x, obj_y, obj_theta))
    new_object.z = height / 2
    room.moving_objects += [new_object]

    return

def create_tertiary_object(room, name, width, length, height, tertiary, index):
    """ A function that creates and places a tertiary object 
        Inputs:
        room: Room for the object to be put in
        name: str, name of the object all lowercase. E.g. 'painting'
        width: float, width of the object (m)
        length: float, length of the object (m)
        height: float, height of the object (m)
        index: int, index of the object in the room's tertiary object list
        tertiary: str, tertiary object type, one of "wall" (for objects that go on the wall e.g. painting),
                 "floor" (for objects that go on the floor e.g. rug), "ceiling" (for objects that go on the ceiling e.g. chandelier), 
                 "table" (for objects that go on a table e.g. lamp). 
    """
    width, length = _valid_object_dimensions(room, name, width, length, tertiary)
    orientations = [0, np.pi/2, np.pi, 3*np.pi/2]
    position = (np.random.uniform(0, room.width), np.random.uniform(0, room.length), orientations[np.random.randint(0, 4)])
    new_object = Object(name, width, length, height, position=position, index=index, tertiary=tertiary)
    room.tertiary_objects += [new_object]

    return


def set_z(room, constraints):
    """Set z from the surface supporting each object."""
    for obj in room.fixed_objects + room.moving_objects:
        obj.z = obj.height / 2

    supports = {}
    names = r"(?:on_top_central|on_top_corner|on_wall_near|ceiling_above)"
    patterns = [
        names + r"\(positions,\s*room,\s*(\d+),\s*(\d+)",
        r"check_and_call\(\s*['\"]" + names + r"['\"]\s*,\s*positions,\s*room,\s*(\d+),\s*(\d+)",
    ]
    for pattern in patterns:
        for tertiary_index, support_index in re.findall(pattern, constraints):
            supports[int(tertiary_index)] = int(support_index)

    for index, obj in enumerate(room.tertiary_objects):
        support_index = supports.get(index)
        obj.support_index = support_index
        if obj.tertiary == "ceiling":
            obj.z = room.height - obj.height / 2
        elif obj.tertiary == "wall":
            if support_index is None:
                obj.z = room.height / 2
            else:
                support = room.moving_objects[support_index]
                obj.z = min(room.height - obj.height / 2, support.height + obj.height / 2)
        elif obj.tertiary == "table" and support_index is not None:
            support = room.moving_objects[support_index]
            obj.z = support.height + obj.height / 2
        else:
            obj.z = obj.height / 2

def distance_point_from_line(p1, p2, p):
    """ Perpendicular distance of p from the line going from p1 to p2. 
        Args: 
        p1: tuple, point 1
        p2: tuple, point 2
        p: tuple, point to find distance from
        
    """
    dist = abs((p2[1] - p1[1])*p[0] - (p2[0] - p1[0])*p[1] + p2[0]*p1[1] - p2[1]*p1[0])/np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
    return dist 


def LINK(positions, room, object_indices):
    """ The function LINK links all the objects with the the indices in object_indices. 
        This means that the objects will move together. 
        
        Args: 
        positions: list of tuples, the positions of the objects to be linked
        room: Room, the room where the objects are
        object_indices: list of integers, the indices of the objects to be linked
    """

    val = 0

    for i in range(len(object_indices)):
        xi, yi, theta_i = positions[i]
        for j in range(i, len(object_indices)):
            xj, yj, theta_j = positions[j]
            
            distance = (xi - xj)**2 + (yi - yj)**2 + (theta_i - theta_j)**2
            val += distance
    
    return val 
