## All the Individual Object constraint functions are defined here
from Class_Structures import *
from shapely.geometry import Polygon
from Individual import *
from Global_Details import *

@safe_execution
def in_bounds(positions, room, weight = 10): 

    """ This function ensures that all objects are within the room. This should be used in every objective function.
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
    """
    val = 0
    objs = room.moving_objects
    for i in range(len(room.moving_objects)):
        x, y, theta = get_position(positions, room, i)
        cs = corners(x, y, theta, objs[i].width, objs[i].length)
        for corner in cs: 
            val += (max(0, corner[0] - room.width)**2 + max(0, corner[1] - room.length)**2)
            val += (max(0, -corner[0])**2 + max(0, -corner[1])**2)
        
    return weight * val 
@safe_execution
def no_overlap(positions, room, weight=5, return_details=False):
    """ This function ensures that no objects overlap in the room. This should be used in every objective function. 
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
    """
    if not return_details:
        total = 0.0
        total += no_overlap_objects(positions, room, weight=weight, return_details=False)
        total += no_overlap_windows(positions, room, weight=weight, return_details=False)
        total += no_overlap_doors(positions, room, weight=weight, return_details=False)
        return total

    obj_obj_penalty, obj_obj_details = no_overlap_objects(
        positions, room, weight=weight, return_details=True
    )
    obj_win_penalty, obj_win_details = no_overlap_windows(
        positions, room, weight=weight, return_details=True
    )
    obj_door_penalty, obj_door_details = no_overlap_doors(
        positions, room, weight=weight, return_details=True
    )

    total = obj_obj_penalty + obj_win_penalty + obj_door_penalty

    return total, {
        "object_object_penalty": obj_obj_penalty,
        "object_window_penalty": obj_win_penalty,
        "object_door_penalty": obj_door_penalty,
        "object_object_details": obj_obj_details,
        "object_window_details": obj_win_details,
        "object_door_details": obj_door_details,
    }


@safe_execution
def aligned(positions, room):
    """ aligned is a function that penalises orientations that are not one of the cardinal directions.
        Since most furniture in a room is in one of the cardinal directions, we want to encourage this. 
        This constraint is quite week in order to not prevent rotations. This should be used in all rooms.
        Args: 
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
    """
    val = 0
    x_axis_vector = np.array([1.0, 0.0])
    y_axis_vector = np.array([0.0, 1.0])

    num_objects = len(positions) // 3
    for i in range(num_objects):
        theta = positions[3*i + 2]
        
        object_direction_vector = np.array([np.cos(theta), np.sin(theta)])
        
        dot_product_x = np.dot(object_direction_vector, x_axis_vector)
        dot_product_y = np.dot(object_direction_vector, y_axis_vector)
        
        penalty = 4 * (dot_product_x**2 * dot_product_y**2) / 5
        
        val += penalty
        
    return val

@safe_execution
def balanced(positions, room):

    """ This function ensures that the room is balanced.
    
        Args: 
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
    """
    
    if positions.shape[0] == 3: 
        return 0
    objs = room.moving_objects
    room_x, room_y = room.width/2, room.length/2
    av_x, av_y = 0.0, 0.0
    total_weight = 0.0
    for i in range(len(objs)):
        x, y, theta = get_position(positions, room, i)
        weight = objs[i].width * objs[i].length
        total_weight += weight
        av_x += weight * x
        av_y += weight * y
    
    av_x /= total_weight
    av_y /= total_weight

    val = (av_x - room_x)**2 + (av_y - room_y)**2
    return val 

@safe_execution
def wall_attraction(positions, room, weight=1): 
    """ This function is a very weak constraint that attracts the objects to near the walls 
        in order to prevent 'floating' objects - objects that are placed in the middle of the room. 
        This should be used in all rooms.
        
        Args:
        positions: list of floats, x, y, theta values for all objects in the room
        room: rectangular Room object
    """

    val = 0.0
    for i in range(len(room.moving_objects)):
        val += wall_attraction_individual(
            positions, room, i, weight=weight, return_details=False
        )
    return val 






                
















