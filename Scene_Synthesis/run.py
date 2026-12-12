import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import openai
import requests
from dotenv import load_dotenv
from scipy.optimize import Bounds, differential_evolution, minimize
from Setup_Functions import *
from Class_Structures import *
from Individual import *
from InterObject import *
from Global import *
from Metrics import *
from Tertiary import *
from optimizer.geometry_repair import metric_repair_room
from optimizer.primary_planner import *
from optimizer.primary_repair import *
from optimizer.repair_replanner import *
from optimizer.secondary_planner import *
from optimizer.secondary_repair import *
from optimizer.staged_planner import *

scene_dir = Path(__file__).resolve().parent
os.chdir(scene_dir)
project_dir = scene_dir.parent
cards_dir = scene_dir / "BlankConstraints"
load_dotenv(project_dir / "hidden.env")

api_key = os.environ["OPENAI_API_KEY"]
base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
client = openai.Client(api_key=api_key, base_url=base_url)
url = base_url + "/chat/completions"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

with (cards_dir / "fixed_function_cards_embedded.json").open(encoding="utf-8") as file:
    embedded_fixed_cards = json.load(file)
with (cards_dir / "inter_function_cards_embedded.json").open(encoding="utf-8") as file:
    embedded_inter_cards = json.load(file)

scene_descriptor = "A bedroom that is 4m x 5m, with a large bed and a wardrobe."

scene_analysis_prompt = f"""
Analyze only the requirements explicitly stated or directly expressed in the scene description below.
Do not add recommended furniture, decorations, relations, dimensions, quantities, or functional zones.

Scene description:
{scene_descriptor}

Use these classification rules:

1. functional_zones
Independent room functions or activity areas stated in the description, such as sleeping, dining, working, reading, or dressing.

2. primary_objects
The single most important anchor object for each functional zone. A primary object is the object that best defines the zone. Assign at most one primary object to each zone. Rugs and mats are never primary objects.

3. primary_relations
Explicit spatial requirements involving a primary object and a wall, window, door, socket, another primary object, or a named area of the room.

4. secondary_objects
Other explicitly requested floor-standing furniture, plants, or usable objects that are not the primary anchor of a zone. Objects placed on walls, ceilings, tables, or other furniture are not secondary objects. Rugs and mats are not secondary objects.

5. secondary_relations
Explicit spatial requirements involving a secondary object and a fixed room feature, primary object, or another secondary object.

6. tertiary_objects
Explicitly requested rugs or mats, wall-mounted objects, ceiling objects, and objects placed on top of furniture. Examples include paintings, mirrors, lamps, computers, televisions placed on units, and chandeliers.

7. tertiary_relations
Explicit support, attachment, alignment, proximity, or placement requirements involving tertiary objects, such as above a bed, on a desk, centered over a table, or attached to a wall.

Preserve object names, quantities, dimensions, zones, and relations exactly when supplied. A relation belongs to the level of the object it primarily constrains. If the description does not contain a value for a category, return an empty string. Return valid JSON only, using exactly this structure:
{{
  "functional_zones": "semicolon-separated requirements",
  "primary_objects": "semicolon-separated requirements",
  "primary_relations": "semicolon-separated requirements",
  "secondary_objects": "semicolon-separated requirements",
  "secondary_relations": "semicolon-separated requirements",
  "tertiary_objects": "semicolon-separated requirements",
  "tertiary_relations": "semicolon-separated requirements"
}}
"""

scene_analysis_response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": scene_analysis_prompt}],
    temperature=0.0,
    response_format={"type": "json_object"},
)
scene_analysis = json.loads(scene_analysis_response.choices[0].message.content)

functional_zones = str(scene_analysis.get("functional_zones", "")).strip()
primary_objects_input = str(scene_analysis.get("primary_objects", "")).strip()
primary_relations_input = str(scene_analysis.get("primary_relations", "")).strip()
secondary_objects_input = str(scene_analysis.get("secondary_objects", "")).strip()
secondary_relations_input = str(scene_analysis.get("secondary_relations", "")).strip()
tertiary_objects_input = str(scene_analysis.get("tertiary_objects", "")).strip()
tertiary_relations_input = str(scene_analysis.get("tertiary_relations", "")).strip()

file_path1 = os.path.join("BlankConstraints", "Setup_Functions.py")
with open(file_path1, "r") as file:
    file_contents1 = file.read()

file_path2 = os.path.join("BlankConstraints", "Individual.py")
with open(file_path2, "r") as file:
    file_contents2 = file.read()

file_path3 = os.path.join("BlankConstraints", "InterObject.py")
with open(file_path3, "r") as file:
    file_contents3 = file.read()

file_path4 = os.path.join("BlankConstraints", "Tertiary.py")
with open(file_path4, "r") as file:
    file_contents4 = file.read()

with open(cards_dir / "furniture_dimensions_all_3d.json", "r") as file:
    furniture_dimensions = json.load(file)

with open(cards_dir / "place.json", "r") as file:
    place_data = json.load(file)


def remove_identical_lines(function):
    lines = function.split("\n")
    unique_lines = []
    for i in range(len(lines)):
        line = lines[i]
        if line not in unique_lines:
            unique_lines.append(line)
    return ("\n").join(unique_lines)


def check_and_call(func_name, *args, **kwargs):
    """Calls a generated constraint when it exists."""
    func = globals().get(func_name)
    return func(*args, **kwargs) if callable(func) else 1e6


def post_json(url, headers, data, max_attempts=6):
    """Send a JSON request with bounded retries."""
    last_error = None
    for attempt in range(max_attempts):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=180)
            if response.status_code not in {408, 429, 500, 502, 503, 504}:
                return response
            last_error = RuntimeError(
                f"HTTP {response.status_code}: {response.text[:300]}"
            )
        except requests.RequestException as exc:
            last_error = exc
        if attempt + 1 < max_attempts:
            time.sleep(min(30, 2**attempt))
    raise last_error


def call_openai(prompt):
    """Helper function to call OpenAI's API and return the response content."""
    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]}
    response = post_json(url, headers, data)
    if response.status_code == 200:
        response_data = response.json()
        if "```python" in response_data["choices"][0]["message"]["content"]:
            response = (
                response_data["choices"][0]["message"]["content"].split("```python")[1]
            ).split("```")[0]
        elif "```" in response_data["choices"][0]["message"]["content"]:
            response = (
                response_data["choices"][0]["message"]["content"].split("```")[1]
            ).split("```")[0]
        else:
            response = response_data["choices"][0]["message"]["content"]
        return response
    else:
        print("Failed to get a response", response.text)
        return


lang_prompt1 = (
    """ I am designing the layout for a """
    + scene_descriptor
    + """. Give me the dimensions of the room, as well as the number of windows, 
doors,sockets. For each of these, tell me the dimensions in meters, which wall it should be on, as well as where on the wall it should 
be (a value between 0 and 1 determining how far along the wall it should be). Here is an example for a room and window set up: 
{Room: width = 5, length = 6}, {Object type: window, width = 1, length = 0.1, wall = south, position = 3}. The windows and doors should all 
have length 0.1. Ensure that every object has dimensions, position, and wall. No other text please. Just the list with no commentary or explanation.
"""
)

lang1output = call_openai(lang_prompt1)
objects = lang1output.split("}, {") if lang1output else []


prompt1 = (
    """The functions in the following file are used to create a room and out objects in it: """
    + file_contents1
    + """. The room is described 
as """
    + scene_descriptor
    + """. For every element in this list, """
    + str(objects)
    + """, translate it into a function call using the file attached.
For example, given the room descriptor 'a small kitchen' as well as the list: {Room: width = 5, length = 6}, 
{Object type: window, Number: 1, width = 1, length = 0.1, wall = south, position = 0.3}, the output would be:
kitchen = create_room(5, 6), create_fixed_object(kitchen, 'window', 1, 0.1, 'south', position = 0.3).Door and window dimensions should be proportionate
to the room size. Smaller rooms require smaller doors and windows. Return only the python script. 
No other text. Please ensure the correct number of inputs are given for each function."""
)


response1 = call_openai(prompt1)

lines = response1.split("\n")
response1 = [i for i in lines if "create_room" in i]
for line in response1:
    if "=" not in line:
        response1 = ["room = " + line]
for line in lines[1:]:
    if "create_fixed_object" in line:
        response1.append(line)

response1 = ("\n").join(response1)

width = (response1.split("create_room("))[1].split(",")[0]
length = (response1.split("create_room("))[1].split(",")[1].split(")")[0]
room_name = (response1.split("create_room("))[0].split("=")[0].strip()

lang_prompt2 = f"""I am designing the layout of a {scene_descriptor} that is {width}m x {length}m. Interior designers
suggest that a good layout will have different regions in the room for different functions. What regions should I use, and how many regions 
(minimum is 1 region - small rooms, e.g. 3x3, 2x3, etc, should only have 1 region, small medium sized rooms will have 2, 3x4, 4x3, 4x4, medium will have 3, etc) 
should there be based on the description, as well as the size of the room. Make sure to not add too many regions as this causes overcrowding 
(very few rooms will have more than 4 regions). Return this as a simple bullet list of regions to 
include. Return these in list of priority order. Do NOT add too many regions.
Only return the list of regions. No other information please.
Must include: "{functional_zones}".
"""


lang2output = call_openai(lang_prompt2)

prompt2 = (
    "Given the room name: "
    + room_name
    + ", and the regions: "
    + lang2output
    + """, using the function region_setup defined below, 
initialise each region. For example 'eating region' might output 'region_setup(kitchen, 'eating', 0). Where possible the region name ('eating') should be 
only one word. No other text please, 
only the python script. Don't include the function in the output. The function is: 
def region_setup(room_name, name, index):
    '''A function that initialises the regions in a room randomly.
        Inputs:
        room_name: Room obj (this should be the name of the room)
        name: str, the name of the region e.g 'sleeping'
        index: int, the index of the region (0, 1, 2, ...). First one must be 0, and the rest must be in order.
    '''
    return
"""
)

response2 = call_openai(prompt2)
global_context = globals().copy()
local_context = {}
exec(
    response1 + "\n" + response2.replace("'" + room_name + "'", room_name),
    global_context,
    local_context,
)

fixed_objects = ""
for i in range(len(local_context[room_name].fixed_objects)):
    if i < len(local_context[room_name].fixed_objects) - 1:
        fixed_objects += local_context[room_name].fixed_objects[i].name + ", "
    else:
        fixed_objects += local_context[room_name].fixed_objects[i].name + "."

region_names = ""
list_region_names = []
for i in range(len(local_context[room_name].regions)):
    if i < len(local_context[room_name].regions) - 1:
        region_names += local_context[room_name].regions[i].name + ", "
        list_region_names.append(local_context[room_name].regions[i].name)
    else:
        region_names += local_context[room_name].regions[i].name + "."
        list_region_names.append(local_context[room_name].regions[i].name)
num_primary_objects = len(list_region_names)
num_regions = len(list_region_names)

if "'" + room_name + "'" in response2:
    response2 = response2.replace("'" + room_name + "'", "local_context[room_name]")
elif '"' + room_name + '"' in response2:
    response2 = response2.replace('"' + room_name + '"', "local_context[room_name]")
else:
    response2 = response2.replace(room_name, "local_context[room_name]")

lang_prompt3 = f"""The room is described as {scene_descriptor}. The size of the room is {width} m x {length}m .
Now for each one of the regions: {region_names}, select the most important object and provide its dimensions (width of back, length of side, NO height) in meters.
ONLY one object per region. For example,Sleeping: Queen Bed - Width: 1.8m, Length: 2.1m.Include any objects that go on the walls (e.g., wall art), but exclude rugs/mats.
Here is a reference list of furniture dimensions: {json.dumps(furniture_dimensions)}.
NOTE: Use this list as a baseline, but STRICTLY ADAPT the specific dimensions to the room size:
Do not strictly limit yourself to the reference list if the room requires a different size.
Based on design principles, provide the dimensions strictly in this format. Give no other information please.
Must include: "{primary_objects_input}".
"""


lang3output = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": lang_prompt3}],
    max_tokens=2000,
)

print(lang3output.choices[0].message.content)

lang_prompt4 = f"""Objects: {lang3output.choices[0].message.content}.List the placement constraints and considerations for each object. 
Use the room described as {scene_descriptor}. Use the room size {str(width)}m x {str(length)}m.Use only fixed objects in the room. 
Fixed objects like walls, windows, doors,Make every constraint refer to one specific fixed object.
Return a bullet list for each object. State things like whether it should be against a wall, or which side should be accessible for use 
(most objects will need an accessible constraint e.g. front of wardrobe needs to be accessible - however very few objects need all of their sides to be accessible 
and very few need their back to be accessible.) or if its tall, maybe it shouldn't block a window, etc. Bear in mind the size of the room, for example if the room is 
large, then the front, left, and right of the bed should be accessible, but if the room is very small, maybe only one side of the bed needs to be accessible.For example,
"### Object Name
- **constraint one.
- **constraint two.
- **       .
Here is a reference list of furniture dimensions: {json.dumps(place_data)}.
NOTE:
- Use this list only as a baseline.
- Adapt the constraints to the room size.
- Adapt the constraints to the room description.
- Give only concrete constraints and considerations.
- Do not use vague words.
- Do not invent dependency objects.
- Use fixed objects only.

Must meet the applicable requirements in: "{primary_relations_input}".
"""

lang4output = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "system",
            "content": (
                "You may use the provided reference file(s) as supplementary background material, but they are not the sole source of truth."
                "Prioritize the user's current task and instructions."
                "Use the reference material only when relevant."
                "Do not restrict the answer to the reference file."
                "If the file is incomplete, use general reasoning and knowledge to produce a complete response."
                "Do not summarize or mirror the file unless explicitly asked."
                "The final response should be guided by the user's request, not by the structure of the reference file."
            ),
        },
        {"role": "user", "content": lang_prompt4},
    ],
    max_tokens=2000,
)

print(lang4output.choices[0].message.content)

lang_prompt5 = f"""Tell me all of the constraints and considerations between the objects in this list {lang3output.choices[0].message.content} that depend only on each other.
These objects are for different regions, so the constraints should only really be about them being away from each other at least 600mm or near each other, 
nothing more specific. For example, maybe a desk should not be close to a bed, etc. The room is described as {scene_descriptor}, with size: {str(width)} m x {str(length)} m
Only give the constraints and considerations between objects, no other information.The object name must be consistent with {lang4output.choices[0].message.content}
Must meet the applicable requirements in: "{primary_relations_input}".
"""


lang5output = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "system",
            "content": (
                "Use short, direct sentences."
                "Use one constraint per bullet."
                "Write hard constraints only."
                "Prefer exact distances."
                "Do not explain reasons."
                "Do not use vague words such as ideally, preferably, reasonable, sufficient, or recommended."
            ),
        },
        {"role": "user", "content": lang_prompt5},
    ],
    max_tokens=2000,
)

print(lang5output.choices[0].message.content)

lang_prompt6 = f"""Given a room described as: {scene_descriptor}, with size:{str(width)}m x {str(length)} m with these regions within 
it: {region_names}, and these primary objects already in it: {lang3output.choices[0].message.content}, what other objects should be added in? 
Give me 0-3 objects per region (depending on the size of the room - fewer objects for smaller rooms, and more objects for larger room) that should be added 
into the room (so make sure they are the most appropriate/necessary objects for their regions). Ensure to add objects that are necessary,e.g. if there's a desk, always add a 
desk chair. Try not to give objects that are redundant, e.g. if there is a tv stand in the room, you don't need a media console.
Objects should be things like furniture or plants or other objects that sit on the floor.
For each one, make sure that they make sense to go into one of the regions, and tell me which region they should go into. There can be more than one of 
each object kind (eg. multiple dining chairs or multiple nightstands) so make sure to specify how many of each object. Make sure to also give the dimensions of every object in meters (width of the back 
of the object and length of the side of the object but NOT HEIGHT). Remove any objects that are not placed directly on the floor, e.g. table lamp,
and remove any objects that are mounted on the wall (e.g. paintings). Don't include rugs. For example,region name: object name  - Width: 1.8m, Length: 2.1m.
Here is a reference list of furniture dimensions: {json.dumps(furniture_dimensions)}.
NOTE: Use this list as a baseline, but STRICTLY ADAPT the specific dimensions to the room size.Only give objects that get placed onto the floor. Give no other text in the response. 
Only the list of objects.
Must include: "{secondary_objects_input}".
"""


lang6output = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": lang_prompt6}],
    max_tokens=1000,
)

print(lang6output.choices[0].message.content)

lang_prompt7 = f"""For each of these objects {lang6output.choices[0].message.content}, tell me all of the considerations and constraints for its placement 
within the room that depends only on fixed features in the room like walls, windows, doors etc. (return these as a bullet list for each object). 
Include practical things like whether it should be against a wall and what side of the object (one of: left, right, back, front) or if it should be
against a wall, or which side should be accessible for use (Most objects will have an accessible constraint -
 this would be something like the wardrobe needs to be accessible from the front so that the doors can open, or the bed needs to be accessible from the sides
 - but only give necessary accessible constraints. If an object can have its side against something, then don't say its side needs to be accessible 
 e.g. for a nightstand, etc). The room is described as {scene_descriptor}. Don't include any constraints that depend on other objects. Note that if there are 
two instances of the same object, their constraint lists must be kept separate. Do not assume that identical object types share the same constraints.
 Only give these constraints and considerations, no other information.Here is a reference list of furniture dimensions: {json.dumps(place_data)}. 
Must meet the applicable requirements in: "{secondary_relations_input}".
"""

lang7output = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "system",
            "content": (
                "You may use the provided reference file(s) as supplementary background material, but they are not the sole source of truth."
                "Prioritize the user's current task and instructions."
                "Use the reference material only when relevant."
                "Do not restrict the answer to the reference file."
                "If the file is incomplete, use general reasoning and knowledge to produce a complete response."
                "Do not summarize or mirror the file unless explicitly asked."
                "The final response should be guided by the user's request, not by the structure of the reference file."
            ),
        },
        {"role": "user", "content": lang_prompt7},
    ],
    max_tokens=2000,
)

print(lang7output.choices[0].message.content)

lang_prompt8 = f"""Tell me all of the constraints and considerations between the objects in this list {lang6output.choices[0].message.content} as well as 
in this list {lang3output.choices[0].message.content}. For example, a desk chair should have its front against the front of the desk, or the left side of one 
of the nightstands should be against the right side of the bed, etc.  Be specific with relationships between objects to include sides (one of: left, right, back, front) 
if appropriate, or minimum/maximum distances between objects etc. The room is described as {scene_descriptor}.
Only give the constraints and considerations between objects in {lang6output.choices[0].message.content} and {lang3output.choices[0].message.content} , but not only for objects in{lang3output.choices[0].message.content}.no other information.
Note that if there are two instances of the same object, their constraint lists must be kept separate. Do not assume that identical object types share the same constraints.Dont use possessive pronoun 
Must meet the applicable requirements in: "{secondary_relations_input}".
"""

lang8output = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "system",
            "content": (
                "Use short, direct sentences."
                "Use one constraint per bullet."
                "Write hard constraints only."
                "Prefer exact distances."
                "Do not explain reasons."
                "Do not use vague words such as ideally, preferably, reasonable, sufficient, or recommended."
            ),
        },
        {"role": "user", "content": lang_prompt8},
    ],
    max_tokens=2000,
)

print(lang8output.choices[0].message.content)

lang_prompt9 = f"""Given a room described as: {scene_descriptor}, with size: {str(width)} m x {str(length)} m with these regions within 
it: {region_names}, and these objects already in it: {lang3output.choices[0].message.content} {lang6output.choices[0].message.content}, 
suggest any rugs or other decorations or objects (these are things that go on top of other objects) that should be placed in the room.
For example, a tv to go on the tv unit, a painting above the bed, a table lamp on the nightstand, or a chandelier over the dining table, a 
computer to go on the desk, etc. Don't give any furniture or objects that go on the floor (other than rugs).
Everything should either go on the wall, on the ceiling, or on top of a piece of furniture. Don't include curtains.
Tell me the dimensions of the objects (width and length not height - in meters). If it is a wall object, its length should be 0.1m. 
Tell me how they should be placed (with respect to one object. e.g. painting should be placed near the dining table or lamp should 
be placed on a nightstand). Don't give too many objects and don't include multi-object objects e.g. gallery walls or shelves. 
Must include: "{tertiary_objects_input}".
Must meet: "{tertiary_relations_input}".
"""

lang9output = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": lang_prompt9}],
    max_tokens=1000,
)

print(lang9output.choices[0].message.content)

cleaning_prompt1 = f"""I am going to give you a list of constraints. Please normalize them by merging similar constraints, removing duplicate constraints, 
removing contradictory constraints, and rewriting each retained constraint in clear, canonical, and concise language while preserving its original meaning. 
Each bullet must express exactly one atomic constraint. If a bullet contains multiple constraints, split it into separate bullets. If a bullet refers to 
multiple targets such as windows and doors, split it into separate bullets, one target per bullet. If a constraint contains an 'or' statement, choose one 
option only. Remove any constraints that contain if-conditions or that depend on height. Do not invent any new requirements, do not weaken any requirement,
and do not infer missing details. Preserve the object grouping: every cleaned constraint must remain under the object it belongs to, and constraints from 
different objects must not be mixed together. Return only the cleaned constraints grouped by object, using the format consistent '**Object Name**' followed by bullet 
points for that object, with no extra explanation., with no headings, no numbering, and no extra explanation. Note that if there are two instances of the same object, 
their constraint lists must be kept separate. Do not assume that identical object types share the same constraints. Preserve explicit facing and orientation constraints.
Here is the list of constraints: {lang4output.choices[0].message.content}."""

cleaning1output = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": cleaning_prompt1}],
    max_tokens=2000,
)


cleaning_prompt2 = f"""I am going to give you a list of constraints. Please normalize them by merging similar constraints, removing duplicate constraints, 
removing contradictory constraints, and rewriting each retained constraint in clear, canonical, and concise language while preserving its original meaning. 
Each bullet must express exactly one atomic constraint. If a bullet contains multiple constraints, split it into separate bullets. If a bullet refers to 
multiple targets such as windows and doors, split it into separate bullets, one target per bullet. If a constraint contains an 'or' statement, choose one 
option only. Remove any constraints that contain if-conditions or that depend on height. Do not invent any new requirements, do not weaken any requirement,
and do not infer missing details. Preserve the object grouping: every cleaned constraint must remain under the object it belongs to, and constraints from 
different objects must not be mixed together. Return only the cleaned constraints grouped by object, using the format consistent'**Object Name**' followed by bullet 
points for that object, with no extra explanation., with no headings, no numbering, and no extra explanation. Note that if there are two instances of the same object, 
their constraint lists must be kept separate. Do not assume that identical object types share the same constraints.
Here is the list of constraints: {lang5output.choices[0].message.content}."""

cleaning2output = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": cleaning_prompt2}],
    max_tokens=2000,
)

cleaning_prompt3 = f"""I am going to give you a list of constraints. Please normalize them by merging similar constraints, removing duplicate constraints, 
removing contradictory constraints, and rewriting each retained constraint in clear, canonical, and concise language while preserving its original meaning. 
Each bullet must express exactly one atomic constraint. If a bullet contains multiple constraints, split it into separate bullets. If a bullet refers to 
multiple targets such as windows and doors, split it into separate bullets, one target per bullet. If a constraint contains an 'or' statement, choose one 
option only. Remove any constraints that contain if-conditions or that depend on height. Do not invent any new requirements, do not weaken any requirement,
and do not infer missing details. Preserve the object grouping: every cleaned constraint must remain under the object it belongs to, and constraints from 
different objects must not be mixed together. Return only the cleaned constraints grouped by object, using the format consistent'**Object Name**' followed by bullet 
points for that object, with no extra explanation., with no headings, no numbering, and no extra explanation. Note that if there are two instances of the same object, 
their constraint lists must be kept separate. Do not assume that identical object types share the same constraints.
Here is the list of constraints: {lang7output.choices[0].message.content}."""
cleaning3output = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": cleaning_prompt3}],
    max_tokens=2000,
)


cleaning_prompt4 = f"""I am going to give you a list of constraints. Please normalize them by merging similar constraints, removing duplicate constraints, 
removing contradictory constraints, and rewriting each retained constraint in clear, canonical, and concise language while preserving its original meaning. 
Each bullet must express exactly one atomic constraint. If a bullet contains multiple constraints, split it into separate bullets. If a bullet refers to 
multiple targets such as windows and doors, split it into separate bullets, one target per bullet. If a constraint contains an 'or' statement, choose one 
option only. Remove any constraints that contain if-conditions or that depend on height. Do not invent any new requirements, do not weaken any requirement,
and do not infer missing details. Preserve the object grouping: every cleaned constraint must remain under the object it belongs to, and constraints from 
different objects must not be mixed together. Return only the cleaned constraints grouped by object, using the format consistent '**Object Name**' followed by bullet 
points for that object, with no extra explanation., with no headings, no numbering, and no extra explanation. Note that if there are two instances of the same object, 
their constraint lists must be kept separate. Do not assume that identical object types share the same constraints.
Here is the list of constraints: {lang8output.choices[0].message.content}."""

cleaning4output = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": cleaning_prompt4}],
    max_tokens=2000,
)


p_ind_cons = cleaning1output.choices[0].message.content
p_io_cons = cleaning2output.choices[0].message.content
s_ind_cons = cleaning3output.choices[0].message.content
s_io_cons = cleaning4output.choices[0].message.content

prompt4 = f"""Given this list of primary objects: {lang3output.choices[0].message.content}, and this list of secondary objects: {lang6output.choices[0].message.content}, use the file attached to create the objects with the correct parameters.
The room name is: {room_name}, the region names are: {str(list_region_names)}. The room is already set up, only add in the objects using the 'create_moving_object' function. 
Ensure that each objects index is unique and that the indices begin from 0. The objects should be added in the correct regions. Add in all of the primary objects first.
This is the file: {file_contents1}. No extra text, only the function calls. Don't have 'python' at the start of the code. Do not define ANY functions, only call them."""

response4 = call_openai(prompt4)
lines = response4.split("\n")
response4_1 = []
for line in lines:
    if "create_moving_object" in line:
        response4_1.append(line)
response4_1 = ("\n").join(response4_1)

response4_1 = response4_1.replace(
    "create_moving_object(room,", "create_moving_object(" + room_name + ","
)
response4 = remove_identical_lines(response4_1).replace(
    "(" + room_name, "(local_context[room_name]"
)

strings = response4.split("create_moving_object(local_context[room_name],")
primary_objects = []
for string in strings[1:]:
    if "'" in string:
        primary_objects.append(string.split("'")[1])
    else:
        primary_objects.append(string.split('"')[1])

print(response4)

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


def _singular_object_name(name):
    name = re.sub(r"\s+", " ", str(name)).strip()
    low = name.lower()
    if low.endswith("ies"):
        return name[:-3] + "y"
    if low.endswith("s") and not low.endswith(("ss", "us")):
        return name[:-1]
    return name


def _split_count_and_name(name):
    text = re.sub(r"\s+", " ", str(name)).strip()
    match = re.match(r"^(\d+)\s*(?:x\s*)?(.+)$", text, flags=re.I)
    if match:
        return max(1, int(match.group(1))), _singular_object_name(match.group(2))
    match = re.match(
        r"^(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(.+)$",
        text,
        flags=re.I,
    )
    if match:
        return _NUMBER_WORDS[match.group(1).lower()], _singular_object_name(
            match.group(2)
        )
    return 1, _singular_object_name(text)


def _normalize_object_key(name):
    _, base = _split_count_and_name(name)
    return re.sub(r"[^a-z0-9]+", "", base.lower())


def _replace_call_name(line, old_name, new_name):
    pattern = (
        r"(create_moving_object\s*\([^,]+,\s*)(['\"])" + re.escape(old_name) + r"\2"
    )
    return re.sub(
        pattern,
        lambda m: m.group(1) + m.group(2) + new_name + m.group(2),
        line,
        count=1,
    )


def _reindex_call(line, index):
    return re.sub(r",\s*-?\d+\s*\)\s*,?\s*$", f", {index})", line.strip())


def _expand_counted_object_calls(source):
    rows = []
    for line in source.splitlines():
        if "create_moving_object" not in line:
            continue
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", line)
        if not quoted:
            continue
        raw_name = quoted[0]
        count, clean_name = _split_count_and_name(raw_name)
        clean_line = _replace_call_name(line, raw_name, clean_name)
        rows.extend([clean_line] * count)

    return "\n".join(_reindex_call(row, index) for index, row in enumerate(rows))


response4 = _expand_counted_object_calls(response4)
print("[count expansion] independent moving-object calls:", len(response4.splitlines()))

object_creations = ["" for _ in range(num_regions + 1)]
_moving_lines = [
    line.strip() for line in response4.split("\n") if "create_moving_object" in line
]


def _parse_moving_line(line):
    quoted = re.findall(r"""['"]([^'"]+)['"]""", line)
    object_name = quoted[0] if quoted else None
    region_name = quoted[-1] if len(quoted) >= 2 else None
    index_match = re.search(r",\s*(-?\d+)\s*\)?\s*,?\s*$", line.strip())
    index = int(index_match.group(1)) if index_match else None
    return object_name, region_name, index


_parsed_rows = []
_used_indices = set()

for _line in _moving_lines:
    _object_name, _region_name, _index = _parse_moving_line(_line)
    if _object_name is None:
        continue
    if _index is not None:
        _used_indices.add(_index)
    _parsed_rows.append(
        {
            "line": _line,
            "object_name": _object_name,
            "region_name": _region_name,
            "index": _index,
        }
    )

_next_index = 0
for _row in _parsed_rows:
    if _row["index"] is not None:
        continue
    while _next_index in _used_indices:
        _next_index += 1
    _row["index"] = _next_index
    _used_indices.add(_next_index)
    _next_index += 1

primary_objects = []
secondary_objects = []
primary_object_indices = []
_primary_indices = set()

for _region_idx, _region_name in enumerate(list_region_names):
    _region_rows = [
        row
        for row in _parsed_rows
        if row["region_name"] == _region_name
        or ("'" + _region_name + "'," in row["line"])
        or ('"' + _region_name + '",' in row["line"])
    ]

    if not _region_rows:
        print(f"[cell25 warning] no moving object parsed for region {_region_name!r}")
        continue

    _primary = _region_rows[0]
    object_creations[0] = "\n".join([object_creations[0], _primary["line"]]).strip()
    object_creations[_region_idx + 1] = "\n".join(
        row["line"] for row in _region_rows[1:]
    )
    primary_objects.append(_primary["object_name"])
    primary_object_indices.append(int(_primary["index"]))
    _primary_indices.add(int(_primary["index"]))

    for _row in _region_rows[1:]:
        secondary_objects.append(_row["object_name"])

secondary_object_indices = [
    int(row["index"])
    for row in _parsed_rows
    if int(row["index"]) not in _primary_indices
]

if not primary_objects:
    raise ValueError(
        "No primary objects parsed from response4; cannot continue layout optimization."
    )

result = get_primary_function_calls_rag(
    p_ind_cons=p_ind_cons,
    p_io_cons=p_io_cons,
    embedded_fixed_cards=embedded_fixed_cards,
    embedded_inter_cards=embedded_inter_cards,
    room_name=room_name,
    primary_objects=primary_objects,
    primary_object_indices=primary_object_indices,
    file_contents2=file_contents2,
    file_contents3=file_contents3,
    url=url,
    headers=headers,
    client=client,
    constraint_metadata_path=str(scene_dir / "optimizer/constraint_metadata.json"),
    top_k=5,
    model="gpt-4o",
    max_tokens=80,
    max_retries=6,
    request_interval=1.0,
    verbose=True,
)

primary_function = result["primary_function"]
coverage_report = result["coverage_report"]
all_calls = result["all_calls"]
relevant_metadata = result["relevant_metadata"]
relevant_metadata_text = result["relevant_metadata_text"]
priority_plan = result["priority_plan"]

primary_accessible_constraints = []
lines = primary_function.split("\n")
for line in lines:
    if "ind_accessible" in line:
        primary_accessible_constraints.append("output" + line.split("output")[1])

objects_per_region = [[] for i in range(num_regions)]
lines = response4.split("\n")
for i in range(len(lines)):
    for j in range(num_regions):
        if (
            list_region_names[j] + "'," in lines[i]
            or list_region_names[j] + '",' in lines[i]
        ):
            object_index = int(lines[i].split(", ")[-1].split(")")[0])
            objects_per_region[j].append(object_index)

object_regions = [
    list_region_names[k] for k in range(num_regions) for i in objects_per_region[k][1:]
]
obj_ind = [
    (secondary_objects[i], secondary_object_indices[i], object_regions[i])
    for i in range(len(secondary_objects))
]

set_embedding_client(client)
secondary_region_info = extract_secondary_region_info(
    object_creations,
    list_region_names,
)

secondary_function, secondary_coverage_report = get_secondary_function_calls_rag(
    s_ind_cons=s_ind_cons,
    s_io_cons=s_io_cons,
    embedded_fixed_cards=embedded_fixed_cards,
    embedded_inter_cards=embedded_inter_cards,
    room_name=room_name,
    region_names=region_names,
    primary_objects=primary_objects,
    primary_object_indices=primary_object_indices,
    secondary_objects=secondary_objects,
    secondary_object_indices=secondary_object_indices,
    file_contents2=file_contents2,
    file_contents3=file_contents3,
    url=url,
    headers=headers,
    top_k=5,
    model="gpt-4o",
    max_tokens=120,
    max_retries=6,
    request_interval=1.0,
    keep_region_call=True,
    secondary_region_info=secondary_region_info,
    verbose=True,
)

secondary_functions = ["" for i in range(num_regions)]
lines = secondary_function.split("\n")

for i in range(num_regions - 1, -1, -1):
    function = ("\n").join(lines[:2]) + "\n" + indent
    function += ("\n" + indent).join(primary_accessible_constraints[: i + 1])

    for obj_index in objects_per_region[i]:
        for line in lines:
            if " " + str(obj_index) + "," in line or " " + str(obj_index) + ")" in line:
                if line not in function:
                    function += "\n" + line

    for line in lines:
        if "no_overlap" in line:
            function += "\n" + line
        if "in_bounds" in line:
            function += "\n" + line
        if "aligned" in line:
            function += "\n" + line
        if "return" in line:
            function += "\n" + line

    secondary_functions[i] = function

prompt7 = (
    f"""Given this list of tertiary objects: {lang9output.choices[0].message.content} use the function attached to create the objects with the correct parameters.
The room name is: {room_name}. The room description is: {scene_descriptor}. The room is already set up, only add in the objects using the 'create_tertiary_object' function.
Ensure that each objects index is unique and that the indices begin from 0. The object names should be simple and short. The objects should be given the correct tertiary type 
(ceiling, floor, wall, or table). Wall objects should all have length 0.1m. Ensure that th parameters are set correctly. This is the function: """
    + """
def create_tertiary_object(room, name, width, length, tertiary, index):
        " A function that creates and places a tertiary object 
        Inputs:
        room: Room for the object to be put in
        name: str, name of the object all lowercase. E.g. 'painting'
        width: float, width of the object (m)
        length: float, length of the object (m)
        tertiary: str, tertiary object type, one of "wall" (for objects that go on the wall e.g. painting),
                 "floor" (for objects that go on the floor e.g. rug), "ceiling" (for objects that go on the ceiling e.g. chandelier), 
                 "table" (for objects that go on a table e.g. lamp). 
        index: int, index of the object in the room's tertiary object list
    " """
)
prompt7 += "No extra text, only the function calls. Don't have 'python' at the start of the code. Do not define ANY functions, only call them."


data = {"model": "gpt-4o", "messages": [{"role": "user", "content": prompt7}]}

response7 = post_json(url, headers, data)
if response7.status_code == 200:
    response_data7 = response7.json()

    if "```" in response_data7["choices"][0]["message"]["content"]:
        list_objects = (response_data7["choices"][0]["message"]["content"]).split("\n")[
            1:-1
        ]
        response7_1 = ""
        for i in range(len(list_objects)):
            response7_1 += list_objects[i] + "\n"

    lines = response_data7["choices"][0]["message"]["content"].split("\n")
    response7_1 = []
    for line in lines:
        if "create_tertiary_object" in line:
            response7_1.append(line)
    response7_1 = ("\n").join(response7_1)

    response7_1 = response7_1.replace(
        "create_tertiary_object(room,", "create_tertiary_object(" + room_name + ","
    )
    if "'" + room_name + "'" in response7_1:
        response7 = remove_identical_lines(response7_1).replace(
            "'" + room_name + "'", "local_context[room_name]"
        )
    elif '"' + room_name + '"' in response7_1:
        response7 = remove_identical_lines(response7_1).replace(
            '"' + room_name + '"', "local_context[room_name]"
        )
    elif room_name in response7_1:
        response7 = remove_identical_lines(response7_1).replace(
            "(" + room_name, "(local_context[room_name]"
        )

else:
    print("Failed to get a response")
    print(response7.text)


if not isinstance(response7, str):
    raise RuntimeError("response7 was not converted to tertiary function-call text")

    if _dimension_lines:
        response7 = "\n".join(_dimension_lines)
        response7 = response7.replace(
            "create_tertiary_object(room,", "create_tertiary_object(" + room_name + ","
        )
        response7 = response7.replace("(" + room_name, "(local_context[room_name]")

    if re.search(
        r"create_tertiary_object[^\n]*(?:None|null|unknown|N/A)", response7, flags=re.I
    ):
        raise ValueError(
            "tertiary dimension completion still returned a non-numeric value: "
            + response7
        )

tertiary_indices = [i for i in range(len(response7.split("\n")))]
tertiary_objects = []
lines = response7.split("\n")
for line in lines:
    if "'" in line:
        tertiary_objects.append(line.split("'")[1])
    else:
        tertiary_objects.append(line.split('"')[1])

print(response7)

tertiary_objects = []
lines = response7.split("\n")
for line in lines:
    if '"' in line:
        tertiary_objects.append(line.split('"')[1])
    else:
        tertiary_objects.append(line.split("'")[1])
print(tertiary_objects)


def get_tertiary_function_calls():
    prompt8 = f"""Given all the objects in the room: {str(primary_objects)} {str(secondary_objects)} and their indices: {str(primary_object_indices)} {str(secondary_object_indices)}
    as well as the region names: {region_names}. Here are the tertiary objects and how they should be placed: {str(tertiary_objects)} {lang9output.choices[0].message.content}.
    These are there indices: {str(tertiary_indices)}. Using the script attached, transform each placement into a SINGLE function call that will ensure that 
    the tertiary objects are placed correctly. If there is not a function that fits, then choose another. 
    Here is the  script: {file_contents4}. I want the output to begin with: ’def optimize_tertiary_objects(positions, room): \n output = 0\n’, followed by each function call 
    added to the output, (each line should begin with 'output +='). Do not define ANY functions, only call them. No extra text please, 
    only the functions and the output."""

    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": prompt8}]}

    response8 = post_json(url, headers, data)
    if response8.status_code == 200:
        if "```" in response8.json()["choices"][0]["message"]["content"]:
            list_objects = (response8.json()["choices"][0]["message"]["content"]).split(
                "\n"
            )[1:-1]
            response8_1 = ""
            for i in range(len(list_objects)):
                response8_1 += list_objects[i] + "\n"
        else:
            response8_1 = response8.json()["choices"][0]["message"]["content"]

        indent1 = (response8_1.split("output")[0]).split("\n")[-1]

        response8 = (
            "def optimize_tertiary_objects(positions, room):\n"
            + indent
            + "output = 0\n"
        )
        response8 += (
            indent
            + "\n"
            + (("\n").join((response8_1.split("return")[0]).split("\n")[2:])).replace(
                indent1, indent
            )
            + "\n"
            + indent
            + "return output \n"
        )

        whole_calls = ["output += t_valid(positions, room)\n" + indent + "return"]
        new = response8.split("return")[0]
        for call in whole_calls:
            new += call
        new += response8.split("return")[1]
        response8 = new

        lines = response8.split("\n")
        for line in lines[1:]:
            if "positions" in line:
                function_name = (line.split("(")[0]).split("= ")[1].strip()
                args = (line.split("(")[1]).split(")")[0]
                new_line = (
                    line.split("+=")[0]
                    + " += check_and_call('"
                    + function_name
                    + "', "
                    + args
                    + ")"
                )
                lines[lines.index(line)] = new_line

        response8 = ("\n").join(lines)
        print(response8)

    else:
        print("Failed to get a response")
        response8 = response8.text

    return response8


response8 = get_tertiary_function_calls()
lines = response8.split("\n")
new_lines = []
for i in range(len(lines)):
    if "output" in lines[i] or "def" in lines[i]:
        new_lines.append(lines[i])
response8 = ("\n").join(new_lines)

global_context = globals().copy()
local_context = {}

exec(response1, global_context, local_context)
exec(primary_function, global_context, local_context)
exec(response2)
room = local_context[room_name]
exec(object_creations[0])
room = local_context[room_name]

constraint_calls = extract_primary_constraint_calls(primary_function)


def wrapper_func(positions, room):
    values = eval_call_list(
        constraint_calls,
        positions,
        room,
        global_context=global_context,
        local_context=local_context,
        penalty_nan=1e6,
    )
    return float(sum(values.values()))


num_variables = len(room.moving_objects) - len(room.fm_indices)
bounds = [
    bound
    for _ in range(num_variables)
    for bound in ((0.0, room.width), (0.0, room.length), (-np.pi, np.pi))
]

candidates = []
for run_index in range(int(os.environ.get("RFGENERATION_PRIMARY_RUNS", "3"))):
    result = differential_evolution(
        lambda positions: wrapper_func(positions, room),
        bounds=bounds,
        strategy="best1bin",
        maxiter=int(os.environ.get("RFGENERATION_DE_MAXITER", "35")),
        popsize=int(os.environ.get("RFGENERATION_DE_POPSIZE", "5")),
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=False,
        seed=11 + run_index,
    )
    rank = (
        int(in_bounds(result.x, room) > 1e-6) + int(no_overlap(result.x, room) > 1e-6),
        float(in_bounds(result.x, room) + no_overlap(result.x, room)),
        float(result.fun),
    )
    candidates.append((rank, result))

best_rank, best_result = min(candidates, key=lambda item: item[0])
x_primary, primary_repair_history, primary_repair_log, primary_repair_images = (
    run_iterative_repair_with_log(
        room=room,
        x_init=best_result.x,
        primary_function=primary_function,
        global_context=global_context,
        local_context=local_context,
        wrapper_func=wrapper_func,
        num_regions=num_regions,
        max_rounds=20,
        de_maxiter=int(os.environ.get("RFGENERATION_DE_MAXITER", "35")),
        de_popsize=int(os.environ.get("RFGENERATION_REPAIR_DE_POPSIZE", "5")),
        evaluator_module=repair_replanner,
        evaluator_client=client,
        evaluator_model="gpt-4o",
        scene_description=scene_descriptor,
        log_root=str(scene_dir / "Result_txt/repair_logs"),
    )
)

for object_index in range(len(room.fm_indices), len(room.moving_objects)):
    compact_index = object_index - len(room.fm_indices)
    room.moving_objects[object_index].position = tuple(
        x_primary[3 * compact_index : 3 * compact_index + 3]
    )

local_context[room_name] = room


def reset_to_primary(room, count):
    room.moving_objects = room.moving_objects[:count]
    room.fm_indices = list(range(count))
    room.tertiary_objects = []
    return room


room = reset_to_primary(room, num_primary_objects)
local_context[room_name] = room
for region_index, region_name in enumerate(list_region_names):
    exec(object_creations[region_index + 1])
    exec(secondary_functions[region_index], global_context, local_context)
    room = local_context[room_name]
    objective = local_context["optimize_secondary_objects"]
    object_indices = list(range(len(room.fm_indices), len(room.moving_objects)))
    variable_count = len(object_indices)
    if variable_count == 0:
        continue

    bounds = [
        bound
        for _ in range(variable_count)
        for bound in ((0.0, room.width), (0.0, room.length), (-np.pi, np.pi))
    ]
    candidates = []
    for run_index in range(int(os.environ.get("RFGENERATION_SECONDARY_RUNS", "3"))):
        result = differential_evolution(
            lambda positions: float(objective(positions, room)),
            bounds=bounds,
            strategy="best1bin",
            maxiter=int(os.environ.get("RFGENERATION_DE_MAXITER", "35")),
            popsize=int(os.environ.get("RFGENERATION_DE_POPSIZE", "5")),
            mutation=(0.5, 1.0),
            recombination=0.7,
            polish=False,
            seed=42 + region_index * 100 + run_index,
        )
        rank = (
            int(in_bounds(result.x, room) > 1e-6)
            + int(no_overlap(result.x, room) > 1e-6),
            float(in_bounds(result.x, room) + no_overlap(result.x, room)),
            float(result.fun),
        )
        candidates.append((rank, result))

    _, best_result = min(candidates, key=lambda item: item[0])
    x_secondary, repair_history, repair_log, repair_images = (
        run_iterative_secondary_repair_with_log(
            room=room,
            x_init=best_result.x,
            secondary_function=secondary_functions[region_index],
            secondary_object_indices=object_indices,
            global_context=global_context,
            local_context=local_context,
            wrapper_func=lambda positions, current_room: float(
                objective(positions, current_room)
            ),
            num_regions=num_regions,
            max_rounds=20,
            de_maxiter=int(os.environ.get("RFGENERATION_DE_MAXITER", "35")),
            de_popsize=int(os.environ.get("RFGENERATION_REPAIR_DE_POPSIZE", "5")),
            evaluator_module=repair_replanner,
            evaluator_client=client,
            evaluator_model="gpt-4o",
            scene_description=scene_descriptor,
            log_root=str(scene_dir / "Result_txt/secondary_repair_logs"),
        )
    )

    for object_index in object_indices:
        compact_index = object_index - len(room.fm_indices)
        room.moving_objects[object_index].position = tuple(
            x_secondary[3 * compact_index : 3 * compact_index + 3]
        )

    region_objects = [obj for obj in room.moving_objects if obj.region == region_name]
    if region_objects:
        room.regions[region_index].x = np.mean(
            [obj.position[0] for obj in region_objects]
        )
        room.regions[region_index].y = np.mean(
            [obj.position[1] for obj in region_objects]
        )

    room.fm_indices.extend(object_indices)
    local_context[room_name] = room

local_context[room_name] = room
room.tertiary_objects = []
exec(response7)
room = local_context[room_name]
exec(response8, global_context, local_context)
objective = local_context["optimize_tertiary_objects"]
tertiary_count = len(room.tertiary_objects)

if tertiary_count:
    bounds = Bounds(
        [0.0, 0.0, -np.inf] * tertiary_count,
        [room.width, room.length, np.inf] * tertiary_count,
    )
    candidates = []
    rng = np.random.default_rng(42)
    for _ in range(int(os.environ.get("RFGENERATION_TERTIARY_STARTS", "8"))):
        start = np.empty(3 * tertiary_count)
        start[0::3] = rng.uniform(0.0, room.width, tertiary_count)
        start[1::3] = rng.uniform(0.0, room.length, tertiary_count)
        start[2::3] = rng.uniform(0.0, 2.0 * np.pi, tertiary_count)
        result = minimize(
            objective,
            start,
            args=(room,),
            method="SLSQP",
            bounds=bounds,
            options={
                "maxiter": int(os.environ.get("RFGENERATION_TERTIARY_MAXITER", "80")),
                "ftol": 1e-10,
            },
        )
        if np.isfinite(result.fun):
            candidates.append(result)

    if candidates:
        best_result = min(candidates, key=lambda result: float(result.fun))
        for index, obj in enumerate(room.tertiary_objects):
            obj.position = tuple(best_result.x[3 * index : 3 * index + 3])

metric_environment = {
    "scene_descriptor": scene_descriptor,
    "OOR": OOR,
    "OOB": OOB,
    "pathway_cost": pathway_cost,
    "FOR": FOR,
}
room, final_metrics = metric_repair_room(room, metric_environment, scene_descriptor)

if final_metrics["OOR"] > 1e-6 or final_metrics["OOB"] > 1e-6:
    raise RuntimeError(
        f"Final layout is not geometrically valid: OOR={final_metrics['OOR']} OOB={final_metrics['OOB']}"
    )

local_context[room_name] = room
print(
    f"Final layout | OOR={final_metrics['OOR']:.6f} | "
    f"OOB={final_metrics['OOB']:.6f} | C_p={final_metrics['C_p']:.6f} | "
    f"FOR={final_metrics['FOR']:.6f}"
)
room.draw()
