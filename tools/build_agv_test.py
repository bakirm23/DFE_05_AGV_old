"""Build the AGV feasibility-test scene (AGVtest.json / _env / _anim) from the course DFE_05 files.

Test content:
  1. PP1 (robot 1, behind B1's back end) picks part_01 from B1 and places it in holder pocket P02.
  2. part_08 / part_09 (friction 0.1) and part_10 start inside pockets P09, P10, P05.
  3. The AGV drives the full route loading station -> box station (straights + 90 deg turns).
Watch: do the parts stay in their pockets during acceleration, turns and stops?
"""
import copy, json, math, sys

SRC = sys.argv[1]      # folder with the course DFE_05.json / _env / _anim
OUT = sys.argv[2]
NAME = 'AGVtest'
PI = math.pi

scene = json.load(open(f'{SRC}/DFE_05.json'))
env = json.load(open(f'{SRC}/DFE_05_env.json'))
A = {a['id']: a for a in scene['assets']}

# ---------------- geometry ----------------
sys.path.insert(0, __import__('os').path.dirname(__file__))
import make_agv as MA
AGV_LOAD = (60.0, -1370.0, 0.0)          # x, z, rotation y. Rotation 0 = driving towards world -z
DECK = MA.DECK


def to_world(lx, lz, agv=AGV_LOAD):
    x, z, th = agv
    c, s = math.cos(th), math.sin(th)
    # Babylon/VEB.js rotation y: local (lx, lz) -> (lx*c + lz*s, -lx*s + lz*c)
    return (x + lx * c + lz * s, z - lx * s + lz * c)


def pocket_world(k, agv=AGV_LOAD):
    px, pz = MA.POCKETS[k]
    return to_world(MA.TRAY_C[0] + px, MA.TRAY_C[1] + pz, agv)


# Robot 1 (standard Pick_and_Place_Robot.glb, rotation 0)
P1 = (-40.0, -1230.0)
FX0 = [-243.7, 369.0, 114.2]
FX_ROT = [0, -PI / 2, 0]
FZ_X, FZ_Y = -120.0, 80.0
FY_X, FY_Z = -6.0, -171.0
FLOOR = MA.DECK + MA.BASE_H                          # pocket floor height (196)
Y_TRAVEL, Y_PICK, Y_PLACE = -40.0, -175.0, round(FLOOR + 6.8 - 409.8, 1)   # gripper tip y = 409.8 + FY_y


def r1_pose(xw, zw):
    """FloatingX z and FloatingZ z so the gripper centre is over world (xw, zw)."""
    c = xw - P1[0]
    gz = zw - P1[1]
    fz_z = -c - 75.9
    fx_z = gz - FZ_X - (FY_X + 13.0)
    return round(fx_z, 1), round(fz_z, 1)


def mv(target, pos, dur=None, delay=None, rot=None):
    a = {"action": "moveTo", "target": target, "position": [round(v, 1) for v in pos]}
    if rot is not None:
        a["rotation"] = [round(v, 6) for v in rot]
    if dur is not None:
        a["duration"] = int(dur)
    if delay is not None:
        a["delay"] = int(delay)
    return a


def fingers(rid, closed, delay=None, dur=500):
    z = 3 if closed else 38
    return [mv(f'{rid}.Finger1', [0, -38, z], dur, delay), mv(f'{rid}.Finger2', [0, -38, -z], dur, delay)]


# ---------------- parts ----------------
start_pockets = {'part_08': 9, 'part_09': 10, 'part_10': 5}
for pid, k in start_pockets.items():
    x, z = pocket_world(k)
    A[pid]['position'] = [round(x, 1), round(FLOOR, 1), round(z, 1)]

# ---------------- remove course robot PP (re-added as PP1) ----------------
old_pp = [i for i in scene['scene'] if i == 'PP' or i.startswith('PP.')]
scene['scene'] = [i for i in scene['scene'] if i not in old_pp]
pp_assets = {a['id']: a for a in scene['assets'] if a['id'] in old_pp}
scene['assets'] = [a for a in scene['assets'] if a['id'] not in old_pp]

rid = 'PP1'
robot = copy.deepcopy(pp_assets['PP'])
robot['id'] = rid
robot['position'] = [P1[0], 0, P1[1]]
robot['rotation'] = [0, 0, 0]

pick_fx, pick_fz = r1_pose(0.0, -900.0)              # part_01 on B1
place_xy = pocket_world(2)
place_fx, place_fz = r1_pose(*place_xy)


def fx(z, dur=None, delay=None):
    return mv(f'{rid}.FloatingX', [FX0[0], FX0[1], z], dur, delay, FX_ROT)


def fz(z, dur=None, delay=None):
    return mv(f'{rid}.FloatingZ', [FZ_X, FZ_Y, z], dur, delay)


def fy(y, dur=None, delay=None):
    return mv(f'{rid}.FloatingY', [FY_X, y, FY_Z], dur, delay)


robot['statechart'] = {
    "id": "PP1_SC", "initial": "rest",
    "states": {
        "rest":    {"on": {"goPick": "pick"},
                    "entry": [fx(pick_fx, 1000), fz(pick_fz, 1000), fy(Y_TRAVEL, 1000)] + fingers(rid, False)},
        "pick":    {"on": {"goLift": "lift"},
                    "entry": [fy(Y_PICK, 1000)] + fingers(rid, True, delay=1200)},
        "lift":    {"on": {"goMove": "move"}, "entry": [fy(Y_TRAVEL, 1000)]},
        "move":    {"on": {"goLower": "lower"}, "entry": [fx(place_fx, 1500), fz(place_fz, 1500)]},
        "lower":   {"on": {"goUp": "up"},
                    "entry": [fy(Y_PLACE, 1000)] + fingers(rid, False, delay=1200)},
        "up":      {"on": {"goHome": "home"}, "entry": [fy(Y_TRAVEL, 1000)]},
        "home":    {"on": {"goPick": "pick"}, "entry": [fx(pick_fx, 1500), fz(pick_fz, 1500)]},
    }}

new_robot_assets = [robot]
for sub in old_pp[1:]:
    a = copy.deepcopy(pp_assets[sub])
    a['id'] = sub.replace('PP.', f'{rid}.')
    a['placementRelTo'] = a['placementRelTo'].replace('PP', rid, 1)
    a['parentObject'] = a['parentObject'].replace('PP', rid, 1)
    new_robot_assets.append(a)

# ---------------- AGV + clamp + tray ----------------
V = 400.0          # mm/s on straights
TURN = 2500        # ms per 90 deg turn
T_CLAMP = 12000    # clamp closes after robot 1 has loaded
route = [          # (state, x, z, rotation y). One turn only; the long +z leg is driven sideways
    ('L1', 60, -1900, 0.0),             # forward (-z), away from B1 and PP1
    ('T1', 60, -1900, PI / 2),          # turn on the spot: front now points -x
    ('L2', -1650, -1900, PI / 2),       # forward (-x)
    ('T2', -1650, -1900, 0.0),          # turn back: front points -z again
    ('L3', -1650, 2450, 0.0),           # reverse (+z) - only headings 0 and 90 deg are used
    ('T3', -1650, 2450, PI / 2),        # turn: front points -x
    ('L4', -2200, 2450, PI / 2),        # forward (-x) into the box station
]
agv_states = {"atLoad": {"on": {"AGV_L1": "L1"}}}
timeline = [(T_CLAMP, 'AGV', 'AGV_clamp')]
agv_states["atLoad"]["on"]["AGV_clamp"] = "clamped"
agv_states["clamped"] = {"on": {"AGV_L1": "L1"},
                         "entry": [mv('AGV.ClampFinger1', [0, MA.JAW_Y, MA.JAW_CLOSED], 800),
                                   mv('AGV.ClampFinger2', [0, MA.JAW_Y, -MA.JAW_CLOSED], 800)]}
prev = AGV_LOAD
t = T_CLAMP + 1500
for i, (st, x, z, th) in enumerate(route):
    dist = math.hypot(x - prev[0], z - prev[1])
    dur = TURN if dist < 1 else int(dist / V * 1000)
    nxt = route[i + 1][0] if i + 1 < len(route) else 'release'
    agv_states[st] = {"on": {f'AGV_{nxt}': nxt}, "entry": [mv('AGV', [x, 0, z], dur, rot=[0, th, 0])]}
    timeline.append((t, 'AGV', f'AGV_{st}'))
    t += dur + 400
    prev = (x, z, th)
agv_states['release'] = {"entry": [mv('AGV.ClampFinger1', [0, MA.JAW_Y, MA.JAW_OPEN], 800),
                                   mv('AGV.ClampFinger2', [0, MA.JAW_Y, -MA.JAW_OPEN], 800)]}
timeline.append((t, 'AGV', 'AGV_release'))
T_END = t + 1000

agv = {
    "id": "AGV",
    "type": "https://w3id.org/ontoeng/factory#Artifact",
    "representations": [{"file": "AGV.glb", "unit": 1}],
    "descr": "AGV body: Industrial 3D AGV Trolley (Omron HD-1500), Sketchfab, CC BY 4.0, cargo removed, scaled 0.42",
    "position": [AGV_LOAD[0], 0, AGV_LOAD[1]],
    "rotation": [0, 0, 0],
    "placementRelTo": "building",
    "properties": {"mass": 0, "restitution": 0.1, "friction": 0.9, "MotionType": "ANIMATED"},
    "statechart": {"id": "AGV_SC", "initial": "atLoad", "states": agv_states},
}
clamp = {"id": "AGV.Clamp", "type": "https://w3id.org/ontoeng/factory#JawGripper",
         "representations": [{"file": "AGV.glb#AGV_Clamp", "unit": 1}],
         "placementRelTo": "AGV", "parentObject": "AGV"}
fingers_a = [{"id": f"AGV.ClampFinger{k}", "type": "https://w3id.org/ontoeng/factory#JawFinger",
              "representations": [{"file": f"AGV.glb#AGV_ClampFinger{k}", "unit": 1}],
              "placementRelTo": "AGV.Clamp", "parentObject": "AGV.Clamp",
              "properties": {"mass": 0, "restitution": 0.0, "friction": 0.0, "MotionType": "ANIMATED", "isTrigger": True}}
             for k in (1, 2)]
tx, tz = to_world(*MA.TRAY_C)
tray = {"id": "Tray", "type": "https://w3id.org/ontoeng/factory#Artifact",
        "representations": [{"file": "Tray.glb", "unit": 1}],
        "position": [round(tx, 1), round(DECK, 1), round(tz, 1)], "rotation": [0, 0, 0],
        "placementRelTo": "building",
        "properties": {"mass": 5, "restitution": 0.05, "friction": 0.9}}
agv_assets = [agv, clamp] + fingers_a + [tray]

# insert robot + AGV before Grid
gi = scene['scene'].index('Grid')
scene['scene'][gi:gi] = [a['id'] for a in new_robot_assets + agv_assets]
ai = [a['id'] for a in scene['assets']].index('Grid')
scene['assets'][ai:ai] = new_robot_assets + agv_assets

# ---------------- anim ----------------
robot_events = [(1000, 'goPick'), (3500, 'goLift'), (5000, 'goMove'), (7000, 'goLower'),
                (9500, 'goUp'), (11000, 'goHome')]
nodes = {}
for tt, ev in robot_events:
    nodes.setdefault(rid, []).append((tt, ev))
for tt, node, ev in timeline:
    nodes.setdefault(node, []).append((tt, ev))
anim = {
    "context": {"assetTrail": False, "UnitOfMeasureScale": 0.001, "Zup": False, "RepoAnim": ""},
    "nodes": [{"id": n, "actions": [{"trigger": {"type": "timestamp", "data": str(tt)},
                                     "event": {"type": "sendEvent", "data": ev}} for tt, ev in evs]}
              for n, evs in nodes.items()],
    "sequences": [], "bookmarks": []}

env['physics']['gravity'] = [0, -40, 0]

json.dump(scene, open(f'{OUT}/{NAME}.json', 'w'), indent=2)
json.dump(env, open(f'{OUT}/{NAME}_env.json', 'w'), indent=1)
json.dump(anim, open(f'{OUT}/{NAME}_anim.json', 'w'), indent=2)

print('robot1 pick  FX z', pick_fx, ' FZ z', pick_fz)
print('robot1 place FX z', place_fx, ' FZ z', place_fz, ' pocket P02 world', [round(v, 1) for v in place_xy])
for pid, k in start_pockets.items():
    print(pid, '-> P%02d' % k, A[pid]['position'])
print('tray', tray['position'], ' box-station pockets:', [tuple(round(v) for v in pocket_world(k, (-2200, 2450, PI / 2))) for k in (1, 2, 9, 10)])
print('timeline:', [(tt, ev) for tt, _, ev in timeline], 'end', T_END)
