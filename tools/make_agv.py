"""Generate AGV.glb + Tray.glb for DFE_05 (units: metres -> "unit": 1 in the scene).

AGV.glb  (asset "AGV", ANIMATED)
  local frame: origin on the floor at the vehicle centre, y up, driving direction = local -z
  (so rotation 0 in the scene = driving towards world -z).  700 (z) x 420 (x) mm, deck top y 190.
  node AGV_Clamp           -> asset AGV.Clamp   (type JawGripper)
    node AGV_ClampFinger1  -> asset AGV.ClampFinger1 (type JawFinger, trigger)
    node AGV_ClampFinger2  -> asset AGV.ClampFinger2
  The two clamp jaws sit at both ends of the tray. Closing them = VEB.js JawGripper "pick":
  the tray and every part inside the tray are fixed to the AGV until the jaws open again.

Tray.glb (asset "Tray", DYNAMIC) - local origin at the tray centre, bottom y 0.
  Base 40 mm (pocket floor = deck 190 + 40 = 230, same height as the B1 belt), 2 x 5 pockets.
  Part 57 x 61 mm (31 tall): pockets 72 x 76 pitch, walls 8 thick, 15 high,
  with a 26 mm gap in the middle of every side for the robot's gripper fingers.
"""
import json, struct, math, sys
import numpy as np

# ---------------- parameters (mm) ----------------
import os
HERE = os.path.dirname(os.path.abspath(__file__))
BODY_GLB = os.path.join(HERE, '..', 'models', 'AGV_HD1500.glb')   # CC BY 4.0 Sketchfab model, cargo removed
BODY_SCALE = 0.42
DECK = 156.0                 # top of the scaled HD1500 deck (370 mm * 0.42)
TRAY_C = (-100.0, 130.0)     # tray centre on the AGV, local (x, z)
BASE_H = 40.0
WALL_H = 15.0
PITCH_A, PITCH_B = 72.0, 76.0     # along tray long axis (z) / across (x)
NA, NB = 5, 2
T = 8.0
GAP = 13.0
JAW_Y = DECK + 20.0               # clamp jaw centre height, touches only the tray base
JAW_OPEN, JAW_CLOSED = 200.0, 186.0   # jaw centre distance from tray centre along z
TRAY_HALF = NA * PITCH_A / 2 + T / 2  # 184

MATS = [
    ("body_yellow", [0.95, 0.72, 0.10, 1]),
    ("dark_grey", [0.15, 0.15, 0.17, 1]),
    ("deck_grey", [0.55, 0.57, 0.60, 1]),
    ("holder_blue", [0.12, 0.35, 0.75, 1]),
    ("beacon_orange", [1.0, 0.45, 0.05, 1]),
    ("rubber_black", [0.05, 0.05, 0.05, 1]),
    ("clamp_red", [0.80, 0.10, 0.10, 1]),
]
M = {n: i for i, (n, _) in enumerate(MATS)}


def box(x0, x1, y0, y1, z0, z1):
    p, n, idx = [], [], []
    faces = [
        ((1, 0, 0), [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]),
        ((-1, 0, 0), [(x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (x0, y0, z0)]),
        ((0, 1, 0), [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)]),
        ((0, -1, 0), [(x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1)]),
        ((0, 0, 1), [(x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (x0, y0, z1)]),
        ((0, 0, -1), [(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)]),
    ]
    for nrm, c in faces:
        b = len(p)
        p += c
        n += [nrm] * 4
        idx += [b, b + 1, b + 2, b, b + 2, b + 3]
    return np.array(p, float), np.array(n, float), idx


def cylinder(cx, cy, cz, r, h, axis, seg=24):
    """axis 'y': from cy to cy+h ; axis 'x': centred on cx, width h."""
    p, n, idx = [], [], []

    def P(a, t):
        if axis == 'y':
            return (cx + r * math.cos(a), cy + t, cz + r * math.sin(a))
        return (cx + t, cy + r * math.cos(a), cz + r * math.sin(a))

    def N(a):
        return (math.cos(a), 0, math.sin(a)) if axis == 'y' else (0, math.cos(a), math.sin(a))

    t0, t1 = (0, h) if axis == 'y' else (-h / 2, h / 2)
    for i in range(seg):
        a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
        b = len(p)
        p += [P(a0, t0), P(a1, t0), P(a1, t1), P(a0, t1)]
        n += [N(a0), N(a1), N(a1), N(a0)]
        idx += [b, b + 1, b + 2, b, b + 2, b + 3]
    ax = (0, 1, 0) if axis == 'y' else (1, 0, 0)
    for t, s in ((t1, 1), (t0, -1)):
        c = len(p)
        p.append((cx, cy + t, cz) if axis == 'y' else (cx + t, cy, cz))
        n.append(tuple(s * v for v in ax))
        for i in range(seg):
            a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
            b = len(p)
            p += [P(a0, t), P(a1, t)]
            n += [tuple(s * v for v in ax)] * 2
            idx += [c, b, b + 1]
    return np.array(p, float), np.array(n, float), idx


class Model:
    def __init__(self, root):
        self.nodes = [{"name": root, "children": []}]

    def add(self, name, geom, mat, parent=0, translation=(0, 0, 0)):
        p, n, idx = geom
        node = {"name": name, "geom": (p - np.array(translation if geom is not None else 0), n, idx) if geom else None,
                "mat": M[mat] if mat else None, "children": [], "translation": translation}
        self.nodes.append(node)
        self.nodes[parent]["children"].append(len(self.nodes) - 1)
        return len(self.nodes) - 1

    def add_node(self, name, parent=0, translation=(0, 0, 0)):
        self.nodes.append({"name": name, "geom": None, "children": [], "translation": translation})
        self.nodes[parent]["children"].append(len(self.nodes) - 1)
        return len(self.nodes) - 1

    def write(self, path, generator):
        binbuf = bytearray()
        bufferViews, accessors, meshes, gnodes = [], [], [], []

        def add_view(data, target):
            while len(binbuf) % 4:
                binbuf.append(0)
            off = len(binbuf)
            binbuf.extend(data)
            bufferViews.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
            return len(bufferViews) - 1

        for nd in self.nodes:
            g = {"name": nd["name"]}
            if nd.get("children"):
                g["children"] = nd["children"]
            tr = nd.get("translation", (0, 0, 0))
            if any(abs(v) > 1e-9 for v in tr):
                g["translation"] = [v / 1000.0 for v in tr]
            if nd.get("geom") is not None:
                p, n, idx = nd["geom"]
                pm = (p / 1000.0).astype(np.float32)
                nn = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)).astype(np.float32)
                ii = np.array(idx, dtype=np.uint32)
                vp, vn, vi = add_view(pm.tobytes(), 34962), add_view(nn.tobytes(), 34962), add_view(ii.tobytes(), 34963)
                accessors += [
                    {"bufferView": vp, "componentType": 5126, "count": len(pm), "type": "VEC3",
                     "min": pm.min(0).tolist(), "max": pm.max(0).tolist()},
                    {"bufferView": vn, "componentType": 5126, "count": len(nn), "type": "VEC3"},
                    {"bufferView": vi, "componentType": 5125, "count": len(ii), "type": "SCALAR"}]
                a = len(accessors)
                meshes.append({"name": nd["name"], "primitives": [
                    {"attributes": {"POSITION": a - 3, "NORMAL": a - 2}, "indices": a - 1, "material": nd["mat"]}]})
                g["mesh"] = len(meshes) - 1
            gnodes.append(g)
        gltf = {"asset": {"version": "2.0", "generator": generator}, "scene": 0,
                "scenes": [{"nodes": [0]}], "nodes": gnodes, "meshes": meshes,
                "materials": [c if isinstance(c, dict) else {"name": nm, "doubleSided": True, "pbrMetallicRoughness": {
                    "baseColorFactor": c, "metallicFactor": 0.1, "roughnessFactor": 0.7}} for nm, c in MATS],
                "accessors": accessors, "bufferViews": bufferViews, "buffers": [{"byteLength": len(binbuf)}]}
        if any(isinstance(c, dict) and 'extensions' in c for _, c in MATS):
            gltf["extensionsUsed"] = ["KHR_materials_emissive_strength"]
        while len(binbuf) % 4:
            binbuf.append(0)
        js = json.dumps(gltf, separators=(',', ':')).encode()
        while len(js) % 4:
            js += b' '
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binbuf)))
            f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
            f.write(struct.pack('<II', len(binbuf), 0x004E4942)); f.write(binbuf)


# ======================= AGV =======================
agv = Model("AGV")


def add_body():
    """HD1500 meshes, baked: centred on the floor, control-panel end (+x) -> front (-z), scaled."""
    sys.path.insert(0, HERE)
    from hdload import meshes_world
    ms = meshes_world(BODY_GLB)
    allp = np.vstack([m[1] for m in ms])
    c = (allp.min(0) + allp.max(0)) / 2
    ymin = allp[:, 1].min()
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)     # (x, y, z) -> (z, y, -x)
    for name, P, N, I, mat in ms:
        Q = (P - [c[0], ymin, c[2]]) @ R.T * 1000.0 * BODY_SCALE
        Nn = N @ R.T
        MATS.append((mat['name'], dict(mat)))
        M[mat['name']] = len(MATS) - 1
        agv.add("AGV_Body_" + name.split('_')[1] + '_' + name.split('_')[2], (Q, Nn, list(I)), mat['name'])
    return (allp.max(0) - allp.min(0)) * 1000.0 * BODY_SCALE


BODY_SIZE = add_body()

# clamp: housings (fixed, part of the vehicle) + JawGripper node with two jaws
tx, tz = TRAY_C
jaw_far = JAW_OPEN + 5 + 2          # housing starts behind the open jaw
agv.add("AGV_ClampHousingRear", box(tx - 35, tx + 35, DECK, DECK + 40, tz + jaw_far, tz + jaw_far + 18), 'dark_grey')
clamp = agv.add("AGV_Clamp", box(tx - 35, tx + 35, DECK, DECK + 40, tz - jaw_far - 18, tz - jaw_far),
                'dark_grey', translation=(tx, 0, tz))
for k, s in ((1, 1), (2, -1)):
    c = (tx, JAW_Y, tz + s * JAW_OPEN)
    # finger node translation is relative to the clamp node -> subtract clamp translation
    geom = box(c[0] - 30, c[0] + 30, JAW_Y - 12, JAW_Y + 12, c[2] - 5, c[2] + 5)
    p, n, idx = geom
    p = p - np.array([tx, 0, tz])
    agv.nodes.append({"name": f"AGV_ClampFinger{k}", "geom": (p - np.array([0, JAW_Y, s * JAW_OPEN]), n, idx),
                      "mat": M['clamp_red'], "children": [], "translation": (0, JAW_Y, s * JAW_OPEN)})
    agv.nodes[clamp]["children"].append(len(agv.nodes) - 1)

# ======================= Tray =======================
tray = Model("Tray")
la0, la1 = -NA * PITCH_A / 2, NA * PITCH_A / 2      # along z
lb0, lb1 = -NB * PITCH_B / 2, NB * PITCH_B / 2      # across x
tray.add("Tray_Base", box(lb0 - T / 2, lb1 + T / 2, 0, BASE_H, la0 - T / 2, la1 + T / 2), 'deck_grey')
segs = set()
zs = [la0 + i * PITCH_A for i in range(NA + 1)]
xs = [lb0 + j * PITCH_B for j in range(NB + 1)]
for i in range(NA):
    for j in range(NB):
        cz, cx = (zs[i] + zs[i + 1]) / 2, (xs[j] + xs[j + 1]) / 2
        for zl in (zs[i], zs[i + 1]):          # walls at constant z (run along x)
            for a, b in ((cx + GAP, xs[j + 1] + T / 2), (xs[j] - T / 2, cx - GAP)):
                segs.add((round(a, 2), round(b, 2), round(zl - T / 2, 2), round(zl + T / 2, 2)))
        for xl in (xs[j], xs[j + 1]):          # walls at constant x (run along z)
            for a, b in ((cz + GAP, zs[i + 1] - T / 2), (zs[i] + T / 2, cz - GAP)):
                segs.add((round(xl - T / 2, 2), round(xl + T / 2, 2), round(a, 2), round(b, 2)))
for k, (x0, x1, z0, z1) in enumerate(sorted(segs)):
    tray.add(f"Tray_Wall{k+1:02d}", box(x0, x1, BASE_H, BASE_H + WALL_H, z0, z1), 'holder_blue')

# pocket numbering: P1/P2 nearest the tray's +z end (towards B1 at loading), P1 = -x column
POCKETS = {}
k = 1
for i in reversed(range(NA)):
    for j in range(NB):
        POCKETS[k] = ((xs[j] + xs[j + 1]) / 2, (zs[i] + zs[i + 1]) / 2)
        k += 1

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    agv.write(f'{out}/AGV.glb', 'DFE_05 make_agv.py')
    tray.write(f'{out}/Tray.glb', 'DFE_05 make_agv.py')
    print('tray walls', len(segs), ' tray half-length', TRAY_HALF)
    print('pockets (tray-local x, z):', POCKETS)
