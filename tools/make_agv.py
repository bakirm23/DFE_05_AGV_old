"""Generate AGV.glb for DFE_05 (units: metres -> use "unit": 1 in the scene).

Local frame of the AGV (mm in this script, written as metres):
  origin = floor, centre of the vehicle
  +x = driving direction (front), y = up, z = width
Body 700 x 420 mm, deck top y 190.
Holder (2 x 5 pockets) on the deck, pocket floor y 230 (same as the B1 belt top),
centred at local (HX, HZ). Every holder piece is its own node/mesh (like Box_large),
so each one gets its own collider.

Pocket: part 57 mm along local x, 61 mm along local z (31 tall).
Pitch 72 (x) x 76 (z). Walls 8 thick, 15 high, with a 26 mm gap in the middle of
every side so gripper fingers can reach in from either direction.
"""
import json, struct, math, sys
import numpy as np

HX, HZ = -120.0, -100.0          # holder centre on the deck (mm)
FLOOR = 230.0                    # pocket floor height (mm)
WALL_H = 15.0
PITCH_X, PITCH_Z = 72.0, 76.0
NX, NZ = 5, 2
T = 8.0                          # wall thickness
GAP = 13.0                       # half of the central finger gap

meshes = []   # (name, positions(N,3) mm, normals, indices, material index)
MATS = [
    ("body_yellow", [0.95, 0.72, 0.10, 1]),
    ("dark_grey", [0.15, 0.15, 0.17, 1]),
    ("deck_grey", [0.55, 0.57, 0.60, 1]),
    ("holder_blue", [0.12, 0.35, 0.75, 1]),
    ("beacon_orange", [1.0, 0.45, 0.05, 1]),
    ("rubber_black", [0.05, 0.05, 0.05, 1]),
]
M = {n: i for i, (n, _) in enumerate(MATS)}


def box(name, x0, x1, y0, y1, z0, z1, mat):
    p, n, idx = [], [], []
    faces = [  # normal, 4 corners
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
    meshes.append((name, np.array(p, float), np.array(n, float), idx, M[mat]))


def cylinder(name, cx, cy, cz, r, h, axis, mat, seg=24):
    """axis 'y' (vertical, from cy to cy+h) or 'z' (centred on cz, width h)."""
    p, n, idx = [], [], []

    def P(a, t):  # a angle, t along axis
        if axis == 'y':
            return (cx + r * math.cos(a), cy + t, cz + r * math.sin(a))
        return (cx + r * math.cos(a), cy + r * math.sin(a), cz + t)

    def N(a):
        if axis == 'y':
            return (math.cos(a), 0, math.sin(a))
        return (math.cos(a), math.sin(a), 0)

    t0, t1 = (0, h) if axis == 'y' else (-h / 2, h / 2)
    for i in range(seg):
        a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
        b = len(p)
        p += [P(a0, t0), P(a1, t0), P(a1, t1), P(a0, t1)]
        n += [N(a0), N(a1), N(a1), N(a0)]
        idx += [b, b + 2, b + 1, b, b + 3, b + 2] if axis == 'y' else [b, b + 1, b + 2, b, b + 2, b + 3]
    ax = (0, 1, 0) if axis == 'y' else (0, 0, 1)
    for t, s in ((t1, 1), (t0, -1)):
        c = len(p)
        p.append(P(0, t)[:0] or ((cx, cy + t, cz) if axis == 'y' else (cx, cy, cz + t)))
        n.append(tuple(s * v for v in ax))
        for i in range(seg):
            a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
            b = len(p)
            p += [P(a0, t), P(a1, t)]
            n += [tuple(s * v for v in ax)] * 2
            idx += [c, b, b + 1] if (s > 0) == (axis == 'y') else [c, b + 1, b]
            # orientation fixed below by double-sided material anyway
    meshes.append((name, np.array(p, float), np.array(n, float), idx, M[mat]))


# ---------------- vehicle ----------------
for i, (sx, sz) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
    cylinder(f"AGV_Wheel{i+1}", sx * 250, 50, sz * 185, 50, 30, 'z', 'rubber_black')
box("AGV_Chassis", -335, 335, 40, 160, -200, 200, 'body_yellow')
box("AGV_Deck", -350, 350, 160, 190, -210, 210, 'deck_grey')
box("AGV_BumperFront", 335, 360, 55, 115, -195, 195, 'dark_grey')
box("AGV_BumperRear", -360, -335, 55, 115, -195, 195, 'dark_grey')
box("AGV_SideStripL", -300, 300, 90, 110, 200, 203, 'dark_grey')
box("AGV_SideStripR", -300, 300, 90, 110, -203, -200, 'dark_grey')
cylinder("AGV_Lidar", 305, 190, 0, 28, 28, 'y', 'dark_grey')
cylinder("AGV_Beacon", 300, 190, 150, 14, 60, 'y', 'beacon_orange')
box("AGV_FrontMark", 250, 290, 190, 192, -60, 60, 'beacon_orange')   # shows driving direction

# ---------------- holder ----------------
hx0 = HX - NX * PITCH_X / 2
hx1 = HX + NX * PITCH_X / 2
hz0 = HZ - NZ * PITCH_Z / 2
hz1 = HZ + NZ * PITCH_Z / 2
box("Holder_Base", hx0 - T / 2, hx1 + T / 2, 190, FLOOR, hz0 - T / 2, hz1 + T / 2, 'deck_grey')

segs = set()
xs = [hx0 + i * PITCH_X for i in range(NX + 1)]       # wall lines across x
zs = [hz0 + j * PITCH_Z for j in range(NZ + 1)]
for i in range(NX):
    for j in range(NZ):
        cx, cz = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
        for xl in (xs[i], xs[i + 1]):              # walls at constant x, along z
            for a, b in ((cz + GAP, zs[j + 1] + T / 2), (zs[j] - T / 2, cz - GAP)):
                segs.add((round(xl - T / 2, 2), round(xl + T / 2, 2), round(a, 2), round(b, 2)))
        for zl in (zs[j], zs[j + 1]):              # walls at constant z, along x
            for a, b in ((cx + GAP, xs[i + 1] - T / 2), (xs[i] + T / 2, cx - GAP)):
                segs.add((round(a, 2), round(b, 2), round(zl - T / 2, 2), round(zl + T / 2, 2)))
for k, (x0, x1, z0, z1) in enumerate(sorted(segs)):
    box(f"Holder_Wall{k+1:02d}", x0, x1, FLOOR, FLOOR + WALL_H, z0, z1, 'holder_blue')

pockets = []
for i in range(NX):
    for j in range(NZ):
        pockets.append(((xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2))


# ---------------- write GLB ----------------
def write_glb(path):
    binbuf = bytearray()
    bufferViews, accessors, gl_meshes, nodes = [], [], [], []

    def add_view(data, target):
        while len(binbuf) % 4:
            binbuf.append(0)
        off = len(binbuf)
        binbuf.extend(data)
        bufferViews.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        return len(bufferViews) - 1

    for name, p, nrm, idx, mat in meshes:
        pm = (p / 1000.0).astype(np.float32)
        nn = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        nn = nn.astype(np.float32)
        ii = np.array(idx, dtype=np.uint32)
        vp = add_view(pm.tobytes(), 34962)
        vn = add_view(nn.tobytes(), 34962)
        vi = add_view(ii.tobytes(), 34963)
        accessors.append({"bufferView": vp, "componentType": 5126, "count": len(pm), "type": "VEC3",
                          "min": pm.min(0).tolist(), "max": pm.max(0).tolist()})
        ap = len(accessors) - 1
        accessors.append({"bufferView": vn, "componentType": 5126, "count": len(nn), "type": "VEC3"})
        an = len(accessors) - 1
        accessors.append({"bufferView": vi, "componentType": 5125, "count": len(ii), "type": "SCALAR"})
        ai = len(accessors) - 1
        gl_meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": ap, "NORMAL": an},
                                                        "indices": ai, "material": mat}]})
        nodes.append({"name": name, "mesh": len(gl_meshes) - 1})

    root = {"name": "AGV", "children": list(range(len(nodes)))}
    nodes.append(root)
    gltf = {
        "asset": {"version": "2.0", "generator": "DFE_05 make_agv.py"},
        "scene": 0,
        "scenes": [{"nodes": [len(nodes) - 1]}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "materials": [{"name": n, "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": c, "metallicFactor": 0.1, "roughnessFactor": 0.7}}
                      for n, c in MATS],
        "accessors": accessors,
        "bufferViews": bufferViews,
        "buffers": [{"byteLength": len(binbuf)}],
    }
    while len(binbuf) % 4:
        binbuf.append(0)
    js = json.dumps(gltf, separators=(',', ':')).encode()
    while len(js) % 4:
        js += b' '
    total = 12 + 8 + len(js) + 8 + len(binbuf)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack('<II', len(binbuf), 0x004E4942)); f.write(binbuf)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'AGV.glb'
    write_glb(out)
    print('meshes', len(meshes), 'holder walls', len(segs))
    print('pocket centres (local x, z) mm, floor y', FLOOR)
    for k, (x, z) in enumerate(pockets):
        print(f'  P{k+1:02d}: ({x:.1f}, {z:.1f})')
