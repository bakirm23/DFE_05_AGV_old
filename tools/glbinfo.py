"""Print node hierarchy and world-space bounding boxes of a GLB file."""
import json, struct, sys
import numpy as np


def load(path):
    data = open(path, 'rb').read()
    magic, ver, length = struct.unpack_from('<III', data, 0)
    off = 12
    js, binc = None, None
    while off < length:
        clen, ctype = struct.unpack_from('<II', data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk)
        else:
            binc = chunk
        off += 8 + clen
    return js, binc


def mat_of(node):
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=float).reshape(4, 4).T
    t = np.array(node.get('translation', [0, 0, 0]), float)
    r = node.get('rotation', [0, 0, 0, 1])
    s = np.array(node.get('scale', [1, 1, 1]), float)
    x, y, z, w = r
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s
    M[:3, 3] = t
    return M


def positions(js, binc, acc_idx):
    acc = js['accessors'][acc_idx]
    bv = js['bufferViews'][acc['bufferView']]
    off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = bv.get('byteStride', 12)
    n = acc['count']
    out = np.zeros((n, 3))
    for i in range(n):
        out[i] = struct.unpack_from('<fff', binc, off + i * stride)
    return out


def walk(js, binc, idx, parent, depth, scale, rows):
    node = js['nodes'][idx]
    M = parent @ mat_of(node)
    bb = None
    if 'mesh' in node:
        pts = []
        for prim in js['meshes'][node['mesh']]['primitives']:
            p = positions(js, binc, prim['attributes']['POSITION'])
            pts.append(p)
        p = np.vstack(pts)
        pw = (M[:3, :3] @ p.T).T + M[:3, 3]
        bb = (pw.min(0) * scale, pw.max(0) * scale)
    local_t = np.array(node.get('translation', [0, 0, 0])) * scale
    rows.append((depth, node.get('name', f'#{idx}'), local_t, bb))
    for c in node.get('children', []):
        walk(js, binc, c, M, depth + 1, scale, rows)


def main(path, scale=1000.0):
    js, binc = load(path)
    rows = []
    for r in js['scenes'][js.get('scene', 0)]['nodes']:
        walk(js, binc, r, np.eye(4), 0, scale, rows)
    allmin, allmax = np.full(3, 1e18), np.full(3, -1e18)
    for d, name, t, bb in rows:
        s = '  ' * d + f'{name}  t={np.round(t, 1)}'
        if bb is not None:
            s += f'  bb min={np.round(bb[0], 1)} max={np.round(bb[1], 1)}'
            allmin = np.minimum(allmin, bb[0]); allmax = np.maximum(allmax, bb[1])
        print(s)
    print('TOTAL bb min', np.round(allmin, 1), 'max', np.round(allmax, 1), 'size', np.round(allmax - allmin, 1))


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1000.0)
