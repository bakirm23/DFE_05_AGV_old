import sys, struct, numpy as np
sys.path.insert(0, '/home/claude/tools')
from glbinfo import load, mat_of
CT = {5126: ('f', 4), 5123: ('H', 2), 5125: ('I', 4), 5121: ('B', 1)}


def acc(js, b, ai, ncomp):
    a = js['accessors'][ai]; bv = js['bufferViews'][a['bufferView']]
    f, sz = CT[a['componentType']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0); st = bv.get('byteStride', ncomp * sz)
    return np.array([struct.unpack_from('<%d%s' % (ncomp, f), b, off + i * st) for i in range(a['count'])], float)


def meshes_world(path):
    """[(name, P_world_m, N_world, idx, material_dict)]"""
    js, b = load(path)
    out = []

    def walk(i, M):
        n = js['nodes'][i]; M2 = M @ mat_of(n)
        if 'mesh' in n:
            for p in js['meshes'][n['mesh']]['primitives']:
                P = acc(js, b, p['attributes']['POSITION'], 3)
                N = acc(js, b, p['attributes']['NORMAL'], 3)
                I = acc(js, b, p['indices'], 1).astype(int).ravel()
                Pw = (M2[:3, :3] @ P.T).T + M2[:3, 3]
                Nw = (np.linalg.inv(M2[:3, :3]).T @ N.T).T
                Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
                if np.linalg.det(M2[:3, :3]) < 0:
                    I = I.reshape(-1, 3)[:, ::-1].ravel()
                out.append((js['meshes'][n['mesh']]['name'], Pw, Nw, I, js['materials'][p['material']]))
        for c in n.get('children', []):
            walk(c, M2)
    for r in js['scenes'][0]['nodes']:
        walk(r, np.eye(4))
    return out
