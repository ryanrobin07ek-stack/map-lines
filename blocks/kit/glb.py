"""Mesh accumulation and a small GLB writer (positions, normals, uvs, vertex colours, uint32 indices,
PBR materials with embedded JPEG/PNG textures). Plan coords (x east, y north, z up) are written as
glTF/three.js coords (X = x, Y = z, Z = -y)."""
import json, struct, io, numpy as np
from PIL import Image

def lin(c):
    c = np.asarray(c, np.float64); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

class Mesh:
    def __init__(self):
        self.P = []; self.N = []; self.UV = []; self.C = []; self.I = []; self.n = 0
    def add(self, P, N, UV, C, I):
        P = np.asarray(P, np.float64).reshape(-1, 3)
        if len(P) == 0 or len(I) == 0: return
        self.P.append(P); self.N.append(np.asarray(N, np.float32).reshape(-1, 3))
        self.UV.append(np.asarray(UV, np.float32).reshape(-1, 2))
        C = np.asarray(C, np.float32)
        if C.ndim == 1: C = np.tile(C, (len(P), 1))
        if C.shape[1] == 3: C = np.concatenate([C, np.ones((len(C), 1), np.float32)], 1)
        self.C.append(C); self.I.append(np.asarray(I, np.int64).reshape(-1) + self.n); self.n += len(P)
    def merged(self):
        if not self.P: return None
        return (np.concatenate(self.P), np.concatenate(self.N), np.concatenate(self.UV), np.concatenate(self.C), np.concatenate(self.I))
    def extend(self, other):
        m = other.merged()
        if m is not None: self.add(m[0], m[1], m[2], m[3], m[4] - 0)

class Scene:
    """groups -> materials -> Mesh, plus instanced props: groups -> proto -> [(x, y, z, yaw, sz)]"""
    def __init__(self): self.g = {}; self.i = {}
    def m(self, group, mat):
        return self.g.setdefault(group, {}).setdefault(mat, Mesh())
    def inst(self, group, proto, pos, yaw, sz=1.0):
        self.i.setdefault(group, {}).setdefault(proto, []).append((pos[0], pos[1], pos[2], yaw, sz))
    def groups(self):
        return list(dict.fromkeys(list(self.g) + list(self.i)))

# ---------------------------------------------------------------------------------- grid strips
def grid(P, UV=None, C=None, flip=False, smooth=True):
    """P: (N along, M across, 3). Faces up when 'across' runs right->left of 'along'. Returns arrays."""
    N, M, _ = P.shape
    idx = np.arange(N * M).reshape(N, M)
    a = idx[:-1, :-1].ravel(); b = idx[1:, :-1].ravel(); c = idx[1:, 1:].ravel(); d = idx[:-1, 1:].ravel()
    if flip: I = np.stack([a, c, b, a, d, c], 1).ravel()
    else: I = np.stack([a, b, c, a, c, d], 1).ravel()
    dA = np.gradient(P, axis=0) if N > 1 else np.zeros_like(P)
    dB = np.gradient(P, axis=1) if M > 1 else np.zeros_like(P)
    Nn = np.cross(dA, dB)
    if flip: Nn = -Nn
    L = np.linalg.norm(Nn, axis=2, keepdims=True); Nn = np.where(L > 1e-9, Nn / np.maximum(L, 1e-9), [0, 0, 1])
    if UV is None: UV = np.zeros((N, M, 2))
    if C is None: C = np.ones((N, M, 4))
    return P.reshape(-1, 3), Nn.reshape(-1, 3), np.asarray(UV).reshape(-1, 2), np.asarray(C).reshape(N * M, -1), I

def box(c, ax, ay, az, hx, hy, hz):
    """oriented box: centre c, unit axes ax, ay, az (plan coords), half sizes. Flat faces."""
    c = np.asarray(c, float); ax, ay, az = (np.asarray(v, float) for v in (ax, ay, az))
    P = []; N = []; UV = []; I = []
    for nrm, u, v, hn, hu, hv in ((ax, ay, az, hx, hy, hz), (-ax, -ay, az, hx, hy, hz), (ay, -ax, az, hy, hx, hz),
                                  (-ay, ax, az, hy, hx, hz), (az, ax, ay, hz, hx, hy), (-az, ax, -ay, hz, hx, hy)):
        k = len(P)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            P.append(c + nrm * hn + u * hu * su + v * hv * sv); N.append(nrm); UV.append(((su + 1) * hu, (sv + 1) * hv))
        I += [k, k + 1, k + 2, k, k + 2, k + 3]
    return np.array(P), np.array(N), np.array(UV) / 2.0, np.array(I)

def prism(base_pts, z0, z1, top=True):
    """vertical prism over a closed CCW polygon base_pts (k,2) from z0 to z1 (arrays or scalars)."""
    b = np.asarray(base_pts, float); k = len(b)
    z0 = np.broadcast_to(np.asarray(z0, float), (k,)); z1 = np.broadcast_to(np.asarray(z1, float), (k,))
    P = []; N = []; UV = []; I = []
    per = 0.0
    for i in range(k):
        a, c = b[i], b[(i + 1) % k]; e = c - a; L = np.hypot(*e); n = np.array([e[1], -e[0]]) / max(L, 1e-9)
        q = len(P)
        P += [[a[0], a[1], z0[i]], [c[0], c[1], z0[(i + 1) % k]], [c[0], c[1], z1[(i + 1) % k]], [a[0], a[1], z1[i]]]
        N += [[n[0], n[1], 0]] * 4
        UV += [[per, z0[i]], [per + L, z0[(i + 1) % k]], [per + L, z1[(i + 1) % k]], [per, z1[i]]]
        I += [q, q + 1, q + 2, q, q + 2, q + 3]; per += L
    if top:
        q = len(P)
        for i in range(k): P.append([b[i, 0], b[i, 1], z1[i]]); N.append([0, 0, 1]); UV.append([b[i, 0], b[i, 1]])
        for i in range(1, k - 1): I += [q, q + i, q + i + 1]
    return np.array(P), np.array(N), np.array(UV), np.array(I)

# ---------------------------------------------------------------------------------- writer
def _img_bytes(img, fmt):
    b = io.BytesIO()
    if fmt == 'png': img.save(b, 'PNG', optimize=True)
    else: img.convert('RGB').save(b, 'JPEG', quality=86)
    return b.getvalue()

def write(path, scene, materials, textures, extras=None, protos=None):
    """materials: name -> dict(color, rough, metal, tex, emissive, double, alpha, uvscale)
    textures: name -> (PIL image, 'jpg'|'png')"""
    bin_ = bytearray(); bviews = []; accs = []
    def view(data, target=None):
        while len(bin_) % 4: bin_.append(0)
        off = len(bin_); bin_.extend(data)
        bv = dict(buffer=0, byteOffset=off, byteLength=len(data))
        if target: bv['target'] = target
        bviews.append(bv); return len(bviews) - 1
    def acc(arr, ctype, typ, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        v = view(arr.tobytes(), target)
        a = dict(bufferView=v, componentType=ctype, count=int(arr.shape[0]), type=typ)
        if normalized: a['normalized'] = True
        if minmax:
            a['min'] = [float(x) for x in arr.min(0)]; a['max'] = [float(x) for x in arr.max(0)]
        accs.append(a); return len(accs) - 1
    images = []; texs = []; tex_index = {}
    for name, (img, fmt) in textures.items():
        v = view(_img_bytes(img, fmt))
        images.append(dict(bufferView=v, mimeType='image/png' if fmt == 'png' else 'image/jpeg', name=name))
        texs.append(dict(source=len(images) - 1, sampler=0)); tex_index[name] = len(texs) - 1
    mats = []; mat_index = {}
    for name, m in materials.items():
        col = list(m.get('color', (1, 1, 1, 1))); col = [float(x) for x in lin(col[:3])] + [col[3]]
        pbr = dict(baseColorFactor=col, roughnessFactor=m.get('rough', 0.9), metallicFactor=m.get('metal', 0.0))
        if m.get('tex'): pbr['baseColorTexture'] = dict(index=tex_index[m['tex']])
        md = dict(name=name, pbrMetallicRoughness=pbr)
        if m.get('emissive'): md['emissiveFactor'] = list(m['emissive'])
        if m.get('double'): md['doubleSided'] = True
        if m.get('alpha'): md['alphaMode'] = 'BLEND'
        if m.get('mask'): md['alphaMode'] = 'MASK'; md['alphaCutoff'] = 0.5
        mats.append(md); mat_index[name] = len(mats) - 1
    meshes = []; nodes = []
    def prims_of(mm):
        prims = []
        for mname, mesh in mm.items():
            M = mesh.merged()
            if M is None: continue
            P, N, UV, C, I = M
            G = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1).astype(np.float32)
            Ng = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1).astype(np.float32)
            Ng /= np.maximum(np.linalg.norm(Ng, axis=1, keepdims=True), 1e-9)
            s = materials[mname].get('uvscale', 1.0)
            attrs = dict(POSITION=acc(G, 5126, 'VEC3', 34962, minmax=True), NORMAL=acc(Ng, 5126, 'VEC3', 34962),
                         TEXCOORD_0=acc((UV * s).astype(np.float32), 5126, 'VEC2', 34962))
            if not materials[mname].get('nocolor'):
                Cl = np.concatenate([lin(C[:, :3]), C[:, 3:4]], 1)
                attrs['COLOR_0'] = acc(np.clip(Cl * 255 + 0.5, 0, 255).astype(np.uint8), 5121, 'VEC4', 34962, normalized=True)
            prims.append(dict(attributes=attrs, indices=acc(I.astype(np.uint32), 5125, 'SCALAR', 34963), material=mat_index[mname]))
        return prims
    proto_mesh = {}
    used = False
    tops = []
    for group in scene.groups():
        kids = []
        prims = prims_of(scene.g.get(group, {}))
        if prims:
            meshes.append(dict(name=group, primitives=prims)); nodes.append(dict(name=group + '_surface', mesh=len(meshes) - 1)); kids.append(len(nodes) - 1)
        for proto, lst in scene.i.get(group, {}).items():
            if proto not in proto_mesh:
                meshes.append(dict(name=proto, primitives=prims_of(protos[proto]))); proto_mesh[proto] = len(meshes) - 1
            a = np.array(lst, np.float64)
            tr = np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1).astype(np.float32)
            h = a[:, 3] / 2           # yaw about plan z = rotation about glTF +Y
            q = np.stack([np.zeros_like(h), np.sin(h), np.zeros_like(h), np.cos(h)], 1).astype(np.float32)
            sc_ = np.stack([np.ones(len(a)), a[:, 4], np.ones(len(a))], 1).astype(np.float32)
            ext = dict(attributes=dict(TRANSLATION=acc(tr, 5126, 'VEC3'), ROTATION=acc(q, 5126, 'VEC4'), SCALE=acc(sc_, 5126, 'VEC3')))
            nodes.append(dict(name=f'{group}_{proto}', mesh=proto_mesh[proto], extensions=dict(EXT_mesh_gpu_instancing=ext))); kids.append(len(nodes) - 1)
            used = True
        if kids:
            nodes.append(dict(name=group, children=kids)); tops.append(len(nodes) - 1)
    root = dict(name='root', children=tops)
    if extras: root['extras'] = extras
    nodes.append(root)
    gl = dict(asset=dict(version='2.0', generator='roads/glb.py'), scene=0, scenes=[dict(nodes=[len(nodes) - 1])], nodes=nodes,
              meshes=meshes, materials=mats, accessors=accs, bufferViews=bviews,
              buffers=[dict(byteLength=len(bin_))])
    if used: gl['extensionsUsed'] = ['EXT_mesh_gpu_instancing']
    if texs:
        gl['textures'] = texs; gl['images'] = images
        gl['samplers'] = [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]
    js = json.dumps(gl, separators=(',', ':')).encode()
    while len(js) % 4: js += b' '
    while len(bin_) % 4: bin_.append(0)
    out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_))
    out += struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(bin_), 0x004E4942) + bytes(bin_)
    open(path, 'wb').write(out)
    return len(out)
