"""Byte-exact readers/writers for the AC binary formats: KN5, KSANIM (v1/v2), KNH.

Matrices are 4x4 numpy arrays in row-vector convention (translation in m[3,:3],
world = local @ parent_world, world_pos = [x y z 1] @ world).
"""
import struct
from dataclasses import dataclass, field

import numpy as np

VERT = np.dtype([('pos', '<f4', 3), ('nrm', '<f4', 3), ('uv', '<f4', 2), ('tan', '<f4', 3)])
SKIN_VERT = np.dtype([('pos', '<f4', 3), ('nrm', '<f4', 3), ('uv', '<f4', 2), ('tan', '<f4', 3),
                      ('weights', '<f4', 4), ('bones', '<f4', 4)])
FRAME = np.dtype([('q', '<f4', 4), ('t', '<f4', 3), ('s', '<f4', 3)])  # quaternion is x,y,z,w
assert (VERT.itemsize, SKIN_VERT.itemsize, FRAME.itemsize) == (44, 76, 40)


class Reader:
    def __init__(self, data):
        self.d, self.o = data, 0

    def raw(self, n):
        assert 0 <= n <= len(self.d) - self.o, f'bad length {n} at {self.o}'
        self.o += n
        return self.d[self.o - n:self.o]

    def un(self, fmt):
        return struct.unpack(fmt, self.raw(struct.calcsize(fmt)))

    def i(self):
        return self.un('<i')[0]

    def s(self):
        return self.raw(self.i()).decode('utf-8', 'surrogateescape')

    def arr(self, dtype, n):
        return np.frombuffer(self.raw(np.dtype(dtype).itemsize * n), dtype).copy()

    def mat(self):
        return self.arr('<f4', 16).reshape(4, 4)

    def done(self):
        assert self.o == len(self.d), f'{len(self.d) - self.o} leftover bytes'


def pstr(s):
    b = s.encode('utf-8', 'surrogateescape')
    return struct.pack('<i', len(b)) + b


def pmat(m):
    return np.asarray(m, '<f4').tobytes()


# ---------------------------------------------------------------- KN5

@dataclass
class Node:
    cls: int                      # 1 transform, 2 mesh, 3 skinned mesh
    name: str
    active: int
    children: list = field(default_factory=list)
    matrix: np.ndarray = None     # cls 1
    flags: bytes = b''            # castShadows, visible, transparent
    verts: np.ndarray = None
    idx: np.ndarray = None
    material: int = 0
    bones: list = None            # cls 3: [(name, 4x4)]
    tail: bytes = b''             # cls 2: layer,lodIn,lodOut | cls 3: same
    center: np.ndarray = None     # cls 2 bounding sphere
    radius: float = 0.0
    renderable: int = 1

    def walk(self, parent_world=None, path=()):
        """Yield (node, world matrix, tuple of ancestor nodes); float64 matrices."""
        w = np.eye(4) if parent_world is None else parent_world
        if self.cls == 1:
            w = self.matrix.astype('f8') @ w
        yield self, w, path
        for c in self.children:
            yield from c.walk(w, path + (self,))

    def find(self, name):
        return next(n for n, _, _ in self.walk() if n.name == name)


@dataclass
class Kn5:
    head: bytes                   # magic..end of materials, preserved verbatim
    textures: dict                # name -> bytes
    materials: list               # (name, shader, {slot: texture}, blend mode)
    root: Node
    trailer: bytes = b''          # whatever followed the node tree; only kept by read_kn5(strict=False)


def read_kn5(path, strict=True):
    """A model. Bytes after the node tree mean a file this reader does not fully understand, so it stops on them,
    unless strict is False: then they are kept as the trailer and written back as they were. Some tools leave a
    short tag there; a model with locked meshes has megabytes."""
    r = Reader(open(path, 'rb').read())
    assert r.raw(6) == b'sc6969'
    ver = r.i()
    if ver > 5:
        r.i()
    textures = {}
    for _ in range(r.i()):
        r.i()
        name = r.s()
        textures[name] = r.raw(r.i())
    materials = []
    for _ in range(r.i()):
        name, shader = r.s(), r.s()
        blend = r.raw(2)[0]
        if ver > 4:
            r.i()
        for _ in range(r.i()):
            r.s()
            r.raw(40)
        slots = {}
        for _ in range(r.i()):
            slot = r.s()
            r.i()
            slots[slot] = r.s()
        materials.append((name, shader, slots, blend))
    head = r.d[:r.o]
    root = _read_node(r)
    if strict:
        r.done()
    return Kn5(head, textures, materials, root, r.d[r.o:])


def read_car_kn5(path):
    """A car's model, for a tool that will write it back. A short tag left after the node tree by another tool is
    kept as it is; megabytes there are locked meshes, which this reader cannot read and will not unlock."""
    k = read_kn5(path, strict=False)
    assert len(k.trailer) < 1024, f'{path} has {len(k.trailer)} bytes after its node tree: its meshes are locked'
    return k


def _read_node(r):
    cls, name, nch, active = r.i(), r.s(), r.i(), r.raw(1)[0]
    n = Node(cls, name, active)
    if cls == 1:
        n.matrix = r.mat()
    elif cls in (2, 3):
        n.flags = r.raw(3)
        if cls == 3:
            n.bones = [(r.s(), r.mat()) for _ in range(r.i())]
        n.verts = r.arr(VERT if cls == 2 else SKIN_VERT, r.i())
        n.idx = r.arr('<u2', r.i())
        n.material = r.i()
        n.tail = r.raw(12)
        if cls == 2:
            n.center = r.arr('<f4', 3)
            n.radius, n.renderable = r.un('<fB')
    else:
        raise ValueError(f'unknown node class {cls}')
    n.children = [_read_node(r) for _ in range(nch)]
    return n


def kn5_bytes(k):
    out = [k.head]

    def w(n):
        out.append(struct.pack('<i', n.cls) + pstr(n.name) + struct.pack('<iB', len(n.children), n.active))
        if n.cls == 1:
            out.append(pmat(n.matrix))
        else:
            out.append(n.flags)
            if n.cls == 3:
                out.append(struct.pack('<i', len(n.bones)))
                out.extend(pstr(b) + pmat(m) for b, m in n.bones)
            out.append(struct.pack('<i', len(n.verts)) + n.verts.tobytes())
            out.append(struct.pack('<i', len(n.idx)) + n.idx.tobytes())
            out.append(struct.pack('<i', n.material) + n.tail)
            if n.cls == 2:
                out.append(n.center.astype('<f4').tobytes() + struct.pack('<fB', n.radius, n.renderable))
        for c in n.children:
            w(c)
    w(k.root)
    return b''.join(out) + k.trailer


# ---------------------------------------------------------------- KSANIM

@dataclass
class Anim:
    version: int
    tracks: list                  # [(node name, FRAME array (v2) | (n,4,4) matrices (v1))]


def read_ksanim(path):
    r = Reader(open(path, 'rb').read())
    ver, count = r.un('<ii')
    assert ver in (1, 2)
    tracks = []
    for _ in range(count):
        name, n = r.s(), r.i()
        tracks.append((name, r.arr(FRAME, n) if ver == 2 else r.arr('<f4', n * 16).reshape(n, 4, 4)))
    r.done()
    return Anim(ver, tracks)


def ksanim_bytes(a):
    out = [struct.pack('<ii', a.version, len(a.tracks))]
    for name, fr in a.tracks:
        out.append(pstr(name) + struct.pack('<i', len(fr)) + fr.tobytes())
    return b''.join(out)


def quat_to_mat3(q):
    """(...,4) xyzw -> (...,3,3) row-vector rotation matrices."""
    x, y, z, w = np.moveaxis(np.asarray(q, 'f8'), -1, 0)
    m = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)],
                  [2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)],
                  [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]])
    return np.moveaxis(m, (0, 1), (-2, -1))


def frames_to_mats(fr):
    """v2 FRAME array -> (n,4,4) row-vector matrices (scale, then rotate, then translate)."""
    m = np.zeros((len(fr), 4, 4))
    m[:, :3, :3] = fr['s'][:, :, None].astype('f8') * quat_to_mat3(fr['q'])
    m[:, 3, :3] = fr['t']
    m[:, 3, 3] = 1
    return m


def mats_to_frames(m):
    out = np.zeros(len(m), FRAME)
    s = np.linalg.norm(m[:, :3, :3], axis=2)
    out['t'], out['s'] = m[:, 3, :3], s
    R = m[:, :3, :3] / s[:, :, None]
    assert np.all(np.linalg.det(R) > 0), 'mirrored matrix cannot be stored as a quaternion'
    prev = None
    for i, r in enumerate(R):
        c = r.T  # column-vector rotation, textbook formula
        w2 = np.array([1 + c[0, 0] - c[1, 1] - c[2, 2], 1 - c[0, 0] + c[1, 1] - c[2, 2],
                       1 - c[0, 0] - c[1, 1] + c[2, 2], 1 + c[0, 0] + c[1, 1] + c[2, 2]])
        k = int(np.argmax(w2))
        q = [np.array([w2[0], c[0, 1] + c[1, 0], c[0, 2] + c[2, 0], c[2, 1] - c[1, 2]]),
             np.array([c[0, 1] + c[1, 0], w2[1], c[1, 2] + c[2, 1], c[0, 2] - c[2, 0]]),
             np.array([c[0, 2] + c[2, 0], c[1, 2] + c[2, 1], w2[2], c[1, 0] - c[0, 1]]),
             np.array([c[2, 1] - c[1, 2], c[0, 2] - c[2, 0], c[1, 0] - c[0, 1], w2[3]])][k]
        q = q / np.linalg.norm(q)
        if prev is not None and q @ prev < 0:
            q = -q  # keep neighbouring keys in one hemisphere so interpolation takes the short way
        out['q'][i] = prev = q
    return out


def track_mats(anim, fr):
    """One track's frames as (n,4,4) float64 matrices, whichever version the file is."""
    return frames_to_mats(fr) if anim.version == 2 else fr.astype('f8')


def mats_track(anim, m):
    """Matrices back into the frame layout of anim's version."""
    return mats_to_frames(m) if anim.version == 2 else np.asarray(m, '<f4')


# ---------------------------------------------------------------- KNH

@dataclass
class Knh:
    name: str
    matrix: np.ndarray            # local
    children: list


def read_knh(path):
    r = Reader(open(path, 'rb').read())

    def node():
        name, m = r.s(), r.mat()
        return Knh(name, m, [node() for _ in range(r.i())])
    root = node()
    r.done()
    return root


def knh_bytes(n):
    return pstr(n.name) + pmat(n.matrix) + struct.pack('<i', len(n.children)) + b''.join(map(knh_bytes, n.children))


def knh_walk(n, parent_world=None, parent=None):
    """Yield (node, world, parent name)."""
    w = n.matrix.astype('f8') @ (np.eye(4) if parent_world is None else parent_world)
    yield n, w, parent
    for c in n.children:
        yield from knh_walk(c, w, n.name)
