"""A car's .kn5 with its textures and materials fully parsed, so materials and meshes can be appended.

acrhd.formats keeps the header as an opaque blob; here every field is read and written back, and an
untouched file re-serialises byte-identical. The node tree is acrhd's.
"""
import io
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from acrhd import formats as F

GROUP = 'AERO_KIT'


@dataclass
class Texture:
    kind: int               # always 1 in practice
    name: str
    data: bytes             # the image file as embedded (DDS, PNG...)


@dataclass
class Prop:
    name: str
    value: float
    rest: bytes = bytes(36)  # vec2 + vec3 + vec4 payload, nearly always zero


@dataclass
class Material:
    name: str
    shader: str
    blend: int              # 0 opaque, 1 alpha blend, 2 alpha to coverage
    alpha_tested: int
    depth: int | None       # version > 4 only
    props: list = field(default_factory=list)
    slots: list = field(default_factory=list)   # (slot name, slot index, texture name)


@dataclass
class Model:
    version: int
    extra: int | None       # version > 5 only, meaning unknown
    textures: list
    materials: list
    root: F.Node
    trailer: bytes = b''    # a short tag some tools leave after the node tree, written back as it was


def read_model(path):
    try:
        return _read(F.Reader(Path(path).read_bytes()))
    except (AssertionError, ValueError, struct.error) as e:
        raise AssertionError(f'{Path(path).name} cannot be read: it is protected, damaged or not a kn5 ({e})') from e


def _read(r):
    assert r.raw(6) == b'sc6969', 'wrong file signature'
    ver = r.i()
    extra = r.i() if ver > 5 else None
    textures = []
    for _ in range(r.i()):
        kind, name = r.i(), r.s()
        textures.append(Texture(kind, name, r.raw(r.i())))
    materials = []
    for _ in range(r.i()):
        name, shader = r.s(), r.s()
        blend, alpha = r.un('<BB')
        m = Material(name, shader, blend, alpha, r.i() if ver > 4 else None)
        for _ in range(r.i()):
            pn = r.s()
            m.props.append(Prop(pn, r.un('<f')[0], r.raw(36)))
        for _ in range(r.i()):
            sn, si = r.s(), r.i()
            m.slots.append((sn, si, r.s()))
        materials.append(m)
    root = F._read_node(r)
    trailer = r.d[r.o:]
    assert len(trailer) < 1024, f'{len(trailer)} bytes after its node tree: its meshes are locked'      # as acrhd.read_car_kn5
    return Model(ver, extra, textures, materials, root, trailer)


def model_bytes(m):
    i32 = struct.Struct('<i').pack
    out = [b'sc6969', i32(m.version)]
    if m.version > 5:
        out.append(i32(m.extra))
    out.append(i32(len(m.textures)))
    for t in m.textures:
        out += [i32(t.kind), F.pstr(t.name), i32(len(t.data)), t.data]
    out.append(i32(len(m.materials)))
    for mat in m.materials:
        out += [F.pstr(mat.name), F.pstr(mat.shader), struct.pack('<BB', mat.blend, mat.alpha_tested)]
        if m.version > 4:
            out.append(i32(mat.depth))
        out.append(i32(len(mat.props)))
        for p in mat.props:
            out += [F.pstr(p.name), struct.pack('<f', p.value), p.rest]
        out.append(i32(len(mat.slots)))
        for sn, si, tn in mat.slots:
            out += [F.pstr(sn), i32(si), F.pstr(tn)]
    out.append(F.kn5_bytes(F.Kn5(b'', {}, [], m.root)))        # acrhd writes head + nodes; the head is ours
    return b''.join(out) + m.trailer


def car_models(car_dir, data_files=None):
    """The car's model files in LOD order, main first."""
    car_dir = Path(car_dir)
    lods = data_files.get('lods.ini') if data_files is not None else None
    if lods:
        text = lods.decode('latin-1') if isinstance(lods, bytes) else lods
        found = re.findall(r'(?ms)^\[LOD_(\d+)\].*?^FILE[ \t]*=[ \t]*([^;\r\n]+)', text)
        names = [n.strip() for _, n in sorted(found, key=lambda f: int(f[0]))]
        paths = [car_dir / n for n in names]
        assert paths and all(p.is_file() for p in paths), f'lods.ini names models missing from {car_dir}: {names}'
        return paths
    paths = [p for p in car_dir.glob('*.kn5') if p.name.lower() != 'collider.kn5' and 'driver' not in p.name.lower()]
    assert paths, f'no .kn5 models in {car_dir}'
    return sorted(paths, key=lambda p: (-p.stat().st_size, p.name))    # lower LODs are smaller files


# ------------------------------------------------------------------ materials

# template shaders in order of preference: the first two need nothing but a diffuse texture
SHADERS = ('ksPerPixelReflection', 'ksPerPixel', 'ksPerPixelMultiMap', 'ksPerPixelNM')
# surface values written over the template's wherever the template has the property
LOOK = {
    'carbon': dict(ksAmbient=0.4, ksDiffuse=0.4, ksSpecular=0.5, ksSpecularEXP=150, fresnelC=0.03, fresnelEXP=3.5,
                   fresnelMaxLevel=0.25, isAdditive=1),
    'black': dict(ksAmbient=0.35, ksDiffuse=0.3, ksSpecular=0.3, ksSpecularEXP=60, fresnelC=0.01, fresnelEXP=2,
                  fresnelMaxLevel=0.01, isAdditive=1),
}
RESET = dict(ksEmissive=0, ksAlphaRef=0, useDetail=0, damageZones=0, dirt=0)


def carbon_pixels(size=64):
    """A tileable 2x2 twill weave, two repeats across."""
    y, x = np.mgrid[0:size, 0:size]
    cell = size // 8
    tow = ((x // cell) + (y // cell)) % 4 < 2
    along = np.where(tow, x, y) % cell / cell
    v = 34 + 26 * np.sin(along * np.pi) + np.where(tow, 8, -4)
    return np.clip(np.dstack([v, v, v * 1.03]), 0, 255).astype('u1')


def dds_rgba8(rgb):
    """Uncompressed A8R8G8B8 DDS with a full mip chain, the layout Kunos uses for small tiling textures."""
    from PIL import Image
    im = Image.fromarray(np.asarray(rgb, 'u1'), 'RGB').convert('RGBA')
    w, h = im.size
    levels = []
    while True:
        levels.append(np.asarray(im, 'u1')[:, :, [2, 1, 0, 3]].tobytes())       # BGRA byte order
        if im.size == (1, 1):
            break
        im = im.resize((max(1, im.size[0] // 2), max(1, im.size[1] // 2)), Image.BOX)
    hdr = struct.pack('<4sIIIIIII44x', b'DDS ', 124, 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000, h, w, w * 4, 0, len(levels))
    hdr += struct.pack('<II4sIIIII', 32, 0x41, bytes(4), 32, 0x00ff0000, 0x0000ff00, 0x000000ff, 0xff000000)
    hdr += struct.pack('<IIIII', 0x8 | 0x1000 | 0x400000, 0, 0, 0, 0)
    assert len(hdr) == 128
    return hdr + b''.join(levels)


def texture_for(kind):
    pixels = carbon_pixels() if kind == 'carbon' else np.full((4, 4, 3), 20, 'u1')
    return Texture(1, f'aero_{kind}.dds', dds_rgba8(pixels))


def pick_template(m):
    """An opaque material to clone, by shader preference so it does not depend on any one car's names."""
    def rank(mat):
        props = {p.name: p.value for p in mat.props}
        dark = any(w in mat.name.lower() for w in ('carbon', 'plastic', 'black'))
        return SHADERS.index(mat.shader), props.get('nmObjectSpace', 0) != 0, not dark
    cands = [mat for mat in m.materials if mat.shader in SHADERS and mat.blend == 0 and not mat.alpha_tested
             and any(s[0] == 'txDiffuse' for s in mat.slots)]
    assert cands, f'no opaque material using one of {SHADERS} to base the aero material on'
    return min(cands, key=rank)


def ensure_material(m, kind, main=None):
    """Index of the AERO_<kind> material in m, appending it (and, in the main model, its texture) if missing.

    For a lower LOD pass the main model: LOD files embed no textures and redefine same-named materials
    differently, so the template always comes from the main one.
    """
    assert kind in LOOK, f"material must be one of {sorted(LOOK)}, not {kind!r}"
    name = f'AERO_{kind}'
    for i, mat in enumerate(m.materials):
        if mat.name == name:
            return i
    src = main or m
    tex = texture_for(kind)
    made = next((mat for mat in src.materials if mat.name == name), None)     # the main model already has it: copy as is
    if made is None:
        t = pick_template(src)
        values = RESET | LOOK[kind]
        made = Material(name, t.shader, 0, 0, t.depth,
                        [Prop(p.name, float(np.float32(values.get(p.name, p.value)))) for p in t.props],
                        [(sn, si, tex.name if sn == 'txDiffuse' else tn) for sn, si, tn in t.slots])
    if main is None and tex.name.lower() not in {t.name.lower() for t in m.textures}:
        m.textures.append(tex)
    m.materials.append(Material(name, made.shader, 0, 0, (made.depth or 0) if m.version > 4 else None,
                                [Prop(p.name, p.value, p.rest) for p in made.props], list(made.slots)))
    return len(m.materials) - 1


# ------------------------------------------------------------------ meshes

def tangents(pos, normal, uv, tri):
    """Per-vertex tangent (direction of increasing u), orthogonal to the normal."""
    p, t = pos.astype('f8'), uv.astype('f8')
    e1, e2 = p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]
    d1, d2 = t[tri[:, 1]] - t[tri[:, 0]], t[tri[:, 2]] - t[tri[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    face = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * np.sign(np.where(det == 0, 1, det))[:, None]
    tan = np.zeros_like(p)
    for c in range(3):
        np.add.at(tan, tri[:, c], face)
    n = normal.astype('f8')
    tan -= n * (tan * n).sum(1, keepdims=True)
    length = np.linalg.norm(tan, axis=1, keepdims=True)
    fallback = np.cross(n, [0, 1, 0]) + np.cross(n, [1, 0, 0]) * 1e-3          # any direction in the surface
    fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-12)
    return np.where(length > 1e-9, tan / np.maximum(length, 1e-12), fallback)


def mesh_node(name, verts, tri, material):
    n = F.Node(2, name, 1, flags=b'\x01\x01\x00', verts=verts, idx=tri.astype('<u2').ravel(), material=material,
               tail=bytes(12), renderable=1)                   # flags/tail as on the car's own opaque meshes
    lo, hi = verts['pos'].min(0), verts['pos'].max(0)
    n.center = ((lo + hi) / 2).astype('f4')
    n.radius = float(np.linalg.norm(verts['pos'] - n.center, axis=1).max())
    return n


def add_parts(m, meshes, material, limit=65535):
    """Hang the meshes under one identity node AERO_KIT at the root, replacing a kit that is already there."""
    assert 0 <= material < len(m.materials), f'material index {material} out of range'
    m.root.children = [c for c in m.root.children if c.name != GROUP]
    if not meshes:
        return None
    group = F.Node(1, GROUP, 1, matrix=np.eye(4, dtype='f4'))
    for pm in meshes:
        tri = np.asarray(pm.idx).reshape(-1, 3).astype(np.int64)
        v = np.zeros(len(pm.pos), F.VERT)
        v['pos'], v['nrm'], v['uv'] = pm.pos, pm.normal, pm.uv
        v['tan'] = tangents(v['pos'], v['nrm'], v['uv'], tri)
        if len(v) <= limit:
            group.children.append(mesh_node(pm.name, v, tri, material))
            continue
        # indices are 16 bit: cut the triangle list into runs that each touch few enough vertices
        part, start = 0, 0
        while start < len(tri):
            end = min(start + limit // 3, len(tri))
            used, local = np.unique(tri[start:end], return_inverse=True)
            group.children.append(mesh_node(f'{pm.name}_{part}', v[used], local.reshape(-1, 3), material))
            part, start = part + 1, end
    m.root.children.append(group)
    return group
