"""Fit a set of wheels to a car folder itself, as one more layer over the backup every tool shares (acrhd.layers)."""
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
from acaero import model as AM
from acrhd import formats as F
from acrhd import layers

from . import finish, mesh, wheels
from .finish import PREFIX

LAYER = 'wheels'
CORNERS = ('LF', 'RF', 'LR', 'RR')
TYRE = re.compile(r'tyre|tire', re.I)


# ------------------------------------------------------------------ reading the car

def _meshes(node, world=None, path=()):
    """Every mesh below a node, with its matrix to that node's own space."""
    for n, w, p in node.walk(np.eye(4) if world is None else world, path):
        if n.cls == 2:
            yield n, w, p


def _inside(node):
    """The meshes of a wheel node in the node's own space: the node's own matrix is left out."""
    return [(n, w, p) for c in node.children for n, w, p in _meshes(c)]


def kind_of(m, n):
    """'tyre', 'disc' or 'rim' for a mesh under a WHEEL_ node. Parent nodes do not count: a rim can hang under one
    named after the tyre."""
    mat = m.materials[n.material]
    if mat.shader == 'ksBrakeDisc' or 'disc' in n.name.lower():
        return 'disc'
    return 'tyre' if mat.shader == 'ksTyres' or any(TYRE.search(s) for s in (mat.name, n.name)) else 'rim'


def _profile(items, side):
    """Outline of some meshes about the axle: (height, distance) of their points, edge and face middles."""
    out = []
    for n, w in items:
        v = n.verts['pos'].astype('f8') @ w[:3, :3] + w[3, :3]
        t = v[n.idx.reshape(-1, 3)]
        q = np.vstack([v, t.mean(1), (t[:, 0] + t[:, 1]) / 2, (t[:, 1] + t[:, 2]) / 2, (t[:, 0] + t[:, 2]) / 2])
        out.append(np.c_[q[:, 0] * side, np.hypot(q[:, 1], q[:, 2])])
    return np.vstack(out) if out else np.zeros((0, 2))


def measure(m, axle, size=18):
    """The space an axle leaves a wheel of a size, over both its sides: a Fit without the bolt circle or the split-rim centre's face, and what it
    was read from."""
    nodes = {n.name: (n, w) for n, w, _ in m.root.walk() if n.cls == 1}
    rows = dict(rim=[], cal=[], disc=[], tyre=[])
    for side, s in (('L', 1), ('R', -1)):
        corner = side + axle
        wheel, ww = nodes[f'WHEEL_{corner}']
        for n, w, p in _inside(wheel):
            if not any('BLUR' in a.name for a in p):
                rows[kind_of(m, n)].append(_profile([(n, w)], s))
        for group, key in (('SUSP', 'cal'), ('DISC', 'disc')):
            if f'{group}_{corner}' in nodes:
                g, gw = nodes[f'{group}_{corner}']
                back = np.linalg.inv(ww)
                rows[key] += [_profile([(n, w @ back)], s) for n, w, _ in _meshes(g, gw @ np.linalg.inv(g.matrix.astype('f8')))]
    q = {k: np.vstack(v) for k, v in rows.items()}
    top = lambda a, r0, r1, d: float(a[(a[:, 1] >= r0) & (a[:, 1] < r1), 0].max(initial=d))
    rim, cal, disc = q['rim'], q['cal'], q['disc']
    hat = top(disc, .040, .080, 0.0)
    reach = wheels.flange(size) - (wheels.FLANGE_R - wheels.ROOM)       # past the spokes' ends, to where the barrel can be at its widest
    back = max(top(cal, .080, reach, 0.0), top(disc, .080, reach, 0.0)) + .004      # room for the wheel to flex and turn
    inner = float(rim[:, 0].min())
    within = cal[(cal[:, 0] > inner + .012) & (cal[:, 1] < wheels.flange(size))]        # the rest is beside the wheel, not in it
    clear = float(within[:, 1].max(initial=0)) + .003
    seen = dict(caliper=top(cal, .08, reach, 0.0), caliper_radius=clear - .003, hat=hat,
                bead=float(q['tyre'][:, 1].min()), rim_radius=float(rim[:, 1].max()))
    return wheels.Fit(float(rim[:, 0].max()), inner, back, hat + .0005, 0.0, size, clear), seen


def split_mesh_face(f, seen):
    """How far out the gold centre sits: as deep behind the lip as the caliper lets it, 19 mm of metal at least."""
    return max(f.back + .019, min(f.lip - .0245, f.back + .024))


# ------------------------------------------------------------------ writing the model

def _material(m, main, kind):
    """Index of a finish's material in m. Textures and the shader come from the car's main model: lower levels embed none."""
    name = PREFIX + kind
    for i, mat in enumerate(m.materials):
        if mat.name == name:
            return i
    t = AM.pick_template(main)
    values = finish.RESET | finish.FINISH[kind][2]
    tex = f'wheel_{kind}.dds'
    props = [AM.Prop(p.name, float(np.float32(values.get(p.name, p.value)))) for p in t.props]
    m.materials.append(AM.Material(name, t.shader, 0, 0, (t.depth or 0) if m.version > 4 else None, props,
                                   [(sn, si, tex if sn == 'txDiffuse' else tn) for sn, si, tn in t.slots]))
    if m is main:
        m.textures.append(finish.texture(kind))
    return len(m.materials) - 1


def _to_car(q, side):
    """Wheel frame to a wheel node's own space: outwards is +x on the left of the car and -x on the right."""
    return np.c_[q[:, 2], q[:, 1], -q[:, 0]] if side > 0 else np.c_[-q[:, 2], q[:, 1], q[:, 0]]


def _nodes(m, main, surfaces, side, tag):
    out = []
    for s in surfaces:
        v = np.zeros(len(s.pos), F.VERT)
        v['pos'], v['nrm'], v['uv'] = _to_car(s.pos, side), _to_car(s.normal, side), s.uv
        v['tan'] = AM.tangents(v['pos'], v['nrm'], v['uv'], s.tri)
        assert len(v) < 65536, f'{s.kind} has too many points for one mesh'
        out.append(AM.mesh_node(f'{PREFIX}{s.kind}_{tag}', v, s.tri, _material(m, main, s.kind)))
    return out


def _clear(m, node):
    """Take the car's own rim out from under a wheel node; its tyre and disc stay, and so do the rim's own nodes,
    which blurred_objects.ini switches by name. Returns how many meshes went."""
    gone = 0
    for c in list(node.children):
        if c.cls == 1:
            gone += _clear(m, c)
            if not c.children and not c.name.startswith(('RIM_LF', 'RIM_RF', 'RIM_LR', 'RIM_RR', 'RIM_BLUR')):
                node.children.remove(c)
        elif c.cls == 2 and kind_of(m, c) == 'rim':
            node.children.remove(c)
            gone += 1
    return gone


def tuck_tyre(m, node, bead, rim=wheels.FLANGE_R):
    """Bring a tyre drawn for a bigger wheel in to one whose edge is at rim: its sidewall grows inwards, its tread stays put."""
    if bead <= rim - .0010:
        return 0.0
    move, out = bead - (rim - .0017), bead + .052               # all of it at the bead, none from the shoulder on
    for n, w, p in _inside(node):
        if kind_of(m, n) != 'tyre':
            continue
        inv = np.linalg.inv(w)
        v = n.verts['pos'].astype('f8') @ w[:3, :3] + w[3, :3]
        r = np.hypot(v[:, 1], v[:, 2])
        f = np.clip((out - r) / (out - bead), 0, 1)
        k = (r - move * f ** 1.5) / r
        v[:, 1:] *= k[:, None]
        n.verts['pos'] = v @ inv[:3, :3] + inv[3, :3]
        lo, hi = n.verts['pos'].min(0), n.verts['pos'].max(0)
        n.center = ((lo + hi) / 2).astype('f4')
        n.radius = float(np.linalg.norm(n.verts['pos'] - n.center, axis=1).max())
    return move


def _tyre_outline(items):
    """Smallest distance from the axle a tyre's triangles reach, corners cut by coarse ones included."""
    return float(_profile(items, 1)[:, 1].min())


def round_tyre(m, node, main, other, rim=wheels.FLANGE_R):
    """Some lower levels of detail have a tyre of so few triangles that it cuts straight across an open rim. Such a
    tyre gets the main model's shape. True if it was changed."""
    own = [(n, w) for n, w, p in _inside(node) if kind_of(m, n) == 'tyre']
    good = [(n, w) for n, w, p in _inside(other) if kind_of(main, n) == 'tyre']
    if len(own) != 1 or len(good) != 1 or _tyre_outline(own) > rim - .0165:
        return False
    (n, w), (g, gw) = own[0], good[0]
    to = gw @ np.linalg.inv(w)
    v = g.verts.copy()
    v['pos'] = v['pos'].astype('f8') @ to[:3, :3] + to[3, :3]
    for k in ('nrm', 'tan'):
        d = v[k].astype('f8') @ to[:3, :3]
        v[k] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    new = AM.mesh_node(n.name, v, g.idx.reshape(-1, 3), n.material)
    n.verts, n.idx, n.center, n.radius = new.verts, new.idx, new.center, new.radius
    return True


# ------------------------------------------------------------------ the blurred disc shown at speed

def blur_texture(parts, radius, size=512):
    """The turning centre, seen from outside and smeared round: colour and how much of it is metal."""
    from .preview import Studio, surface_items
    st = Studio((size * 2, size * 2))
    items = [(p, n, uv, t, nm, d, dict(ksAmbient=.42, ksDiffuse=.0), 0, 0) for p, n, uv, t, nm, d, *_ in surface_items({'c': parts})]
    far, fov = 6.0, 2 * np.degrees(np.arctan(radius / 6.0))
    flat = np.asarray(st.shoot(items, (far, 0, 1e-4), (0, 0, 0), fov=fov, clear=(1, 0, 1)), 'f4')
    back = (flat[..., 0] > 200) & (flat[..., 1] < 40) & (flat[..., 2] > 200)
    c = size - .5
    a = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    r = (np.arange(size) + .5) / size * size
    i, j = (np.clip(np.round(c + s * r[:, None] * f(a)), 0, 2 * size - 1).astype(int) for s, f in ((-1, np.sin), (1, np.cos)))
    metal = ~back[i, j]
    share = metal.mean(1)
    colour = (flat[i, j] * metal[..., None]).sum(1) / np.maximum(metal.sum(1), 1)[:, None]
    good = metal.sum(1) > 20
    colour = np.stack([np.interp(r, r[good], colour[good, k]) for k in range(3)], 1)
    y, x = np.mgrid[0:size, 0:size]
    at = np.hypot(x - size / 2 + .5, y - size / 2 + .5) * 2
    rgb = np.stack([np.interp(at, r, colour[:, k]) for k in range(3)], -1)
    alpha = np.interp(at, r, np.convolve(np.pad(share, 4, 'edge'), np.ones(9) / 9, 'valid')) ** .8
    return rgb.clip(0, 255).astype('u1'), (alpha * 255).clip(0, 255).astype('u1')


def _blur_material(m, main, tex):
    """The car's own blurred-rim material with our picture on it."""
    name = PREFIX + 'blur'
    for i, mat in enumerate(m.materials):
        if mat.name == name:
            return i
    src = next(mat for mat in main.materials if mat.blend == 1 and 'blur' in mat.name.lower())
    values = dict(ksAmbient=.34, ksDiffuse=.36, fresnelC=.05, fresnelMaxLevel=.25)
    have = {t.name for t in main.textures}
    swap = {'txDiffuse': tex.name, 'txNormal': 'flat_nm.dds' if 'flat_nm.dds' in have else None}
    mat = AM.Material(name, src.shader, 1, src.alpha_tested, src.depth, [AM.Prop(p.name, values.get(p.name, p.value), p.rest) for p in src.props],
                      [(sn, si, swap.get(sn) or tn) for sn, si, tn in src.slots])
    m.materials.append(mat)
    if m is main:
        m.textures.append(tex)
    return len(m.materials) - 1


def _blur_node(m, main, tex, profile, radius, side, tag, turn):
    rows = [(h + .001, r) for h, r in profile]
    p, t = mesh.revolve([(rows[0][0], .0365)] + rows, turn)
    p, n, t = mesh.shade(p, t, 60)
    v = np.zeros(len(p), F.VERT)
    v['pos'], v['nrm'] = _to_car(p, side), _to_car(n, side)
    v['uv'] = np.c_[.5 + p[:, 0] / radius / 2, .5 - p[:, 1] / radius / 2]
    v['tan'] = AM.tangents(v['pos'], v['nrm'], v['uv'], t)
    node = AM.mesh_node(f'{PREFIX}blur_{tag}', v, t, _blur_material(m, main, tex))
    node.flags = b'\x01\x01\x01'                                # drawn with the see-through things
    return node


# ------------------------------------------------------------------ the layer

def fits(clear, size):
    """Whether the barrel of a rim this size can be opened out far enough."""
    return clear - wheels.flange(size) <= wheels.ROOM - wheels.FLANGE_R


class Set:
    """A set of wheels for one car: the space its main model leaves them, and the wheels made to fill it.

    cache keeps measurements and finished wheels between sets for the same car, for the window.
    """

    def __init__(self, main, settings, cache=None):
        name, size = settings['wheel'], settings.get('size', 18)
        assert name in wheels.WHEELS, f'unknown wheel {name!r}: there are {sorted(wheels.WHEELS)}'
        assert size in wheels.SIZES, f'no {size} inch wheels: there are {wheels.SIZES}'
        self.name, self.size, self.finish = name, size, settings.get('finish') or wheels.FINISHES[name][0]
        self.cache, self.blur, self.sets = {} if cache is None else cache, None, {}
        self.report = dict(wheel=name, size=size, finish=self.finish, axles={}, models={})
        for axle in ('F', 'R'):
            f, seen = self._once(('space', axle, size), lambda: measure(main, axle, size))
            f = replace(f, pcd=settings['pcd'])
            if name == 'split_mesh':
                f = replace(f, face=split_mesh_face(f, seen))
            other = [s for s in wheels.SIZES if fits(f.clear, s)]
            assert size in other, (f'the {"front" if axle == "F" else "rear"} caliper reaches {1000 * seen["caliper_radius"]:.1f} mm from the axle, too far '
                                   f'for {size} inch rims' + (f': use --size {other[0]}' if other else ''))
            self.sets[axle] = f
            self.report['axles'][axle] = dict(f.__dict__, **seen)

    def _once(self, key, make):
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    def describe(self, axle):
        f, seen = self.sets[axle], self.report['axles'][axle]
        return (f'{"front" if axle == "F" else "rear"}: {self.size} x {(f.lip - f.inner) / .0254 - .5:.1f}, ' + (f'lip {1000 * (f.lip - f.face):.0f} mm, ' if f.face else '') +
                f'{1000 * (f.back - seen["caliper"]):.0f} mm behind the spokes to the caliper')

    def parts(self, axle, detail):
        """(surfaces, profile of the blurred disc) of one axle's wheel."""
        def make():
            for other in wheels.FINISHES[self.name]:            # the same wheel in another colour needs no making again
                if made := self.cache.get((self.name, other, self.sets[axle], detail.name)):
                    swap = {other: self.finish, wheels.LETTERS[other]: wheels.LETTERS[self.finish]}
                    return {part: [replace(s, kind=swap.get(s.kind, s.kind)) for s in ss] for part, ss in made[0].items()}, made[1]
            w = wheels.make(self.name, self.sets[axle], detail, self.finish)
            return finish.surfaces(w), w.blur
        return self._once((self.name, self.finish, self.sets[axle], detail.name), make)

    def put_on(self, m, main, level, first, blur=True):
        """Swap the wheels of one model of the car. first: the main model's nodes by name. Returns the triangles in all
        four, or None for a model without wheels of its own: the far-away one has them baked into the body."""
        nodes = {n.name: n for n, _, _ in m.root.walk() if n.cls == 1}
        if not all(f'WHEEL_{c}' in nodes and any(kind_of(m, n) == 'rim' for n, _, p in _inside(nodes[f'WHEEL_{c}'])) for c in CORNERS):
            return None
        detail, count = (wheels.NEAR, wheels.MID, wheels.FAR)[min(level, 2)], 0
        for c in CORNERS:
            node, axle, side = nodes[f'WHEEL_{c}'], c[1], 1 if c[0] == 'L' else -1
            seen = self.report['axles'][axle]
            moving = nodes.get(f'RIM_BLUR_{c}')
            swaps = blur and moving is not None and any(_meshes(moving))        # some cars have the node, empty, and never show it
            _clear(m, node)
            if not (level and round_tyre(m, node, main, first[f'WHEEL_{c}'], wheels.flange(self.size))):     # the main model's is tucked in already
                seen['tyre_in'] = tuck_tyre(m, node, seen['bead'], wheels.flange(self.size))
            s, profile = self.parts(axle, detail)
            centre, rim = _nodes(m, main, s['centre'], side, c), _nodes(m, main, s['rim'], side, c)
            count += sum(len(n.idx) // 3 for n in centre + rim)
            (nodes.get(f'RIM_{c}') or node).children += centre
            node.children += rim
            if swaps and profile:
                radius = profile[-1][1] + .002
                if self.blur is None:
                    rgb, alpha = blur_texture(self.parts(axle, wheels.NEAR)[0]['centre'], radius)
                    self.blur = AM.Texture(1, 'wheel_blur.dds', finish.dds(rgb, alpha))
                moving.children.append(_blur_node(m, main, self.blur, profile, radius, side, c, 60 if level == 0 else 24))
        return count


def fit(car_dir, files, read, settings, say=print):
    """Every model of the car that has wheels, with the new ones on: ({file name: bytes}, report)."""
    paths = [p.name for p in AM.car_models(car_dir, files)]
    main = _load(read(paths[0]), paths[0])
    first = {n.name: n for n, _, _ in main.root.walk() if n.cls == 1}
    new, out = Set(main, settings), {}
    for axle in ('F', 'R'):
        say('  ' + new.describe(axle))
    for i, file in enumerate(paths):
        m = main if i == 0 else _load(read(file), file)
        count = new.put_on(m, main, i, first)
        if count is None:
            continue
        out[file] = AM.model_bytes(m)
        new.report['models'][file] = count
        say(f'  {file}: {count // 4} triangles a wheel')
    assert out, 'none of the car\'s models has wheels this tool can find'
    return out, new.report


def _load(data, name):
    try:
        return AM._read(F.Reader(data))
    except (AssertionError, ValueError) as e:
        raise AssertionError(f'{name} cannot be read: it is protected, damaged or not a kn5 ({e})') from e


def replay(state, settings, say):
    """This tool's layer (acrhd.layers). It goes on last, over the model as an aero kit leaves it."""
    models, report = fit(state.car, state.files, state.read, settings, say)
    state.extra.update(models)
    return report


def apply(car_dir, wheel, pcd, size=18, finish=None, say=print):
    return layers.apply(Path(car_dir), LAYER, dict(wheel=wheel, pcd=pcd, size=size, finish=finish or wheels.FINISHES[wheel][0]), say)[LAYER]


def revert(car_dir):
    return layers.remove(car_dir, LAYER)
