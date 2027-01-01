"""Work out a car's settings file from the car itself: `python -m acrhd derive <car>`.

Everything is measured on the most detailed model with the driver on +X (a right-hand-drive source is
looked at through a mirror and the numbers turned back at the end). What is found:

  cabin        the COCKPIT_HR / COCKPIT_LR nodes, plus lopsided meshes at the driver's place outside them;
               from a mesh that spans the car, only the pieces at the driver's place, or the whole cabin
               where a distant model has it baked in
  lettering    textures that are only ever used one way round, on flat pieces, and show small sharp shapes
  wheel        the STEER_HR / STEER_LR nodes, and loose pieces on the column behind the rim (stalks),
               which follow the cowl where that is not centred on the wheel
  instruments  needles and digital displays named in the car's data, with the faces they sit on
  pedals       small pieces in the driver's footwell that the passenger's lacks, and what they hang from; a
               plate out by the door is a footrest. With a clutch it is removed, because its place beside
               the tunnel is where the clutch ends up; without one it stays
  labels       lettered pieces that mirror each other about a line of their own (a heater panel, a row of
               radio buttons) cross as one unit, so they keep their order; so does a word in several pieces
  wipers       the nodes the wiper animation moves at the front of the car
  door cards   animated mirror-image nodes inside the cabin

These are rules of thumb, tuned on the cars in cars/. The file they produce is meant to be read, checked
against the preview pictures, and edited where a car does not fit them.
"""
import copy
import functools
import glob
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import acd
from . import formats as F
from .build import model_files, model_key
from .cockpit import components, islands, world_pos
from .driver import LEG, pose
from .paths import ac_root

ROOTS = ('COCKPIT_HR', 'COCKPIT_LR')
WHEEL = ('STEER_HR', 'STEER_LR')
ASYM = 0.02             # a mirrored vertex this far from the nearest real one is not a mirror image
LABEL = 0.06            # lettered pieces up to this size are labels, which can pair up
PANEL = 0.30            # labels further apart than this are not on one panel
WORD = 2.5              # pieces that touch are a word when they run this many times as long as they are tall
ROW = 0.003             # labels in one row agree this well in height and depth
PLANE = 0.0025          # pairs agreeing this well on their centre line share it
DEDICATED = 0.15        # a texture that is nothing but lettering covers no more of the cabin than this, in square metres
SHEET = 0.30            # a shared sheet holds lettering when this share of its pieces are lettered, or some clearly are
GRAIN = 400, 0.75, 0.30 # a texture with more sharp shapes than this, over this much of it, is grain and not lettering;
                        # the last is for one that repeats across its pieces, as a material does
CLUSTER = 0.25          # instruments this close to the column's line, sideways, are the cluster behind the wheel
EVEN = 0.82             # a cluster's dials are laid out the same left to right when this much of their ground matches
ALONE = 0.10            # two labels with no others in their row are a unit only this close together
REACH = 0.19            # pedals lie this close to the column's line; unmatched pieces further out may be a footrest
STAND = 0.05, 0.12      # a footrest is at least this wide and this tall; a lever or a switch by the door is not
SPARE = 0.10            # with this much room between brake and footrest there is no clutch
CLEAR = 0.02            # a footrest that is kept ends up this far from the brake
BAKED = 10              # a distant mesh with this many lopsided pieces at the driver's place has the whole cabin in it
SCREEN = 0.50           # the widest a lettered face may be to count as the screen its needles or bars sit on
OFF_CENTRE = 0.02       # a part an animation turns has its frame reflected when its pivot is this far from the car's middle
COWL = 0.0025           # stalks follow the column's cowl when it is centred this far or more from the wheel


@dataclass(eq=False)
class Piece:
    """One connected piece of a cabin mesh, in the driver-on-+X frame."""
    node: object
    path: tuple
    tex: str
    p: np.ndarray
    normal: np.ndarray
    area: float
    flatness: float         # 1 for a piece that lies in one plane, less the more it curves
    upos: float             # area whose UVs run one way round
    uneg: float             # ... and the other
    cutout: bool
    uv: np.ndarray = None   # its triangles in the texture (m, 3, 2), their areas on the car (m,), and
    ta: np.ndarray = None   # their corners there (m, 3, 3)
    tri: np.ndarray = None
    isl: np.ndarray = None  # the island each triangle belongs to (m,): see cockpit.islands
    text: bool = False      # carries lettering: see lettering()
    ink: float = 0.0        # share of its surface that shows small sharp shapes
    deep: float = 0.0       # how far down the steering column it reaches: see column_unit()
    unit: object = None
    lo: np.ndarray = field(init=False)
    hi: np.ndarray = field(init=False)

    def __post_init__(self):
        self.lo, self.hi = self.p.min(0), self.p.max(0)

    @property
    def mid(self):
        return (self.lo + self.hi) / 2

    @property
    def size(self):
        return float((self.hi - self.lo).max())

    @property
    def flat(self):
        return self.flatness > 0.97


def scan(kn5, roots, extra, side):
    """Every connected piece of the cabin's meshes."""
    out = []
    for n, w, path in kn5.root.walk():
        if n.cls != 2 or not len(n.idx) or not (any(a.name in roots for a in path) or n.name in extra):
            continue
        _, shader, slots, blend = kn5.materials[n.material]
        cut = bool(blend) or bool(n.flags[2]) or 'AT' in shader
        p, comp, isl = world_pos(n, w) * [side, 1, 1], components(n), islands(n)
        t = n.idx.reshape(-1, 3).astype(int)
        cr = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]) * side      # keeps facing outwards
        u = n.verts['uv'][t].astype('f8')
        e, f = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]
        d = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        a, tc = np.linalg.norm(cr, axis=1) / 2, comp[t[:, 0]]
        for c in range(comp.max() + 1):
            m = tc == c
            area = float(a[m].sum())
            total = cr[m].sum(0)
            out.append(Piece(n, path, slots.get('txDiffuse', ''), p[comp == c], total / max(np.linalg.norm(total), 1e-12),
                             area, float(np.linalg.norm(total) / 2 / area) if area > 0 else 0.0,
                             float(a[m][d[m] > 1e-12].sum()), float(a[m][d[m] < -1e-12].sum()), cut, u[m], a[m], p[t[m]], isl[t[m][:, 0]]))
    return out


# ---------------------------------------------------------------- lettering

def glyph_mask(data, alpha):
    """(count, mask) of the sharp shapes in a texture: letters and icons, fine and bold, not shading. The
    mask takes them from every channel (a sheet may print its dials in colour and cut its labels out of
    the alpha); the count is of the fine ones in the channel with most. The alpha channel only counts
    where it is seen, on a cut-out material; elsewhere it holds the gloss, and grain there is not lettering."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data)).convert('RGBA')
    except Exception:
        return 0, None
    if max(im.size) > 1024:
        k = 1024 / max(im.size)
        im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.BILINEAR)
    a = np.asarray(im).astype('f4') / 255
    fine = max(1, round(min(a.shape[:2]) / 170))        # a fine stroke is up to about a hundredth of the picture wide
    most, every = 0, None
    for ch in (a[..., 0], a[..., 1], a[..., 2], a[..., :3].mean(2), *([a[..., 3]] if alpha else [])):
        if np.percentile(ch, 99.5) - np.percentile(ch, 0.5) < 0.15:
            continue
        count, mask = 0, np.zeros(ch.shape, bool)
        for r in (fine, 3 * fine):
            k = 2 * r + 1
            shapes = 0                                  # light ones and dark ones apart, or the gaps between
            for thin in (ch - ndimage.grey_opening(ch, size=(k, k)) > 0.3,      # letters would join them up
                         ndimage.grey_closing(ch, size=(k, k)) - ch > 0.3):
                found = ndimage.label(thin)[0]
                sizes = np.bincount(found.ravel())
                keep = (sizes >= 3) & (sizes <= 600 * max(1, r / 3) ** 2)
                keep[0] = False
                shapes += int(keep.sum())
                mask |= keep[found]
            count = count or shapes
        most, every = max(most, count), mask if every is None else every | mask
    return most, None if every is None else ndimage.binary_dilation(every, iterations=max(1, fine // 3))


def _coverage(pieces, mask):
    """Per piece, the share of its surface that shows the mask's shapes: sampled inside every triangle, more
    densely the more of the texture the triangle covers."""
    h, w = mask.shape
    uv = np.concatenate([q.uv for q in pieces])
    own = np.concatenate([np.full(len(q.uv), i) for i, q in enumerate(pieces)])
    e, f = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    px = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) / 2 * h * w
    level = np.clip(np.ceil(np.sqrt(px) / 2), 1, 12).astype(int)
    hit = np.zeros(len(uv))
    for n in np.unique(level):
        m = level == n
        g = np.array([(i, j, 3 * n - i - j) for i in range(1, 3 * n) for j in range(1, 3 * n - i)]) / (3 * n) \
            if n > 1 else np.array([[1, 1, 1]]) / 3
        s = np.einsum('gk,tkc->tgc', g, uv[m])
        x = np.floor(s[..., 0] % 1 * w).astype(int) % w
        y = np.floor(s[..., 1] % 1 * h).astype(int) % h
        hit[m] = mask[y, x].mean(1)
    area = np.concatenate([q.ta for q in pieces])
    return np.bincount(own, hit * area, len(pieces)) / np.maximum(np.bincount(own, area, len(pieces)), 1e-12)


def _islands(q):
    """A piece's islands as pieces of their own, when it has more than one."""
    if q.isl is None or len(np.unique(q.isl)) < 2:
        return []
    e, f = q.uv[:, 1] - q.uv[:, 0], q.uv[:, 2] - q.uv[:, 0]
    d = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    cr = np.cross(q.tri[:, 1] - q.tri[:, 0], q.tri[:, 2] - q.tri[:, 0])
    out = []
    for i in np.unique(q.isl):
        m = q.isl == i
        area, total = float(q.ta[m].sum()), cr[m].sum(0)
        if area > 0:
            out.append(Piece(q.node, q.path, q.tex, q.tri[m].reshape(-1, 3), total / max(np.linalg.norm(total), 1e-12), area,
                             float(np.linalg.norm(total) / 2 / area), float(q.ta[m][d[m] > 1e-12].sum()),
                             float(q.ta[m][d[m] < -1e-12].sum()), q.cutout, q.uv[m], q.ta[m]))
    return out


def _clear_ink(q, mask):
    """The share of a piece's patch of its texture taken by sharp shapes that lie wholly inside the patch,
    clear of its edge: a letter or a symbol. The creases of a shading map run along a patch's edges or
    across it from side to side."""
    from PIL import Image, ImageDraw
    h, w = mask.shape
    p = q.uv.reshape(-1, 2) * [w, h]
    lo, hi = np.floor(p.min(0)).astype(int) - 3, np.ceil(p.max(0)).astype(int) + 3
    if np.any(hi - lo > 2 * max(w, h)):
        return 0.0
    im = Image.new('1', (int(hi[0] - lo[0]), int(hi[1] - lo[1])))
    draw = ImageDraw.Draw(im)
    for tri in q.uv * [w, h] - lo:
        draw.polygon([tuple(x) for x in tri.tolist()], fill=1, outline=1)
    patch = np.asarray(im, bool)
    shapes, n = ndimage.label(mask[np.ix_(np.arange(lo[1], hi[1]) % h, np.arange(lo[0], hi[0]) % w)])
    if not n:
        return 0.0
    cut = np.bincount(shapes[~ndimage.binary_erosion(patch)], minlength=n + 1)
    sizes = np.bincount(shapes.ravel(), minlength=n + 1)
    sizes[0] = 0
    return float(sizes[cut == 0].sum() / max(patch.sum(), 1))


def _reversible(q):
    """Whether a piece's patch of its texture is the same shape left to right. Only then can the picture be
    turned back within the patch once the piece is mirrored; a lopsided patch would pick up its neighbours."""
    p = q.uv.reshape(-1, 2)
    lo, span = p.min(0), np.ptp(p, 0)
    if span.min() < 1e-9:
        return False
    g = (np.arange(24) + 0.5) / 24
    pts = lo + np.stack(np.meshgrid(g, g), -1).reshape(-1, 1, 2) * span
    a, e, f = q.uv[:, 0], q.uv[:, 1] - q.uv[:, 0], q.uv[:, 2] - q.uv[:, 0]
    d = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    ok = np.abs(d) > 1e-15
    d = np.where(ok, d, 1)
    r = pts - a
    s, u = (r[..., 0] * f[:, 1] - r[..., 1] * f[:, 0]) / d, (e[:, 0] * r[..., 1] - e[:, 1] * r[..., 0]) / d
    grid = (ok & (s >= -0.02) & (u >= -0.02) & (s + u <= 1.02)).any(1).reshape(24, 24)
    return (grid & grid[:, ::-1]).sum() >= 0.8 * (grid | grid[:, ::-1]).sum()


def lettering(kn5, pieces):
    """Mark the pieces that would read backwards if mirrored (q.text), and say how a settings file names
    them: (whole textures, {texture: (way, pieces)} for textures that also hold other things).

    A texture that is nothing but lettering (a set of dial faces, a display) is small on the car, used one
    way round, and sits on flat pieces or is cut out of a see-through one; its picture shows small sharp
    shapes somewhere. It counts whole.

    More often the lettering shares a sheet with trim and patterns, and is settled piece by piece. A
    lettered piece is a label or a dial face: flat, cut from one part of the sheet, drawn one way round,
    showing small sharp shapes over its own patch. A label is small; anything larger must have a patch
    that is the same shape left to right. Where a solid piece carries its lettering itself (a button with
    its symbol on its face), the same goes for each island of it: the face is lettered, the piece is not.
    A sheet's lettering all runs the same way round, so a piece that uses it the other way was mirrored
    by whoever built the car (the passenger's door switch) and comes right by being mirrored again.
    Two that show one patch both ways round side by side are a pair of arrows, and neither is lettering.

    A shading map shows sharp shapes too, where it is creased. So a sheet only counts when some of its
    pieces show a shape that lies clear inside their patch, as a letter does and a crease does not, or
    when a good third of its pieces are lettered. And a texture that repeats across its pieces is a
    material (leather, with its grain), not a sheet.

    Returns (whole textures, {texture: (way, lettered pieces, lettered islands, everything else)}).
    The mirror's texture counts whole, because the game draws the view behind into it."""
    by_tex = {}
    for q in pieces:
        by_tex.setdefault(q.tex, []).append(q)
    whole, shared = [], {}
    for tex, qs in by_tex.items():
        if tex.lower().startswith('mirror'):
            whole.append(tex)
            continue
        qs = [q for q in qs if q.area > 0]
        area, ways = sum(q.area for q in qs), sum(q.upos + q.uneg for q in qs)
        if tex not in kn5.textures or area < 5e-5 or not ways:
            continue
        repeats = sum(q.area for q in qs if np.ptp(q.uv.reshape(-1, 2), 0).max() > 1) > 0.2 * area
        count, mask = glyph_mask(kn5.textures[tex], any(q.cutout for q in qs))
        if count < (5 if area > 2e-4 else 10) or (count > GRAIN[0] and mask.mean() > GRAIN[2 if repeats else 1]):    # nothing sharp, or grain all over
            continue
        one_way = max(sum(q.upos for q in qs), sum(q.uneg for q in qs)) / ways
        printed = one_way >= 0.8 and sum(q.area for q in qs if q.flat) >= 0.6 * area
        seam = sum(q.area for q in qs if np.ptp(q.uv.reshape(-1, 2), 0).max() > 3) > 0.5 * area     # stitches, over and over
        cut_out = one_way >= 0.999 and any(q.cutout for q in qs) and not seam
        if area <= DEDICATED and (printed or cut_out):
            whole.append(tex)
            continue
        if repeats:
            continue

        def reads(some):
            out = []
            for q, c in zip(some, _coverage(some, mask) if some else ()):
                q.ink = float(c)
                if c >= 0.04 and q.flatness > 0.85 and max(q.upos, q.uneg) >= 0.99 * (q.upos + q.uneg) \
                        and np.ptp(q.uv.reshape(-1, 2), 0).max() <= 1 and (q.size <= LABEL or (q.size <= 0.35 and _reversible(q))):
                    out.append(q)
            return out
        found = reads(qs)
        rest = [q for q in qs if not any(q is x for x in found)]
        islands = [i for q in rest for i in _islands(q)]
        faces = reads(islands)
        rest += [i for i in islands if not any(i is x for x in faces)]
        if sum(_clear_ink(q, mask) >= 0.02 for q in found + faces) < 3 and len(found) < max(3, SHEET * len(qs)):
            continue
        way = 1 if sum(q.area for q in found + faces if q.upos > q.uneg) >= sum(q.area for q in found + faces) / 2 else -1
        back = [q for q in found + faces if (q.upos > q.uneg) != (way > 0)]

        def paired(q):
            """One of two pieces that show the same patch either way round, side by side: a pair of
            arrows. Those are meant as mirror images. (Across the car's middle it is a door label on a
            door that was copied from the other side, and the label wants putting right.)"""
            lo, hi = q.uv.reshape(-1, 2).min(0), q.uv.reshape(-1, 2).max(0)
            return any(abs(q.mid[0] + b.mid[0]) > 0.10 and np.abs(b.uv.reshape(-1, 2).min(0) - lo).max() < 0.004
                       and np.abs(b.uv.reshape(-1, 2).max(0) - hi).max() < 0.004 for b in back)
        keep = [q for q in found + faces if (q.upos > q.uneg) == (way > 0) and not paired(q)]
        rest += [q for q in found + faces if (q.upos > q.uneg) == (way > 0) and paired(q)]
        found, faces = ([q for q in some if any(q is x for x in keep)] for some in (found, faces))
        if found or faces:
            shared[tex] = way, found, faces, rest
    for q in pieces:
        q.text = q.tex in whole or any(q is x for _, found, _, _ in shared.values() for x in found)
    return sorted(whole, key=str.lower), shared


def uv_boxes(found, others):
    """The parts of a texture that lettered pieces are cut from, as boxes [[u, v], [u, v]] that hold each of
    them whole and none of the texture's other pieces."""
    def box(q):
        p = q.uv.reshape(-1, 2)
        return Box(np.c_[p, np.zeros(len(p))])
    return [[b[0][:2], b[1][:2]] for b in cover([box(q) for q in found], [box(q) for q in others])]


# ---------------------------------------------------------------- helpers

def offset(p, among=None):
    """How far the mirror image of these points lies from the points that are there."""
    return float(np.percentile(cKDTree(p if among is None else among).query(p * [-1, 1, 1])[0], 95))


def lopsided(p, among=None):
    return offset(p, among) > ASYM


class Box:
    """Just the extent of some points, for cover()."""

    def __init__(self, p):
        self.lo, self.hi = p.min(0), p.max(0)


def gap(a_lo, a_hi, b_lo, b_hi):
    """Distance between two boxes (0 when they touch or overlap)."""
    return float(np.linalg.norm(np.maximum(0, np.maximum(a_lo - b_hi, b_lo - a_hi))))


def bounds(pieces, points=()):
    pts = [q.lo for q in pieces] + [q.hi for q in pieces] + [np.asarray(x) for x in points]
    return np.min(pts, 0), np.max(pts, 0)


def panel_yaw(normal):
    """The angle, seen from above, of the face a normal belongs to (0 for a face square to the car)."""
    if np.hypot(normal[0], normal[2]) < 0.3:
        return 0.0
    a = (np.degrees(np.arctan2(normal[0], -normal[2])) + 90) % 180 - 90
    return float(a) if 1 <= abs(a) <= 45 else 0.0


def moving(anim):
    """Names of the tracks that actually change (the older files list every node of the car)."""
    return {n for n, fr in anim.tracks if len(fr) > 1 and np.abs(F.track_mats(anim, fr) - F.track_mats(anim, fr[:1])).max() > 1e-5}


def ini_values(files, name, key):
    return re.findall(rf'(?im)^{key}[ \t]*=[ \t]*([^\s;]+)', files.get(name, b'').decode('latin-1'))


def cover(mine, others, pad=0.0015):
    """Boxes that hold every piece of `mine` whole and no piece of `others`: one per piece, merged while
    the merged box still holds nothing else."""
    boxes = [(np.floor((q.lo - pad) * 1000) / 1000, np.ceil((q.hi + pad) * 1000) / 1000) for q in mine]
    boxes = sorted({(tuple(a), tuple(b)) for a, b in boxes})
    boxes = [(np.array(a), np.array(b)) for a, b in boxes]
    olo, ohi = (np.array([q.lo for q in others]), np.array([q.hi for q in others])) if others else (np.zeros((0, 3)),) * 2

    def clean(lo, hi):
        return not np.any(np.all(olo >= lo, 1) & np.all(ohi <= hi, 1))
    again = True
    while again:
        again = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                lo, hi = np.minimum(boxes[i][0], boxes[j][0]), np.maximum(boxes[i][1], boxes[j][1])
                if clean(lo, hi):
                    boxes[i] = (lo, hi)
                    del boxes[j]
                    again = True
                    break
            if again:
                break
    return [[[round(float(x), 3) for x in lo], [round(float(x), 3) for x in hi]] for lo, hi in boxes]


# ---------------------------------------------------------------- the driver's place

class Station:
    """Where the driver sits: steering hub and column, feet, hips."""

    def __init__(self, kn5, car, side):
        flip = np.array([side, 1, 1])
        nodes = {n.name: w for n, w, _ in kn5.root.walk() if n.cls == 1}
        name = next((x for x in WHEEL if x in nodes), None)
        assert name, 'no STEER_HR or STEER_LR node: cannot tell where the driver sits'
        w = nodes[name]
        self.hub = w[3, :3] * flip
        axis = w[2, :3] * flip
        axis /= np.linalg.norm(axis)
        self.axis = axis if axis[2] > 0 else -axis          # pointing at the front of the car
        rim = np.concatenate([world_pos(n, nw) * flip for n, nw, p in kn5.root.walk()
                              if n.cls == 2 and any(a.name == name for a in p)] or [self.hub[None]])
        self.rim = float(np.percentile(self.radial(rim)[1], 99))
        base = F.read_knh(car / 'driver_base_pos.knh')
        steer = car / 'animations' / 'steer.ksanim'
        anim = F.read_ksanim(steer) if steer.is_file() else None
        bones = pose(base, anim, len(anim.tracks[0][1]) // 2 if anim else 0)
        parent = {n.name: p for n, _, p in F.knh_walk(base)}
        at = {b: m[3, :3] * flip for b, m in bones.items()}
        self.feet = np.array([v for b, v in at.items() if re.search(r'RIG_(Hill|Foot)_', b)])
        hips = [v for b, v in at.items() if LEG.search(b) and not LEG.search(parent[b] or '')]
        self.hips = float(np.mean([v[0] for v in hips])) if hips else float(self.hub[0])

    def radial(self, p):
        """Distance along the column from the hub (towards the dash), and out from the column's line."""
        rel = p - self.hub
        along = rel @ self.axis
        return along, np.linalg.norm(rel - np.outer(along, self.axis), axis=1)


# ---------------------------------------------------------------- units

def _sweeps(q, at):
    """Whether a piece is the face a needle pivoted at `at` sweeps: flat, and just behind the pivot. A dial's
    face is small; a screen with its picture on it may be wider (a display across the middle of the dash)."""
    return q.flatness > 0.85 and q.size <= (SCREEN if q.text else 0.35) and abs((at - q.mid) @ q.normal) < 0.03 \
        and bool(np.all(at >= q.lo - 0.01) and np.all(at <= q.hi + 0.01))


def _line(pieces, lo, hi, about, reach=0.015):
    """Where the surround of a box is the same left to right: the sideways position, near `about`, that its
    pieces mirror onto themselves across."""
    pad = np.array([0.03, 0.03, 0.05])
    near = [q.p for q in pieces if q.unit is None and np.all(q.hi >= lo - pad) and np.all(q.lo <= hi + pad)]
    pts = np.concatenate(near) if near else np.zeros((0, 3))
    pts = pts[np.all(pts >= lo - pad, 1) & np.all(pts <= hi + pad, 1)]
    if len(pts) < 200:
        return float(about)
    tree = cKDTree(pts)
    return min((float(np.minimum(tree.query(pts * [-1, 1, 1] + [2 * c, 0, 0])[0], 0.02).mean()), abs(c - about), float(c))
               for c in about + np.arange(-reach, reach + 1e-9, 0.001))[2]


def _balanced(faces, line, cell=0.002):
    """Whether dial faces cover the same ground either side of a line, seen from the seat: only then do the
    dials, carried over in their order, land in the holes of the surround that was mirrored around them.
    Returns the share of the ground they cover that is covered on both sides."""
    if not faces:
        return 1.0
    lo, hi = bounds(faces)
    half = int(np.ceil(max(line - lo[0], hi[0] - line) / cell)) + 1
    grid = np.zeros((int(np.ceil((hi[1] - lo[1]) / cell)) + 1, 2 * half), bool)
    for q in faces:
        x0, x1 = (int(round((v - line) / cell)) + half for v in (q.lo[0], q.hi[0]))
        y0, y1 = (int(round((v - lo[1]) / cell)) for v in (q.lo[1], q.hi[1]))
        grid[y0:y1 + 1, x0:x1 + 1] = True
    return float((grid & grid[:, ::-1]).sum() / max((grid | grid[:, ::-1]).sum(), 1))


def _screens(pieces, faces, line):
    """Blank screens that the game draws on: there is nothing on them in the model, but each is the twin of a
    dial on the other side of the cluster's line, and belongs with the dials."""
    def twin(q, f):
        return abs(q.lo[0] + f.hi[0] - 2 * line) < 0.006 and abs(q.hi[0] + f.lo[0] - 2 * line) < 0.006 \
            and np.abs(np.r_[q.lo[1:] - f.lo[1:], q.hi[1:] - f.hi[1:]]).max() < 0.006
    return [q for q in pieces if q.unit is None and q.flatness > 0.85 and not any(q is f for f in faces) and any(twin(q, f) for f in faces)]


def instrument_names(files, car=None):
    """Names of the nodes the game turns or draws on: needles and digital displays from the car's data, and
    the needles Custom Shaders Patch turns, which a car names under [ANALOG_INDICATOR_...] in its own
    extension/ext_config.ini."""
    named = set(ini_values(files, 'analog_instruments.ini', r'OBJECT_NAME\w*')) | set(ini_values(files, 'digital_instruments.ini', 'PARENT'))
    patch = Path(car) / 'extension' / 'ext_config.ini' if car else None
    if patch and patch.is_file():
        for part in re.findall(r'(?ms)^[ \t]*\[[ \t]*ANALOG_INDICATOR[^\]\r\n]*\](.*?)(?=^[ \t]*\[|\Z)', patch.read_text('latin-1')):
            named |= set(re.findall(r'(?im)^[ \t]*NAME[ \t]*=[ \t]*([^\s;]+)', part))
    return named


def outside_instruments(kn5, roots, named, inside, side):
    """Instruments that hang outside the cabin's nodes and yet lie in the cabin (a screen that was added
    under the body): their nodes' names, and the names of the meshes under those."""
    lo, hi = inside.min(0) - 0.03, inside.max(0) + 0.03
    nodes, meshes = [], []
    for n, w, path in kn5.root.walk():
        at = w[3, :3] * [side, 1, 1]
        if n.cls == 1 and n.name in named and not any(a.name in roots for a in path) and np.all(at >= lo) and np.all(at <= hi):
            nodes.append(n.name)
            meshes += [m.name for m, _, _ in n.walk() if m.cls == 2 and len(m.idx)]
    return list(dict.fromkeys(nodes)), list(dict.fromkeys(meshes))


def instrument_units(kn5, files, roots, pieces, st, side, named=None, outside=()):
    """Needles and digital displays with the faces they sit on. The cluster behind the wheel is one unit
    when its dials are laid out the same left to right, so they keep their order; otherwise each dial is
    carried to the hole that was mirrored for it. A display elsewhere is a unit of its own."""
    flip = np.array([side, 1, 1])
    named = instrument_names(files) if named is None else named
    seeds, empties = {}, {}
    for n, w, path in kn5.root.walk():
        if n.cls != 1 or not (any(a.name in roots for a in path) or n.name in outside) or any(a.name in WHEEL for a in path) or n.name in WHEEL:
            continue
        if n.name in named or n.name.startswith('ARROW_'):
            seeds[n.name] = w[3, :3] * flip
        elif not any(m.cls != 1 for m, _, _ in n.walk()) and np.abs(w[3, :3]).max() > 1e-6:
            empties[n.name] = w[3, :3] * flip
    for name, at in empties.items():                    # placement helpers beside an instrument go with it
        if any(np.linalg.norm(at - s) < 0.10 for s in list(seeds.values())):
            seeds[name] = at

    def gather(names, grow):
        under = [q for q in pieces if q.unit is None and any(a.name in names for a in q.path)]
        lo, hi = bounds(under, [seeds[x] for x in names])
        chain = under + [q for q in pieces if q.unit is None and not any(q is x for x in under)
                         and any(_sweeps(q, seeds[x]) for x in names)]
        lo, hi = bounds(chain, [lo, hi])
        while grow:                                     # behind the wheel, the lettered faces beside those too
            grow = False
            for q in pieces:
                if q.unit is None and not any(q is x for x in chain) and q.text and q.size <= 0.35 \
                        and abs(q.mid[0] - st.hub[0]) < CLUSTER and gap(lo, hi, q.lo, q.hi) < 0.03:
                    chain.append(q)
                    lo, hi = np.minimum(lo, q.lo), np.maximum(hi, q.hi)
                    grow = True
        return chain, [q for q in chain[len(under):] if q.flat], lo, hi

    def unit(name, names, chain, faces, lo, hi, center=None):
        inside = [q for q in pieces if q.unit is None and not any(q is x for x in chain)
                  and np.all(q.lo >= lo - 0.005) and np.all(q.hi <= hi + 0.005)]
        normal = np.sum([q.normal * q.area for q in faces], 0) if faces else np.zeros(3)
        u = dict(name=name, center=float(lo[0] + hi[0]) / 2 if center is None else center,
                 yaw=panel_yaw(normal / max(np.linalg.norm(normal), 1e-12)),
                 z=float(lo[2] + hi[2]) / 2, nodes=list(names), pieces=chain + inside, lo=lo, hi=hi)
        for q in u['pieces']:
            q.unit = u
        return u

    def apart(names, reach):
        """Seeds in sets: those within reach of each other, or over the same face."""
        sets = []
        for name in sorted(names):
            face = [q for q in pieces if q.unit is None and _sweeps(q, seeds[name])]
            near = [s for s in sets if any(np.linalg.norm(seeds[name] - seeds[x]) < reach for x in s[0])
                    or any(q is x for q in face for x in s[1])]
            sets = [s for s in sets if not any(s is x for x in near)]
            sets.append((sorted({name, *(x for s in near for x in s[0])}), face + [q for s in near for q in s[1]]))
        return [s[0] for s in sets]

    def behind_wheel(at):
        return abs(at[0] - st.hub[0]) < CLUSTER and abs(at[1] - st.hub[1]) < 0.35

    units, single = [], []
    if cluster := sorted(x for x in seeds if behind_wheel(seeds[x])):
        chain, faces, lo, hi = gather(cluster, True)
        line = _line(pieces, lo, hi, st.hub[0])
        plates = [q for q in chain if q.flatness > 0.85 and q.size >= 0.04 and not any(a.name in cluster for a in q.path)]
        if screens := _screens(pieces, plates, line):       # a twin each side: the cluster faces straight back
            chain, plates, faces = chain + screens, plates + screens, []
            lo, hi = bounds(screens, [lo, hi])
        if _balanced(plates, line) >= EVEN:
            units.append(unit('cluster', cluster, chain, faces, lo, hi, line))
        else:
            single = [('dial', s) for s in apart(cluster, 0.05)]
    for name, names in single + [('display', s) for s in apart([x for x in seeds if not behind_wheel(seeds[x])], 0.10)]:
        units.append(unit(name, names, *gather(names, False)))
    return units


def _own_line(q, st, within):
    """The centre line of a piece that wraps round the column and is the same left to right,
    to `within`, else None."""
    x = q.mid[0]
    if abs(x - st.hub[0]) > 0.015 or q.hi[0] - q.lo[0] < 0.04 or st.radial(q.p)[1].min() > 0.10:
        return None
    return float(x) if np.percentile(cKDTree(q.p).query(q.p * [-1, 1, 1] + [2 * x, 0, 0])[0], 95) < within else None


def cowl_line(pieces, stalks, st):
    """Where the stalks' unit is centred. The cowl they come out of is mirrored with the dash, so when a
    car's cowl is not centred on its wheel they have to follow the cowl; otherwise they go with the wheel.
    Of several pieces round the column, the one nearest the wheel's line decides."""
    lo, hi = bounds(stalks)
    lines = [x for q in pieces if q.unit is None and gap(q.lo, q.hi, lo, hi) < 0.01 and (x := _own_line(q, st, 0.002)) is not None]
    x = min(lines, key=lambda x: abs(x - st.hub[0]), default=float(st.hub[0]))
    return x if abs(x - st.hub[0]) >= COWL else float(st.hub[0])


def column_unit(pieces, st, limit):
    """Loose pieces on the steering column, between the rim and the instruments: stalks and their labels.

    A stalk starts at the column, so what counts is a piece reaching in towards the column's line, plus
    whatever touches one and lies no deeper than it does (the caps and lettering at a stalk's end). A button
    on the dash beside the column, or a switch's ring sunk in the dash behind a stalk, does neither and stays
    with the dash. So does a ring round the column, which is the same left to right."""
    near, stalks = [], []
    for q in pieces:
        if q.unit is None and not any(a.name in WHEEL for a in q.path):
            along, out = st.radial(q.p)
            arm = out.min() < (0.6 if q.flatness < 0.85 else 0.56) * st.rim     # a flat panel of the dash can come close too
            aside = q.lo[0] > st.hub[0] or q.hi[0] < st.hub[0]      # one stalk can end a little outside the rim
            if along.min() > -0.05 and along.max() < limit and out.max() < (1.25 if arm and aside else 1.15) * st.rim \
                    and (q.text or _own_line(q, st, 0.004) is None):
                q.deep = along.max()
                (stalks if arm else near).append(q)
    grew = bool(stalks)
    while grew:
        grew = False
        for q in list(near):
            if any(gap(q.lo, q.hi, s.lo, s.hi) < 0.005 and q.deep < s.deep + 0.005 for s in stalks):
                near.remove(q)
                stalks.append(q)
                grew = True
    return stalks


def footwell(pieces, st, every):
    """(pedals, footrest): pieces by the driver's feet with no twin in the passenger's footwell.

    What is small and near the column's line is a pedal, and so is what joins it: the arm it hangs from,
    the throttle's housing. Further out by the door stands the footrest. A plate a foot can rest on is tall
    and wide; the bonnet lever and the switches in the same place are neither, and stay with the trim."""
    tree = cKDTree(every)
    lo = np.array([st.hub[0] - REACH - 0.15, -np.inf, st.feet[:, 2].min() - 0.25])
    hi = np.array([st.hub[0] + 0.40, st.feet[:, 1].max() + 0.35, st.feet[:, 2].max() + 0.30])

    def alone(q):
        return np.median(tree.query(q.p * [-1, 1, 1])[0]) >= ASYM
    near = [q for q in pieces if q.unit is None and q.size <= 0.45 and np.all(q.lo >= lo) and np.all(q.hi <= hi)]
    pedals, plates, others = [], [], []
    for q in near:
        off = q.mid[0] - st.hub[0]
        if np.any(q.hi[1:] > hi[1:] - [0.15, 0.10]) or q.lo[0] < lo[0] + 0.05 or not alone(q):
            others.append(q)
        elif off > REACH or (off > 0 and q.size > 0.30):    # out by the door, or on the door's side and too long to press
            (plates if q.hi[0] - q.lo[0] >= STAND[0] and q.hi[1] - q.lo[1] >= STAND[1] else others).append(q)
        elif abs(off) <= REACH and q.size <= 0.30:
            pedals.append(q)
        else:
            others.append(q)
    # a lone scrap on the floor (a badge on the mat) is no pedal
    pedals = [q for q in pedals if q.hi[1] - q.lo[1] > 0.02 or q.size > LABEL or any(gap(q.lo, q.hi, o.lo, o.hi) < 0.05 for o in pedals if o is not q)]
    grew = bool(pedals)
    while grew:
        grew = False
        plo, phi = bounds(pedals)
        for q in [q for q in others if q.mid[0] < st.hub[0] + REACH and q.size <= 0.40 and q.hi[0] - q.lo[0] <= 0.20]:
            within = np.all(q.lo >= plo - 0.005) and np.all(q.hi <= phi + 0.005)
            if (within or alone(q)) and any(gap(q.lo, q.hi, o.lo, o.hi) < 0.005 for o in pedals):
                pedals.append(q)
                others.remove(q)
                grew = True
    if plates:                                              # the ribs and screws on it go with it
        flo, fhi = bounds(plates)
        plates += [q for q in others if np.all(q.lo >= flo - 0.005) and np.all(q.hi <= fhi + 0.005)]
    return pedals, plates


def keep_footrest(pedals, rest):
    """(centre for the pedals, centre for the footrest) when the footrest can stay, else None.

    With a clutch, the clutch ends up where the footrest would have to go. Without one there is an empty
    space the width of a pedal between brake and footrest: then the footrest takes the place mirrored for
    the throttle, beside the tunnel, and the pedals move over just enough to stand clear of it."""
    lo, hi = bounds(pedals)
    flo, fhi = bounds(rest)
    p = np.concatenate([q.p for q in pedals])
    brake = float(p[p[:, 1] < fhi[1], 0].max())             # as high as the footrest goes; the arms above may cross it
    if flo[0] - brake < SPARE:
        return None
    centre = float(lo[0] + fhi[0]) / 2
    return max(float(lo[0] + hi[0]) / 2, centre + (brake - flo[0] + CLEAR) / 2), centre


def _pair(a, b):
    """(left, right, yaw, midpoint) if two labels can be mirror images of each other on one panel."""
    l, r = (a, b) if a.mid[0] < b.mid[0] else (b, a)
    d = r.mid - l.mid
    if not 0.004 < d[0] < PANEL or abs(d[1]) > ROW or a.normal @ b.normal < 0.9:
        return None
    if max(len(a.p), len(b.p)) > 2 * min(len(a.p), len(b.p)):   # a printed knob cap is no partner for a flat label
        return None
    yaw = float(np.degrees(np.arctan2(d[2], d[0])))
    n = (a.normal + b.normal) / 2
    if np.hypot(n[0], n[2]) < 0.3:                      # lying flat: the two must also agree in depth
        return (l, r, yaw, (l.mid + r.mid) / 2) if abs(d[2]) <= ROW else None
    if abs(yaw) > 45 or abs(yaw - ((np.degrees(np.arctan2(n[0], -n[2])) + 90) % 180 - 90)) > 8:
        return None
    return l, r, yaw, (l.mid + r.mid) / 2


def _axis(yaw):
    return np.array([np.cos(np.radians(yaw)), 0, np.sin(np.radians(yaw))])


def _whole_row(row):
    """The pairs of a row of labels that is symmetric about its own middle, else nothing. Evenly spaced
    buttons are symmetric about several lines; only this one maps the row onto itself."""
    order = sorted(row, key=lambda q: q.mid[0])
    whole = [_pair(order[i], order[-1 - i]) for i in range(len(order) // 2)]
    if not whole or not all(whole):
        return []
    mid, yaw = np.mean([w[3] for w in whole], 0), float(np.mean([w[2] for w in whole]))
    ok = all(abs((w[3] - mid) @ _axis(yaw)) < PLANE for w in whole) and \
        (len(order) % 2 == 0 or abs((order[len(order) // 2].mid - mid) @ _axis(yaw)) < PLANE)
    return whole if ok else []


def _agreeing(row, least=2):
    """The largest set of pairs in a row that share a centre line; two at least, as one pair of a lopsided
    row could be any two labels."""
    order = sorted(row, key=lambda q: q.mid[0])
    pairs = [x for i, a in enumerate(order) for b in order[i + 1:] if (x := _pair(a, b))]
    best = []
    for _, _, yaw, mid in pairs:
        fit, used = [], set()
        for x in sorted(pairs, key=lambda x: abs((x[3] - mid) @ _axis(yaw))):
            if not {id(x[0]), id(x[1])} & used and abs(x[2] - yaw) < 2.5 and abs((x[3] - mid) @ _axis(yaw)) < PLANE:
                fit.append(x)
                used |= {id(x[0]), id(x[1])}
        if len(fit) > len(best):
            best = fit
    return best if len(best) >= least else []


def _unit(pairs):
    w = np.array([r.mid[0] - l.mid[0] for l, r, _, _ in pairs])
    return dict(pieces=[q for x in pairs for q in x[:2]], yaw=float(np.average([x[2] for x in pairs], weights=w)),
                mid=np.mean([x[3] for x in pairs], 0), weight=float(w.sum()))


def _merge(units):
    """Rows one above the other on the same line are one panel."""
    merged = True
    while merged:
        merged = False
        for i, u in enumerate(units):
            for v in units[i + 1:]:
                if _same_panel(u, v):
                    k = u['weight'] + v['weight']
                    u.update(pieces=u['pieces'] + v['pieces'], yaw=(u['yaw'] * u['weight'] + v['yaw'] * v['weight']) / k,
                             mid=(u['mid'] * u['weight'] + v['mid'] * v['weight']) / k, weight=k)
                    units.remove(v)
                    merged = True
                    break
            if merged:
                break
    return units


def _within(q, u):
    lo, hi = bounds(u['pieces'])
    return bool(np.all(q.lo >= lo - 0.005) and np.all(q.hi <= hi + 0.005))


def _beside(q, u):
    return min(gap(q.lo, q.hi, o.lo, o.hi) for o in u['pieces']) < 0.04


def _same_panel(u, v):
    """Two units on one centre line, with a label of one next to a label of the other."""
    return abs(u['yaw'] - v['yaw']) < 2.5 and abs((u['mid'] - v['mid']) @ _axis(u['yaw'])) < PLANE \
        and any(_beside(q, u) for q in v['pieces'])


def _joined(a, b):
    """Whether two lettered pieces are parts of one word or badge: cut from one texture, in one plane, and as
    good as touching. Labels on two buttons have the buttons' edges between them."""
    return a.tex == b.tex and a.normal @ b.normal > 0.98 and gap(a.lo, a.hi, b.lo, b.hi) < 0.15 * min(a.size, b.size) \
        and abs((a.mid - b.mid) @ a.normal) < 0.002


def word_units(pieces):
    """Words and badges built of several pieces, as units with a centre line. Turned round piece by piece, the
    letters would change places. A unit is turned along the way it runs: a word on a sill runs front to back.
    Only words that stand alone count; one among the labels of a panel keeps its place on the panel."""
    labels = [q for q in pieces if q.unit is None and q.text and q.size <= PANEL]
    left, units = labels[:], []
    while left:
        word = [left.pop()]
        for q in word:                                      # grows as it goes
            new = [o for o in left if _joined(q, o)]
            word += new
            left = [o for o in left if not any(o is x for x in new)]
        lo, hi = bounds(word)
        p = np.concatenate([q.p for q in word]) - (lo + hi) / 2
        runs = np.linalg.svd(p, full_matrices=False)[2]
        long, wide = np.ptp(p @ runs[0]), np.ptp(p @ runs[1])
        alone = not any(gap(lo, hi, o.lo, o.hi) < 0.04 for o in labels if not any(o is x for x in word))
        several = max(q.size for q in word) < 0.6 * long      # not one long piece with something beside it, or its copy
        if several and alone and long >= WORD * wide and abs(runs[0][1]) < 0.1:
            yaw = float((np.degrees(np.arctan2(runs[0][2], runs[0][0])) + 90) % 180 - 90)
            units.append(dict(pieces=word, yaw=yaw if abs(yaw) >= 1 else 0.0, mid=(lo + hi) / 2, weight=float(long)))
    return units


def label_units(pieces):
    """Lettered pieces that mirror each other about a line of their own, as units with a centre line."""
    labels = sorted((q for q in pieces if q.unit is None and q.text and q.size <= LABEL), key=lambda q: -q.mid[1])
    rows = []
    for q in labels:                                    # same height, facing the same way, on one panel
        home = next((r for r in rows if any(abs(q.mid[1] - o.mid[1]) <= ROW and q.normal @ o.normal > 0.9
                                            and abs(q.mid[0] - o.mid[0]) < PANEL for o in r)), None)
        home.append(q) if home else rows.append([q])
    # two labels alone are a unit when they sit together (a pair of arrows); far apart, at the two ends of
    # a dash, each belongs to whatever it is printed beside
    units = _merge([_unit(w) for w in map(_whole_row, rows) if w])
    units = [u for u in units if len(u['pieces']) > 2 or u['weight'] <= ALONE]
    taken = {id(q) for u in units for q in u['pieces']}

    def left(row):
        return [q for q in row if id(q) not in taken]
    for row in rows:                                    # lopsided rows: what two pairs or more agree on
        while pairs := _agreeing(left(row)):
            units.append(_unit(pairs))
            taken.update(id(q) for q in units[-1]['pieces'])
    units = _merge(units)
    for row in rows:                                    # ... or one pair, if both sit by a unit and on its line
        for pair in _agreeing(left(row), 1):            # (marks at the far ends of a dash are not part of its middle)
            one = _unit([pair])
            if not {id(q) for q in one['pieces']} & taken and (home := next(
                    (u for u in units if _same_panel(u, one) and all(_beside(q, u) for q in one['pieces'])), None)):
                home['pieces'] += one['pieces']
                taken.update(id(q) for q in one['pieces'])
    for q in labels:                                    # the rest of a panel's lettering keeps its place on it
        if id(q) not in taken and (home := [u for u in units if _within(q, u)]):
            min(home, key=lambda u: np.prod(np.ptp(bounds(u['pieces']), 0) + 0.001))['pieces'].append(q)
            taken.add(id(q))
    def strays(u):
        lo, hi = bounds(u['pieces'])
        return [q for q in labels if id(q) not in taken and not lo[0] <= q.mid[0] <= hi[0] and _beside(q, u)
                and any(abs(q.mid[1] - o.mid[1]) <= ROW and q.normal @ o.normal > 0.9 for o in u['pieces'])]
    units = [u for u in units if len(strays(u)) < 2]        # some of a longer row: they agree by chance
    for u in units:
        u['yaw'] = u['yaw'] if abs(u['yaw']) >= 1 else 0.0
    return units


# ---------------------------------------------------------------- the settings

def cabin_extra(kn5, roots, skip, st, side, wipers, inside):
    """Meshes outside the cabin nodes that belong to the driver's place: those with a lopsided piece at the
    wheel, the instruments or the centre line in front of the driver (the inside mirror).

    Returns (whole, parts). A mesh that lies inside the cabin is taken whole. One that spans the car (a
    distant model with driver and wheel baked into its body) gives up only those pieces, as boxes, so the
    outside of the car stays as it is; when there are many, the whole cabin is baked in, and everything goes
    that lies where the detailed model's cabin has something (`inside`, its points)."""
    flip = np.array([side, 1, 1])
    lo = np.array([-0.15, st.feet[:, 1].min() - 0.10, st.hub[2] - 0.75])
    hi = np.array([st.hub[0] + 0.30, st.hub[1] + 0.45, st.hub[2] + 0.60])
    cabin = inside.min(0) - 0.03, inside.max(0) + 0.03
    whole, parts = [], {}
    for n, w, path in kn5.root.walk():
        names = [a.name for a in path]
        if n.cls != 2 or len(n.idx) < 3 or n.name in wipers or any(x in roots or x in skip or x.startswith(('WHEEL_', 'SUSP_')) for x in names):
            continue
        p, comp = world_pos(n, w) * flip, components(n)
        mine, rest, places = [], [], []
        for c in range(comp.max() + 1):
            q = p[comp == c]
            mid = (q.min(0) + q.max(0)) / 2
            here = np.all(mid >= lo) and np.all(mid <= hi) and np.all(q.min(0) >= lo - 0.25) and np.all(q.max(0) <= hi + 0.25)
            if here and lopsided(q, p):
                mine.append(Box(q))
            else:
                rest.append(Box(q))
                places.append(q)
        if not mine:
            continue
        if np.all(p.min(0) >= cabin[0]) and np.all(p.max(0) <= cabin[1]):
            whole.append(n.name)
        else:
            if len(mine) >= BAKED:                          # mirroring only the lopsided ones would pull the cabin apart
                tree = cKDTree(inside)
                held = [np.all(b.lo >= cabin[0]) and np.all(b.hi <= cabin[1]) and np.percentile(tree.query(q)[0], 75) < 0.03
                        for b, q in zip(rest, places)]
                mine, rest = mine + [b for b, x in zip(rest, held) if x], [b for b, x in zip(rest, held) if not x]
            parts[n.name] = cover(mine, rest)
    return list(dict.fromkeys(whole)), parts


def in_front(bs, st):
    """Whether boxes lie between the car's middle and the wheel, and not out at a door with its window."""
    return all(abs(a[0] + b[0]) / 2 < st.hub[0] for a, b in bs)


def wiper_setup(car, models):
    """(wiper nodes, meshes that hold the wipers in models without those nodes)."""
    main = models[0][1]
    f = car / 'animations' / 'car_wiper.ksanim'
    swept = moving(F.read_ksanim(f)) if f.is_file() else {n.name for n, _, _ in main.root.walk() if n.cls == 1 and n.name.upper().startswith('WIPER')}
    nodes, pts = [], []
    for n, w, path in main.root.walk():
        if n.cls == 1 and n.name in swept and not any(a.name in swept or a.name in ROOTS for a in path):
            p = [world_pos(m, mw) for m, mw, _ in n.walk(np.linalg.inv(n.matrix.astype('f8')) @ w) if m.cls == 2]
            if p and np.concatenate(p)[:, 2].min() > 0:
                nodes.append(n.name)
                pts += p
    if not nodes:
        return [], []
    pts = np.concatenate(pts)
    lo, hi = pts.min(0) - 0.05, pts.max(0) + 0.05
    lo[0], hi[0] = -max(abs(lo[0]), abs(hi[0])), max(abs(lo[0]), abs(hi[0]))     # either side
    meshes = []
    for _, k in models[1:]:
        if any(n.cls == 1 and n.name in nodes for n, _, _ in k.root.walk()):
            continue
        for n, w, path in k.root.walk():
            if n.cls != 2 or not len(n.idx) or any(a.name in ROOTS for a in path):
                continue
            p, comp = world_pos(n, w), components(n)
            front = [p[comp == c] for c in range(comp.max() + 1) if p[comp == c][:, 2].min() > 0]
            off = [offset(q, p) for q in front if np.all(q.min(0) >= lo) and np.all(q.max(0) <= hi)]
            blades = [x for x in off if x > ASYM]       # parked to one side: at least one far from its mirror image
            if blades and len(blades) * 2 >= len(front) and max(blades) > 0.15:
                meshes.append(n.name)
    return nodes, list(dict.fromkeys(meshes))


def animated(car):
    """Names of the nodes that the car's own animations move."""
    live = set()
    for f in sorted((car / 'animations').glob('*.ksanim')):
        a = F.read_ksanim(f)
        if not any(n.startswith('DRIVER:') for n, _ in a.tracks):
            live |= moving(a)
    return live


def swap_pairs(live, kn5, roots):
    """Animated mirror-image nodes inside the cabin (door cards under their hinges)."""
    at = {n.name: w[3, :3] for n, w, path in kn5.root.walk()
          if n.cls == 1 and n.name in live and any(a.name in roots for a in path)}
    return [[a, b] for a in sorted(at) for b in sorted(at)
            if at[a][0] > 0.05 and np.abs(at[a] * [-1, 1, 1] - at[b]).max() < 0.01]


def derive(car_dir):
    """The settings for a car, as the dictionary a settings file holds (without its folder entries)."""
    car = Path(car_dir)
    files = acd.load_data(car)
    paths = model_files(car, files)
    models = [(p, F.read_car_kn5(p)) for p in paths]
    main = models[0][1]
    eye = float(re.search(r'(?m)^DRIVEREYES[ \t]*=[ \t]*([-+]?[\d.]+)', files['car.ini'].decode('latin-1'))[1])
    side = 1 if eye > 0 else -1
    roots = [r for r in ROOTS if any(n.cls == 1 and n.name == r for n, _, _ in main.root.walk())]
    assert roots, f'{paths[0].name} has no COCKPIT_HR or COCKPIT_LR node'
    # on some cars the steering wheel hangs beside the cabin's node, not under it
    roots += [n.name for n, _, path in main.root.walk() if n.cls == 1 and n.name in WHEEL and not any(a.name in roots for a in path)]
    st = Station(main, car, side)

    wiper_nodes, wiper_meshes = wiper_setup(car, models)
    live = animated(car)
    swaps = swap_pairs(live, main, roots)
    inside = np.concatenate([world_pos(n, w) * [side, 1, 1] for n, w, path in main.root.walk()
                             if n.cls == 2 and len(n.idx) and any(a.name in roots for a in path)])
    extra, parts = cabin_extra(main, roots, set(wiper_nodes) | {x for pr in swaps for x in pr}, st, side, (), inside)
    lods, lod_parts = {}, {}
    if parts := {n: bs for n, bs in parts.items() if in_front(bs, st)}:
        lod_parts['main'] = parts                           # a screen's back or the mirror's foot, part of an outside mesh
    for p, k in models[1:]:
        key = model_key(paths[0], p)
        whole, parts = cabin_extra(k, roots, set(wiper_nodes), st, side, wiper_meshes, inside)
        if found := [x for x in whole if x not in extra]:
            lods[key] = found
        if parts:
            lod_parts[key] = parts

    named = instrument_names(files, car)
    outside, under = outside_instruments(main, roots, named, inside, side)
    extra += [x for x in outside + under if x not in extra]
    pieces = scan(main, roots, extra, side)
    text_whole, shared = lettering(main, pieces)
    every = np.concatenate([q.p for q in pieces])

    # units, most specific first; a piece belongs to the first that claims it
    for q in pieces:
        if any(a.name in WHEEL for a in q.path):
            q.unit = 'wheel'
    instruments = instrument_units(main, files, roots, pieces, st, side, named, outside)
    limit = min([0.25] + [float(st.radial(np.array([u['lo'], u['hi']]))[0].min()) - 0.02 for u in instruments if u['name'] in ('cluster', 'dial')])
    column = column_unit(pieces, st, limit)
    for q in column:
        q.unit = 'column'
    stalks = cowl_line(pieces, column, st) if column else 0
    pedals, rest = footwell(pieces, st, every)
    for q in pedals:
        q.unit = 'pedals'
    for q in rest:
        q.unit = 'footrest'
    lettered = []
    for name, find in (('word', word_units), ('labels', label_units)):
        for i, u in enumerate(sorted(find(pieces), key=lambda u: -float(u['mid'][1])), 1):
            u['name'] = f'{name}_{i}'
            lettered.append(u)
            for q in u['pieces']:
                q.unit = u

    def boxes(mine, among=None):
        mine = {id(q) for q in mine}
        among = pieces if among is None else among
        return cover([q for q in among if id(q) in mine], [q for q in among if id(q) not in mine])

    def placed(mine, names=()):
        """A group's nodes and boxes. A node all of whose pieces go with the unit moves as a node, when it is one
        of `names` or animated (a stalk, a pedal), so its pivot and its animations follow."""
        ids, whole = {id(q) for q in mine}, set(names)
        for n, _, path in main.root.walk():
            if n.cls == 1 and n.name in live and any(a.name in roots for a in path):
                held = [q for q in pieces if any(a is n for a in q.path)]
                if held and all(id(q) in ids for q in held):
                    whole.add(n.name)
        loose = [q for q in mine if not any(a.name in whole for a in q.path)]
        nodes = [n.name for n, _, path in main.root.walk() if n.cls == 1 and n.name in whole and not any(a.name in whole for a in path)]
        nodes = [*names, *(x for x in nodes if x not in names)]
        return dict(**(dict(nodes=list(dict.fromkeys(nodes))) if nodes else {}), **(dict(boxes=boxes(loose)) if loose else {}))

    def turned(g):                                      # back from the driver-on-+X frame
        if side < 0:
            for k in ('center', 'yaw'):
                if k in g:
                    g[k] = -g[k]
            flip_boxes(g.get('boxes', ()))
        return g

    def flip_boxes(bs):
        for b in bs:
            b[0][0], b[1][0] = -b[1][0], -b[0][0]

    groups = []
    wheel = dict(name='wheel_column', center=round(float(st.hub[0]), 4),
                 nodes=[x for x in WHEEL if any(n.cls == 1 and n.name == x for n, _, _ in main.root.walk())])
    if column and stalks == st.hub[0]:
        wheel.update(placed(column, wheel['nodes']))
    groups.append(wheel)
    if column and stalks != st.hub[0]:
        groups.append(dict(name='stalks', center=round(stalks, 4), **placed(column)))
    seen = {}
    for u in instruments:
        seen[u['name']] = seen.get(u['name'], 0) + 1
        g = dict(name=u['name'] if seen[u['name']] == 1 else f"{u['name']}_{seen[u['name']]}", center=round(u['center'], 4))
        if u['yaw']:
            g.update(yaw=round(u['yaw'], 2), z=round(u['z'], 4))
        # a node all of whose pieces go with the unit moves as a node, so its pivot and animations follow
        whole = set(u['nodes'])
        for n, w, path in main.root.walk():
            if n.cls == 1 and n.name not in roots and any(a.name in roots for a in path):
                mine = [q for q in pieces if any(a is n for a in q.path)]
                if mine and all(q.unit is u for q in mine):
                    whole.add(n.name)
            elif n.cls == 1 and path and n.name not in roots and any(m.cls == 1 and m.name in outside for m, _, _ in n.walk()):
                # outside the cabin's nodes only what was taken for an instrument is known to be the cabin's,
                # so a node there goes whole when every mesh under it does
                mine = [q for q in pieces if any(a is n for a in q.path)]
                if mine and all(q.unit is u for q in mine) \
                        and {id(q.node) for q in mine} == {id(m) for m, _, _ in n.walk() if m.cls == 2 and len(m.idx)}:
                    whole.add(n.name)
                    extra += [n.name] if n.name not in extra else []
            elif n.cls == 1 and path and n.name in live and not any(a.name in roots for a in path):
                # ... and so does one an animation moves that lies wholly on the unit (a marker on a screen's gauge)
                pts = [world_pos(m, mw) * [side, 1, 1] for m, mw, _ in n.walk(np.linalg.inv(n.matrix.astype('f8')) @ w) if m.cls == 2 and len(m.idx)]
                if pts and all(np.all(p >= u['lo'] - 0.005) and np.all(p <= u['hi'] + 0.005) for p in pts):
                    whole.add(n.name)
                    extra += [x for x in [n.name] + [m.name for m, _, _ in n.walk() if m.cls == 2 and len(m.idx)] if x not in extra]
        tops = [n.name for n, _, path in main.root.walk()
                if n.cls == 1 and n.name in whole and not any(a.name in whole for a in path)]
        g['nodes'] = list(dict.fromkeys(tops))
        loose = [q for q in u['pieces'] if not any(a.name in whole for a in q.path)]
        if loose:
            g['boxes'] = boxes(loose)
        groups.append(g)
    seat = st.hips
    if pedals:
        lo, hi = bounds(pedals)
        kept = keep_footrest(pedals, rest) if rest else None
        centre = kept[0] if kept else float(lo[0] + hi[0]) / 2
        groups.append(dict(name='pedals', center=round(centre, 4), **placed(pedals)))
        seat = (st.hips + centre) / 2                   # the legs cross with the pedals, the body is mirrored:
    if rest:                                            # halfway keeps feet near pedals and hips near body
        place = dict(center=round(kept[1], 4)) if pedals and kept else dict(action='remove')
        groups.append(dict(name='footrest', **place, boxes=boxes(rest)))
    for u in lettered:
        g = dict(name=u['name'], center=round(float(u['mid'][0]), 4))
        if u['yaw']:
            g.update(yaw=round(u['yaw'], 2), z=round(float(u['mid'][2]), 4))
        g.update(reseat=True, text_only=True, boxes=boxes(u['pieces'], [q for q in pieces if q.text]))
        groups.append(g)

    # parts an animation turns about a pivot of their own, off the car's middle, that no unit carries: see cockpit.reframe
    taken = {x for g in groups for x in g.get('nodes', ())} | set(wiper_nodes) | {x for pr in swaps for x in pr}
    turning = []
    for n, w, path in main.root.walk():
        if n.cls != 1 or n.name not in live or n.name in roots or n.name in taken or not path or abs(w[3, 0]) < OFF_CENTRE \
                or any(a.name in taken or a.name in turning for a in path) or any(m.cls == 1 and m.name in taken for m, _, _ in n.walk()):
            continue
        meshes = [m for m, _, _ in n.walk() if m.cls == 2 and len(m.idx)]
        parent_w = np.linalg.inv(n.matrix.astype('f8')) @ w
        if meshes and (any(a.name in roots for a in path) or all(m.name in extra for m in meshes)) \
                and np.allclose(np.diag([-1.0, 1, 1, 1]) @ parent_w @ np.diag([-1.0, 1, 1, 1]), parent_w, atol=1e-5):
            turning.append(n.name)

    cfg = dict(interior_roots=roots, interior_extra=[glob.escape(x) for x in extra])     # these are name patterns
    if turning:
        cfg['mirror_nodes'] = turning
    if lods:
        cfg['lod_interior'] = {k: [glob.escape(x) for x in v] for k, v in lods.items()}
    if lod_parts:
        if side < 0:
            for parts in lod_parts.values():
                for bs in parts.values():
                    flip_boxes(bs)
        cfg['lod_parts'] = lod_parts
    cfg['text_textures'] = [glob.escape(x) for x in text_whole]
    if shared:
        cfg['text_regions'] = {tex: dict(way=way, boxes=uv_boxes(found + faces, rest))
                               for tex, (way, found, faces, rest) in sorted(shared.items(), key=lambda x: x[0].lower())}
    if swaps:
        cfg['swap_nodes'] = swaps
    cfg['groups'] = [turned(g) for g in groups]
    cfg.update(mirror_wipers=bool(wiper_nodes), wiper_nodes=wiper_nodes, wiper_meshes=wiper_meshes,
               driver_seat_x=round(float(seat) * side, 4))
    return cfg


@functools.lru_cache(maxsize=None)
def _settings(car):
    return dict(source=car, driver_dir=str(ac_root() / 'content' / 'driver'), **derive(Path(car)))


def settings(car_dir):
    """A car's settings as the converter takes them, worked out and never written anywhere. A second call
    for the same car gets a copy of the first's answer."""
    return copy.deepcopy(_settings(str(car_dir)))


def dumps(cfg):
    """A settings file's text: one setting per line, one group per line."""
    def one(v):
        return json.dumps(v, ensure_ascii=False)
    lines = []
    for k, v in cfg.items():
        if k == 'groups':
            rows = []
            for g in v:
                head = ', '.join(f'{one(a)}: {one(b)}' for a, b in g.items() if a != 'boxes')
                if 'boxes' in g:
                    sep = ',\n               '
                    head += f',\n     "boxes": [{sep.join(one(b) for b in g["boxes"])}]'
                rows.append('    {' + head + '}')
            lines.append('  "groups": [\n' + ',\n'.join(rows) + '\n  ]')
        elif k == 'text_regions':
            rows = [f'    {one(tex)}: {{"way": {r["way"]}, "boxes": {one(r["boxes"])}}}' for tex, r in v.items()]
            lines.append('  "text_regions": {\n' + ',\n'.join(rows) + '\n  }')
        else:
            lines.append(f'  {one(k)}: {one(v)}')
    return '{\n' + ',\n'.join(lines) + '\n}\n'
