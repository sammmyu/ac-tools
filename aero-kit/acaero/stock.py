"""Taking the car's own rear wing off, so the kit's wing can stand in its place.

Kunos and most mods do not give a fixed wing a node of its own: its blade, uprights and bolts are loose pieces
("islands": triangles joined to each other and to nothing else) inside the body's meshes. The blade is found by
its shape and by the air under it, the rest by touching the blade, and what comes off is described as boxes in
model space, because each level of detail cuts the same wing into different pieces.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .fit import SKIP_PREFIX, visible_meshes

WELD = 1e-4             # vertices closer than this are one point: meshes split their vertices along hard edges
GROW = 0.02             # the boxes are this much bigger than the pieces, so a simplified copy of a piece still fits
MIN_SPAN = 0.8          # a blade is at least this wide, or half the car's width if that is more
MAX_CHORD, MAX_DEEP = 0.7, 0.30
MIN_GAP = 0.04          # and stands at least this far clear of the body under it
PANEL = 0.5             # a piece under the blade at least this wide that lies on the body is a panel of the body
AHEAD = 0.10            # its middle is no further ahead of the rear axle than this: further is over the cabin
LIGHTS = ('LIGHT', 'BRAKE')     # a lamp on the wing is named in lights.ini: taking its mesh away is not ours to do


def unjoined(pieces, triangles):
    """A mesh exported with no shared vertices is thousands of one-triangle pieces, which say nothing about what
    belongs together: nothing is taken from one."""
    return pieces > triangles / 4


@dataclass
class StockWing:
    boxes: list         # (low corner, high corner) pairs in model space: a piece wholly inside them comes off
    blades: int         # how many of the pieces found are blades; the rest hold them up
    pieces: int
    span: float
    kept: list          # meshes touching the wing that are left where they are: lamps, glass, unjoined meshes


def islands(n, w):
    """The loose pieces of one mesh: (island of each triangle, low corners, high corners, vertex positions),
    the corners and positions in model space."""
    p = n.verts['pos'].astype('f8') @ w[:3, :3] + w[3, :3]
    tri = n.idx.reshape(-1, 3).astype(np.int64)
    _, weld = np.unique(np.round(p / WELD).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()
    t, k = weld[tri], int(weld.max()) + 1
    g = coo_matrix((np.ones(len(t) * 2, bool), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(k, k))
    count, label = connected_components(g, directed=False)
    of_vert = label[weld]
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lo, of_vert, p)
    np.maximum.at(hi, of_vert, p)
    return label[t[:, 0]], lo, hi, p


def body_meshes(m):
    """The exterior meshes a wing can be part of: (node, world matrix, parent, is a lamp or glass, is a
    see-through layer). A see-through layer is never a blade (the heater lines on a rear window are wide, slim
    and loose too) but goes with one it lies on, as a sticker on an endplate does."""
    for n, w, path in visible_meshes(m):
        if not len(n.verts) or not len(n.idx):
            continue
        chain = [a.name.upper() for a in path + (n,)]
        if any(a.startswith(SKIP_PREFIX) for a in chain):
            continue
        mat = m.materials[n.material]
        glass = 'glass' in mat.name.lower() or 'vetro' in mat.name.lower() or mat.shader == 'ksWindscreen'
        yield (n, w, path[-1] if path else None, glass or any(a.startswith(LIGHTS) for a in chain),
               bool(mat.blend) or bool(n.flags[2]))


def _heights(T, x, z):
    """Where the vertical line through (x, z) crosses the triangles T."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    d = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
    ok = np.abs(d) > 1e-12
    d = np.where(ok, d, 1)
    u = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / d
    v = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / d
    inside = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
    return (u * a[:, 1] + v * b[:, 1] + (1 - u - v) * c[:, 1])[inside]


def _stands_clear(blade, near):
    """Whether a piece is the top of the car where it is, with air between it and the body: (yes or no, the
    lowest the body gets under it). A lamp or a trim strip lies on the body or under a lens instead.
    `near` is the rest of the car's triangles around it."""
    lo, hi = blade.min((0, 1)), blade.max((0, 1))
    gaps, floor, covered = [], [], 0
    for x in np.linspace(lo[0], hi[0], 13)[1:-1]:
        for z in np.linspace(lo[2], hi[2], 5)[1:-1]:
            own = _heights(blade, x, z)
            if not len(own):
                continue
            body = _heights(near, x, z)
            covered += bool((body > own.max()).any())
            under = body[body <= own.max()]                                    # a body that comes up inside it is no gap
            gaps.append(own.min() - under.max() if len(under) else np.inf)     # past the tail there is only air
            floor += [under.max()] if len(under) else []
    if len(gaps) < 6 or covered > 0.2 * len(gaps) or np.median(gaps) < MIN_GAP:
        return False, None
    return True, min(floor) if floor else lo[1]


def find_wing(m):
    """The car's own fixed rear wing in its main model, or None: a wide, slim loose piece standing clear above
    the body at the back, and the loose pieces that reach from it down to the body."""
    wheels = {n.name: w[3, :3] for n, w, _ in m.root.walk() if n.cls == 1 and n.name.startswith('WHEEL_')}
    front = [p[2] for k, p in wheels.items() if k.endswith('F')]
    rear = [p[2] for k, p in wheels.items() if k.endswith('R')]
    if not front or not rear:
        return None
    f = 1.0 if np.mean(front) > np.mean(rear) else -1.0
    rear_z, hub_y = float(np.mean(rear)) * f, float(np.mean([p[1] for p in wheels.values()]))

    # every loose piece of every mesh, as arrays: corners, whether it may be taken, and which mesh it is from
    lo, hi, fixed, sheer, mesh, tris, of_tri, names = [], [], [], [], [], [], [], []
    for n, w, _, lamp, thin in body_meshes(m):
        label, l, h, p = islands(n, w)
        soup = unjoined(len(l), len(label))
        of_tri.append(label + sum(len(x) for x in lo))
        tris.append(p[n.idx.reshape(-1, 3).astype(np.int64)])
        lo.append(l), hi.append(h)
        fixed.append(np.full(len(l), lamp or soup))
        sheer.append(np.full(len(l), thin))
        mesh.append(np.full(len(l), len(names)))
        names.append(n.name)
    if not lo:
        return None
    lo, hi, fixed, mesh = np.concatenate(lo), np.concatenate(hi), np.concatenate(fixed), np.concatenate(mesh)
    sheer = np.concatenate(sheer)
    tris, of_tri = np.concatenate(tris), np.concatenate(of_tri)
    tlo, thi = tris.min(1), tris.max(1)
    size, mid, width = hi - lo, (lo + hi) / 2, hi[:, 0].max() - lo[:, 0].min()

    shaped = (~fixed & ~sheer & (size[:, 0] >= max(MIN_SPAN, 0.5 * width)) & (size[:, 1] <= MAX_DEEP) & (size[:, 2] <= MAX_CHORD)
              & (np.abs(mid[:, 0]) <= 0.05) & (mid[:, 2] * f <= rear_z + AHEAD) & (lo[:, 1] >= hub_y))
    over = lambda i: ((thi[:, 0] >= lo[i, 0]) & (tlo[:, 0] <= hi[i, 0])         # triangles above or below piece i
                      & (thi[:, 2] >= lo[i, 2]) & (tlo[:, 2] <= hi[i, 2]))
    blades, floor = [], np.inf
    for i in np.flatnonzero(shaped):
        clear, under = _stands_clear(tris[of_tri == i], tris[over(i) & (of_tri != i)])
        if clear:
            blades.append(int(i))
            floor = min(floor, under)
    if not blades:
        return None

    # everything loose that reaches from the blades down to the body: it has to touch what is already taken, and
    # stay within the blades' outline, so a badge lying on the boot between the uprights is left alone
    rlo = lo[blades].min(0) - (0.03, 0, 0.15)
    rhi = hi[blades].max(0) + (0.03, 0.03, 0.15)
    rlo[1] = min(rlo[1], floor) - 0.10                           # the feet of the uprights reach into the boot lid
    free = (lo >= rlo).all(1) & (hi <= rhi).all(1)
    free[blades] = False
    # the uprights may stand on a loose panel of the deck (a pop-up spoiler, a grille): that is bodywork, and taking
    # it leaves a hole. A bar that ties the uprights together is as wide, but has air under it
    no_blade = ~np.isin(of_tri, blades)
    for i in np.flatnonzero(free & ~fixed & (size[:, 0] >= PANEL) & (hi[:, 1] <= lo[blades, 1].min())):
        free[i] = _stands_clear(tris[of_tri == i], tris[over(i) & no_blade & (of_tri != i)])[0]
    taken, new, kept = list(blades), list(blades), []
    while new:
        i = new.pop()
        touch = np.flatnonzero(free & (lo <= hi[i] + 0.01).all(1) & (hi >= lo[i] - 0.01).all(1))
        free[touch] = False
        kept += [names[k] for k in dict.fromkeys(mesh[touch[fixed[touch]]]) if names[k] not in kept]
        new += touch[~fixed[touch]].tolist()
        taken += touch[~fixed[touch]].tolist()
    boxes = [(lo[i] - GROW, hi[i] + GROW) for i in taken]
    return StockWing(boxes, len(blades), len(taken), float(size[blades, 0].max()), kept)


def remove(m, boxes):
    """Delete every loose piece that lies wholly inside the boxes: each of its corners and the middle of each of
    its triangles is in one box or another, so a strip that only starts in one box and ends in the next stays.
    Returns how many triangles went."""
    if not boxes:
        return 0
    los, his = np.array([b[0] for b in boxes]), np.array([b[1] for b in boxes])
    gone = 0
    for n, w, parent, lamp, _ in list(body_meshes(m)):
        if lamp or parent is None:
            continue
        of_tri, lo, hi, p = islands(n, w)
        if (hi.max(0) < los.min(0)).any() or (lo.min(0) > his.max(0)).any() or unjoined(len(lo), len(of_tri)):
            continue
        boxed = lambda q: ((q[:, None] >= los[None]) & (q[:, None] <= his[None])).all(2).any(1)    # in any of the boxes
        tri = n.idx.reshape(-1, 3).astype(np.int64)
        whole = np.ones(len(lo), bool)
        np.logical_and.at(whole, of_tri, boxed(p)[tri].all(1) & boxed(p[tri].mean(1)))
        kill = whole[of_tri]
        if not kill.any():
            continue
        gone += int(kill.sum())
        if kill.all():
            parent.children = [c for c in parent.children if c is not n]
            continue
        used, local = np.unique(tri[~kill], return_inverse=True)
        n.verts, n.idx = n.verts[used], local.astype('<u2').ravel()
        vlo, vhi = n.verts['pos'].min(0), n.verts['pos'].max(0)
        n.center = ((vlo + vhi) / 2).astype('f4')
        n.radius = float(np.linalg.norm(n.verts['pos'] - n.center, axis=1).max())
    return gone
