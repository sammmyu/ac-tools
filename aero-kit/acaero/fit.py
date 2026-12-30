"""What the part generators need to know about a car, worked out once from its main model.

Everything inside CarFit.soup is in the "car frame": Y up and +Z the front whichever way the model faces
(a model that faces -Z is turned half a turn about Y on the way in; CarFit.rot turns points back).
"""
from dataclasses import dataclass, field

import numpy as np

# AERO_KIT: a kit this tool already put on the car is never fitted against
SKIP_PREFIX = ('COCKPIT', 'STEER', 'WHEEL', 'SUSP', 'DISC', 'WIPER', 'DAMAGE', 'DRIVER', 'RIM', 'TYRE', 'AERO_KIT')
CELL = 0.02


def visible_meshes(m):
    for n, w, path in m.root.walk():
        if n.cls == 2 and n.renderable and n.active and all(a.active for a in path):
            yield n, w, path


class Soup:
    """Triangle soup of the exterior body with a ray caster.

    Rays along an axis look their candidates up in a 2D grid across that axis; level rays use height bins;
    anything else tests every triangle.
    """

    def __init__(self, tris, glass, owner, names, skipped):
        self.T, self.glass, self.owner, self.names, self.skipped = tris, glass, owner, names, skipped
        self.e1, self.e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
        nrm = np.cross(self.e1, self.e2)
        self.n = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        self.lo, self.hi = tris.min(1), tris.max(1)
        self.origin = self.lo.min(0)
        self.grids = {}

    def grid(self, axes):
        """Triangles overlapping each CELL-sized cell over the given axes, as (cells per axis, tri index, start)."""
        if axes not in self.grids:
            ax = list(axes)
            i0 = np.floor((self.lo[:, ax] - self.origin[ax]) / CELL).astype(np.int64)
            i1 = np.floor((self.hi[:, ax] - self.origin[ax]) / CELL).astype(np.int64)
            shape = i1.max(0) + 1
            n = i1 - i0 + 1
            count = n.prod(1)
            tri = np.repeat(np.arange(len(self.T)), count)
            k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)   # position within its triangle
            cell = np.repeat(i0[:, 0], count) + k % np.repeat(n[:, 0], count)
            if len(ax) == 2:
                cell = cell * shape[1] + np.repeat(i0[:, 1], count) + k // np.repeat(n[:, 0], count)
            order = np.argsort(cell, kind='stable')
            start = np.searchsorted(cell[order], np.arange(shape.prod() + 1))
            self.grids[axes] = shape, tri[order], start
        return self.grids[axes]

    def candidates(self, o, d):
        moving = np.abs(d) > 1e-9
        if moving.sum() == 1:
            axes = tuple(int(a) for a in np.flatnonzero(~moving))
        elif not moving[1]:
            axes = (1,)
        else:
            return np.arange(len(self.T))
        shape, tri, start = self.grid(axes)
        c = np.floor((o[list(axes)] - self.origin[list(axes)]) / CELL).astype(np.int64)
        if (c < 0).any() or (c >= shape).any():
            return tri[:0]
        cell = c[0] * shape[1] + c[1] if len(axes) == 2 else c[0]
        return tri[start[cell]:start[cell + 1]]

    def cast(self, o, d, solid_only=False):
        """Nearest hit of the ray o + t*d: (point, normal turned to face the ray's origin, triangle) or None."""
        o, d = np.asarray(o, 'f8'), np.asarray(d, 'f8')
        ii = self.candidates(o, d)
        if solid_only:
            ii = ii[~self.glass[ii]]
        if not len(ii):
            return None
        e1, e2 = self.e1[ii], self.e2[ii]
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-14
        inv = 1 / np.where(ok, det, 1)
        s = o - self.T[ii, 0]
        u = (s * p).sum(1) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = (e2 * q).sum(1) * inv
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6)
        if not hit.any():
            return None
        j = np.flatnonzero(hit)[np.argmin(t[hit])]
        n = self.n[ii[j]]
        return o + t[j] * d, (-n if n @ d > 0 else n), int(ii[j])

    def sample(self, mask, spacing):
        """Points spread over the selected triangles roughly `spacing` apart, corners included."""
        T = self.T[mask]
        n = np.clip(np.ceil(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(1) / spacing).astype(int), 1, 40)
        out = []
        for k in np.unique(n):
            i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
            inside = i + j <= k
            u, v = i[inside] / k, j[inside] / k
            t = T[n == k]
            out.append((t[:, None, 0] * (1 - u - v)[None, :, None] + t[:, None, 1] * u[None, :, None]
                        + t[:, None, 2] * v[None, :, None]).reshape(-1, 3))
        return np.concatenate(out) if out else np.zeros((0, 3))


@dataclass
class CarFit:
    front_sign: float           # +1 when the model's front is +Z
    rot: np.ndarray             # multiply a car-frame point or normal by this to get model space (and back)
    wheels: dict                # WHEEL_* node name -> hub position, model space
    bbox: tuple                 # (min xyz, max xyz) of every visible mesh, model space
    front_axle_z: float         # car frame from here down
    rear_axle_z: float
    tyre_r: float
    ground_y: float             # the road under the tyres: models do not all stand on y = 0
    half_track: float
    soup: Soup
    cache: dict = field(default_factory=dict)   # car-dependent results the generators keep between rebuilds


def analyse(m, exclude=()):
    """Read the body shell, wheels and facing out of a car's main model. `exclude` adds node-name prefixes
    (case-insensitive) to the parts that are never fitted against."""
    skip = SKIP_PREFIX + tuple(e.upper() for e in exclude)
    wheels = {n.name: w[3, :3].copy() for n, w, _ in m.root.walk() if n.cls == 1 and n.name.startswith('WHEEL_')}
    front = [p[2] for n, p in wheels.items() if n.endswith('F')]
    rear = [p[2] for n, p in wheels.items() if n.endswith('R')]
    assert front and rear, f'need WHEEL_LF/RF/LR/RR nodes to find the front of the car, found {sorted(wheels)}'
    f = 1.0 if np.mean(front) > np.mean(rear) else -1.0
    rot = np.array([f, 1, f])

    tris, owner, glass, names, skipped = [], [], [], [], []
    lo, hi, tyre_r = np.full(3, np.inf), np.full(3, -np.inf), {}
    hubs = np.array(list(wheels.values()))
    for n, w, path in visible_meshes(m):
        if not len(n.verts) or not len(n.idx):
            continue
        p = n.verts['pos'].astype('f8') @ w[:3, :3] + w[3, :3]
        lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
        chain = [a.name.upper() for a in path + (n,)]
        if any(a.startswith(('WHEEL_', 'TYRE')) for a in chain):
            # the tyre is whatever reaches furthest from the hub; the percentile shrugs off a stray vertex
            i = int(np.argmin(np.abs(hubs[:, [0, 2]] - p[:, [0, 2]].mean(0)).sum(1)))
            reach = np.percentile(np.hypot(p[:, 1] - hubs[i, 1], p[:, 2] - hubs[i, 2]), 99)
            tyre_r[i] = max(tyre_r.get(i, 0.0), float(reach))
        if any(a.startswith(skip) for a in chain):
            continue
        mat = m.materials[n.material]
        is_glass = 'glass' in mat.name.lower() or 'vetro' in mat.name.lower() or mat.shader == 'ksWindscreen'
        if (n.flags[2] or mat.blend) and not is_glass:
            skipped.append(n.name)                              # see-through but not glass: a decal or stencil layer
            continue
        count = len(n.idx) // 3
        tris.append((p * rot)[n.idx.reshape(-1, 3).astype(int)])
        glass += [is_glass] * count
        owner += [len(names)] * count
        names.append(f'{n.name} [{mat.name}]')
    assert tris, 'no exterior body meshes left to fit against'
    soup = Soup(np.concatenate(tris), np.array(glass), np.array(owner), names, skipped)
    for axes in ((0, 2), (1, 2), (1,)):                         # rays cast down/up, sideways and level
        soup.grid(axes)
    hub_y = float(hubs[:, 1].mean())
    radius = float(np.median(list(tyre_r.values()))) if tyre_r else hub_y    # no wheel meshes: take it the car stands on y = 0
    return CarFit(front_sign=f, rot=rot, wheels=wheels, bbox=(lo, hi),
                  front_axle_z=float(np.mean(front) * f), rear_axle_z=float(np.mean(rear) * f),
                  tyre_r=radius, ground_y=hub_y - radius,
                  half_track=float(np.mean([abs(p[0]) for p in wheels.values()])), soup=soup)
