"""Mesh building for wheels: flat plates cut by a distance field, and profiles turned about the axle.

Wheel frame: u right and v up as seen from outside the car, h along the axle towards the viewer; metres.
A distance field is a function of points (n,2) that is positive inside the metal. A surface is (pos (n,3), tri (m,3)),
wound anticlockwise as seen from the side it faces.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import Delaunay, cKDTree


def smax(k, *ds):
    """Smooth union of distance fields: k is about the radius of the fillet where two of them meet."""
    d = np.stack(ds)
    top = d.max(0)
    return top + k * np.log(np.exp((d - top) / k).sum(0))


def capsules(p, angles, a, b, hw):
    """Distance field of straight bars from a to b (each (radial, sideways)), turned to every angle given.
    hw(t) is the half width along the bar, t from 0 at a to 1 at b. Returns one row per bar."""
    a, b = np.asarray(a, 'f8'), np.asarray(b, 'f8')
    ab = b - a
    out = []
    for t in angles:
        c, s = np.cos(t), np.sin(t)
        q = np.c_[p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c] - a
        f = np.clip(q @ ab / (ab @ ab), 0, 1)
        out.append(hw(f) - np.linalg.norm(q - f[:, None] * ab, axis=1))
    return np.stack(out)


def gradient(sd, p, e=2e-5):
    g = np.c_[sd(p + [e, 0]) - sd(p - [e, 0]), sd(p + [0, e]) - sd(p - [0, e])] / (2 * e)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def project(sd, p, level, steps=6):
    for _ in range(steps):
        p = p - ((sd(p) - level)[:, None] * gradient(sd, p))
    return p


def contours(sd, radius, step, grid=0.0008):
    """Closed outlines of the metal, each (n,2) with the metal on its left. Points are `step` apart, closer in
    tight corners."""
    n = int(radius * 1.02 / grid)
    ax = np.arange(-n, n + 1) * grid + grid * 0.137         # off the symmetry axes, so no sample lands on the outline
    U, V = np.meshgrid(ax, ax, indexing='ij')
    D = sd(np.c_[U.ravel(), V.ravel()]).reshape(U.shape)
    S = D > 0
    links = {}

    def cross(i, j, k, l):
        f = D[i, j] / (D[i, j] - D[k, l])
        return (ax[i] + f * (ax[k] - ax[i]), ax[j] + f * (ax[l] - ax[j]))
    pts = {}
    code = S[:-1, :-1] * 1 + S[1:, :-1] * 2 + S[1:, 1:] * 4 + S[:-1, 1:] * 8
    # cell edges: 0 bottom, 1 right, 2 top, 3 left; each segment keeps the metal on its left
    table = {1: [(0, 3)], 2: [(1, 0)], 3: [(1, 3)], 4: [(2, 1)], 5: [(0, 3), (2, 1)], 6: [(2, 0)], 7: [(2, 3)], 8: [(3, 2)],
             9: [(0, 2)], 10: [(1, 0), (3, 2)], 11: [(1, 2)], 12: [(3, 1)], 13: [(0, 1)], 14: [(3, 0)]}
    for i, j in zip(*np.nonzero((code > 0) & (code < 15))):
        ends = [(i, j, i + 1, j), (i + 1, j, i + 1, j + 1), (i, j + 1, i + 1, j + 1), (i, j, i, j + 1)]
        for a, b in table[int(code[i, j])]:
            links[ends[a]] = ends[b]
            pts[ends[a]] = cross(*ends[a])
    loops = []
    while links:
        start = k = next(iter(links))
        loop = []
        while k in links:
            loop.append(pts[k])
            k = links.pop(k)
        assert k == start, 'outline does not close'
        loops.append(_resample(sd, np.array(loop), step))
    return loops


def _resample(sd, loop, step):
    loop = project(sd, loop, 0.0, 3)
    seg = np.roll(loop, -1, 0) - loop
    ds = np.linalg.norm(seg, axis=1)
    keep = ds > 1e-6
    loop, seg = loop[keep], (np.roll(loop[keep], -1, 0) - loop[keep])
    ds = np.linalg.norm(seg, axis=1)
    g = gradient(sd, loop)
    turn = np.linalg.norm(np.roll(g, -3, 0) - np.roll(g, 3, 0), axis=1) / np.maximum(
        sum(np.roll(ds, k) for k in range(-3, 3)), 1e-9)                                    # curvature, 1/m
    want = np.maximum(1 / step, turn / 0.42)                                                # points per metre
    s = np.r_[0, np.cumsum(ds * np.minimum(want, 3.5 / step))]
    n = max(8, int(round(s[-1])))
    at = np.linspace(0, s[-1], n, endpoint=False)
    closed = np.vstack([loop, loop[:1]])
    return project(sd, np.c_[np.interp(at, s, closed[:, 0]), np.interp(at, s, closed[:, 1])], 0.0, 3)


def fill(rings, sd, level, spacing, extra=None):
    """Triangles over the metal inside `rings` (outlines at the given level), with points scattered through it.
    Returns (points, triangles); the rings' points come first, in order."""
    edge = np.vstack(rings)
    lo, hi = edge.min(0), edge.max(0)
    inner = [] if extra is None else [extra[sd(extra) > level + 0.25 * spacing]]
    if spacing:
        a, b = np.meshgrid(np.arange(lo[0], hi[0], spacing), np.arange(lo[1], hi[1], spacing * 0.866), indexing='ij')
        a = a + (np.arange(a.shape[1]) % 2) * spacing / 2
        g = np.c_[a.ravel(), b.ravel()]
        g = g[sd(g) > level + 0.45 * spacing]
        g = g[cKDTree(np.vstack([edge, *inner])).query(g)[0] > 0.55 * spacing]
        inner.append(g)
    p = np.vstack([edge, *inner])
    tri = Delaunay(p).simplices
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri = np.where(area[:, None] < 0, tri[:, ::-1], tri)
    tri = tri[(sd((a + b + c) / 3) > level) & (np.abs(area) > 1e-12)]
    # a triangle joining three points of one outline can lie just outside it: those have an edge midpoint off the metal
    mids = np.stack([sd((p[tri[:, i]] + p[tri[:, (i + 1) % 3]]) / 2) for i in range(3)])
    return p, tri[mids.min(0) > level - 0.0012]


def strip(rows, closed=True):
    """Quads between successive rows (k,n,3) of points, closed round n. Faces left of the row direction going down."""
    k, n = rows.shape[:2]
    i = np.arange(k * n).reshape(k, n)
    j = np.roll(i, -1, 1) if closed else i[:, 1:]
    i = i if closed else i[:, :-1]
    a, b, c, d = i[:-1].ravel(), j[:-1].ravel(), i[1:].ravel(), j[1:].ravel()
    return rows.reshape(-1, 3), np.concatenate([np.c_[a, c, b], np.c_[b, c, d]])


def plate(sd, radius, front, wall_to, back=None, step=0.0025, spacing=0.0035, round_=0.002, rings=3, draft=0.0,
          extra=None):
    """A plate cut out by sd: its front, rounded edges, walls, and back if one is given.

    front(p), back(p): height there. wall_to(p): how far back the wall goes from each outline point.
    """
    loops, out, tops = contours(sd, radius, step), [], []
    for loop in loops:
        rows = []
        for f in np.linspace(0, 1, rings) ** 1.5 if rings > 1 else [0.0]:      # from the edge in over the rounding
            q = project(sd, loop + gradient(sd, loop) * f * round_, f * round_, 2) if f else loop
            rows.append(np.c_[q, front(q) - (round_ - np.sqrt(max(round_ ** 2 - (round_ * (1 - f)) ** 2, 0)) if rings > 1 else 0)])
        tops.append(rows[-1][:, :2])
        n, zb = gradient(sd, loop), wall_to(loop)
        z0 = rows[0][:, 2]
        down = [np.c_[loop - n * draft * f, z0 + (zb - z0) * f] for f in ((0.5, 1.0) if rings > 1 else (1.0,))]
        out.append(strip(np.stack(rows[::-1] + down)))
    p, tri = fill(tops, sd, round_ if rings > 1 else 0.0, spacing, extra)
    out.append((np.c_[p, front(p)], tri))
    if back is not None:
        wide = lambda q: sd(q) + draft
        edge = [loop - gradient(sd, loop) * draft for loop in loops]
        p, tri = fill(edge, wide, 0.0, spacing * 2)
        out.append((np.c_[p, back(p)], tri[:, ::-1]))
    return merge(out)


def revolve(profile, n, phase=0.0):
    """Turn (h, r) points about the axle. Faces the side on the left of the direction the points run in when h
    is drawn to the right and r up... seen the usual way: a profile running outwards along a flat face looks at +h."""
    prof = np.asarray(profile, 'f8')
    a = phase + np.arange(n) * 2 * np.pi / n
    rows = np.stack([np.c_[r * np.cos(a), r * np.sin(a), np.full(n, h)] for h, r in prof])
    p, t = strip(rows)
    return p, t


def patch(profile, a0, a1, n):
    """Part of a turned profile between two angles, with uv: u along the angle, v along the profile."""
    prof = np.asarray(profile, 'f8')
    a = np.linspace(a0, a1, n)
    rows = np.stack([np.c_[r * np.cos(a), r * np.sin(a), np.full(n, h)] for h, r in prof])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(np.linspace(0, 1, n)[None, :], (s / s[-1])[:, None]), -1).reshape(-1, 2)
    return *strip(rows, closed=False), uv


def prism(centre, h0, h1, r, sides, phase=0.0, chamfer=0.0015, dome=0.0):
    """A bolt head or nut standing on a face from h0 up to h1."""
    prof = [(h0, r), (h1 - chamfer, r), (h1, r - chamfer), (h1 + dome, 1e-5)]
    p, t = revolve(prof[::-1], sides, phase)
    return p + [*centre, 0], t


def lettering(text, width, height, font, slant=0.0, step=.0007):
    """Words cut out as flat shapes, centred on the origin and stretched to the size given: (points (n,2), tri)."""
    try:
        f = ImageFont.truetype(font, 200)
    except OSError:
        f = ImageFont.load_default(200)
    x0, y0, x1, y1 = f.getbbox(text)
    lean, pad = int(slant * (y1 - y0)), 24
    im = Image.new('L', (x1 - x0 + lean + 2 * pad, y1 - y0 + 2 * pad))
    ImageDraw.Draw(im).text((pad - x0, pad - y0), text, font=f, fill=255)
    if lean:
        im = im.transform(im.size, Image.AFFINE, (1, slant, -lean - slant * pad, 0, 1, 0), Image.BICUBIC)
    nx, ny = (round(k / .00005) for k in (width, height))       # twenty samples a millimetre
    im = im.crop((pad, pad, im.size[0] - pad, im.size[1] - pad)).resize((nx, ny), Image.LANCZOS)
    on = np.pad(np.asarray(im) > 127, 12)
    d = (distance_transform_edt(on) - distance_transform_edt(~on)) * .00005
    d = gaussian_filter(d, 1.0)
    cx, cy = (on.shape[1] - 1) / 2, (on.shape[0] - 1) / 2

    def sd(p):
        return map_coordinates(d, [cy - p[:, 1] / .00005, cx + p[:, 0] / .00005], order=1, mode='nearest')
    return fill(contours(sd, width / 2 + .0004, step, .00018), sd, 0.0, 0)


def merge(parts):
    pos, tri, n = [], [], 0
    for p, t in parts:
        pos.append(p)
        tri.append(t + n)
        n += len(p)
    return np.vstack(pos), np.vstack(tri)


def shade(pos, tri, crease=38.0, tol=2e-6):
    """Weld, then give every corner a normal averaged over the faces around it that turn less than the crease.
    Returns (pos, normal, tri) with vertices split only where the normals differ."""
    _, first, same = np.unique(np.round(pos / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    pos, tri = pos[first], same.ravel()[tri]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    size = np.linalg.norm(fn, axis=1)
    tri, fn, size = tri[size > 1e-13], fn[size > 1e-13], size[size > 1e-13]
    unit = fn / size[:, None]
    # corner angle weights, so a fan of slivers does not pull the normal
    corner_v, corner_f = tri.ravel(), np.repeat(np.arange(len(tri)), 3)
    e1 = pos[np.roll(tri, -1, 1)] - pos[tri]
    e2 = pos[np.roll(tri, 1, 1)] - pos[tri]
    cosw = (e1 * e2).sum(2) / np.maximum(np.linalg.norm(e1, axis=2) * np.linalg.norm(e2, axis=2), 1e-15)
    weight = np.arccos(np.clip(cosw, -1, 1)).ravel()
    order = np.argsort(corner_v, kind='stable')
    start = np.searchsorted(corner_v[order], np.arange(len(pos) + 1))
    count = np.diff(start)
    nrm, limit = np.zeros((len(corner_v), 3)), np.cos(np.radians(crease))
    for k in np.unique(count):                                  # every vertex with k corners at once
        if k == 0:
            continue
        c = order[start[:-1][count == k][:, None] + np.arange(k)]
        un = unit[corner_f[c]]
        near = np.einsum('vid,vjd->vij', un, un) > limit
        nrm[c] = np.einsum('vij,vj,vjd->vid', near, weight[c], un)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    key = np.c_[corner_v, np.round(nrm * 200).astype(np.int64)]
    _, first, same = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return pos[corner_v[first]], nrm[first], same.reshape(-1, 3)
