"""Generate the wing, splitter, canards and floor for a car and place them on its body.

Generators work in the car frame (see fit.py) on (pos, normal, uv, tri) chunks; the result is turned back
into model space as PartMesh. Anything that depends only on the car is kept in CarFit.cache so that moving a
slider repeats only the cheap part.
"""
from dataclasses import dataclass, field

import numpy as np

from .kit import FLOOR_REARS, SPLITTER_UNDERSIDES, Anchor, Kit, PartMesh

UV_PER_M = 80.0     # the carbon texture holds two weave repeats: 80 tiles/m is a 6 mm twill (3 mm tows)
UP = np.array([0.0, 1.0, 0.0])


class FitError(Exception):
    """A part cannot be placed on this car; the message says why in plain words."""


@dataclass
class Parts:
    meshes: list = field(default_factory=list)      # PartMesh, model space
    anchors: dict = field(default_factory=dict)     # kind -> Anchor, only for parts that were built
    log: dict = field(default_factory=dict)         # fit diagnostics per part
    problems: list = field(default_factory=list)    # why a part, or a piece of one, could not be placed


# ------------------------------------------------------------------ mesh primitives

def grid_patch(P, flip=False):
    """Smooth-shaded quad grid P[M,N,3] -> (pos, normal, uv, tri). Normal = cross(d/di, d/dj), or its negative."""
    M, N = P.shape[:2]
    idx = np.arange(M * N).reshape(M, N)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    if flip:
        tri = tri[:, ::-1]
    p = P.reshape(-1, 3)
    fn = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    vn = np.zeros_like(p)
    for k in range(3):
        np.add.at(vn, tri[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    # uv is distance along each grid direction, so the weave has the same size on every part
    du = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[M // 2], axis=0), axis=1))]
    dv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, N // 2], axis=0), axis=1))]
    uv = np.stack(np.broadcast_arrays(du[None, :], dv[:, None]), -1).reshape(-1, 2) * UV_PER_M
    return p, vn, uv, tri


def thick_surface(P, t, normal=None):
    """Closed solid from a mid-surface grid: two skins offset +-t/2 and four edge strips."""
    n = grid_patch(P)[1].reshape(P.shape)
    if normal is not None:                                      # flat plate: also survives degenerate quads
        n = np.broadcast_to(np.asarray(normal, 'f8'), P.shape)
    top, bot = P + n * t / 2, P - n * t / 2
    chunks = [grid_patch(top), grid_patch(bot, flip=True)]
    if (chunks[0][1] * n.reshape(-1, 3)).sum() < 0:
        chunks = [grid_patch(top, flip=True), grid_patch(bot)]
    if normal is not None:
        chunks = [(chunks[0][0], n.reshape(-1, 3).copy(), *chunks[0][2:]),
                  (chunks[1][0], -n.reshape(-1, 3), *chunks[1][2:])]
    centre = P.reshape(-1, 3).mean(0)
    for sl in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
        E = np.stack([top[sl], bot[sl]])
        edge = grid_patch(E)
        if edge[1].mean(0) @ (E.reshape(-1, 3).mean(0) - centre) < 0:
            edge = grid_patch(E, flip=True)
        chunks.append(edge)
    return chunks


def naca4(m, p, t, n=24):
    """Upper surface, lower surface and camber line (in chords) at cosine-spaced stations, LE -> TE."""
    x = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    yt = 5 * t * (.2969 * np.sqrt(x) - .1260 * x - .3516 * x ** 2 + .2843 * x ** 3 - .1036 * x ** 4)
    yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
    return x, yc + yt, yc - yt, yc


def smooth(y, x, width):
    """Gaussian smoothing on a uniform grid, edges clamped."""
    sig = width / (x[1] - x[0])
    r = int(3 * sig) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    return np.convolve(np.pad(y, r, mode='edge'), k / k.sum(), mode='valid')


# ------------------------------------------------------------------ rear wing

def boot_deck(fit):
    """(tail z, deck rear edge z, deck front edge z, body the deck belongs to): from the tail forward, the
    first run of near-level top surface on the centreline that is not glass."""
    if 'deck' not in fit.cache:
        soup = fit.soup
        rear_z = float(soup.lo[:, 2].min())
        rows = []
        for z in np.arange(rear_z, rear_z + 1.6, 0.01):
            h = soup.cast((0.0, 3.0, z), (0, -1, 0))
            if h:
                rows.append((z, h[0][1], h[1][1], bool(soup.glass[h[2]]), soup.owner[h[2]]))
        found = None
        if len(rows) > 8:
            prof = np.array(rows)
            z, y, ny, glass = prof[:, 0], prof[:, 1], prof[:, 2], prof[:, 3] > 0
            level = (ny > np.cos(np.radians(20))) & ~glass & (y - fit.ground_y > 0.6 * (y.max() - fit.ground_y))
            i0 = next((i for i in range(len(z) - 5) if level[i:i + 5].all()), None)
            if i0 is not None:
                i1 = next((i for i in range(i0, len(z) - 3) if not level[i:i + 3].any()), len(z) - 1)
                found = rear_z, float(z[i0]), float(z[i1]), soup.names[int(prof[i0, 4])]
        fit.cache['deck'] = found
    if fit.cache['deck'] is None:
        raise FitError('no level boot deck behind the rear window to stand a wing on (hatchback, or a wing is already there)')
    return fit.cache['deck']


def flat_solid(P, t, normal):
    """thick_surface for a flat plate of any outline, such as a hooked band: each edge strip is turned to face
    away from the row of the grid next to it, where thick_surface looks at the centre of the whole grid."""
    n = np.asarray(normal, 'f8')
    top, bot = P + n * t / 2, P - n * t / 2
    chunks = []
    for S, s in ((top, 1.0), (bot, -1.0)):
        p, vn, uv, tri = grid_patch(S)
        if vn.sum(0) @ n * s < 0:
            tri = tri[:, ::-1]
        chunks.append((p, np.broadcast_to(n * s, p.shape).copy(), uv, tri))
    for sl, inner in ((np.s_[0, :], np.s_[1, :]), (np.s_[-1, :], np.s_[-2, :]), (np.s_[:, 0], np.s_[:, 1]), (np.s_[:, -1], np.s_[:, -2])):
        E = np.stack([top[sl], bot[sl]])
        edge = grid_patch(E)
        if (edge[1] * np.tile(P[sl] - P[inner], (2, 1))).sum() < 0:
            edge = grid_patch(E, flip=True)
        chunks.append(edge)
    return chunks


def blade(place, xs, up, lo, half, closed):
    """One wing element: the skin, with its tips capped when no endplate is there to swallow them.
    Returns (chunks, section outline z, y)."""
    # skin: TE -> LE along the pressure (top) side, then LE -> TE along the suction side
    lz, ly = place(np.r_[xs[::-1], xs[1:]], np.r_[lo[::-1], up[1:]])
    P = np.stack([np.stack([np.full_like(lz, x), ly, lz], 1) for x in (half, 0.0, -half)], 1)
    skin = grid_patch(P)
    if ((skin[0] - P.reshape(-1, 3).mean(0)) * skin[1]).sum(1).mean() < 0:
        skin = grid_patch(P, flip=True)
    chunks = [skin]
    if closed:
        n = len(xs)
        for sx in (1.0, -1.0):                                  # tip caps: the pressure side joined to the suction side
            C = np.stack([P[n - 1::-1, 1], P[n - 1:, 1]]) * (0, 1, 1) + (sx * half, 0, 0)
            p, vn, uv, tri = grid_patch(C)
            if vn[:, 0].sum() * sx < 0:
                tri = tri[:, ::-1]
            chunks.append((p, np.broadcast_to((sx, 0.0, 0.0), p.shape).copy(), uv, tri))
    return chunks, lz, ly


def endplate_grid(style, zf, zfb, zr, yb, yt, ytf, y_pivot):
    """Outline of an endplate as a grid of (z, y) points: top row front to rear, then the bottom row."""
    if style == 'rect':
        return np.array([[[zf, ytf], [zr, yt]], [[zfb, yb], [zr, yb]]])
    if style == 'cut':                                          # the rear lower corner comes off on a diagonal
        zc = zr + 0.45 * (zf - zr)
        return np.array([[[zf, ytf], [zc, ytf + (yt - ytf) * (zf - zc) / (zf - zr)], [zr, yt]],
                         [[zfb, yb], [zc, yb], [zr, yb + 0.55 * (yt - yb)]]])
    if style == 'swept':                                        # raked back about the blade, leading top corner chamfered
        g = np.array([[[zf, yt - 0.25 * (yt - yb)], [zf - 0.20 * (zf - zr), yt], [zr, yt]],
                      [[zf, yb], [(zf + zr) / 2, yb], [zr, yb]]])
        g[..., 0] -= np.tan(np.radians(22)) * (g[..., 1] - y_pivot)
        return g
    raise FitError(f'unknown endplate style {style!r}')


def swan_neck(soup, q, sx, ux, z_foot, place, lands):
    """A plate that stands on the boot, sweeps up past the front of the leading edge and lies down onto the top
    of the blade, leaving the suction side clean. Its two edges are the blade's own outline pushed outward:
    the inner one by the clearance, shrinking to nothing where the neck lands; the outer one by the height of
    the neck. Each runs straight from the foot until it touches its curve. Returns (chunks, foot heights)."""
    c, L, clear = q.chord, q.upright_len, 0.025
    rise = max(0.02, 0.15 * c)                                  # how far the neck stands above the top skin
    front = max(clear + max(0.022, 0.08 * c), rise)             # and how far its outer edge passes ahead of the nose
    s_on, s_end, s_top = 0.225, 0.475, 0.05                     # chord stations: lands, ends, is over the nose
    xs, up, lo, _ = naca4(q.camber, 0.4, q.thickness, 80)
    top = np.r_[xs[xs < s_end - 1e-3], s_end]
    z, y = place(np.r_[xs[:0:-1], top], np.r_[up[:0:-1], np.interp(top, xs, lo)])   # under the blade forwards, then back over it
    s = np.r_[np.zeros(len(xs) - 1), top]
    tz, ty = np.gradient(z), np.gradient(y)
    out = np.stack([ty, -tz], 1) / np.hypot(tz, ty)[:, None]

    def ease(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    near = min(clear, 0.35 * rise)
    g = np.where(s < s_top, near + (clear - near) * (1 - ease(s / s_top)), near * (1 - ease((s - s_top) / (s_on - s_top))))
    G = np.where(s < s_top, rise + (front - rise) * (1 - ease(s / s_top)), rise * (1 - ease((s - s_top) / (s_end - s_top))))
    inner = np.stack([z, y], 1) + out * (g - 0.006 * ease((s - s_on) / 0.05))[:, None]      # ends buried in the blade
    outer = np.stack([z, y], 1) + out * (G - 0.003 * ease((s - s_top) / (s_end - s_top)))[:, None]

    feet = []
    for zf in (z_foot + L / 2, z_foot, z_foot - L / 2):
        h = soup.cast((sx * ux, 3, zf), (0, -1, 0), solid_only=True)
        if h is None:
            raise FitError('a wing upright hangs off the edge of the boot: move the wing forward or narrow the uprights')
        feet.append(h[0][1] - 0.006)                            # sunk 6 mm so no daylight shows under the foot
        lands.add(soup.names[soup.owner[h[2]]])

    def touch(foot, curve, ok):
        """Where a string pulled tight from the foot round the front of the curve first touches it."""
        d = curve - foot
        lean = np.where(ok, np.arctan2(d[:, 0], d[:, 1]), -np.inf)
        return int(np.argmax(lean))

    foot_out, foot_in = np.array([z_foot + L / 2, feet[0]]), np.array([z_foot - L / 2, feet[2]])
    wrap = s <= s_top
    i = touch(foot_in, inner, wrap)
    j = touch(foot_out, outer, wrap & (outer[:, 1] > feet[0] + 0.02))
    if inner[i, 1] < feet[2] + 0.02 or outer[j, 1] < feet[0] + 0.02:
        raise FitError('the wing sits too low for swan neck mounts here: raise it or move the mounts forward')

    def spread(line, n):
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        return np.stack([np.interp(np.linspace(0, d[-1], n), d, line[:, k]) for k in (0, 1)], 1)

    m = max(i, j)                                               # from here on both edges follow their curves
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(outer[m:], axis=0).T))]
    keep = m + np.unique(np.searchsorted(d, np.linspace(0, d[-1], 17)[1:]))
    edge_in = np.concatenate([spread(np.concatenate([[foot_in], inner[i:m + 1]]), 7), inner[keep]])
    edge_out = np.concatenate([spread(np.concatenate([[foot_out], outer[j:m + 1]]), 7), outer[keep]])
    mid = (edge_in + edge_out) / 2
    mid[0, 1] = feet[1]
    P = np.stack([np.concatenate([np.full((len(e), 1), sx * ux), e[:, ::-1]], 1) for e in (edge_out, mid, edge_in)])
    return flat_solid(P, q.plate_t * 1.5, (1.0, 0.0, 0.0)), feet


def build_wing(fit, q, log):
    soup = fit.soup
    rear_z, deck_rear, deck_front, deck_node = boot_deck(fit)
    ux = q.upright_spacing / 2
    z_anchor = deck_rear + 0.05 + q.upright_len / 2 + q.fore_aft     # uprights stand on the rear of the deck
    h = soup.cast((ux, 3, z_anchor), (0, -1, 0), solid_only=True)
    if h is None:
        raise FitError('the wing uprights miss the body: bring them closer together or move the wing')
    y_boot = h[0][1]
    c, a = q.chord, np.radians(q.angle)
    xs, up, lo, cam = naca4(q.camber, 0.4, q.thickness)
    z_wing, y_wing = z_anchor - 0.02, y_boot + q.height
    swan, dual, plated = q.mount == 'swan', q.elements >= 2, q.endplate != 'none'
    if q.mount not in ('standard', 'swan'):
        raise FitError(f'unknown wing mount style {q.mount!r}')

    def section(z0, y0, chord, angle, pivot):
        def place(s, hgt):
            """Section coordinates (chords from the LE, height with + on the suction side = down) -> (z, y)."""
            zz, yy = (pivot - s) * chord, -hgt * chord          # LE forward, section inverted
            ca, sa = np.cos(angle), np.sin(angle)               # nose down about the pivot
            return z0 + zz * ca + yy * sa, y0 - zz * sa + yy * ca
        return place

    place = section(z_wing, y_wing, c, a, 0.5)                  # the main blade turns about mid chord
    half = q.span / 2
    chunks, lz, ly = blade(place, xs, up, lo, half, not plated)
    all_z, all_y = lz, ly
    qz, qy = place(0.25, 0.0)                                   # lift acts at the quarter chord
    chord = c
    if dual:
        # the flap: its nose just above the main blade's trailing edge, overlapping it a little, a slot between
        cf = q.flap_chord * c
        fz, fy = place(1 - 0.03, float(np.interp(1 - 0.03, xs, lo)))
        place_f = section(fz, fy + max(0.010, 0.035 * c), cf, a + np.radians(q.flap_angle), 0.0)
        more, fz, fy = blade(place_f, xs, up, lo, half, not plated)
        chunks += more
        all_z, all_y = np.r_[lz, fz], np.r_[ly, fy]
        fqz, fqy = place_f(0.25, 0.0)
        qz, qy, chord = (qz * c + fqz * cf) / (c + cf), (qy * c + fqy * cf) / (c + cf), c + cf

    if plated:
        # endplates: flat plates that swallow the open ends of the wing, grown where an element would poke out
        yc, L, H = y_wing - 0.25 * q.endplate_h, q.endplate_len / 2, q.endplate_h / 2
        Lf = all_z.max() - z_wing + 0.02 if all_z.max() > z_wing + L - 0.01 else L
        zr = all_z.min() - 0.02 if all_z.min() < z_wing - L + 0.01 else z_wing - L
        yt = all_y.max() + 0.015 if all_y.max() > yc + H - 0.01 else yc + H
        yb = all_y.min() - 0.015 if all_y.min() < yc - H + 0.01 else yc - H
        quad = endplate_grid(q.endplate, z_wing + Lf, z_wing + Lf * 0.8, zr, yb, yt, yc + H * 0.55, y_wing)
        for sx in (1, -1):
            E = np.concatenate([np.full(quad.shape[:2] + (1,), sx * (half + q.plate_t / 2)), quad[..., ::-1]], -1)
            chunks += thick_surface(E, q.plate_t)

    # where the feet stand: under the blade, or for a swan neck under its nose so that the stem rakes forward;
    # mount_offset slides them along the deck from there and stops short of its ends (boot lids end in a lip)
    ends = deck_rear + q.upright_len / 2 + 0.02, deck_front - q.upright_len / 2 - 0.01
    z_foot = float(np.clip(lz.max() - 0.02, min(ends[0], z_anchor), max(ends[1], z_anchor))) if swan else z_anchor
    if q.mount_offset:
        want = z_foot + q.mount_offset
        z_foot = float(np.clip(want, min(ends[0], z_foot), max(ends[1], z_foot)))
        if abs(z_foot - want) > 1e-6:
            log.setdefault('warnings', []).append(
                f'the wing mounts cannot move {q.mount_offset * 100:+.1f} cm without leaving the boot deck: '
                f'stopped at {(z_foot - want + q.mount_offset) * 100:+.1f} cm')
    lands, feet = set(), {}
    if swan:
        for sx in (1, -1):
            neck, by = swan_neck(soup, q, sx, ux, z_foot, place, lands)
            chunks += neck
            feet['L' if sx > 0 else 'R'] = [round(float(v), 4) for v in by]
    else:
        # uprights: the top edge follows the camber line inside the wing, the bottom edge is cast onto the boot
        s_top = np.linspace(0.30, 0.70, 7)
        tz, ty = place(s_top, np.interp(s_top, xs, cam))
        bz = np.linspace(z_foot + q.upright_len / 2, z_foot - q.upright_len / 2, 7)
        for sx in (1, -1):
            by = []
            for z in bz:
                h = soup.cast((sx * ux, 3, z), (0, -1, 0), solid_only=True)
                if h is None:
                    raise FitError('a wing upright hangs off the edge of the boot: move the wing forward or narrow the uprights')
                by.append(h[0][1])
                lands.add(soup.names[soup.owner[h[2]]])
            by = np.array(by) - 0.006                           # sunk 6 mm so no daylight shows under the foot
            if (by > ty - 0.01).any():
                raise FitError('the wing sits too low for its uprights: raise it')
            U = np.stack([np.stack([np.full(7, sx * ux), ty, tz], 1), np.stack([np.full(7, sx * ux), by, bz], 1)])
            chunks += thick_surface(U, q.plate_t * 1.5)
            feet['L' if sx > 0 else 'R'] = [round(float(v), 4) for v in by]
    log.update(rear_z=rear_z, deck_rear_z=deck_rear, deck_front_z=deck_front, deck_len=deck_front - deck_rear,
               deck_node=deck_node, z_anchor=z_anchor, boot_y_at_upright=float(y_boot), wing_y=float(y_wing),
               uprights_land_on=sorted(lands), upright_foot_y=feet)
    if swan or q.mount_offset:
        log.update(foot_z=z_foot)
    return chunks, Anchor((0.0, float(qy), float(qz)), q.span, chord, q.angle)


# ------------------------------------------------------------------ front splitter

STEP_DEG = 1.5


def nose_outline(fit, band, z_back):
    """Plan-view outline of the bottom `band` of the nose as a polar curve r(theta) about the middle of the
    plate's back edge, which unlike z(x) can wrap round the bumper corners. Returns (theta, r, empty bins)."""
    key = ('outline', round(band, 4), round(z_back, 4))
    if key not in fit.cache:
        soup = fit.soup
        y_lip = nose_lip(fit)
        pts = soup.sample((soup.lo[:, 1] <= y_lip + band) & (soup.hi[:, 2] >= z_back), 0.008)
        pts = pts[(pts[:, 1] <= y_lip + band) & (pts[:, 2] >= z_back)]
        edges = np.arange(-90, 90 + 1e-6, STEP_DEG)
        tc = (edges[:-1] + edges[1:]) / 2
        raw = np.full(len(tc), -np.inf)
        if len(pts):
            th = np.degrees(np.arctan2(pts[:, 0], pts[:, 2] - z_back))
            b = np.clip(((th + 90) / STEP_DEG).astype(int), 0, len(tc) - 1)
            np.maximum.at(raw, b, np.hypot(pts[:, 0], pts[:, 2] - z_back))
        empty = np.isinf(raw)
        if empty.mean() > 0.5:
            fit.cache[key] = None
        else:
            fit.cache[key] = tc, np.interp(tc, tc[~empty], raw[~empty]), int(empty.sum())
    if fit.cache[key] is None:
        raise FitError('could not trace the front bumper outline for the splitter')
    return fit.cache[key]


def nose_lip(fit):
    """Height of the lowest body under the nose between the wheels: the plate has to clear it (undertrays
    hang lower than the bumper lip)."""
    if 'lip' not in fit.cache:
        soup = fit.soup
        nose = (soup.hi[:, 2] > soup.hi[:, 2].max() - 0.25) & (np.abs(soup.T[:, :, 0]).max(1) < fit.half_track)
        fit.cache['lip'] = float(soup.lo[nose, 1].min()) if nose.any() else None
    if fit.cache['lip'] is None:
        raise FitError('no bodywork found ahead of the front wheels for the splitter')
    return fit.cache['lip']


TUNNEL_LEN = 0.30   # a tunnel's ramp is at most this long, ending at the plate's back edge ahead of the wheel
TUNNEL_MIN = 0.15   # and where the plate is too short for a ramp at least this long there is none


WALL = 0.03         # surfaces closer together than this are one wall of the bumper, not a space inside it
SHOWS = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.7071, 0.0, 0.7071))     # forward, outward, and between the two


def tunnel_room(soup, x, z, top, cut):
    """How far the plate may rise at (x, z): to just under the bumper, or with `cut` through the bumper's underside
    skin to just under whatever closes the space inside it. None where nothing covers the plate from above."""
    y, found = top, []
    for _ in range(5):
        hit = soup.cast((x, y + 1e-4, z), (0, 1, 0))
        if hit is None:
            break
        y = float(hit[0][1])
        found.append(y)
    if not found:
        return None
    inside = next((h for h in found[1:] if h - found[0] > WALL), None) if cut else None
    return (inside - 0.01 if inside is not None else found[0] - 0.006) - top


def splitter_tunnels(fit, q, lead, foot_z, z_back, top):
    """Where the plate ramps up into a tunnel ahead of each front wheel: (which columns of the plate, the z each
    one's ramp starts at, the rise at the back edge), or (None, why not). A column only ramps where the bumper
    covers it from above. With underside = 'tunnels' the rise is held to the room under that bumper. With 'cut'
    the ramps go on up inside the bumper, as if its undertray were cut away: they are held to the space inside
    it, and a column is left flat where the raised plate would not be walled in ahead and to the side."""
    soup, x, cut = fit.soup, lead[:, 0], q.underside == 'cut'
    kick = np.minimum(z_back + TUNNEL_LEN, foot_z - 0.02)       # behind the air dam, so the lip itself stays level
    inner, outer = fit.half_track - 0.30, min(float(np.abs(x).max()) - 0.04, fit.half_track + 0.10)
    cols = (np.abs(x) >= inner) & (np.abs(x) <= outer) & (kick - z_back >= TUNNEL_MIN)
    room, shares = np.full(len(x), np.inf), (1.0, 0.75, 0.5, 0.25)          # of the full rise, from the exit forward
    at = lambda i, share: z_back + (1 - share) * (kick[i] - z_back)
    for i in np.flatnonzero(cols):
        for share in shares:
            r = tunnel_room(soup, x[i], at(i, share), top, cut)
            if r is None:
                cols[i] = False
                break
            room[i] = min(room[i], r / share)
    cols &= cols[::-1]                                          # the outline is symmetric: so are the tunnels
    room = np.minimum(room, room[::-1])
    if cols.sum() < 4:
        return None, 'no room under the bumper ahead of the front wheels for tunnels'
    want = float(q.tunnel_rise)
    if cut:
        # the space inside a bumper is uneven: give up the cramped half of the width where that buys more height
        # than it costs in width
        roomy = cols & (room >= min(want, float(np.median(room[cols]))))
        if roomy.sum() * min(want, float(room[roomy].min())) > cols.sum() * min(want, float(room[cols].min())):
            cols = roomy
        rise = min(want, float(room[cols].min()))
        # not tested at the exit itself: that opens into the wheel arch, as a tunnel's exit does
        for i in np.flatnonzero(cols & (x >= 0)):
            for share in (0.8, 0.5):
                o = (x[i], top + rise * share, at(i, share))
                skin = soup.cast((o[0], top + 1e-4, o[2]), (0, 1, 0))       # below it the air dam hides the plate
                if skin is not None and o[1] > skin[0][1] and any(soup.cast(o, d) is None for d in SHOWS):
                    cols[i] = cols[len(x) - 1 - i] = False
                    break
        if cols.sum() < 4:
            return None, 'the tunnels would show outside the bumper: use the ones held under it'
    rise = min(want, float(room[cols].min()))
    if rise < 0.01:
        return None, 'the bumper sits too close above the splitter for tunnels: lower the splitter'
    held = 'the space inside the bumper' if cut else 'the bumper above them'
    return (cols, kick, rise), (f'the tunnels are held to {rise * 100:.1f} cm by {held}' if rise < want - 1e-3 else None)


def build_splitter(fit, q, log):
    soup = fit.soup
    front_z = float(soup.hi[:, 2].max())
    tyre_front = fit.front_axle_z + fit.tyre_r
    y_lip = nose_lip(fit)
    z_back = max(front_z - q.depth, tyre_front + 0.03)
    tc, raw, n_empty = nose_outline(fit, q.band, z_back)
    sym = (raw + raw[::-1]) / 2
    sm = smooth(sym, tc, q.smooth_deg)
    tr = np.radians(tc)
    out_xy = np.stack([sm * np.sin(tr), z_back + sm * np.cos(tr)], 1)
    # offset along the plan-view normal; the protrusion fades towards the corners
    tan = np.gradient(out_xy, axis=0)
    nrm = np.stack([tan[:, 1], -tan[:, 0]], 1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    if nrm[len(nrm) // 2, 1] < 0:
        nrm = -nrm
    fade = q.corner_fade + (1 - q.corner_fade) * np.cos(tr)
    lead = out_xy + nrm * (q.protrusion * fade)[:, None]
    lead[:, 1] = np.maximum(lead[:, 1], z_back + 0.005)
    y0 = y_lip - q.thickness / 2 - q.drop
    if y0 - q.thickness / 2 < fit.ground_y + 0.01:
        raise FitError('the splitter would touch the ground: raise it')
    top = y0 + q.thickness / 2
    foot = out_xy - nrm * q.skirt_inset
    assert q.underside in SPLITTER_UNDERSIDES, f'the splitter\'s underside is {q.underside!r}: it must be one of {", ".join(SPLITTER_UNDERSIDES)}'
    tunnels, extra = None, None
    if q.underside != 'plain':
        tunnels, note = splitter_tunnels(fit, q, lead, foot[:, 1], z_back, top)
        if note:
            log.setdefault('warnings', []).append(note)
    rows = []
    for f in ((0, .5, 1) if tunnels is None else np.linspace(0, 1, 13)):
        z = lead[:, 1] * (1 - f) + z_back * f
        y = np.full(len(lead), y0)
        if tunnels is not None:
            cols, kick, rise = tunnels
            y[cols] += rise * np.clip((kick[cols] - z[cols]) / (kick[cols] - z_back), 0, 1)
        rows.append(np.stack([lead[:, 0], y, z], 1))
    chunks = thick_surface(np.stack(rows), q.thickness, normal=UP)
    # a flat plate never mates with a curved chin, so the daylight is closed with an air-dam skirt that runs
    # just behind the lip and reaches up into the bumper; openings such as grilles are bridged
    gaps = np.full(len(foot), np.nan)
    for i, (x, z) in enumerate(foot):
        h = soup.cast((x, top + 1e-4, z), (0, 1, 0))
        if h:
            gaps[i] = h[0][1] - top
    good = ~np.isnan(gaps) & (gaps <= q.skirt_max + q.drop)
    log.update(front_z=front_z, lip_y=y_lip, tyre_front_z=tyre_front, z_back=z_back, outline_bins=len(tc),
               outline_empty_bins=n_empty, outline_asymmetry_max=float(np.abs(raw - raw[::-1]).max()),
               outline_smoothing_moved_max=float(np.abs(sym - sm).max()),
               outline_half_width=float(np.abs(out_xy[:, 0]).max()), plate_y=y0, ground_clearance=y0 - q.thickness / 2 - fit.ground_y,
               skirt_bins_bridged=int((~good).sum()))
    if good.sum() >= 3:
        g = smooth(np.interp(tc, tc[good], gaps[good]), tc, 3.0) + 0.01
        S = np.stack([np.stack([foot[:, 0], np.full(len(foot), top - 0.004), foot[:, 1]], 1),
                      np.stack([foot[:, 0], top + g, foot[:, 1]], 1)])
        chunks += thick_surface(S, 0.010)
        log.update(gap_plate_to_bumper=dict(min=float(gaps[good].min()), median=float(np.median(gaps[good])),
                                            max=float(gaps[good].max())))
    # planform of the plate for the physics: shoelace area of the leading edge closed along the back edge
    x, z = lead[:, 0], lead[:, 1] - z_back
    area = abs(float((x[:-1] * z[1:] - x[1:] * z[:-1]).sum())) / 2
    span = float(np.ptp(x))
    zc = z_back + float((np.abs(np.diff(x)) * (z[:-1] + z[1:]) ** 2 / 8).sum()) / max(area, 1e-9)
    if tunnels is not None:
        cols, kick, rise = tunnels
        width = float(np.abs(np.gradient(x))[cols].sum())       # both tunnels together
        log.update(tunnel_rise=rise, tunnel_width_each=width / 2, tunnel_len_max=float((kick[cols] - z_back).max()))
        extra = dict(tunnel_share=width / max(span, 1e-9), tunnel_rise=rise, clearance=float(y0 - q.thickness / 2 - fit.ground_y))
    return chunks, Anchor((0.0, float(y0), zc), span, area / max(span, 1e-9), 0.0, extra)


# ------------------------------------------------------------------ canards

def flank_scan(fit, sx, y):
    """The body side at height y from the front of the tyre to the nose, 1 cm apart, rays cast inboard.
    Columns: z, |x| of the skin, sideways share of its plan-view normal, forward share (NaN where nothing is hit)."""
    key = ('flank', sx, round(float(y), 4))
    if key not in fit.cache:
        soup = fit.soup
        rows = []
        for z in np.arange(fit.front_axle_z + fit.tyre_r, soup.hi[:, 2].max(), 0.01):
            h = soup.cast((sx * 2.0, y, z), (-sx, 0, 0), solid_only=True)
            if h and np.hypot(h[1][0], h[1][2]) > 0.3:
                flat = np.hypot(h[1][0], h[1][2])
                rows.append((z, h[0][0] * sx, h[1][0] * sx / flat, h[1][2] / flat))
            else:
                rows.append((z, np.nan, 0.0, 0.0))
        fit.cache[key] = np.array(rows)
    return fit.cache[key]


def flank_run(scan, min_side):
    """The first stretch, counted from the wheel arch, where the skin is continuous and still faces sideways
    enough to carry a canard. Returns (first row, last row, arc length along the skin at each row) or None."""
    if not len(scan) or np.isnan(scan[:, 1]).all():
        return None
    x = scan[:, 1]
    step = np.abs(np.diff(x, prepend=x[0]))
    good = (scan[:, 2] > min_side) & (x > 0.5 * np.nanmax(x)) & ~(step > 0.04)
    start = None
    for i, ok in enumerate(np.r_[good, False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - 1 - start >= 5:
                arc = np.r_[0, np.cumsum(np.hypot(np.diff(scan[start:i, 0]), np.diff(x[start:i])))]
                return start, i - 1, arc
            start = None
    return None


def canard_heights(fit, q, log):
    """Mount heights between the bottom of the nose and the headlights, best first: the ones with the most
    clean flank beside the wheel arch."""
    soup = fit.soup
    nose = soup.hi[:, 2] > fit.front_axle_z + fit.tyre_r
    if not nose.any():
        raise FitError('no bodywork ahead of the front wheels to mount canards on')
    y_lo = float(soup.lo[nose, 1].min())
    lights = nose & soup.glass
    y_hi = float(soup.lo[lights, 1].min()) if lights.any() else y_lo + 0.5
    log['bumper_band_y'] = [y_lo, y_hi]
    cand = np.arange(y_lo + 0.06, y_hi - 0.02, 0.02)
    score = []
    for y in cand:
        run = flank_run(flank_scan(fit, 1, y), q.min_side)
        score.append(0.0 if run is None else min(run[2][-1], q.length + q.gap_to_arch))
    # the root line climbs, so a height is only as good as its neighbours within 4 cm; below the lowest
    # one there is no skin left to dip into
    padded = [0.0, 0.0] + score
    sc = np.array([min(padded[i:i + 5]) for i in range(len(cand))])
    log['height_scan'] = {f'{y:.2f}': round(float(v), 3) for y, v in zip(cand, sc)}
    heights = []
    for i in np.argsort(-sc - 1e-4 * np.arange(len(cand))):                     # ties go to the higher one
        if len(heights) < q.count and sc[i] > 0.1 and all(abs(cand[i] - h) > q.min_spacing - 1e-6 for h in heights):
            heights.append(float(cand[i]))
    if not heights:
        raise FitError('no clean stretch of bumper beside the front wheel arch to mount canards on')
    return heights


def build_canards(fit, q, log):
    soup = fit.soup
    heights = sorted(q.heights) if q.heights else sorted(canard_heights(fit, q, log))
    log['heights'] = [round(h, 3) for h in heights]
    chunks, lengths, centres = [], [], []
    N = 9
    for sx in (1, -1):
        for y_c in heights:
            tag = f'{"L" if sx > 0 else "R"}@{y_c:.2f}'
            scan = flank_scan(fit, sx, y_c)
            run = flank_run(scan, q.min_side)
            if run is None or run[2][-1] < q.gap_to_arch + 0.05:
                log[tag] = 'no usable flank'
                continue
            s, e, arc = run
            a1 = min(q.gap_to_arch + q.length, arc[-1])
            at = np.linspace(a1, q.gap_to_arch, N)                              # front -> rear along the skin
            z = np.interp(at, arc, scan[s:e + 1, 0])
            x = np.interp(at, arc, scan[s:e + 1, 1]) * sx
            nx = np.interp(at, arc, scan[s:e + 1, 2]) * sx
            nz = np.interp(at, arc, scan[s:e + 1, 3])
            y = y_c + (a1 - at - (a1 - q.gap_to_arch) / 2) * np.tan(np.radians(q.rise))   # rises towards the rear
            root, out, nodes = [], [], set()
            for i in range(N):                                  # every root point is cast onto the skin along its normal
                d = np.array([nx[i], 0.0, nz[i]])
                d /= np.linalg.norm(d)
                want = np.array([x[i], y[i], z[i]])
                h = soup.cast(want + d * 0.3, -d, solid_only=True)
                if h is None or abs(h[0] - want).max() > 0.06:
                    h = soup.cast((sx * 2.0, y[i], z[i]), (-sx, 0, 0), solid_only=True)
                if h is None or abs(h[0] - want).max() > 0.06:  # the skin is not where this height's scan had it
                    break
                n = h[1] * (1, 0, 1)
                root.append(h[0])
                out.append(n / max(np.linalg.norm(n), 1e-9) if np.linalg.norm(n) > 0.3 else d)
                nodes.add(soup.names[soup.owner[h[2]]])
            if len(root) < N:
                log[tag] = 'skin breaks up along the root'
                continue
            root, out = np.array(root), np.array(out)
            out = np.stack([smooth(out[:, k], np.arange(N, dtype=float), 1.5) for k in range(3)], 1)
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            wj = q.width * (q.taper + (1 - q.taper) * np.linspace(0, 1, N))     # wider at the back
            rows = [root + out * (t * wj)[:, None] + UP * (q.curl * max(t, 0) ** 2 * wj)[:, None]
                    for t in np.linspace(-0.12, 1.0, 6)]                        # starts inside the bumper to bury the root
            chunks += thick_surface(np.stack(rows), q.thickness)
            lengths.append(a1 - q.gap_to_arch)
            centres.append(root.mean(0))
            log[tag] = dict(usable_skin=round(float(arc[-1]), 3), length=round(float(a1 - q.gap_to_arch), 3),
                            root_z=[round(float(z[-1]), 3), round(float(z[0]), 3)],
                            root_x=[round(float(v), 3) for v in root[:, 0]], hit_nodes=sorted(nodes))
    if not chunks:
        raise FitError('no clean stretch of bumper beside the front wheel arch to mount canards on')
    left_out = sorted({k.split('@')[1] for k, v in log.items() if '@' in k and isinstance(v, str)})
    if left_out:
        log['warnings'] = [f'no clean bumper to mount on at height {", ".join(left_out)} m, left out']
    centre = np.mean(centres, axis=0)
    mean_w = q.width * (1 + q.taper) / 2
    return chunks, Anchor((0.0, float(centre[1]), float(centre[2])), len(lengths) * mean_w, float(np.mean(lengths)), q.rise)


# ------------------------------------------------------------------ public

# ------------------------------------------------------------------ floor and diffuser

ROW = 0.05          # spacing of the belly scan and of the floor's rows along the car
BELLY_BAND = 0.10   # belly within this of its lowest point counts as floor; higher is a wheel well or the tail
FENCE_T = 0.004


def underside(fit):
    """The car's belly seen from the road: (z of each row, x of each column, height), the lower of the left and
    right sides and nan where either has no body above it."""
    if 'belly' not in fit.cache:
        soup = fit.soup
        zs = np.arange(soup.lo[:, 2].min() + 0.01, soup.hi[:, 2].max(), ROW)
        xs = np.arange(0.0, float(np.abs(soup.T[:, :, 0]).max()) + 0.02, 0.02)
        H = np.full((len(zs), len(xs)), np.nan)
        for i, z in enumerate(zs):
            for j, x in enumerate(xs):
                hits = [soup.cast((s * x, fit.ground_y - 0.5, z), (0, 1, 0)) for s in ((1, -1) if j else (1,))]
                if all(hits):
                    H[i, j] = min(h[0][1] for h in hits)
        fit.cache['belly'] = zs, xs, H
    return fit.cache['belly']


FLAT_COVER = 0.15   # a floor with no diffuser ends where the body above it rises more than this clear of the plate:
FLAT_SHORT = 0.03   # past that it would be a shelf sticking out under the bumper. Never closer to the tail than this


def build_floor(fit, q, log):
    """A flat plate under the car from behind the front tyres' leading edge to the tail, as wide as the belly
    (narrower between the wheels), with its last `diffuser_len` ramped up and fenced. With rear = 'flat' there
    is no ramp: the plate stays level and ends where the body above it lifts away, and the kick is simply where
    it has cleared the rear tyres.

    The anchor sits on the centreline at the kick, where the ramp starts, at the height of the plate's
    underside. Its extra: floor_area and ramp_area (plan, m2), floor_len and ramp_len, fed (the share of the
    floor's width that the diffuser draws on), fences, clearance (underside to road) and front_sign.
    """
    soup = fit.soup
    zs, xs, H = underside(fit)
    between = (zs > fit.rear_axle_z) & (zs < fit.front_axle_z)
    belly = H[np.ix_(between, xs < fit.half_track)]
    if not between.any() or np.isnan(belly).mean() > 0.5:
        raise FitError('no underside found between the axles to hang a floor from')
    y_low = float(np.nanpercentile(belly, 1))                   # a stray low vertex does not drag the whole floor down
    top = y_low - 0.004 - q.drop
    bottom = top - q.thickness
    if bottom < fit.ground_y + 0.04:
        raise FitError('the floor would be closer than 4 cm to the road: raise it')
    z_front = fit.front_axle_z + fit.tyre_r + 0.03              # where the deepest splitter ends
    assert q.rear in FLOOR_REARS, f'the floor\'s rear is {q.rear!r}: it must be one of {", ".join(FLOOR_REARS)}'
    ramped = q.rear == 'diffuser'

    # how far out the belly reaches at each row: to the sill, or to a wheel well
    low = H <= y_low + BELLY_BAND
    reach = np.zeros(len(zs))
    for i in range(len(zs)):
        gap = 0
        for j in range(len(xs)):
            gap = 0 if low[i, j] else gap + 1
            if gap == 0:
                reach[i] = xs[j]
            elif gap >= 3:
                break
    k = int(np.ceil(0.08 / ROW))                                # keep clear of a wheel well a row early
    reach = np.array([reach[max(i - k, 0):i + k + 1].min() for i in range(len(zs))])
    reach = smooth(reach, zs, 0.03) - q.inset
    wells = np.abs(zs - fit.rear_axle_z) <= fit.tyre_r
    ramp_half = float(reach[wells].min()) * (min(max(q.width, 0.2), 1.0) if ramped else 1.0)
    if ramp_half < 0.15:
        raise FitError('no room between the rear wheels for the floor')

    tail_z = float(soup.lo[:, 2].min())
    if ramped:
        z_exit, ramp_len = tail_z - q.overhang, float(q.diffuser_len)
    else:
        middle = H[:, xs <= ramp_half]
        seen = np.isfinite(middle).any(1)
        covered = np.zeros(len(zs), bool)
        covered[seen] = np.nanmedian(middle[seen], axis=1) <= top + FLAT_COVER
        behind = covered & (zs < fit.rear_axle_z)
        z_exit = max(float(zs[behind].min()) if behind.any() else fit.rear_axle_z - fit.tyre_r, tail_z + FLAT_SHORT)
        ramp_len = max(fit.rear_axle_z - fit.tyre_r - z_exit, 0.1)
    z_kick = z_exit + ramp_len
    if z_kick > z_front - 0.5:
        raise FitError('the diffuser is as long as the car: shorten it')

    # the ramp may not rise into whatever hangs under the tail: silencer, bumper, exhaust tips
    angle, warnings = (max(float(q.diffuser_angle), 0.0) if ramped else 0.0), []
    under = (zs < z_kick - 0.08) & (zs > z_exit)
    if under.any() and angle > 0:
        room = H[np.ix_(under, xs <= ramp_half)] - 0.008 - top
        if np.isfinite(room).any():
            limit = float(np.degrees(np.arctan(np.nanmin(room / (z_kick - zs[under])[:, None]))))
            if limit < angle:
                angle = max(round(limit - 0.05, 1), 0.0)
                warnings.append(f'the diffuser is held to {angle:g} degrees by the bodywork above it' if angle > 0 else
                                'the bodywork under the tail leaves no room for a ramp: the floor is flat to the tail')
    t = np.tan(np.radians(angle))

    zr = np.r_[np.linspace(z_front, z_kick, max(2, int(np.ceil((z_front - z_kick) / ROW)) + 1)),
               np.linspace(z_kick, z_exit, max(2, int(np.ceil(ramp_len / ROW)) + 1))[1:]]
    half = np.where(zr >= z_kick, np.minimum(np.interp(zr, zs, reach), ramp_half + (zr - z_kick)), ramp_half)
    half = np.maximum(half, min(ramp_half, 0.2))                # a hole in the belly does not pinch the plate to nothing
    y = top - q.thickness / 2 + np.maximum(z_kick - zr, 0) * t
    u = np.linspace(-1, 1, 9)
    chunks = thick_surface(np.stack([np.stack([u * w, np.full(9, yy), np.full(9, z)], 1) for w, yy, z in zip(half, y, zr)]),
                           q.thickness)
    fences = int(q.strakes) if angle > 0.5 else 0
    if fences:
        zz = np.linspace(z_kick, z_exit, 8)
        roof = bottom + (z_kick - zz) * t + 0.002               # just into the ramp, so no daylight shows between them
        for x in (np.linspace(-ramp_half, ramp_half, fences) * (1 - FENCE_T / ramp_half) if fences > 1 else [0.0]):
            side = np.stack([np.stack([np.full(8, x), roof, zz], 1), np.stack([np.full(8, x), np.full(8, bottom), zz], 1)])
            chunks += thick_surface(side, FENCE_T, normal=(1.0, 0.0, 0.0))

    strip = (half[:-1] + half[1:]) * -np.diff(zr)               # plan area between neighbouring rows
    ahead = zr[1:] >= z_kick - 1e-9
    floor_area, ramp_area = float(strip[ahead].sum()), float(strip[~ahead].sum())
    length, floor_len = z_front - z_exit, z_front - z_kick
    log.update(belly_low_y=y_low, plate_top_y=top, ground_clearance=bottom - fit.ground_y, z_front=z_front, z_kick=z_kick,
               z_exit=z_exit, diffuser_half_width=ramp_half, floor_half_width_max=float(half.max()),
               diffuser_angle=angle, exit_height=float(bottom + ramp_len * t - fit.ground_y),
               floor_area=floor_area, ramp_area=ramp_area, fences=fences)
    if warnings:
        log['warnings'] = warnings
    extra = dict(floor_area=floor_area, ramp_area=ramp_area, floor_len=float(floor_len), ramp_len=ramp_len,
                 fed=min(1.0, 2 * ramp_half / (floor_area / floor_len)), fences=fences,
                 clearance=float(bottom - fit.ground_y), front_sign=float(fit.front_sign))
    return chunks, Anchor((0.0, float(bottom), float(z_kick)), (floor_area + ramp_area) / length, float(length), angle, extra)


BUILDERS = dict(wing=build_wing, splitter=build_splitter, canards=build_canards, floor=build_floor)


def generate_part(fit, kit: Kit, kind):
    """One part: its mesh and anchor, or the reason it could not be placed."""
    out = Parts()
    q = getattr(kit, kind)
    if not q.enabled:
        return out
    log = out.log.setdefault(kind, {})
    try:
        chunks, anchor = BUILDERS[kind](fit, q, log)
    except FitError as e:
        out.problems.append(f'{kind}: {e}')
        return out
    pos, nrm, uv, tri, offset = [], [], [], [], 0
    for p, n, t, i in chunks:
        pos.append(p)
        nrm.append(n)
        uv.append(t)
        tri.append(i + offset)
        offset += len(p)
    rot = fit.rot
    out.meshes.append(PartMesh(f'AERO_{kind}', kind, (np.concatenate(pos) * rot).astype('f4'),
                               (np.concatenate(nrm) * rot).astype('f4'), np.concatenate(uv).astype('f4'),
                               np.concatenate(tri).astype(np.uint32).ravel()))
    out.problems += [f'{kind}: {w}' for w in log.get('warnings', [])]
    out.anchors[kind] = Anchor(tuple(float(v) for v in np.array(anchor.pos) * rot), anchor.span, anchor.chord, anchor.angle,
                               anchor.extra)
    return out


def generate(fit, kit: Kit):
    """Every enabled part of the kit."""
    out = Parts()
    for kind in Kit.PARTS:
        part = generate_part(fit, kit, kind)
        out.meshes += part.meshes
        out.anchors.update(part.anchors)
        out.log.update(part.log)
        out.problems += part.problems
    return out
