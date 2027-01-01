"""The wheels themselves. Proportions are read off maker and shop photographs. They are drawn at 18 inch; a bigger
size is the same wheel with its spokes drawn out (see make).

A wheel is built for the space a car leaves it (Fit) and comes back as surfaces by finish. Heights are along the
axle, outwards from the car's own hub node, in metres. Angles are from "right" anticlockwise, seen from outside.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import mesh as M

FLANGE_R = 0.2372           # 18 inch: 436.6 mm across the bead seats and a 17.5 mm flange, plus the paint and rounding
DEG = np.pi / 180


@dataclass(frozen=True)
class Fit:
    """Where a wheel has to go on one axle of a car."""
    lip: float              # outermost face of the rim
    inner: float            # innermost face of the rim
    back: float             # the spokes' back may come no closer to the car than this (caliper)
    pad: float              # the face the wheel bolts up to
    pcd: float              # bolt circle diameter
    size: int = 18          # inches
    clear: float = 0.0      # the inside of the rim may come no closer to the axle than this (caliper)
    face: float = 0.0       # split_mesh: height of the bolted centre's face


SIZES = (18, 19)
INCH = .0127                # what an inch adds to a radius
ROOM = .2225                # the widest the inside of an 18 inch rim can be opened out


def flange(size):
    """Radius of a rim's edge."""
    return FLANGE_R + (size - 18) * INCH


@dataclass(frozen=True)
class Detail:
    """How finely a wheel is meshed. near: in the main model; mid, far: the lower levels of detail."""
    name: str
    step: float
    spacing: float
    rings: int
    turn: int               # segments round the rim


NEAR, MID, FAR = Detail('near', 0.0028, 0.0042, 3, 120), Detail('mid', 0.0055, 0.012, 1, 48), Detail('far', 0.0075, 0.0, 1, 28)


@dataclass
class Wheel:
    centre: dict = field(default_factory=dict)      # finish -> [(pos, tri)]: what the blurred disc replaces at speed
    rim: dict = field(default_factory=dict)         # finish -> [(pos, tri)]: what looks the same turning
    decals: list = field(default_factory=list)      # (pos, tri, uv inside the decal, decal name)
    blur: list = field(default_factory=list)        # (h, r) profile of the blurred disc


def ring_points(rs, n):
    a = np.arange(n) * 2 * np.pi / n
    return np.vstack([np.c_[r * np.cos(a + (i % 2) * np.pi / n), r * np.sin(a + (i % 2) * np.pi / n)] for i, r in enumerate(rs)])


def _ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def inner_half(f, join, r):
    """Rim section from behind the inner flange, over it and along the barrel to (join, r)."""
    i = f.inner
    rows = [(i + .0085, .2355), (i + .0045, FLANGE_R), (i + .0015, .2362), (i, .2315), (i + .002, .2265), (i + .007, .2225),
            (i + .016, .2150), (i + .040, .2125), (i + .062, .2085), ((i + .075 + join) / 2, .2050), (join - .012, r + .0005), (join, r)]
    need = f.clear - (f.size - 18) * INCH                       # as drawn at 18 inch
    if need > min(q for _, q in rows):                          # big brakes: a straight wide barrel, stepping in behind the spokes
        keep = [(h, max(q, need)) for h, q in rows if h < f.back - .012]
        rows = keep + [(f.back - .0010, need), (f.back + .0010, need - .0025), (join, r)]
    return rows


# ------------------------------------------------------------------ split-rim mesh

PX = FLANGE_R / 318         # the front photograph's pixels: 318 from the centre to the edge of the lip


# half a fork, by distance from the centre: how far its outer and inner edge are from the fork's own centre line
_R = np.array([90, 112, 130, 153, 180, 205, 228, 245])
FORK_OUT = PchipInterpolator(_R * PX, np.array([19, 19, 19.6, 22.0, 27.0, 33.2, 40.0, 45.3]) * PX)
FORK_IN = PchipInterpolator(_R * PX, np.array([-19, -17, -11, 2.0, 15.0, 24.4, 32.2, 38.0]) * PX)


def _in_fork(p):
    """(distance from the centre, sideways distance from the nearest fork's centre line)."""
    a = (np.arctan2(p[:, 1], p[:, 0]) + 18 * DEG) % (36 * DEG) - 18 * DEG
    r = np.linalg.norm(p, axis=1)
    return r, r * np.abs(a)


def split_mesh_outline(p):
    """The forged centre: ten forks, each splitting in two on its way to the bolted ring."""
    r, s = _in_fork(p)
    q = np.clip(r, 90 * PX, 245 * PX)
    lean_o, lean_i = (1 / np.hypot(1, f(q, 1)) for f in (FORK_OUT, FORK_IN))
    gap_o, gap_i = (s - FORK_OUT(q)) * lean_o, (FORK_IN(q) - s) * lean_i        # into the openings either side of the spoke
    other = (FORK_IN(q) + s) * lean_i                                           # the same opening from its other half
    d = np.minimum(-gap_o, M.smax(.0013, -gap_i, -other))
    nxt = (2 * r * np.sin(18 * DEG) - s - FORK_OUT(q)) * lean_o                 # the next fork along, for a round bottom
    d = M.smax(.0045, d, -nxt, 104 * PX - r)
    return np.minimum(M.smax(.0022, d, r - 229 * PX), .1945 - r)


def _hub_end(f, bore):
    """The car's own hub, seen through the open bore."""
    hub = f.pad + .001
    return M.revolve([(hub + .0105, .0005), (hub + .0098, .0105), (hub + .0070, .0178), (hub, .0192),
                      (hub, .0290), (hub - .0025, .0300), (hub - .0025, bore)], 40)


def split_mesh(f: Fit, detail=NEAR):
    near = detail.name == 'near'
    w, face = Wheel(), f.face
    lugs = [(f.pcd / 2 * np.cos(a), f.pcd / 2 * np.sin(a)) for a in np.arange(5) * 72 * DEG]
    bore, floor = .0362, max(f.pad + .006, face - .026)
    lug_d = lambda p: np.stack([np.linalg.norm(p - c, axis=1) for c in lugs]).min(0)
    dish = lambda p: M.smax(.0012, .0555 - np.linalg.norm(p, axis=1), .0125 - lug_d(p))    # the "race pocket": inside > 0
    sd = (lambda p: np.minimum(split_mesh_outline(p), -dish(p))) if near else split_mesh_outline

    base = PchipInterpolator([0, .055, .085, .120, .163, .170, .30], [-.0015, -.0008, .0006, .0008, -.0012, -.0016, -.0016])
    wave = lambda a: .1822 + .0042 * np.cos(24 * a + np.pi)         # the scalloped step that runs inside the ring of bolts

    def front(p):
        r, a = np.linalg.norm(p, axis=1), np.arctan2(p[:, 1], p[:, 0])
        h = face + base(r) - .0021 * _ease((r - wave(a) + .0006) / .0012)
        crown = .0011 * (1 - np.clip(split_mesh_outline(p) / .0065, 0, 1)) ** 2
        return h - np.where(r < .170, crown, 0)

    extra = None
    if near:
        a = np.arange(480) * 2 * np.pi / 480
        extra = np.vstack([np.c_[(wave(a) + o) * np.cos(a), (wave(a) + o) * np.sin(a)] for o in (-.0008, .0008)])
        rs = np.arange(.088, .172, .0036)                       # rows along each spoke, so its crown is smooth
        for f_ in (.3, .5, .7):
            side = FORK_IN(rs) * (1 - f_) + FORK_OUT(rs) * f_
            extra = np.vstack([extra] + [np.c_[rs * np.cos(t), rs * np.sin(t)] for k in np.arange(10) * 36 * DEG
                                         for t in (k + side / rs, k - side / rs)])
    in_dish = lambda p: near & (np.linalg.norm(p, axis=1) < .0755) & (dish(p) > -.002)
    web = f.back
    plates = [M.plate(sd, .2, front, lambda p: np.where(in_dish(p), floor, web), (lambda p: np.full(len(p), web)) if near else None,
                      detail.step, detail.spacing, .0016, detail.rings, draft=.0016 if near else 0, extra=extra)]
    if near:
        # the pocket's floor, with the bore and the bolt holes through it
        fl = lambda p: np.minimum(dish(p), np.linalg.norm(p, axis=1) - bore)
        rings = M.contours(fl, .08, detail.step)
        q, t = M.fill(rings, fl, 0.0, detail.spacing)
        plates.append((np.c_[q, np.full(len(q), floor)], t))
        plates.append(M.revolve([(f.pad, .074), (web + .001, .0755)][::-1], 72))        # hub boss behind the spokes
        plates.append(M.revolve([(f.pad - .004, bore), (floor, bore)], 60))             # bore
        bolts, steel = [], []
        for a in np.arange(24) * 15 * DEG:
            c = (.1862 * np.cos(a), .1862 * np.sin(a))
            top = face - .0032
            bolts += [M.prism(c, top - .0005, top + .0006, .0041, 12, a), M.prism(c, top, top + .0030, .0027, 8, a, .0005)]
        for c in lugs:
            steel += [M.revolve([(floor + .0032, .0101), (floor + .0032, .0113), (floor, .0113)], 20),
                      M.prism((0, 0), floor + .001, floor + .0165, .0094, 6, .3, .0018, .0012)]
            steel[-2] = (steel[-2][0] + [*c, 0], steel[-2][1])
            steel[-1] = (steel[-1][0] + [*c, 0], steel[-1][1])
        w.centre['steel'] = bolts + steel
        w.centre['barrel'] = [_hub_end(f, bore)]
    else:
        plates.append(M.revolve([(f.pad, .001), (f.pad, .060)] if detail.name == 'far' else
                                [(floor + .01, .001), (floor, .034), (floor, .056), (face - .001, .0575)], 20))
    w.centre['gold'] = plates

    # the two rim halves bolted behind the centre: a polished outer one and a plain spun inner one
    lip, seat = f.lip, face - .0030
    outer = [(seat, .1940), (seat - .0004, .1985), (seat + .0012, .2020), (seat + .0050, .2050)]
    deep = lip - .0135 - (seat + .0050)
    outer += [(seat + .0050 + deep * t, .2050 + .0090 * _ease(np.array(t)) ** .9) for t in (.25, .5, .75, 1.0)] if deep > .004 else []
    outer += [(lip - .0120, .2158), (lip - .0098, .2188), (lip - .0090, .2212), (lip - .0070, .2226), (lip - .0042, .2236),
              (lip - .0016, .2262), (lip - .0004, .2300), (lip, .2335), (lip - .0008, .2360), (lip - .0028, FLANGE_R),
              (lip - .0060, .2368), (lip - .0080, .2350)]
    w.rim['polish'] = [M.revolve(_thin(outer, detail), detail.turn)]
    w.rim['barrel'] = [M.revolve(_thin(inner_half(f, web + .003, .1965), detail), detail.turn)]
    w.rim['seal'] = [M.revolve([(web + .003, .1966), (web + .003, .1935)][::-1], detail.turn)]
    if near:
        w.rim['seal'].append(M.revolve([(seat + .0004, .1938), (seat + .0012, .1950), (seat + .0006, .1964)], detail.turn))
        a, r = 90 * DEG, .2022                                                           # valve, through the outer half
        c = (r * np.cos(a), r * np.sin(a))
        w.centre['steel'] += [M.prism(c, seat + .004, seat + .0085, .0050, 6, 0, .0006), M.prism(c, seat + .008, seat + .0165, .0031, 10, 0, .0006)]
        band = [(h + .0003, r - .0003) for h, r in outer if lip - .0135 - deep * .80 <= h and r <= .2145] if deep > .016 else None
        band = band if band and len(band) > 1 else [(lip - .0003, .2250), (lip + .0002, .2292), (lip + .0004, .2332)]
        half = 8.5 * DEG
        for a in (160 * DEG, -20 * DEG):                                                 # two red stickers on the lip
            q, t, uv = M.patch(band, a + half, a - half, 14)
            w.decals.append((q, t[:, ::-1], np.c_[uv[:, 0], 1 - uv[:, 1]], 'lip'))
    w.blur = [(face + float(base(r)), r) for r in (.060, .085, .115, .145, .170)] + [(face - .0032, .183), (face - .0032, .1942)]
    return w


def _thin(profile, detail):
    """Fewer steps along a turned profile for the lower levels of detail."""
    if detail.name == 'near':
        return profile
    k = 2 if detail.name == 'mid' else 4
    return [p for i, p in enumerate(profile) if i % k == 0 or i == len(profile) - 1]


# ------------------------------------------------------------------ ten spoke

SPOKES = (np.arange(10) * 36 + 18) * DEG        # the five bolts sit in line with the gaps
WELL = .2035                                    # where the spokes' openings end and the rim begins


def ten_spoke_bars(p):
    hw = lambda t: .0045 + .0105 * np.exp(-t * 6.0) + .0012 * _ease((t - .72) / .28)
    return M.smax(.0015, *M.capsules(p, SPOKES, (.076, 0), (.2165, 0), hw))


def ten_spoke_outline(p):
    r = np.linalg.norm(p, axis=1)
    d = M.smax(.0062, ten_spoke_bars(p), .0830 - r)
    return np.minimum(M.smax(.0026, d, r - WELL), .2182 - r)


def _tips(p):
    """Where a spoke's end stands on the rim: inside > 0."""
    return np.minimum(ten_spoke_bars(p), .2158 - np.linalg.norm(p, axis=1))


def _pads(p):
    """The raised panel between each pair of spokes, on the slope of the rim: inside > 0."""
    r, a = np.linalg.norm(p, axis=1), np.arctan2(p[:, 1], p[:, 0])
    a = (a + 18 * DEG) % (36 * DEG) - 18 * DEG
    q = np.abs(np.c_[a * r, r - .2105]) - [.0455, .0036]
    return .0012 - (np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0))


def ten_spoke(f: Fit, detail=NEAR):
    near = detail.name == 'near'
    w, tip = Wheel(), f.lip - .0125
    dish_r, bore = .0745, .0365
    floor = max(f.pad + .009, f.back - .004)
    sd = (lambda p: np.minimum(ten_spoke_outline(p), np.linalg.norm(p, axis=1) - dish_r)) if near else ten_spoke_outline
    hub = max(tip - .0215, f.back + .0125)
    spoke = PchipInterpolator([0, .074, .088, .110, .145, .180, .207, .2165, .3],
                              [hub] * 2 + [hub + .0008] + [hub + (tip - hub) * s for s in (.14, .47, .83, 1.0, 1.0, 1.0)])
    slope = PchipInterpolator([0, WELL - .002, WELL, .2150, .2182, .3], [tip - .0125, tip - .0125, tip - .0118, tip - .0045, tip - .0040, tip - .0040])

    def front(p):
        r = np.linalg.norm(p, axis=1)
        crown = lambda d: .0030 * (1 - np.clip(d / .0055, 0, 1)) ** 2
        ridge = spoke(r) - crown(ten_spoke_outline(p)) * _ease((r - .083) / .02)
        rim = slope(r) + .0015 * _ease((_pads(p) + .0006) / .0012)
        on = _ease((_tips(p) + .0007) / .0014)
        k = _ease((r - .186) / (WELL - .186))
        return np.where(r < .186, ridge, (1 - k) * ridge + k * (rim + on * np.maximum(spoke(r) - crown(ten_spoke_bars(p)) - rim, 0)))

    extra = None
    if near:
        edge = lambda o: (lambda p: np.minimum(_tips(p) - o, np.linalg.norm(p, axis=1) - .197))
        pad = lambda o: (lambda p: _pads(p) - o)
        extra = np.vstack([q for fn in (edge(-.0008), edge(.0008), pad(-.0007), pad(.0007)) for q in M.contours(fn, .22, .0030)])
        extra = extra[np.linalg.norm(extra, axis=1) > WELL + .0005]
        rs = np.arange(.090, .2135, .0034)                      # rows along each spoke, so its crown is smooth
        for side in (-.0021, 0, .0021):
            extra = np.vstack([extra] + [np.c_[rs * np.cos(a) - side * np.sin(a), rs * np.sin(a) + side * np.cos(a)] for a in SPOKES])
    backs = PchipInterpolator([0, .088, .130, .185, .2035, .3], [f.back, f.back, f.back + .0005, max(f.back + .002, tip - .0225),
                                                                max(f.back + .003, tip - .021), max(f.back + .003, tip - .021)])
    zback = lambda p: backs(np.linalg.norm(p, axis=1))
    join = float(backs(WELL))
    wall = lambda p: np.where(near & (np.linalg.norm(p, axis=1) < dish_r + .002), floor, zback(p))
    body = [M.plate(sd, .225, front, wall, zback if near else None, detail.step, detail.spacing, .0014, detail.rings,
                    draft=.0012 if near else 0, extra=extra)]
    lugs = [(f.pcd / 2 * np.cos(a), f.pcd / 2 * np.sin(a)) for a in np.arange(5) * 72 * DEG]
    if near:
        holes = lambda p: np.stack([np.linalg.norm(p - c, axis=1) for c in lugs]).min(0) - .0098
        fl = lambda p: np.minimum(np.minimum(dish_r - np.linalg.norm(p, axis=1), np.linalg.norm(p, axis=1) - bore), holes(p))
        q, t = M.fill(M.contours(fl, .08, detail.step), fl, 0.0, detail.spacing)
        body.append((np.c_[q, np.full(len(q), floor)], t))
        body.append(M.revolve([(f.pad - .002, bore), (floor - .0015, bore), (floor, bore + .0012)], 60))
        body.append(M.revolve([(f.back + .001, .0815), (f.pad, .0790)], 72))
        w.centre['steel'] = []
        for c in lugs:
            cone, t = M.revolve([(floor - .0120, .0070), (floor - .0035, .0092), (floor, .0098)], 20)
            body.append((cone + [*c, 0], t))
            w.centre['steel'].append(M.prism(c, floor - .010, floor + .0130, .0088, 6, .3, .0016, .0010))
    else:
        body.append(M.revolve([(floor + .004, .001), (floor, .034), (floor, .072), (hub, .0745)], 20))
    w.centre['anthracite'] = body

    lip = f.lip                                 # stepped edge: a groove, then the broad outer flange
    outer = [(tip - .0045, .2174), (tip - .0008, .2184), (tip + .0006, .2194), (tip + .0006, .2212), (tip - .0006, .2222),
             (tip - .0002, .2232), (lip - .0052, .2243), (lip - .0016, .2262), (lip - .0003, .2292), (lip, .2330), (lip - .0008, .2358),
             (lip - .0028, FLANGE_R), (lip - .0060, .2368), (lip - .0080, .2350)]
    w.rim['anthracite'] = [M.revolve(_thin(outer, detail), detail.turn), M.revolve(_thin(inner_half(f, join + .001, .2040), detail), detail.turn)]
    if near:
        a = -90 * DEG + 4 * DEG
        w.centre['steel'] += [M.prism((.2075 * np.cos(a), .2075 * np.sin(a)), tip - .011, tip + .002, .0031, 10, 0, .0006)]
        for name, at, half in (('maker', 108, 10.5), ('model', 36, 8.0), ('forged', 180, 7.0), ('origin', -36, 10.0)):
            band = [(float(slope(r)) + .0021, r) for r in (.2078, .2105, .2132)]
            q, t, uv = M.patch(band, (at + half) * DEG, (at - half) * DEG, 24)
            w.decals.append((q, t[:, ::-1], np.c_[uv[:, 0], 1 - uv[:, 1]], name))
    w.blur = [(float(spoke(r)), r) for r in (.060, .074, .088, .110, .145, .180, .207, .2165)]
    return w


# ------------------------------------------------------------------ six spoke

SIX = np.arange(6) * 60 * DEG
LETTERS = {'bronze': 'print', 'white': 'engraved'}        # finish -> that of its lettering
SIX_WELL = .1995                                # where the openings end and the ledge inside the rim begins
BOWL = .0723                                    # edge of the round hollow the bolts sit in
_HALF = PchipInterpolator([.060, .085, .110, .150, .185, .2120], [.0300, .0268, .0232, .0203, .0210, .0228])
# the maker's section: how far up from the hub to its crest the face of a spoke has come, by distance from the centre
_RISE = PchipInterpolator([.0723, .0964, .1226, .1488, .1706, .1820], [0, .30, .607, .84, .96, 1.0])


def six_spoke_bars(p):
    return M.smax(.0010, *M.capsules(p, SIX, (.060, 0), (.2120, 0), lambda t: _HALF(.060 + .152 * t)))


def six_spoke_outline(p):
    r = np.linalg.norm(p, axis=1)
    d = M.smax(.0058, six_spoke_bars(p), .0765 - r)
    return np.minimum(M.smax(.0030, d, r - SIX_WELL), .2118 - r)


def six_spoke(f: Fit, detail=NEAR, paint='bronze'):
    near = detail.name == 'near'
    w = Wheel()
    lip, tip, ledge = f.lip, f.lip - .0035, f.lip - .0157
    hub = min(max(f.back + .020, lip - .050), lip - .006)       # as hollow as the caliper allows, 50 mm at most
    floor, seat, bore = max(f.pad + .012, hub - .033), f.pad + .006, .0350
    radius = lambda p: np.linalg.norm(p, axis=1)
    lugs = [(f.pcd / 2 * np.cos(a), f.pcd / 2 * np.sin(a)) for a in (np.arange(5) * 72 + 90) * DEG]
    holes = lambda p: np.stack([np.linalg.norm(p - c, axis=1) for c in lugs]).min(0) - .0093
    fall = PchipInterpolator([.182, .190, .1965, .2037, .2105, .2120], [tip, tip - .0016, tip - .0046, tip - .0088, ledge, ledge])

    def face(r):
        x = np.clip((r - .046) / (BOWL - .046), 0, 1)
        bowl = floor + (hub - floor) * (1 - np.sqrt(1 - .95 * x * x)) / (1 - .05 ** .5)
        return np.where(r < BOWL, bowl, np.where(r < .182, hub + (tip - hub) * _RISE(np.clip(r, BOWL, .182)), fall(np.clip(r, .182, .212))))

    def front(p):
        r, bars = radius(p), six_spoke_bars(p)
        top = face(r)
        on = _ease((bars + .0040) / .0050)                      # past the openings a spoke stands on the ledge
        end = ledge + on * np.maximum(top - .0012 * (1 - np.clip(bars / .003, 0, 1)) ** 2 - ledge, 0)
        k = _ease((r - .187) / (SIX_WELL - .187))
        return np.where(r < .187, top, (1 - k) * top + k * end)

    thick = PchipInterpolator([0, .085, .110, .140, .182, .1995, .3], [.034, .034, .034, .031, .0235, .0180, .0180])
    zback = lambda p: np.maximum(f.back, face(np.maximum(radius(p), BOWL)) - thick(radius(p)))
    join = max(f.back, float(face(np.array(SIX_WELL))) - .0180)
    if near:
        sd = lambda p: np.minimum(six_spoke_outline(p), np.minimum(radius(p) - bore, holes(p)))
        wall = lambda p: np.where(radius(p) < bore + .003, f.pad - .002, np.where(holes(p) < .003, seat, zback(p)))
        rings = np.r_[np.linspace(.040, .066, 8), .0685, .0762, .0790]
        turn = np.arange(260) * 2 * np.pi / 260                 # the hollow's edge: rings in step, close enough to stay crisp
        extra = [ring_points(rings, 132)] + [np.c_[r * np.cos(turn), r * np.sin(turn)] for r in (.0700, .0709, .0717, BOWL, .0731, .0740)]
        g = np.arange(-.212, .212, .0013)                       # fine where a spoke's sides come down onto the ledge
        g = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2) + .0002
        g = g[(radius(g) > .1890) & (radius(g) < .2106)]
        b = six_spoke_bars(g)
        extra.append(g[(b > -.0050) & (b < .0036)])
        rs = np.arange(.082, .2085, .0040)                      # rows along each spoke, so its hollow is smooth
        for s in (-.014, -.007, 0, .007, .014):
            extra += [np.c_[rs * np.cos(a) - s * np.sin(a), rs * np.sin(a) + s * np.cos(a)] for a in SIX]
        body = [M.plate(sd, .22, front, wall, None, detail.step, detail.spacing, .0018, detail.rings, draft=.0012, extra=np.vstack(extra))]
        wide = lambda p: np.minimum(six_spoke_outline(p) + .0015, radius(p) - .0735)
        p, t = M.fill(M.contours(wide, .22, detail.step * 1.5), wide, 0.0, detail.spacing * 2)
        body.append((np.c_[p, zback(p)], t[:, ::-1]))
        body.append(M.revolve([(f.back + .001, .0738), (f.pad, .0715), (f.pad, bore)], 72))            # hub boss behind the spokes
        w.centre['steel'] = []
        for c in lugs:
            q, t = M.revolve([(seat - .0060, .0068), (seat, .0095)], 24)
            body.append((q + [*c, 0], t))
            w.centre['steel'].append(M.prism(c, seat - .004, seat + .0190, .0083, 6, .3, .0018, .0012))
        w.centre['barrel'] = [_hub_end(f, bore)]
        a = -98 * DEG                                           # valve, out of the ledge at the bottom
        w.centre['seal'] = [M.prism((.2045 * np.cos(a), .2045 * np.sin(a)), ledge - .004, ledge + .0115, .0042, 12, 0, .0010)]
    else:
        sd = lambda p: np.minimum(six_spoke_outline(p), radius(p) - BOWL)
        body = [M.plate(sd, .22, front, zback, None, detail.step, detail.spacing, .0016, detail.rings)]
        rows = (.001, .034, .050, .062, .0725) if detail.name == 'mid' else (.001, .050, .0725)
        body.append(M.revolve([(float(face(np.array(r))), r) for r in rows], 24 if detail.name == 'mid' else 14))
    w.centre[paint] = body

    # one piece with the spokes: a deep groove, a ridge, the channel with the lettering, and the curled edge
    outer = [(ledge - .0020, .2098), (ledge - .0006, .2112), (ledge, .2128), (lip - .0148, .2146), (lip - .0128, .2164), (lip - .0095, .2179),
             (lip - .0055, .2192), (lip - .0042, .2205), (lip - .0046, .2219), (lip - .0072, .2231), (lip - .0088, .2243), (lip - .0088, .2300),
             (lip - .0076, .2318), (lip - .0045, .2331), (lip - .0012, .2339), (lip, .2351), (lip - .0006, .2364), (lip - .0028, FLANGE_R),
             (lip - .0060, .2368), (lip - .0080, .2350)]
    w.rim[paint] = [M.revolve(_thin(outer, detail), detail.turn), M.revolve(_thin(inner_half(f, join + .001, SIX_WELL + .0005), detail), detail.turn)]
    if near:
        words = []                                              # as on the real wheel: round the channel and along one spoke
        for text, at, wide_, up in (('RAYS ENG', 150, .054, 1), ('FORGED', 30, .046, 1), ('MADE IN JAPAN', -30, .074, -1), ('S-PLUS', -150, .044, -1)):
            q, t = M.lettering(text, wide_, .0036, 'ariblk.ttf')
            a, r = at * DEG - up * q[:, 0] / .2271, .2271 + up * q[:, 1]                # upright from the centre, or from outside
            words.append((np.c_[r * np.cos(a), r * np.sin(a), np.full(len(q), lip - .0085)], t))
        for text, mid, v, size, font, slant in (('VOLK RACING', .137, .0016, (.088, .0112), 'impact.ttf', .22), ('O R I G I N A L', .137, -.0070, (.078, .0026), 'arialbd.ttf', 0)):
            q, t = M.lettering(text, *size, font, slant)
            words.append((np.c_[q[:, 0] + mid, q[:, 1] + v, face(q[:, 0] + mid) + .0003], t))
        w.centre[LETTERS[paint]] = words
    w.blur = [(float(face(np.array(r))), r) for r in (.060, .0723, .0964, .1226, .1488, .1706, .182, .190)] + [(ledge + .002, .2037), (ledge + .0005, .2110)]
    return w


WHEELS = {'split_mesh': split_mesh, 'ten_spoke': ten_spoke, 'six_spoke': six_spoke}
FINISHES = {'split_mesh': ('gold',), 'ten_spoke': ('anthracite',), 'six_spoke': ('bronze', 'white')}      # the first is the default


def make(name, f, detail=NEAR, finish=None):
    """A wheel at the size its Fit asks for. The hub stays as drawn, the spokes are drawn out, and the rim keeps its section."""
    finish = finish or FINISHES[name][0]
    assert finish in FINISHES[name], f'{name} does not come in {finish}: there is {", ".join(FINISHES[name])}'
    w = WHEELS[name](f, detail, finish) if len(FINISHES[name]) > 1 else WHEELS[name](f, detail)
    grow = (f.size - 18) * INCH
    if not grow:
        return w
    wider = lambda r: r + grow * _ease((r - .088) / .097)

    def out(p):
        r = np.hypot(p[:, 0], p[:, 1])
        k = wider(r) / np.maximum(r, 1e-9)
        return np.c_[p[:, 0] * k, p[:, 1] * k, p[:, 2]]
    for part in (w.centre, w.rim):
        for kind in part:
            part[kind] = [(out(p), t) for p, t in part[kind]]
    w.decals = [(out(p), t, uv, n) for p, t, uv, n in w.decals]
    w.blur = [(h, float(wider(np.array(r)))) for h, r in w.blur]
    return w
