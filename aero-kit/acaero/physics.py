"""Aero physics: read a car's wings, estimate its downforce balance, and add wings for the kit's parts.

The game's model, as far as the Kunos data shows it:
    force = 0.5 * rho * v^2 * (CHORD * SPAN) * LUT_AOA(angle) * GAIN * LUT_GH(height)
with positive lift coefficients meaning downforce and POSITION measured from the centre of gravity.
The estimate here is static: no pitch or rake, and ride height taken from the unloaded suspension.
The coefficients given to the kit's parts are textbook placeholders, not measured or validated values.
"""
import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from .acd import Data

RHO = 1.2
G = 9.81
PARTS = {'wing': 'REAR_WING', 'splitter': 'SPLITTER', 'canards': 'CANARDS', 'floor': 'FLOOR'}


@dataclass
class WingDef:
    name: str
    chord: float
    span: float
    pos: tuple                      # aero.ini POSITION: x, y, z in metres from the centre of gravity, +z forward
    angle: float                    # degrees
    cl: np.ndarray                  # (N, 2) angle of attack in degrees -> lift coefficient, + is downforce
    cd: np.ndarray                  # (N, 2) angle of attack in degrees -> drag coefficient
    gh_cl: np.ndarray | None = None  # (N, 2) height above ground in metres -> lift multiplier
    gh_cd: np.ndarray | None = None
    cl_gain: float = 1.0
    cd_gain: float = 1.0
    yaw_cl_gain: float = 0.0
    setup: dict | None = None       # the setup.ini entry that makes the angle adjustable in the pits
    kind: str = ''                  # one of Kit.PARTS for a kit part
    index: int | None = None        # n of [WING_n], for wings the car already has


@dataclass
class CarAero:
    wings: list                     # the car's own WingDefs
    controllers: list               # (wing index, speed km/h -> added angle table, low limit, high limit)
    offset: tuple                   # car.ini GRAPHICS_OFFSET
    wheelbase: float
    front_weight: float             # CG_LOCATION: share of the static weight on the front axle
    cg_height: float
    notes: list = field(default_factory=list)   # what the estimate had to guess or leave out for this car

    @classmethod
    def from_data(cls, files):
        files = Data(files)
        aero, susp, tyres, car = (_ini(files[n]) for n in ('aero.ini', 'suspensions.ini', 'tyres.ini', 'car.ini'))
        basic, notes = susp.get('BASIC', {}), []
        assert 'WHEELBASE' in basic and 'CG_LOCATION' in basic, 'suspensions.ini has no WHEELBASE / CG_LOCATION'
        front = _num(basic['CG_LOCATION'])
        try:    # unloaded: ignores spring sag and rod length, the weak input for anything ground-height dependent
            height = (front * (_num(tyres['FRONT']['RADIUS']) - _num(susp['FRONT']['BASEY']))
                      + (1 - front) * (_num(tyres['REAR']['RADIUS']) - _num(susp['REAR']['BASEY'])))
        except KeyError as e:
            height = 0.35
            notes.append(f'no {e.args[0]} in the tyre / suspension data: assumed the centre of gravity is 0.35 m up')

        def table(ref):
            return _table(files, ref, notes)
        wings = [WingDef(name=w.get('NAME', sec), chord=_num(w.get('CHORD')), span=_num(w.get('SPAN')),
                         pos=_floats(w.get('POSITION', '0,0,0')), angle=_num(w.get('ANGLE')),
                         cl=table(w.get('LUT_AOA_CL')), cd=table(w.get('LUT_AOA_CD')),
                         gh_cl=table(w.get('LUT_GH_CL')), gh_cd=table(w.get('LUT_GH_CD')),
                         cl_gain=_num(w.get('CL_GAIN', '1')), cd_gain=_num(w.get('CD_GAIN', '1')),
                         yaw_cl_gain=_num(w.get('YAW_CL_GAIN')), index=int(sec[5:]))
                 for sec, w in aero.items() if re.fullmatch(r'WING_\d+', sec)]
        ctrl = [(int(_num(c.get('WING'))), t, _num(c.get('DOWN_LIMIT'), -1e9), _num(c.get('UP_LIMIT'), 1e9))
                for sec, c in aero.items() if sec.startswith('DYNAMIC_CONTROLLER')
                if c.get('INPUT') == 'SPEED_KMH' and c.get('COMBINATOR') == 'ADD'
                if (t := table(c.get('LUT'))) is not None]
        offset = (*_floats(car.get('BASIC', {}).get('GRAPHICS_OFFSET', '0,0,0')), 0.0, 0.0, 0.0)[:3]
        return cls(wings, ctrl, offset, _num(basic['WHEELBASE']), front, height, notes)

    def to_physics(self, model_pos):
        """A point in the .kn5's space, as an aero.ini POSITION."""
        return tuple(float(m) + o for m, o in zip(model_pos, self.offset))


def _ini(data):
    out, sec = {}, None
    for line in data.decode('latin-1').splitlines():
        line = re.split(r';|//', line, maxsplit=1)[0].strip()
        if line.startswith('['):
            sec = out.setdefault(line[1:].split(']')[0].strip(), {})
        elif '=' in line and sec is not None:
            k, v = line.split('=', 1)
            sec.setdefault(k.strip(), v.strip())
    return out


def _num(text, default=0.0):
    """The number a value starts with, as the game reads it: mods get away with '0.30.5' and trailing junk."""
    m = re.match(r'\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?', text or '')
    return float(m[0]) if m else default


def _floats(text):
    return tuple(_num(t) for t in text.split(','))


def _table(files, ref, notes):
    """A lookup table named in an ini: a .lut file of 'x|y' lines, or inline as (|x=y|x=y|).

    None when the ini leaves it blank, and also when it names a file the car does not have, which plenty of mods do.
    """
    if not ref:
        return None
    if ref.startswith('('):
        pts = [p.split('=')[:2] for p in ref.strip('()').split('|') if '=' in p]
    elif ref in files:
        lines = (re.split(r';|//', line, maxsplit=1)[0] for line in files[ref].decode('latin-1').splitlines())
        pts = [line.split('|')[:2] for line in lines if '|' in line]
    else:
        pts = []
    if not pts:
        notes.append(f'lookup table {ref} is missing or empty: left out of the estimate')
        return None
    return np.array(sorted((_num(a), _num(b)) for a, b in pts))


def _look(table, x, blank=1.0):
    """Linear between points, held flat beyond the ends. A table the ini leaves blank gives `blank`."""
    return blank if table is None else float(np.interp(x, table[:, 0], table[:, 1]))


# ---------------------------------------------------------------- the kit's parts

ENDPLATE_SPAN = 1.25    # endplates make a wing work as if its span were this much longer; without them it is not


def _wing_tables(span, chord, efficiency=0.75, flap=None, plates=True):
    """A cambered wing: lift rises to a stall near 14 degrees, drag is profile plus induced.

    `flap` is (flap chord / main chord, flap angle in degrees) for a two-element wing, with `chord` then the two
    chords together. A slotted flap adds the lift thin-aerofoil theory gives its share of the chord at about 60%
    effectiveness (less past 20 degrees), a fifth of it lost by the stall, which the slot delays two degrees;
    its profile drag follows the usual 0.9 * (flap share)^1.38 * sin^2(angle).
    """
    ar, lift, stall, cd0 = span / chord, 1.0, 14, 0.02
    if not plates:      # the baseline wing has endplates
        efficiency /= ENDPLATE_SPAN
        lift = (ar / (ar + 2)) / (ar * ENDPLATE_SPAN / (ar * ENDPLATE_SPAN + 2))
    k = math.pi * ar * efficiency
    cl = [(-4, 0.0), (0, 0.45), (2, 0.65), (4, 0.85), (6, 1.02), (8, 1.17), (10, 1.28), (12, 1.35), (14, 1.38),
          (16, 1.25), (20, 0.90)]
    if flap:
        share, angle = flap[0] / (1 + flap[0]), min(max(flap[1], 0.0), 45.0)
        th = math.acos(2 * share - 1)
        more = 0.1 * (1 - (th - math.sin(th)) / math.pi) * float(np.interp(angle, [0, 20, 45], [0.6, 0.6, 0.4])) * angle
        rise = np.maximum.accumulate([c + more * (1 - 0.2 * max(a, 0) / 14) for a, c in cl[:-2]])
        top = float(rise[-1]) + 0.02
        cl = [(a, float(c)) for (a, _), c in zip(cl, rise)] + [(16, top), (18, top * 1.25 / 1.38), (22, top * 0.90 / 1.38)]
        stall, cd0 = 16, cd0 + 0.9 * share ** 1.38 * math.sin(math.radians(angle)) ** 2
    if lift != 1.0 or flap:
        cl = [(a, round(c * lift, 4)) for a, c in cl]
    cd = [(a, round(cd0 + c * c / k + (0.06 if a >= stall + 2 else 0) + (0.10 if a >= stall + 6 else 0), 4)) for a, c in cl]
    if flap:            # so much of this wing's drag is induced that losing lift in the stall must not make it slipperier
        peak = max(d for a, d in cd if a <= stall)
        cd = [(a, max(d, round(peak + 0.06 + (0.10 if a >= stall + 6 else 0), 4)) if a > stall else d) for a, d in cd]
    return np.array(cl, float), np.array(cd)


SPLITTER_CL = np.array([(-4, 0.25), (0, 0.42), (2, 0.46), (4, 0.44)])
SPLITTER_CD = np.array([(-4, 0.02), (0, 0.02), (4, 0.03)])
# The game can only adjust a wing's angle in the pits, so that is what the splitter's setting is: the tables above
# are written to the car moved along by SPLITTER_MID, which makes setting 2 the plate as designed, 0 about a
# fifth less downforce and 4 a tenth more. The plate in the model does not move.
SPLITTER_TRIM, SPLITTER_MID = (0, 4), 2
# a splitter works best close to the ground and fades as it rises
SPLITTER_GH = np.array([(0, 0), (0.02, 0.6), (0.04, 1.15), (0.06, 1.10), (0.08, 1.05), (0.10, 1.00), (0.13, 0.90),
                        (0.16, 0.75), (0.20, 0.55), (0.30, 0.30)])
# Tunnels in the splitter are small diffusers of their own, modelled like the floor's: a ramp that lets the air
# under the plate slow down again, so the air ahead of it runs faster and at lower pressure.
TUNNEL_EXIT_CP = -0.05  # they empty into the wheel wells, where the pressure is close to that of the open air
TUNNEL_HOLD = 0.6       # share of the throat's suction that the plate ahead of a tunnel, and the tunnel, hold on average


def tunnel_cl(x):
    """Lift coefficient the tunnels add on the splitter's plan area. x is the splitter anchor's extra (None for a
    plain plate): tunnel_share of the span, tunnel_rise at the exit, clearance of the plate's underside."""
    if not x or x.get('tunnel_rise', 0) <= 0:
        return 0.0
    ratio = 1 + x['tunnel_rise'] / max(x['clearance'], 0.02)
    recovery = float(RAMP_EFF[0, 1]) * min(1.0, 3.0 / ratio) * (1 - 1 / ratio ** 2)
    throat = (recovery - TUNNEL_EXIT_CP) / (1 - recovery)
    return x['tunnel_share'] * TUNNEL_HOLD * (throat + TUNNEL_EXIT_CP)


CANARD_RISE = 14.0      # the rise angle the canard coefficients below are for; they scale with the kit's rise


# The floor and its diffuser, as a duct: the ramp slows the air leaving under the car, so the air entering the
# ramp (the throat) has to be faster and at lower pressure, and that suction reaches forward under the floor.
BASE_CP = -0.15         # pressure coefficient behind the car, which the diffuser empties into
RAMP_EFF = np.array([(0, 0.55), (10, 0.55), (13, 0.50), (18, 0.25), (25, 0.15)])   # ramp angle -> share of the ideal
                        # pressure recovery it manages: steeper than about 13 degrees the flow leaves the ramp
FLOOR_LEAK = 0.12       # share of the throat's suction the floor ahead holds on average at FLOOR_REF_H: the sides are
FLOOR_REF_H = 0.11      # open, so air leaks in, less so the closer the floor is to the road
RAMP_HOLD, RAMP_FENCE = 0.32, 0.03      # the same for the ramp with only its outer walls, and what each fence adds
RAMP_BARE = 0.8         # a ramp without even its outer walls keeps this much of RAMP_HOLD
CHOKE_H = 0.035         # closer to the road than this the gap starts to fill with slow air
FLOOR_LOAD_AT = 0.45    # the floor's suction acts this share of its length ahead of the kick; the ramp's a third back
FLOOR_SKIN, FLOOR_DRAG = 0.004, 0.05    # drag: skin friction per plan area, plus a share of the downforce
FLOOR_HEIGHTS = (0.02, 0.035, 0.05, 0.065, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50)


def floor_forces(h, angle, x):
    """Downforce of the floor ahead of the kick and of the ramp, each as an area in m2 (force / dynamic pressure),
    with the plate's underside h above the road. x is the floor anchor's extra, see parts.build_floor."""
    h = max(float(h), 1e-3)
    ratio = 1 + x['ramp_len'] * math.tan(math.radians(max(angle, 0.0))) / h      # exit height over throat height
    recovery = float(np.interp(angle, RAMP_EFF[:, 0], RAMP_EFF[:, 1])) * min(1.0, 3.0 / ratio) * (1 - 1 / ratio ** 2)
    throat = (recovery - BASE_CP) / (1 - recovery)              # suction at the kick, as a positive coefficient
    choke = min(1.0, h / CHOKE_H)
    leak = min(0.30, FLOOR_LEAK * math.sqrt(FLOOR_REF_H / h))
    floor = x['floor_area'] * (0.4 + 0.6 * x['fed']) * leak * throat * choke
    hold = RAMP_HOLD * (1.0 if x['fences'] >= 2 else RAMP_BARE) + RAMP_FENCE * min(max(x['fences'] - 2, 0), 5)
    return floor, x['ramp_area'] * hold * (throat - BASE_CP) / 2 * choke


def _floor_wing(car, a, w):
    """The floor as one aero section. Its downforce depends on ground clearance far more than on anything else,
    so that is what the game is given: flat angle tables, and a height table taken from floor_forces."""
    x, area = a.extra, a.span * a.chord
    floor, ramp = floor_forces(x['clearance'], a.angle, x)
    cl = (floor + ramp) / area
    cd = FLOOR_SKIN + FLOOR_DRAG * cl
    heights = sorted({*FLOOR_HEIGHTS, round(x['clearance'], 3)})
    gain = [sum(floor_forces(h, a.angle, x)) / (floor + ramp) for h in heights]
    gh_cl = np.array([(0.0, 0.0)] + list(zip(heights, gain))).round(4)
    gh_cd = np.array([(0.0, FLOOR_SKIN / cd)] + [(h, (FLOOR_SKIN + FLOOR_DRAG * cl * g) / cd) for h, g in zip(heights, gain)]).round(4)
    ahead = (floor * FLOOR_LOAD_AT * x['floor_len'] - ramp * x['ramp_len'] / 3) / (floor + ramp)
    w['pos'] = car.to_physics((a.pos[0], a.pos[1], a.pos[2] + x['front_sign'] * ahead))
    flat = lambda c: np.array([(-4, c), (0, c), (4, c)]).round(5)
    return WingDef(angle=0.0, cl=flat(cl), cd=flat(cd), gh_cl=gh_cl, gh_cd=gh_cd, yaw_cl_gain=-0.05, **w)


def kit_wings(car, kit, anchors):
    """A WingDef for each enabled part of the kit that the fit produced an anchor for."""
    out = []
    for kind, name in PARTS.items():
        a = anchors.get(kind)
        if a is None or not getattr(kit, kind).enabled:
            continue
        w = dict(name=name, chord=float(a.chord), span=float(a.span), pos=car.to_physics(a.pos), kind=kind)
        if kind == 'wing':
            q = kit.wing
            cl, cd = _wing_tables(a.span, a.chord, flap=(q.flap_chord, q.flap_angle) if q.elements >= 2 else None,
                                  plates=q.endplate != 'none')
            lo, hi = min(0, math.floor(a.angle)), max(12, math.ceil(a.angle))
            out.append(WingDef(angle=float(a.angle), cl=cl, cd=cd, yaw_cl_gain=-0.20, **w,
                               setup=dict(NAME='Rear wing', MIN=lo, MAX=hi, STEP=1, HELP='HELP_REAR_WING')))
        elif kind == 'splitter':
            more = tunnel_cl(a.extra)
            cl, cd = (SPLITTER_CL, SPLITTER_CD) if not more else ((SPLITTER_CL + (0, more)).round(4), (SPLITTER_CD + (0, 0.1 * more)).round(4))
            lo, hi = SPLITTER_TRIM
            out.append(WingDef(angle=float(min(max(kit.splitter.trim, lo), hi)), cl=cl + (SPLITTER_MID, 0), cd=cd + (SPLITTER_MID, 0),
                               gh_cl=SPLITTER_GH, yaw_cl_gain=-0.05, **w,
                               # CLICKS: the pits show it as a position counted from MIN, not as an angle in degrees
                               setup=dict(NAME='Front splitter', MIN=lo, MAX=hi, STEP=1, HELP='HELP_FRONT_SPLITTER', CLICKS=2)))
        elif kind == 'floor':
            out.append(_floor_wing(car, a, w))
        else:
            # fixed parts: their tilt is built into the coefficients rather than given to the game as an angle
            f = min(max(kit.canards.rise, 0.0), 25.0) / CANARD_RISE
            cl = np.array([(-4, 0.5 * f), (0, 0.7 * f), (4, 0.8 * f)]).round(4)
            cd = np.array([(-4, 0.02 + 0.16 * f * f), (0, 0.02 + 0.18 * f * f), (4, 0.02 + 0.22 * f * f)]).round(4)
            out.append(WingDef(angle=0.0, cl=cl, cd=cd, yaw_cl_gain=-0.05, **w))
    return out


# ---------------------------------------------------------------- the car's own wing, when the kit replaces it

def stock_rear(car):
    """The car's own aero section that its rear wing is part of, or None. The game's data seldom gives a wing a
    section to itself: Kunos cars have one for the whole rear of the body, and that is the one found here, as the
    highest section acting well behind the middle of the car that makes downforce as the car stands."""
    back = [w for w in car.wings if w.pos[2] < -0.25 * car.wheelbase and w.chord * w.span > 0
            and _look(w.cl, w.angle, 0.0) * w.cl_gain > 0]
    return max(back, key=lambda w: w.pos[1], default=None)


def less_stock_wing(car, share):
    """The car's aero with its own rear wing taken off: (the car with `share` of the rear section's lift and drag
    gone, what was cut as dict(index, name, keep)), or (the car as it was, None) where it has no such section.

    The share is the user's estimate: nothing in the data says how much of the section is wing and how much is
    the body under it. Drag goes by the same share as lift."""
    w = stock_rear(car)
    if w is None:
        return car, None
    keep = 1.0 - min(max(float(share), 0.0), 1.0)
    cut = replace(w, cl_gain=w.cl_gain * keep, cd_gain=w.cd_gain * keep)
    return replace(car, wings=[cut if x is w else x for x in car.wings]), dict(index=w.index, name=w.name, keep=keep)


# ---------------------------------------------------------------- balance

def balance(car, wings=(), speeds=(100, 150, 200, 250), rho=RHO):
    """Drag and downforce of the car's own wings plus the given ones, per speed, split between the axles.

    Each row: kmh, drag_n, down_kg, front_kg, rear_kg, front_pct (None while there is no net downforce) and
    'wings', the per-wing (name, down_kg, drag_n).
    """
    rows = []
    for kmh in speeds:
        q = 0.5 * rho * (kmh / 3.6) ** 2
        drag = down = front = 0.0
        each = []
        for w in (*car.wings, *wings):
            aoa = w.angle + sum(min(max(_look(t, kmh), lo), hi) for i, t, lo, hi in car.controllers if i == w.index)
            h = car.cg_height + w.pos[1]
            area = q * w.chord * w.span
            d = area * _look(w.cd, aoa, 0.0) * w.cd_gain * _look(w.gh_cd, h)
            l = area * _look(w.cl, aoa, 0.0) * w.cl_gain * _look(w.gh_cl, h)
            drag, down = drag + d, down + l
            # share of a vertical force carried by the front axle: its distance ahead of the rear axle over the wheelbase
            front += l * (w.pos[2] + car.wheelbase * car.front_weight) / car.wheelbase
            each.append((w.name, l / G, d))
        rows.append(dict(kmh=kmh, drag_n=drag, down_kg=down / G, front_kg=front / G, rear_kg=(down - front) / G,
                         front_pct=100 * front / down if down > 0 else None, wings=each))
    return rows


# ---------------------------------------------------------------- writing

def _lut_bytes(table, eol):
    return ''.join(f'{a:g}|{b:g}{eol}' for a, b in table).encode('latin-1')


def _append(data, block, eol):
    return data + (eol * 2 + block.strip('\n') + '\n').replace('\n', eol).encode('latin-1')


def _scale_gains(aero, index, keep):
    """aero.ini with the CL_GAIN and CD_GAIN of [WING_index] multiplied by `keep`; a gain the section leaves out is 1."""
    m = re.search(rb'(?ms)^[ \t]*\[WING_%d\][^\r\n]*(\r?\n)(.*?)(?=^[ \t]*\[|\Z)' % index, aero)
    assert m, f'aero.ini has no [WING_{index}] to take the car\'s own wing off'
    body = m[2]
    for key in (b'CL_GAIN', b'CD_GAIN'):
        line = re.search(rb'(?m)^([ \t]*%s[ \t]*=[ \t]*)([^;\r\n]*?)([ \t]*(?:;[^\r\n]*)?\r?)$' % key, body)
        if line:
            new = b'%s%g%s' % (line[1], _num(line[2].decode('latin-1'), 1.0) * keep, line[3])
            body = body[:line.start()] + new + body[line.end():]
        else:
            body = b'%s=%g%s' % (key, keep, m[1]) + body
    return aero[:m.start(2)] + body + aero[m.end(2):]


def apply(files, wings, cut=None):
    """The car's data with the wings added: aero.ini sections, their lookup tables and the pit setup entry.

    Existing wings keep their numbers, because setup.ini and the dynamic controllers refer to them by number.
    `cut` is what less_stock_wing() took off for a wing of the car's own that is being replaced: that section's
    gains are scaled, and its pit setup entry goes, since there is no longer a wing there to adjust. The kit's
    wing takes that entry's place on the AERO tab.
    """
    out = Data(files)
    out.header = getattr(files, 'header', b'')
    aero = out['aero.ini']
    eol = '\r\n' if b'\r\n' in aero else '\n'
    n = max((int(i) for i in re.findall(rb'(?m)^[ \t]*\[WING_(\d+)\]', aero)), default=-1) + 1
    setup = out.get('setup.ini', b'')
    place = None
    if cut:
        aero = _scale_gains(aero, cut['index'], cut['keep'])
        # only the entry's own lines: comment banners below it belong to whatever comes next
        old = re.search(rb'(?m)^[ \t]*\[WING_%d\][^\r\n]*\r?\n(?:[ \t]*[A-Za-z_0-9]+[ \t]*=[^\r\n]*(?:\r?\n|\Z))*' % cut['index'], setup)
        if old:
            was = _ini(old[0]).get(f'WING_{cut["index"]}', {})
            place = (was.get('POS_X'), was.get('POS_Y')) if was.get('TAB') == 'AERO' and 'POS_Y' in was else None
            setup = setup[:old.start()] + setup[old.end():]
    for w in wings:
        low = w.name.lower()
        luts = {'LUT_AOA_CL': (f'aerokit_{low}_AOA_CL.lut', w.cl), 'LUT_AOA_CD': (f'aerokit_{low}_AOA_CD.lut', w.cd),
                'LUT_GH_CL': (f'aerokit_{low}_GH_CL.lut', w.gh_cl), 'LUT_GH_CD': (f'aerokit_{low}_GH_CD.lut', w.gh_cd)}
        ref = {}
        for key, (name, table) in luts.items():
            ref[key] = '' if table is None else name
            if table is not None:
                assert name not in out, f'{name} already exists in the car data'
                out[name] = _lut_bytes(table, eol)
        aero = _append(aero, f"""
[WING_{n}]
NAME={w.name}
CHORD={w.chord:g}
SPAN={w.span:g}
POSITION={w.pos[0]:.3f},{w.pos[1]:.3f},{w.pos[2]:.3f}
LUT_AOA_CL={ref['LUT_AOA_CL']}
LUT_GH_CL={ref['LUT_GH_CL']}
CL_GAIN={w.cl_gain:g}
LUT_AOA_CD={ref['LUT_AOA_CD']}
LUT_GH_CD={ref['LUT_GH_CD']}
CD_GAIN={w.cd_gain:g}
ANGLE={w.angle:g}
YAW_CL_GAIN={w.yaw_cl_gain:g}
ZONE_FRONT_CL=0
ZONE_FRONT_CD=0
ZONE_REAR_CL=0
ZONE_REAR_CD=0
ZONE_LEFT_CL=0
ZONE_LEFT_CD=0
ZONE_RIGHT_CL=0
ZONE_RIGHT_CD=0
""", eol)
        # some mods carry a setup entry for a wing number they never defined: it would take over the new wing
        setup = re.sub(rb'(?ms)^[ \t]*\[WING_%d\].*?(?=^[ \t]*\[|\Z)' % n, b'', setup)
        if w.setup:
            s = w.setup
            tab = [v for v in _ini(setup).values() if v.get('TAB') == 'AERO']
            rows = [float(v['POS_Y']) for v in tab if 'POS_Y' in v]
            row = max(rows) + 1 if rows else 0      # below whatever the car's AERO tab already holds
            name = s['NAME']
            if name.lower() in {v.get('NAME', '').lower() for v in tab}:    # the car has its own: tell the two apart
                name = f'Kit {name[:1].lower()}{name[1:]}'
            col = 0.5
            if place and w.kind == 'wing':          # where the car's own wing was adjusted until now
                col, row = _num(place[0], 0.5), _num(place[1])
            setup = _append(setup, f"""
[WING_{n}]
SHOW_CLICKS={s.get('CLICKS', 0)}
TAB=AERO
NAME={name}
MIN={s['MIN']}
MAX={s['MAX']}
STEP={s['STEP']}
POS_X={col:g}
POS_Y={row:g}
HELP={s['HELP']}
""", '\r\n' if b'\r\n' in setup else eol)
        n += 1
    out['aero.ini'] = aero
    if setup:
        out['setup.ini'] = setup
    return out
