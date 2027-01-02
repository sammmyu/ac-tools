"""A build, which is the parts chosen for one car and how they are set, and what each part does to the car's data.

The parts go on in a fixed order: weight, tyres, coilovers, anti-roll bars, brakes, power. Coilovers come after weight
because ride height and damping are worked out for the car as it will weigh, and against the car as it came, so the
same build always gives the same car whatever was on it before."""
import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import sizes
from .car import (AXLES, DAMPING, G, UNIT, WHEELS, Car, append, bars, block, brakes, compounds, eol, facts, fmt, grip, ini, num,
                  pit_entry, power_curve, put, set_pit_entry, setv, table, table_text, text)

GRIP = ('DY0', 'DY1', 'DX0', 'DX1', 'DY_REF', 'DX_REF')     # every number a compound's grip is read from
GRIP_CURVES = ('DY_CURVE', 'DX_CURVE')      # or the tables of grip against load it is read from instead
HEIGHT_RANGE = (-40, 10)        # mm the ride height may be moved from where the car sits now
HEIGHT_MENU = (30, 10)          # mm the pit menu then lets it go down and up from there
SPRING_LIMITS = (10, 600)      # N/mm a spring or wheel rate may be given as, which only keeps slips of the keyboard out
FADE_OVER = 20.0                # a tyre that goes off when hot has lost its whole share this many degrees past its window
# The heat model of the game's own semi-slicks, as its M3 E92 has it: what heats and cools the tyre at each end, grip
# against temperature, and how many psi under its best hot pressure the tyre starts cold
SEMI_HEAT = {
    'FRONT': dict(SURFACE_TRANSFER='0.0150', PATCH_TRANSFER='0.00027', CORE_TRANSFER='0.00015', INTERNAL_CORE_TRANSFER='0.0017',
                  FRICTION_K='0.05200', ROLLING_K='0.20', GRAIN_GAMMA='1', GRAIN_GAIN='0.4', BLISTER_GAMMA='1', BLISTER_GAIN='0.3',
                  COOL_FACTOR='2.32', SURFACE_ROLLING_K='1.12543'),
    'REAR': dict(SURFACE_TRANSFER='0.0150', PATCH_TRANSFER='0.00027', CORE_TRANSFER='0.00018', INTERNAL_CORE_TRANSFER='0.0014',
                 FRICTION_K='0.04847', ROLLING_K='0.18', GRAIN_GAMMA='1', GRAIN_GAIN='0.4', BLISTER_GAMMA='1', BLISTER_GAIN='0.3',
                 COOL_FACTOR='2.54', SURFACE_ROLLING_K='1.01791')}
SEMI_CURVE = [(0, 0.8), (20, 0.92), (40, 0.95), (60, 0.98), (75, 1.0), (85, 1.0), (95, 1.0), (105, 0.97), (140, 0.95), (160, 0.88),
              (200, 0.82), (220, 0.8), (250, 0.6)]
SEMI_GAIN = {'FRONT': 5, 'REAR': 6}
# where each damper adjuster goes on the pit menu's DAMPERS tab (row, help text), as the game's own race cars have them
DAMPER_ROW = {'DAMP_BUMP': (0, 'BUMP'), 'DAMP_FAST_BUMP': (1, 'FBUMP'), 'DAMP_REBOUND': (2, 'REBOUND'),
              'DAMP_FAST_REBOUND': (3, 'FREBOUND')}
# a compound's class where the catalogue has no profile of the car, from what the game's own cars call theirs
CLASS_BY_NAME = (('semi', 'cup2'), ('street', 'max_performance'))

# what a spring is given as in a build: its own rate where the car's motion ratios are known, else the rate at the wheel
SPRING_KEYS = {'spring': 'springs_n_mm', 'wheel': 'wheel_rates_n_mm'}


@dataclass
class Build:
    # {'part': id, 'ride_height_mm': [front, rear], 'clicks': {adjuster: clicks from soft}}, and to fit other springs than
    # the kit's own 'springs_n_mm': [front, rear], or 'wheel_rates_n_mm' on a car whose motion ratios are not known.
    # None at either end keeps the kit's spring there
    coilovers: dict = None
    anti_roll_bars: dict = None     # {'part': id, 'holes': [front, rear]}: each counted from the softest, 0; None keeps the car's own bar
    brake_pads: str = None      # a pad of the brake pads category; None keeps the pads the car came with
    brake_kit: str = None       # a kit of the brake kit category; None keeps the car's own calipers and discs
    tyres: list = field(default_factory=list)       # part ids; the first becomes the tyre the car starts on
    tyre_size: dict = None      # {'front': '265/35R18', 'rear': '295/30R18'}, as typed; an end left out keeps the car's size
    weight: str = 'full'        # a level of the weight category
    power: float = 0.0          # percent on the whole torque curve
    suffix: str = 'tuned'       # a new car's folder is <car>_<suffix>

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        assert not unknown, f'unknown build settings: {sorted(unknown)}'
        b = cls(**d)
        if b.coilovers:
            unknown = set(b.coilovers) - {'part', 'ride_height_mm', 'clicks', *SPRING_KEYS.values()}
            assert not unknown and 'part' in b.coilovers, f'coilover settings need "part" and may not have {sorted(unknown)}'
        if b.anti_roll_bars:
            unknown = set(b.anti_roll_bars) - {'part', 'holes'}
            assert not unknown and 'part' in b.anti_roll_bars, f'anti-roll bar settings need "part" and may not have {sorted(unknown)}'
        if b.tyre_size:
            unknown = set(b.tyre_size) - {'front', 'rear'}
            assert not unknown, f'tyre sizes are given for front and rear, not {sorted(unknown)}'
        return b

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), 'utf-8')

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text('utf-8')))

    @property
    def empty(self):
        return not (self.coilovers or self.anti_roll_bars or self.brake_pads or self.brake_kit or self.tyres
                    or any((self.tyre_size or {}).values()) or self.power) and self.weight == 'full'


def apply(files, build, cat, car_name, say=lambda *a: None):
    """The car's data with the build on it, and a report of what each part did. `files` is the car as it came
    and is not changed."""
    out = files.copy()
    before, profile = Car.read(out), cat.profile(car_name)
    report = dict(car=car_name, platform=profile and profile['platform'], before=facts(out), parts={}, notes=[])
    for fit in (_weight, _tyres, _coilovers, _bars, _brakes, _power):
        fit(out, build, cat, profile, before, report)
    report['after'] = facts(out)
    for n in report['notes']:
        say(f'  {n}')
    return out, report


# ---------------------------------------------------------------- weight

def _weight(files, build, cat, profile, before, report):
    level = cat.part('weight', build.weight)
    pct = level['percent']['value']
    if not pct:
        return
    mass = round(before.mass * (1 + pct / 100))
    put(files, 'car.ini', setv(text(files, 'car.ini'), 'BASIC', 'TOTALMASS', mass))
    report['parts']['weight'] = dict(name=level['name'], percent=pct, mass=mass, change_kg=mass - before.mass)


# ---------------------------------------------------------------- tyres

def compound_class(name, profile):
    known = {k.lower(): v for k, v in (profile or {}).get('compounds', {}).items() if k not in ('about', 'source', 'confidence')}
    low = name.strip().lower()
    return known.get(low) or next((c for word, c in CLASS_BY_NAME if word in low), None)


def reference(tyre, cars, cat, profile):
    """The car's compound nearest in grip to this tyre, and what its grip is to be multiplied by to make the tyre."""
    classes, want = cat.tyres['classes'], tyre['grip']
    target = classes[want['class']]['grip'] * want['scale']
    known = [(c, classes[k]['grip']) for c in cars for k in [compound_class(c['name'], profile)] if k in classes]
    assert known, ('none of this car\'s compounds (' + ', '.join(c['name'] for c in cars) + ') is a class of tyre the '
                   'catalogue knows, so there is nothing to scale a real tyre from')
    ref, grip = min(known, key=lambda cg: abs(math.log(target / cg[1])))
    return ref, target / grip


def size_made(tyre, width, radius, known=None):
    """The size this tyre is made in that matches a wheel's width and rolling radius, or None. `known` is the size
    the catalogue has for the car, for a car whose data gives the tread's width instead of the tyre's."""
    if known:
        return known if known in tyre.get('sizes', {}) else None
    for size, s in tyre.get('sizes', {}).items():
        m = re.fullmatch(r'(\d{3})/(\d{2})R(\d{2})', size)
        if m and int(m[1]) == round(width * 1000) and abs(s['diameter_mm'] - 2000 * radius) <= 8:
            return size
    return None


def tyre_size(profile, compound, axle):
    """The real size of one of the car's compounds, where the catalogue gives it."""
    return (profile or {}).get('tyre_sizes', {}).get(compound['name'], {}).get(axle)


def _scaled_curve(files, ref, factor, load=1.0):
    """A grip-against-load table with its grip scaled, and its loads for a tyre of another width: the text of a
    .lut file, or the one written in the ini itself as (load=grip|load=grip)."""
    if ref.startswith('('):
        return re.sub(r'([\d.]+)\s*=\s*([\d.]+)', lambda m: f'{fmt(num(m[1]) * load, 3)}={fmt(num(m[2]) * factor, 5)}', ref)
    assert ref in files, f'the tyres take their grip from {ref}, which is not in the car data'
    t = text(files, ref)
    return table_text([(x * load, y * factor) for x, y in table(t)], eol(t), 5)


def _hot_curve(rows, fade):
    """A grip-against-temperature table for a tyre that goes off when hot: past the top of its window it loses
    `fade` of its grip, all of it FADE_OVER degrees on."""
    rows = sorted(rows)
    top = max(y for _, y in rows)
    edge = max(x for x, y in rows if y >= top - 1e-6)
    knee = edge + FADE_OVER
    if all(abs(x - knee) > 1e-6 for x, _ in rows) and rows[-1][0] > knee:
        (x0, y0), (x1, y1) = max(r for r in rows if r[0] < knee), min(r for r in rows if r[0] > knee)
        rows = sorted(rows + [(knee, y0 + (y1 - y0) * (knee - x0) / (x1 - x0))])
    return [(x, max(0.0, y - fade * min(1.0, max(0.0, x - edge) / FADE_OVER))) for x, y in rows]


def _pressures(b, section, hot, gain=None):
    """A compound's text with its best grip at the tyre's own hot pressure, and the cold pressure it then starts on, or
    None if it is left alone. Cold is `gain` psi under hot, or as far under it as the car has it, in the pit menu's whole
    psi. The game adds PRESSURE_SPRING_GAIN to RATE for each psi over PRESSURE_STATIC, so RATE moves with it: the tyre is
    as stiff at any given pressure as it was before."""
    own = ini(b)[section]
    ideal, static = num(own.get('PRESSURE_IDEAL')), num(own.get('PRESSURE_STATIC'))
    if not ideal > static > 0:
        return b, None
    cold = round(hot - (gain or ideal - static))
    rate = num(own.get('RATE')) + (cold - static) * num(own.get('PRESSURE_SPRING_GAIN'))
    if cold <= 0 or rate <= 0:
        return b, None
    for key, value in (('PRESSURE_IDEAL', hot), ('PRESSURE_STATIC', cold), ('RATE', rate)):
        b = setv(b, section, key, fmt(value))
    return b, cold


def _game_heat(t):
    """The tyres file with the patch's own heat model taken out and every compound on the one the game's semi-slicks use.
    The model is chosen for the whole file, so the tyre the car came with has to move too; it keeps its own table of grip
    against temperature."""
    for c in compounds(t):
        for _, sec in AXLES:
            for key, value in SEMI_HEAT[sec].items():
                t = setv(t, f'THERMAL_{sec}{c["suffix"]}', key, value)
    for name in [s for s in ini(t) if s == 'THERMAL_MODEL' or s.startswith('THERMAL2_')]:
        t = t.replace(block(t, name), '', 1)
    return re.sub(r'(?m)^[ \t]*PRACTICAL_TEMP_RATIO[ \t]*=[^\r\n]*\r?\n', '', t)     # part of the same model


def _warmers(files, t, index):
    """The tyres file with its warmers at the temperature the tyre the car starts on grips best, and what they were
    and are now. None for the second if the car does not set them or they are already that warm."""
    was = num(ini(t).get('ADDITIONAL1', {}).get('BLANKETS_TEMP'), None)
    curves = [ini(t).get(f'THERMAL_{sec}_{index}', {}).get('PERFORMANCE_CURVE') for _, sec in AXLES]
    if was is None or not all(c in files for c in curves):
        return t, None
    rows = [table(text(files, c)) for c in curves]
    best = min(min(x for x, y in r if y >= max(y for _, y in r) - 1e-6) for r in rows)     # the cooler end, so neither starts too hot
    return (setv(t, 'ADDITIONAL1', 'BLANKETS_TEMP', fmt(best)), (was, best)) if best > was else (t, None)


def _tyres(files, build, cat, profile, before, report):
    typed = {a: s for a, s in (build.tyre_size or {}).items() if s and s.strip()}
    if not build.tyres and not typed:
        return
    assert len(set(build.tyres)) == len(build.tyres), 'the same tyre is in the build twice'
    t, fitted = text(files, 'tyres.ini'), []
    nl, cars = eol(t), compounds(t)
    want = {a: sizes.parse(s) for a, s in typed.items()}
    default = int(num(ini(t).get('COMPOUND_DEFAULT', {}).get('INDEX')))
    swapped = bool(build.tyres) and any(s.startswith('THERMAL2_') for s in ini(t))
    if swapped:
        t = _game_heat(t)
        report['notes'].append('the car\'s tyres now heat up and cool down the way the game\'s own semi-slicks do, in place of the patch\'s '
                               'heat model; that includes the tyre it came with')
    for part_id in build.tyres or [None]:
        if part_id:
            tyre = cat.part('tyres', part_id)
            ref, factor = reference(tyre, cars, cat, profile)
        else:       # only a size was asked for: the tyre the car starts on, in that size
            ref, factor = next((c for c in cars if c['index'] == default), cars[0]), 1.0
            tyre = dict(name=f'{ref["name"]} resized', short=f'{ref["short"]}R', heat_fade=dict(value=0), wear_rate=dict(value=1))
        n = max(c['index'] for c in compounds(t)) + 1
        slug = re.sub(r'[^a-z0-9]', '', tyre['short'].lower())
        fade, wear = tyre['heat_fade']['value'], tyre['wear_rate']['value']
        made, fits, cold = {}, {}, {}
        for axle, sec in AXLES:
            b = block(t, sec + ref['suffix'])
            b = re.sub(r'\[[^\]]*\]', f'[{sec}_{n}]', b, count=1)
            b = setv(setv(b, f'{sec}_{n}', 'NAME', tyre['name']), f'{sec}_{n}', 'SHORT_NAME', tyre['short'])
            own = ini(b)[f'{sec}_{n}']
            stock = sizes.own_size(own, tyre_size(profile, ref, axle)) if axle in want else None
            more = sizes.load_share(want[axle], stock) if stock else 1.0
            for key in GRIP:
                if key in own and factor != 1:
                    b = setv(b, f'{sec}_{n}', key, fmt(num(own[key]) * factor, 4))
            for key in GRIP_CURVES:     # a car built for the patch may read its grip from these and not from GRIP
                if own.get(key) and (factor != 1 or more != 1):
                    curve = _scaled_curve(files, own[key], factor, more)
                    if not own[key].startswith('('):
                        name = f'{slug}_{key[:2].lower()}_{axle}.lut'
                        assert name not in files, f'{name} already exists in the car data'
                        files[name], curve = curve.encode('latin-1'), name
                    b = setv(b, f'{sec}_{n}', key, curve)
            if stock:
                b = sizes.resize(b, f'{sec}_{n}', want[axle], stock)
                load = before.wheel_load(axle)
                was, now = grip(files, own, load), grip(files, ini(b)[f'{sec}_{n}'], load)
                fits[axle] = dict(size=want[axle].text, was=stock.text, radius_mm=(want[axle].diameter - stock.diameter) / 2,
                                  grip_gain=now / was / factor - 1 if was and now else None)
            if part_id:
                b, cold[axle] = _pressures(b, f'{sec}_{n}', tyre['hot_pressure_psi']['value'], SEMI_GAIN[sec] if swapped else None)
            if wear != 1 and own.get('WEAR_CURVE', '') in files:    # the same wear comes in fewer kilometres
                name = f'{slug}_wear_{axle}.lut'
                assert name not in files, f'{name} already exists in the car data'
                files[name] = table_text([(x / wear, y) for x, y in table(text(files, own['WEAR_CURVE']))], nl).encode('latin-1')
                b = setv(b, f'{sec}_{n}', 'WEAR_CURVE', name)
            th = re.sub(r'\[[^\]]*\]', f'[THERMAL_{sec}_{n}]', block(t, f'THERMAL_{sec}{ref["suffix"]}'), count=1)
            curve = ini(th)[f'THERMAL_{sec}_{n}'].get('PERFORMANCE_CURVE', '')
            if swapped or fade and curve in files:
                name = f'{slug}_heat_{axle}.lut'
                assert name not in files, f'{name} already exists in the car data'
                files[name] = table_text(_hot_curve(SEMI_CURVE if swapped else table(text(files, curve)), fade), nl).encode('latin-1')
                th = setv(th, f'THERMAL_{sec}_{n}', 'PERFORMANCE_CURVE', name)
            t = append(append(t, b), th)
            core = f'THERMAL2_{sec}'        # the patch's second heat model, on the cars that have it
            if core + ref['suffix'] in ini(t):
                t = append(t, re.sub(r'\[[^\]]*\]', f'[{core}_{n}]', block(t, core + ref['suffix']), count=1))
            made[axle] = size_made(tyre, ref['width'][axle], ref['radius'][axle], want[axle].text if axle in want else tyre_size(profile, ref, axle))
        if not fitted:                                  # the car starts on the first tyre of the build
            t = setv(t, 'COMPOUND_DEFAULT', 'INDEX', n) if 'COMPOUND_DEFAULT' in ini(t) else append(t, f'[COMPOUND_DEFAULT]\nINDEX={n}')
        missing = [a for a in made if not made[a]] if part_id else []
        if [a for a in missing if a in want]:
            report['notes'].append(f'{tyre["name"]} is not listed in ' + ' or '.join(f'{want[a].text} ({a})' for a in missing if a in want)
                                   + ': it is fitted in that size all the same')
        if [a for a in missing if a not in want]:
            report['notes'].append(f'{tyre["name"]} is not listed in this car\'s tyre size on ' +
                                   ' or '.join(a for a in missing if a not in want) + ': it is fitted in the car\'s own size all the same')
        if all(cold.get(a) for a in made):
            report['notes'].append(f'{tyre["name"]} grips best at {tyre["hot_pressure_psi"]["value"]:g} psi hot and starts on '
                                   f'{cold["front"]} psi front, {cold["rear"]} psi rear cold; a setup saved before keeps its old pressures')
        fitted.append(dict(id=part_id, name=tyre['name'], index=n, made_from=ref['name'], grip_factor=factor, sizes=made, resized=fits))
    t, warmed = _warmers(files, t, fitted[0]['index'])
    put(files, 'tyres.ini', t)
    report['parts']['tyres'] = fitted
    if warmed:
        report['notes'].append(f'the tyre warmers are set to {warmed[1]:g}°C, where the new tyre grips best, instead of {warmed[0]:g}°C; '
                               'the tyres leave the pits at a higher pressure for it')
    moved = [f'{abs(x["radius_mm"]):.0f} mm {"higher" if x["radius_mm"] > 0 else "lower"} at the {a}'
             for a, x in fitted[0]['resized'].items() if abs(x['radius_mm']) >= 1]
    if moved:
        report['notes'].append('the new tyres\' rolling radius sets the car ' + ' and '.join(moved) + ', on top of any ride height setting, '
                               'and changes its gearing by as much as the driven tyres differ')
    if want:
        report['notes'].append('a new tyre size changes how the car drives, not how its wheels look')


# ---------------------------------------------------------------- coilovers

def motion_ratios(part, profile):
    """Spring travel over wheel travel at each axle with this kit's springs where they sit, or None if not known."""
    mr = (profile or {}).get('motion_ratio')
    if not mr:
        return None
    place = part.get('fitments', {}).get(profile['platform'], {}).get('rear_spring', 'stock_position')
    return dict(front=mr['front_spring'], rear=mr['rear_damper'] if place == 'coilover' else mr[f'rear_spring_{place}'])


def wheel_rates(part, cat, profile, now):
    """Wheel rates in N/m for this kit on this car, and how they were arrived at: a real kit's springs through the
    car's motion ratios where the catalogue has both, else the car's own rates scaled to the tier's ride frequency."""
    fit = part.get('fitments', {}).get(profile['platform']) if profile else None
    if fit and 'motion_ratio' in profile:
        springs, ratio = fit['springs_n_mm'], motion_ratios(part, profile)
        return ({a: springs[a] * 1000 * ratio[a] ** 2 for a, _ in AXLES},
                dict(kind='real kit', based_on=fit['based_on'], springs_n_mm={a: springs[a] for a, _ in AXLES},
                     motion_ratio=ratio, confidence=springs['confidence']), fit)
    target = part['frequency_hz']['value']
    scale = (target / ((now.front.frequency + now.rear.frequency) / 2)) ** 2
    return ({a: now.axle(a).rate * scale for a, _ in AXLES},
            dict(kind='derived', frequency_hz=target, scale=scale, confidence='estimate'), None)


def spring_choice(part, cat, profile, now):
    """What either end's spring can be set to: what it is given as ('spring' or 'wheel'), and for each axle the kit's
    own rate and the range usual for its tier, in N/mm."""
    rates, ratio = wheel_rates(part, cat, profile, now)[0], motion_ratios(part, profile)
    kit = {a: rates[a] / 1000 / (ratio[a] ** 2 if ratio else 1) for a, _ in AXLES}
    return dict(given='spring' if ratio else 'wheel', ratio=ratio, kit=kit,
                usual={a: [round(kit[a] * x) for x in part['spring_range']['value']] for a in kit})


def _chosen_springs(c, part, cat, profile, now, rates, report):
    """The wheel rates with the springs the build asks for in place of the kit's, and those springs by axle."""
    choice = spring_choice(part, cat, profile, now)
    given = choice['given']
    wrong = SPRING_KEYS['wheel' if given == 'spring' else 'spring']
    assert not any(c.get(wrong) or ()), (
        f'this car\'s motion ratios are known, so give its springs as {SPRING_KEYS[given]}, not {wrong}' if given == 'spring' else
        f'this car\'s motion ratios are not known, so a spring\'s rate says nothing of the rate at the wheel: give {SPRING_KEYS[given]} instead')
    asked = c.get(SPRING_KEYS[given]) or [None, None]
    assert len(asked) == 2, f'{SPRING_KEYS[given]} is given as [front, rear]'
    rates, chosen = dict(rates), {}
    for (axle, _), v in zip(AXLES, asked):
        if v is None:
            continue
        assert SPRING_LIMITS[0] <= v <= SPRING_LIMITS[1], f'the {axle} {given} rate, {v:g} N/mm, is outside {SPRING_LIMITS[0]} to {SPRING_LIMITS[1]}'
        rates[axle] = v * 1000 * (choice['ratio'][axle] ** 2 if choice['ratio'] else 1)
        lo, hi = choice['usual'][axle]
        chosen[axle] = dict(rate=v, kit=choice['kit'][axle], usual=[lo, hi])
        if not lo <= v <= hi:
            report['notes'].append(f'a {axle} {given} rate of {v:g} N/mm is outside the {lo} to {hi} usual for {part["name"].lower()} on this car')
    return rates, dict(given=given, axles=chosen)


def weighed(files, build, cat):
    """The car with only the build's weight on it, which is the one its coilovers are worked out for."""
    out = files.copy()
    _weight(out, build, cat, None, Car.read(out), dict(parts={}))
    return Car.read(out)


def default_clicks(part):
    return {a['id']: a['baseline'] for a in part['adjusters']}


def _camber(setup, sus, part, cat):
    """The pit menu with the front camber opened as far as this kit's top mounts reach, and the (from, to) degrees
    it then covers, or None if nothing changed. Only struts have top mounts that set camber. What the car starts
    on, and a range that already reaches further, are left alone."""
    reach = cat.coilovers['camber_mounts']['front']['most_negative_deg']
    if 'front' not in part['camber_mounts'] or ini(sus)['FRONT'].get('TYPE') != 'STRUT':
        return setup, None
    opened = None
    for wheel, _ in WHEELS['front']:
        had = pit_entry(setup, f'CAMBER_{wheel}')
        if had and had[0] > reach:
            setup, opened = setv(setup, f'CAMBER_{wheel}', 'MIN', fmt(reach, 2)), (reach, had[1])
    return setup, opened


def _coilovers(files, build, cat, profile, before, report):
    c = build.coilovers
    if not c:
        return
    part, now = cat.part('coilovers', c['part']), Car.read(files)      # `now` has the build's weight already
    rates, basis, fit = wheel_rates(part, cat, profile, now)
    rates, springs = _chosen_springs(c, part, cat, profile, now, rates, report)
    heights = c.get('ride_height_mm') or [0, 0]
    clicks = {**default_clicks(part), **(c.get('clicks') or {})}
    unknown = set(clicks) - set(default_clicks(part))
    assert not unknown, f'{part["name"]} has no adjuster {sorted(unknown)}'
    adjuster = {a['sets']: a for a in part['adjusters']}
    spans, extra = cat.coilovers['click_span'], (fit or {}).get('bump_travel_mm', {})
    sus = text(files, 'suspensions.ini')
    has_menu = 'setup.ini' in files
    setup = text(files, 'setup.ini') if has_menu else ''
    if not has_menu:
        report['notes'].append('this car has no pit menu file, so the dampers and ride height cannot be adjusted in the pits')
    done = dict(name=part['name'], basis=basis, springs=springs, axles={}, clicks=clicks)

    for (axle, sec), rise in zip(AXLES, heights):
        assert HEIGHT_RANGE[0] <= rise <= HEIGHT_RANGE[1], f'ride height change {rise} mm is outside {HEIGHT_RANGE}'
        a0, a1, old = before.axle(axle), now.axle(axle), ini(sus)[sec]

        def place(key, value, was, step=None, below=0, above=0, new=None):
            """Write one value, on a step of its pit-menu entry. An entry the kit owns is made or redrawn; one the
            car already had is moved along with the value, keeping as many steps either side of it as before."""
            nonlocal sus, setup
            unit = UNIT.get(key, 1.0)
            d = round(value / unit)
            for wheel, x in WHEELS[axle]:
                name, had = f'{key}_{wheel}', pit_entry(setup, f'{key}_{wheel}')
                if step is not None:
                    add = None if new is None else {**new, 'NAME': new['NAME'].format(wheel), 'POS_X': x, 'HELP': new['HELP'].format(wheel)}
                    setup = set_pit_entry(setup, name, d, max(1, round(step / unit)), below, above, add)
                elif had:
                    lo, hi, st = had
                    d0 = round(was / unit)
                    grow = abs(value / was) if key not in ('ROD_LENGTH', 'PACKER_RANGE') and was else 1.0
                    setup = set_pit_entry(setup, name, d, max(1, round(st * grow)), round((d0 - lo) / st), round((hi - d0) / st))
                else:
                    continue
                value = d * unit        # only a value with a menu entry has to sit on a step
            sus = setv(sus, sec, key, fmt(value, 5))
            return value

        rate = place('SPRING_RATE', round(rates[axle], -2), a0.spring)
        if num(old.get('PROGRESSIVE_SPRING_RATE')):         # the kit's springs are linear
            sus = setv(sus, sec, 'PROGRESSIVE_SPRING_RATE', 0)

        # the car is put back at the height it sat at, on its new springs and at its new weight, then moved
        sag = a1.sprung * G / rate
        rod = place('ROD_LENGTH', a0.height + sag + rise / 1000, a0.rod, step=0.001, below=HEIGHT_MENU[0], above=HEIGHT_MENU[1],
                    new=dict(SHOW_CLICKS=2, TAB='SUSPENSIONS', NAME='Height {}', POS_Y=2 if axle == 'front' else 7,
                             HELP='HELP_{}_RODLENGTH') if has_menu else None)
        more = extra.get(axle, 0) / 1000                    # a shorter damper body gives travel back
        if more:
            sus = setv(sus, sec, 'BUMPSTOP_UP', fmt(a0.bump_up + more, 5))
        if a0.packer > 0:                                   # the bump rubbers sit on the damper, so they move with it
            place('PACKER_RANGE', max(0.001, a0.packer + rod - a0.rod + more), a0.packer)

        # damping keeps the share of critical the car came with, on the new springs and at the new weight
        keep = math.sqrt(rate * a1.sprung / (a0.rate * a0.sprung))
        damping = {}
        for key in DAMPING:
            if key not in a0.damping:
                continue
            base, adj = a0.damping[key] * keep, adjuster.get(key)
            if adj and has_menu:
                lo, hi = spans['fast' if 'FAST' in key else 'slow']
                step, n, at = base * (hi - lo) / adj['clicks'], adj['clicks'], clicks[adj['id']]
                assert 0 <= at <= n, f'{adj["label"]} has {n} clicks, not {at}'
                row, help_ = DAMPER_ROW[key]
                damping[key] = place(key, round(base) + (at - adj['baseline']) * max(1, round(step)), a0.damping[key],
                                     step=step, below=at, above=n - at,
                                     new=dict(SHOW_CLICKS=2, TAB='DAMPERS', NAME=adj['label'],
                                              POS_Y=row + (0 if axle == 'front' else 5), HELP=f'HELP_{{}}_DAMPER_{help_}'))
            else:
                damping[key] = place(key, round(base), a0.damping[key])
        done['axles'][axle] = dict(rate=rate, rod=rod, ride_height_mm=rise, bump_travel_mm=1000 * more, damping=damping)

    if basis['kind'] == 'derived' and basis['scale'] < 1 and len(springs['axles']) < 2:
        report['notes'].append(f'this car is already stiffer than {part["name"].lower()}: fitting them softens it, unless stiffer springs are given')
    if (profile or {}).get('motion_ratio', {}).get('confidence') == 'estimate':
        report['notes'].append('no motion ratios are published for this car: what its springs come to at the wheel rests on an estimate')
    put(files, 'suspensions.ini', sus)
    if has_menu:
        setup, done['front_camber_deg'] = _camber(setup, sus, part, cat)
        put(files, 'setup.ini', setup)
    report['parts']['coilovers'] = done


# ---------------------------------------------------------------- anti-roll bars

def bar_holes(part, profile, axle):
    """Each hole's stiffness on one axle as a multiple of the car's own bar, softest first, and how it was arrived
    at: a real bar's published figures against the stock bar where the catalogue has a fitment, else the tier's own."""
    fit = (part.get('fitments', {}).get(profile['platform']) if profile else None) or {}
    if axle in fit:
        return list(fit[axle]['holes']), dict(kind='real bar', based_on=fit['based_on'], bar=fit[axle]['bar'])
    lo, hi = part['stiffness'][axle]
    n = part['stiffness']['holes'][axle]
    return [lo + (hi - lo) * i / max(1, n - 1) for i in range(n)], dict(kind='derived')


def _bars(files, build, cat, profile, before, report):
    b = build.anti_roll_bars
    if not b:
        return
    part, own = cat.part('anti_roll_bars', b['part']), bars(files)
    at = b.get('holes') or [0, 0]
    assert len(at) == 2, 'anti-roll bar holes are given as [front, rear]'
    sus = text(files, 'suspensions.ini')
    has_menu = 'setup.ini' in files
    setup = text(files, 'setup.ini') if has_menu else ''
    done = dict(name=part['name'], axles={})
    for (axle, sec), hole in zip(AXLES, at):
        if hole is None:                    # this end keeps the bar the car came with
            continue
        holes, basis = bar_holes(part, profile, axle)
        n = len(holes)
        assert 0 <= hole < n, f'the {axle} bar has {n} holes, counted from 0: not {hole}'
        if not own[axle]:
            report['notes'].append(f'this car has no {axle} anti-roll bar to work from, so none is fitted there')
            continue
        # the pit menu takes equal steps, so the holes between the softest and the stiffest are spread evenly
        grain = 100 if own[axle] >= 2000 else 1             # the softest hole lands on a round number, as Kunos's do
        soft = grain * round(own[axle] * holes[0] / grain)
        step = max(1, grain // 10 * round((own[axle] * holes[-1] - soft) / (n - 1) / (grain // 10))) if n > 1 else 1
        rate = soft + hole * step
        sus = setv(sus, 'ARB', sec, rate)
        if has_menu:
            setup = set_pit_entry(setup, f'ARB_{sec}', rate, step, hole, n - 1 - hole,
                                  new=dict(SHOW_CLICKS=2, TAB='SUSPENSIONS', NAME=f'ARB {axle.capitalize()}', POS_X=0.5,
                                           POS_Y=0 if axle == 'front' else 8, HELP=f'HELP_{sec}_ARB') if n > 1 else None)
        done['axles'][axle] = dict(rate=rate, was=own[axle], hole=hole, holes=n, softest=soft, stiffest=soft + (n - 1) * step, basis=basis)
    if not has_menu:
        report['notes'].append('this car has no pit menu file, so the anti-roll bars cannot be moved to another hole in the pits')
    put(files, 'suspensions.ini', sus)
    if has_menu:
        put(files, 'setup.ini', setup)
    report['parts']['anti_roll_bars'] = done


# ---------------------------------------------------------------- brakes

def brake_reach(end):
    """What one caliper on its disc is worth, to set against another: the area of the pistons on one side of the
    disc, times how far out the pad acts. That is taken as the disc's radius less half the pad's height, since no
    maker publishes it. Torque is this times the pad's friction and the pressure in the line."""
    return sum(math.pi / 4 * d * d for d in end['pistons_mm']) * (end['disc_mm'][0] - end['pad_height_mm']) / 2


def kit_torque(kit, profile):
    """What a brake kit multiplies each axle's torque by with the pads left as they are, and how it was arrived at:
    the kit's pistons and discs against the car's own where the catalogue has both, else the kit's own figure."""
    fit = kit.get('fitments', {}).get(profile['platform']) if profile else None
    stock = (profile or {}).get('brakes')
    if fit and stock:
        return ({a: brake_reach(fit[a]) / brake_reach(stock[a]) for a, _ in AXLES},
                dict(kind='real kit', based_on=fit['based_on']))
    return {a: kit['torque'][a] for a, _ in AXLES}, dict(kind='derived')


def pad_bite(pad, cat):
    """What a pad multiplies brake torque by: its friction over that of the pad a road car is taken to come with."""
    return pad['friction']['value'] / cat.brake_pads['stock']['friction']['value']


def _brakes(files, build, cat, profile, before, report):
    if not (build.brake_pads or build.brake_kit):
        return
    was = brakes(files)
    assert was['front'] + was['rear'] > 0, 'this car has no brake torque in its data to work from'
    pad = cat.part('brake_pads', build.brake_pads) if build.brake_pads else None
    kit = cat.part('brake_kit', build.brake_kit) if build.brake_kit else None
    bite = pad_bite(pad, cat) if pad else 1.0
    by, basis = kit_torque(kit, profile) if kit else ({a: 1.0 for a, _ in AXLES}, None)
    front, rear = (was[a] * bite * by[a] for a, _ in AXLES)
    t, share = text(files, 'brakes.ini'), was['share']
    if by['front'] != by['rear']:           # the same pad goes on both axles, so only a kit moves the balance
        share = round(front / (front + rear), 4)
        entry = pit_entry(text(files, 'setup.ini'), 'FRONT_BIAS') if 'setup.ini' in files else None
        if entry:       # the game holds the balance inside its pit-menu entry, which counts in percent
            lo, hi, step = entry
            pct = lo + step * round((100 * share - lo) / step)
            move = min(0, pct - lo) + max(0, pct - hi)
            if move:
                setup = text(files, 'setup.ini')
                for key, v in (('MIN', lo + move), ('MAX', hi + move)):
                    setup = setv(setup, 'FRONT_BIAS', key, fmt(v, 2))
                put(files, 'setup.ini', setup)
            share = round(pct / 100, 4)
        t = setv(t, 'DATA', 'FRONT_SHARE', fmt(share, 4))
    put(files, 'brakes.ini', setv(t, 'DATA', 'MAX_TORQUE', round(front + rear)))
    if kit and basis['kind'] == 'derived':
        report['notes'].append('the catalogue has no caliper and disc sizes for this kit on this car, so it is taken to give '
                               'the torque the car\'s own brakes do: only pads change how hard it brakes')
    if kit and 'TEMPS_FRONT' not in ini(t):
        report['notes'].append('this car\'s brakes do not heat up in the game, so the kit\'s bigger discs have no fade to cure')
    report['parts']['brakes'] = dict(pads=pad and pad['name'], kit=kit and kit['name'], bite=bite, kit_torque=by, basis=basis,
                                     was=was, now=brakes(files))


# ---------------------------------------------------------------- power

def _power(files, build, cat, profile, before, report):
    pct = build.power
    lo, hi = cat.power['range_percent']
    assert lo <= pct <= hi, f'power change {pct}% is outside {lo} to {hi}'
    if not pct:
        return
    f = 1 + pct / 100
    name, _ = power_curve(files)
    t, n = re.subn(r'(?m)^([ \t]*[-+]?[\d.]+[ \t]*\|[ \t]*)([-+]?[\d.]+)', lambda m: m[1] + fmt(float(m[2]) * f, 2), text(files, name))
    assert n, f'{name} has no torque values to scale'
    put(files, name, t)
    done = dict(percent=pct, curve=name)
    drive = text(files, 'drivetrain.ini') if 'drivetrain.ini' in files else ''
    clutch = num(ini(drive).get('CLUTCH', {}).get('MAX_TORQUE'))
    if f > 1 and clutch:            # or the clutch the car came with would slip under the extra torque
        done['clutch_nm'] = math.ceil(clutch * f)
        put(files, 'drivetrain.ini', setv(drive, 'CLUTCH', 'MAX_TORQUE', done['clutch_nm']))
    report['parts']['power'] = done


# ---------------------------------------------------------------- the showroom card

def card(t, before, after):
    """The car's showroom card (ui_car.json, as text) with its power, torque, weight and curves brought into line
    with what the build did. Figures the card does not give as plain numbers are left as they are."""
    f = after['power_kw'] / before['power_kw'] if before['power_kw'] else 1.0
    dkg = after['mass'] - before['mass']

    def number(key, change, places=0):
        nonlocal t
        m = re.search(rf'("{key}"\s*:\s*")(\d+(?:\.\d+)?)', t)
        if not m:
            return None
        v = change(float(m[2]))
        t = t[:m.start(2)] + f'{v:.{places}f}' + t[m.end(2):]
        return v

    bhp, _, kg = number('bhp', lambda v: v * f), number('torque', lambda v: v * f), number('weight', lambda v: v + dkg)
    if bhp and kg:
        number('pwratio', lambda v: kg / bhp, 2)
    if f != 1:
        for key in ('torqueCurve', 'powerCurve'):
            m = re.search(rf'"{key}"\s*:\s*\[((?:\s*\[[^\[\]]*\]\s*,?)*)', t)
            if m:
                pairs = re.sub(r'(\[\s*"?[\d.]+"?\s*,\s*"?)([\d.]+)', lambda p: p[1] + f'{float(p[2]) * f:.0f}', m[1])
                t = t[:m.start(1)] + pairs + t[m.end(1):]
    return t
