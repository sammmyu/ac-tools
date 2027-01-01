"""A car's own numbers, read from its data files, and the small edits this tool makes to those files.

The files are edited as text, a value at a time, so every byte this tool has no reason to touch stays as it was:
comments, spacing and line ends included."""
import math
import re
from dataclasses import dataclass

G = 9.81
DAMPING = ('DAMP_BUMP', 'DAMP_FAST_BUMP', 'DAMP_REBOUND', 'DAMP_FAST_REBOUND')
AXLES = (('front', 'FRONT'), ('rear', 'REAR'))


# ---------------------------------------------------------------- the files as text

def text(files, name):
    # latin-1 maps every byte to one character, so untouched bytes survive whatever the real encoding is
    return files[name].decode('latin-1')


def put(files, name, t):
    files[name] = t.encode('latin-1')


def eol(t):
    return '\r\n' if '\r\n' in t else '\n'


def ini(t):
    """section -> {key: value}, as the game reads the file: the first of a repeated key wins."""
    out, sec = {}, None
    for line in t.splitlines():
        line = re.split(r';|//', line, maxsplit=1)[0].strip()
        if line.startswith('['):
            sec = out.setdefault(line[1:].split(']')[0].strip(), {})
        elif '=' in line and sec is not None:
            k, v = line.split('=', 1)
            sec.setdefault(k.strip(), v.strip())
    return out


def num(value, default=0.0):
    """The number a value starts with, as the game reads it: mods get away with '0.30.5' and trailing junk."""
    m = re.match(r'\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?', value or '')
    return float(m[0]) if m else default


def fmt(v, places=5):
    s = f'{v:.{places}f}'
    s = s.rstrip('0').rstrip('.') if '.' in s else s
    return '0' if s in ('', '-0') else s


def span(t, section):
    """(start, end) of a section in the text, from its heading to the next heading, or None if it has none."""
    m = re.search(rf'(?mi)^[ \t]*\[{re.escape(section)}\][^\r\n]*(?:\r?\n|\Z)', t)
    if not m:
        return None
    nxt = re.compile(r'(?m)^[ \t]*\[').search(t, m.end())
    return m.start(), nxt.start() if nxt else len(t)


def setv(t, section, key, value):
    """The text with one value replaced; a comment after it on the line, and everything else, is left alone.
    A key the section does not have yet is added under its heading."""
    at = span(t, section)
    assert at, f'no [{section}] section'
    body = t[at[0]:at[1]]
    out, n = re.subn(rf'(?m)^([ \t]*{re.escape(key)}[ \t]*=[ \t]*)[^\r\n;]*?([ \t]*(?:;[^\r\n]*|//[^\r\n]*)?)(?=\r?$)',
                     lambda m: m[1] + str(value) + m[2], body, count=1)
    if not n:
        head = re.match(r'[^\r\n]*(?:\r?\n|\Z)', body)[0]
        line = head if head.endswith('\n') else head + eol(t)
        out = line + f'{key}={value}{eol(t)}' + body[len(head):]
    return t[:at[0]] + out + t[at[1]:]


def block(t, section):
    """A section's own lines: its heading and values, without the blank lines and comment banners that trail it,
    which belong to whatever comes next."""
    at = span(t, section)
    assert at, f'no [{section}] section'
    lines = t[at[0]:at[1]].splitlines(keepends=True)
    while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith((';', '/'))):
        lines.pop()
    return ''.join(lines)


def append(t, more):
    """The text with a block added at its end, on a line of its own."""
    nl = eol(t)
    return t.rstrip('\r\n') + nl + nl + more.strip('\r\n').replace('\r\n', '\n').replace('\n', nl) + nl


def table(t):
    """A lookup table's rows as (x, y) pairs."""
    rows = []
    for line in t.splitlines():
        cells = re.split(r';|//', line, maxsplit=1)[0].split('|')
        if len(cells) >= 2 and re.match(r'\s*[-+]?[\d.]', cells[0]):
            rows.append((num(cells[0]), num(cells[1])))
    return rows


def table_text(rows, nl, places=3):
    return ''.join(f'{fmt(x, 3)}|{fmt(y, places)}{nl}' for x, y in rows)


# ---------------------------------------------------------------- the car

@dataclass
class Axle:
    spring: float       # SPRING_RATE, N/m: the wheel rate with the spring at its free length
    rod: float          # ROD_LENGTH, m: the suspension's travel at its design position
    bump_up: float      # m from the design position up to the hard stop
    packer: float       # travel in m at which the bump rubbers start to push back; 0 for none
    hub: float          # kg of each wheel's unsprung mass
    sprung: float       # kg each spring carries
    damping: dict       # DAMP_* -> N s/m at the wheel
    rising: float = 0.0     # N/m2: a progressive spring pushes back with spring x travel + rising x travel squared

    @property
    def rate(self):
        """Wheel rate where the car sits, N/m. A progressive spring is stiffer there than its SPRING_RATE says."""
        return self.spring + 2 * self.rising * self.sag

    @property
    def sag(self):
        """Metres the spring is squeezed with the car at rest. The game counts travel from the spring's free
        length, so this is also the travel the car sits at."""
        load = self.sprung * G
        return 2 * load / (self.spring + math.sqrt(max(0.0, self.spring ** 2 + 4 * self.rising * load)))

    @property
    def frequency(self):
        return math.sqrt(self.rate / self.sprung) / (2 * math.pi)

    @property
    def height(self):
        """Metres the car sits above its design position."""
        return self.rod - self.sag

    @property
    def bump_left(self):
        """Metres of travel between the car at rest and whichever stops it first."""
        stops = [self.rod + self.bump_up] + ([self.packer] if self.packer > 0 else [])
        return min(stops) - self.sag


@dataclass
class Car:
    mass: float         # kg with driver, no fuel
    front_share: float  # share of that on the front axle
    front: Axle
    rear: Axle

    @classmethod
    def read(cls, files):
        car = ini(text(files, 'car.ini'))
        sus = ini(text(files, 'suspensions.ini'))
        mass, share = num(car['BASIC']['TOTALMASS']), num(sus['BASIC']['CG_LOCATION'])
        # How the game turns PROGRESSIVE_SPRING_RATE into force is not documented. This tool's understanding: the base
        # game adds rate x travel squared, and the patch's FIX_PROGRESSIVE_RATE halves that, which makes the wheel
        # rate SPRING_RATE + PROGRESSIVE_SPRING_RATE x travel, as the cars that use it work theirs out.
        share_of = 0.5 if num(sus.get('_EXTENSION', {}).get('FIX_PROGRESSIVE_RATE')) else 1.0
        axles = {}
        for key, sec in AXLES:
            a = sus[sec]
            # HUB_MASS is taken as one wheel's, which is how the game's race cars read (37 kg on the M3 GT2)
            hub = num(a.get('HUB_MASS'))
            load = mass * (share if key == 'front' else 1 - share) / 2
            assert load > hub > 0 and num(a.get('SPRING_RATE')) > 0, f'{sec}: the car\'s masses and wheel rate do not add up'
            axles[key] = Axle(num(a.get('SPRING_RATE')), num(a.get('ROD_LENGTH')), num(a.get('BUMPSTOP_UP')),
                              num(a.get('PACKER_RANGE')), hub, load - hub, {k: num(a[k]) for k in DAMPING if k in a},
                              share_of * num(a.get('PROGRESSIVE_SPRING_RATE')))
        return cls(mass, share, **axles)

    def wheel_load(self, key):
        """Newtons on each tyre of an axle with the car at rest."""
        return self.mass * (self.front_share if key == 'front' else 1 - self.front_share) / 2 * G

    def axle(self, key):
        return getattr(self, key)


def compounds(tyres):
    """The car's tyre compounds, in the order the game numbers them."""
    secs, out = ini(tyres), []
    for name, front in secs.items():
        m = re.fullmatch(r'FRONT(?:_(\d+))?', name)
        if m:
            i = int(m[1] or 0)
            sfx = '' if m[1] is None else f'_{i}'
            rear = secs.get(f'REAR{sfx}', {})
            out.append(dict(index=i, suffix=sfx, name=front.get('NAME', f'compound {i}'), short=front.get('SHORT_NAME', ''),
                            width=dict(front=num(front.get('WIDTH')), rear=num(rear.get('WIDTH'))),
                            radius=dict(front=num(front.get('RADIUS')), rear=num(rear.get('RADIUS'))),
                            grip=num(front.get('DY_REF') or front.get('DY0'))))
    return sorted(out, key=lambda c: c['index'])


def grip(files, tyre, load, way='Y'):
    """A tyre's peak grip with this many newtons on it, sideways (Y) or along (X): from its table of grip against
    load if it has one, else from the numbers the game's own cars use. None if it has neither."""
    ref, ref_load = tyre.get(f'D{way}_CURVE', ''), num(tyre.get('FZ0'))
    if ref:
        rows = ([tuple(num(v) for v in p.split('=')) for p in ref.strip('()').split('|') if '=' in p] if ref.startswith('(')
                else table(text(files, ref)) if ref in files else [])
        rows = sorted(rows)
        if not rows:
            return None
        for (x0, y0), (x1, y1) in zip(rows, rows[1:]):
            if x0 <= load <= x1 and x1 > x0:
                return y0 + (y1 - y0) * (load - x0) / (x1 - x0)
        return rows[0][1] if load < rows[0][0] else rows[-1][1]
    at, power = num(tyre.get(f'D{way}_REF')), num(tyre.get(f'LS_EXP{way}'))
    return at * (load / ref_load) ** (power - 1) if at and power and ref_load and load > 0 else None


def power_curve(files):
    """(file name, rows of rpm and torque) of the car's torque curve."""
    name = ini(text(files, 'engine.ini')).get('HEADER', {}).get('POWER_CURVE', 'power.lut')
    return name, table(text(files, name))


def facts(files):
    """What the editor and the report show of a car, before and after: plain numbers that survive JSON."""
    car = Car.read(files)
    name, curve = power_curve(files)
    kw, at = max(((rpm * nm * 2 * math.pi / 60000, rpm) for rpm, nm in curve), default=(0.0, 0.0))
    t = text(files, 'tyres.ini')
    default = int(num(ini(t).get('COMPOUND_DEFAULT', {}).get('INDEX'), 0))
    out = dict(mass=car.mass, power_kw=kw, power_rpm=at, torque_nm=max((nm for _, nm in curve), default=0.0),
               compounds=[c['name'] for c in compounds(t)], default_compound=default)
    for key, _ in AXLES:
        a = car.axle(key)
        out[key] = dict(rate=a.rate, frequency=a.frequency, height_mm=1000 * a.height, bump_left_mm=1000 * a.bump_left,
                        damping=dict(a.damping))
    sfx = f'_{default}' if default else ''
    out['tyre'] = {key: dict(width_mm=1000 * num(x.get('WIDTH')), radius_mm=1000 * num(x.get('RADIUS')), grip=grip(files, x, car.wheel_load(key)))
                   for key, sec in AXLES for x in [ini(t).get(sec + sfx) or ini(t).get(sec, {})]}
    out['arb'] = bars(files)
    out['roll_front_share'] = roll_share(files)
    out['brakes'] = brakes(files)
    return out


def brakes(files):
    """Brake torque at full pedal in Nm, at each front wheel and at each rear wheel, and the front's share of it.

    The game gives each front wheel MAX_TORQUE x FRONT_SHARE and each rear wheel the rest, so the whole car has
    twice MAX_TORQUE. A car with no brake data has none."""
    d = ini(text(files, 'brakes.ini')).get('DATA', {}) if 'brakes.ini' in files else {}
    torque, share = num(d.get('MAX_TORQUE')), num(d.get('FRONT_SHARE'), 0.5)
    return dict(front=torque * share, rear=torque * (1 - share), share=share)


def bars(files):
    """The anti-roll bars' rates in N/m, front and rear. A car without a bar has 0."""
    arb = ini(text(files, 'suspensions.ini')).get('ARB', {})
    return {key: num(arb.get(sec)) for key, sec in AXLES}


def roll_share(files):
    """The front axle's share of what resists the car rolling, springs and bars together.

    The game pushes each wheel of an axle with the bar's rate times the difference in height between the two, so
    in roll a bar counts as twice its rate at each wheel."""
    sus, arb, car = ini(text(files, 'suspensions.ini')), bars(files), Car.read(files)
    k = {key: (car.axle(key).rate + 2 * arb[key]) * (num(sus[sec].get('TRACK'), 1.0) or 1.0) ** 2 for key, sec in AXLES}
    return k['front'] / (k['front'] + k['rear'])


# ---------------------------------------------------------------- the pit menu (setup.ini)

# what one step of a pit-menu entry is worth in the data file's own unit: the menu counts wheel rates in N/mm,
# ride height in tenths of a millimetre and bump-rubber gap in millimetres
UNIT = {'SPRING_RATE': 1000.0, 'ROD_LENGTH': 1e-4, 'PACKER_RANGE': 1e-3}
WHEELS = {'front': (('LF', 0), ('RF', 1)), 'rear': (('LR', 0), ('RR', 1))}


def pit_entry(setup, name):
    """An entry's (MIN, MAX, STEP), or None if the car's pit menu has no such entry."""
    sec = ini(setup).get(name)
    return (num(sec.get('MIN')), num(sec.get('MAX')), num(sec.get('STEP'), 1.0) or 1.0) if sec else None


def set_pit_entry(setup, name, default, step, below, above, new=None):
    """The menu with an entry running `below` steps under the car's own value and `above` over it. An entry the
    car already has keeps its place and name; `new` is the lines of one it does not have yet.

    The car's own value has to sit exactly on a step, as it does on every Kunos car, so the caller writes
    default * unit back to the data file.

    The game reads an entry by its SHOW_CLICKS: 2 counts steps up from MIN, so any value on a step is kept exactly;
    1 counts in whole multiples of STEP from zero, so the game rounds a value that is not one (5802 on a step of 483
    is read as 12 steps, 5796). A new entry is therefore never written as 1, and one the car had as 1 is made 2."""
    low, high = int(default - below * step), int(default + above * step)
    assert new is None or str(new.get('SHOW_CLICKS')) != '1', f'{name} would be rounded by the game'
    if pit_entry(setup, name):
        if ini(setup)[name].get('SHOW_CLICKS') == '1':
            setup = setv(setup, name, 'SHOW_CLICKS', 2)
        for key, v in (('MIN', low), ('MAX', high), ('STEP', int(step))):
            setup = setv(setup, name, key, v)
        return setup
    if new is None:
        return setup
    first = ('SHOW_CLICKS', 'TAB', 'NAME')        # the order the game's own cars write an entry in
    lines = ([f'[{name}]'] + [f'{k}={new[k]}' for k in first if k in new] + [f'MIN={low}', f'MAX={high}', f'STEP={int(step)}']
             + [f'{k}={v}' for k, v in new.items() if k not in first])
    return append(setup, '\n'.join(lines))
