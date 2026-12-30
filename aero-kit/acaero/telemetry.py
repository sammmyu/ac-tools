"""Read the telemetry the game dumps after every session, and compare suspension travel between two runs.

The game overwrites Documents/Assetto Corsa/aim/telemetry_dump.act each time a session ends (with
EXPORT_ENTIRE_SESSION=1 in system/cfg/assetto_corsa.ini), so a run worth keeping is copied aside first:

    python -m acaero.telemetry save stock          after driving the stock car
    python -m acaero.telemetry save aero           after driving the car with the kit, same track
    python -m acaero.telemetry compare stock aero  suspension, downforce and where the lap time went
    python -m acaero.telemetry show                the session just driven, on its own

What is worked out from the file layout and one car's numbers rather than documented anywhere:
- SUS_TRAVEL_* is spring compression in mm (it reproduces the car's axle weights through the wheel rates),
  it equals ROD_LENGTH at the design position, so the bump stop engages at ROD_LENGTH + BUMPSTOP_UP;
- SPEED is in m/s. The top speed is printed in km/h so a wrong guess shows.
"""
import argparse
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from acrhd import acd
from acrhd.paths import ac_root

from . import physics
from .physics import G, _ini, _num

HEAD, RECORD_HEAD = 1480, 1068          # file header, then per channel: a header and float32 samples
TEXT_AT = dict(driver=132, car=260, track=324)
KEEP = Path(__file__).parent.parent / 'build' / 'telemetry'
AXLES = dict(front=('SUS_TRAVEL_LF', 'SUS_TRAVEL_RF'), rear=('SUS_TRAVEL_LR', 'SUS_TRAVEL_RR'))
SETTLE = 3.0        # seconds after the car is dropped on the track before its suspension is believed
BANDS = ((0, 100), (100, 140), (140, 180), (180, None))     # km/h, for saying where on the lap time is gained
ROLLING, LIFT = 50 / 3.6, 10 / 3.6      # m/s: a stretch that starts below ROLLING is timed from where the car first
                                        # slows by LIFT, its first braking point, so the launch is not counted


@dataclass
class Run:
    car: str
    track: str
    driver: str
    channels: dict = field(default_factory=dict)        # name -> (unit id, samples per second, float32 array)

    def get(self, name):
        assert name in self.channels, f'the recording has no {name} channel (it has {", ".join(self.channels)})'
        return self.channels[name][2]

    def rate(self, name):
        return self.channels[name][1]

    @property
    def seconds(self):
        return len(self.get('SPEED')) / self.rate('SPEED')


def documents():
    """The user's Documents folder, which Windows lets them move off the system drive."""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(260)
        ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf)
        if buf.value:
            return Path(buf.value)
    except (AttributeError, OSError):
        pass
    return Path.home() / 'Documents'


def live_dump():
    return documents() / 'Assetto Corsa' / 'aim' / 'telemetry_dump.act'


def _text(d, at):
    s = d[at:at + 128].split(b'\0')[0]
    return s.decode('latin-1') if s and all(32 <= c < 127 for c in s) else '?'


def read_dump(path):
    d = Path(path).read_bytes()
    first = d.find(b'LAP_BEACON\0')             # the first channel the game writes; the header before it is fixed-size
    o = first if first > 0 else HEAD
    run = Run(*(_text(d, TEXT_AT[k]) for k in ('car', 'track', 'driver')))
    while o + RECORD_HEAD <= len(d):
        name = d[o:o + 32].split(b'\0')[0].decode('latin-1')
        unit, hz, n = struct.unpack_from('<3i', d, o + 32)
        assert name and 0 < hz <= 1000 and 0 <= n and o + RECORD_HEAD + 4 * n <= len(d), f'{path} is not a telemetry dump this tool can read (lost its way at byte {o})'
        run.channels[name] = (unit, hz, np.frombuffer(d, '<f4', n, o + RECORD_HEAD))
        o += RECORD_HEAD + 4 * n
    assert o == len(d) and run.channels, f'{path} is not a telemetry dump this tool can read'
    return run


def dump_bytes(run):
    """The same layout written back, with the parts of the headers this tool does not use left blank."""
    head = bytearray(HEAD)
    for k, at in TEXT_AT.items():
        s = getattr(run, k).encode('latin-1')
        head[at:at + len(s)] = s
    out = [bytes(head)]
    for name, (unit, hz, v) in run.channels.items():
        rec = bytearray(RECORD_HEAD)
        rec[:len(name)] = name.encode('latin-1')
        struct.pack_into('<3i', rec, 32, unit, hz, len(v))
        out += [bytes(rec), np.asarray(v, '<f4').tobytes()]
    return b''.join(out)


# ---------------------------------------------------------------- the car's suspension limits

@dataclass
class Axle:
    rate: float         # wheel rate, N/m
    bump: float         # travel in mm at which the bump stop starts to push back
    packer: float       # travel in mm at which the packers stop the suspension dead

    @property
    def limit(self):
        return min(x for x in (self.bump, self.packer) if x > 0)


def suspension(files):
    s = _ini(acd.Data(files)['suspensions.ini'])
    out = {}
    for key, sec in (('front', 'FRONT'), ('rear', 'REAR')):
        a = s[sec]
        out[key] = Axle(_num(a.get('SPRING_RATE')), 1000 * (_num(a.get('ROD_LENGTH')) + _num(a.get('BUMPSTOP_UP'))),
                        1000 * _num(a.get('PACKER_RANGE')))
    return out


def estimate(files, kmh=200):
    """The editor's balance estimate for the car as it is on disk: (front kg, rear kg), then the same with the
    nose-up moment of drag added. The springs feel that moment, so the second pair is the one to compare."""
    car = physics.CarAero.from_data(files)
    row = physics.balance(car, speeds=(kmh,))[0]
    shift = sum(d * (car.cg_height + w.pos[1]) for w, (_, _, d) in zip(car.wings, row['wings'])) / car.wheelbase / G
    return (row['front_kg'], row['rear_kg']), (row['front_kg'] - shift, row['rear_kg'] + shift)


# ---------------------------------------------------------------- analysis

def _blocks(v, size, fn):
    n = len(v) // size
    return fn(v[:n * size].reshape(n, size), axis=1)


def analyse(run, susp):
    """Per axle: how the suspension sits against speed, how close it gets to its limits, and the downforce its
    springs are carrying. Everything is on the SPEED channel's time base."""
    hz = run.rate('SPEED')
    v, glon = run.get('SPEED').astype('f8'), run.get('G_LON').astype('f8')
    out = dict(seconds=run.seconds, top_kmh=float(v.max()) * 3.6, axles={})
    for key, (left, right) in AXLES.items():
        ax, k = susp[key], run.rate(left) // hz
        corners = [run.get(c).astype('f8') for c in (left, right)]
        mean = (_blocks(corners[0], k, np.mean) + _blocks(corners[1], k, np.mean)) / 2
        peak = np.maximum(_blocks(corners[0], k, np.max), _blocks(corners[1], k, np.max))
        n = min(len(v), len(mean))
        t = np.arange(n) / hz
        mean, peak, vv, gl = mean[:n], peak[:n], v[:n], glon[:n]
        driving = t >= SETTLE
        a = dict(limit=ax.limit, bump=ax.bump, packer=ax.packer, fit=None,
                 max=float(peak[driving].max()) if driving.any() else float('nan'),
                 on_stops_pct=100 * float((peak[driving] >= ax.limit).mean()) if driving.any() else 0.0)
        # travel = at rest + aero (grows with speed squared) + pitch under braking and power; the stops are not springs
        use = driving & (vv > 3) & (peak < ax.limit)
        if use.sum() >= 200 and vv[use].max() > 25:
            x = np.stack([np.ones(use.sum()), vv[use] ** 2, gl[use]], 1)
            coef, *_ = np.linalg.lstsq(x, mean[use], rcond=None)
            resid = mean[use] - x @ coef
            a['fit'] = dict(rest=float(coef[0]), per_v2=float(coef[1]), per_g=float(coef[2]), samples=int(use.sum()),
                            rms=float(np.sqrt((resid ** 2).mean())))
            a['down_kg'] = lambda kmh, c=coef[1], rate=ax.rate: 2 * rate * c * (kmh / 3.6) ** 2 / 1000 / G
            a['travel'] = lambda kmh, c=coef: float(c[0] + c[1] * (kmh / 3.6) ** 2)
        else:
            still = driving & (vv < 1)
            a['rest'] = float(np.median(mean[still])) if still.any() else float('nan')
        out['axles'][key] = a
    return out


# ---------------------------------------------------------------- lap time

@dataclass
class Stretch:
    """One unbroken drive round the track: position along the lap (0 to 1), seconds and m/s at each sample."""
    s: np.ndarray
    t: np.ndarray
    v: np.ndarray
    lo: float       # timed from here: the start, or the first braking point of a car that started from rest
    hi: float

    def seconds(self, lo=None, hi=None):
        return float(np.interp(self.hi if hi is None else hi, self.s, self.t)
                     - np.interp(self.lo if lo is None else lo, self.s, self.t))

    @property
    def metres_per_lap(self):
        return float((0.5 * (self.v[1:] + self.v[:-1]) * np.diff(self.t)).sum() / (self.s[-1] - self.s[0]))


def stretches(run):
    """The session cut at the start line and wherever the car was moved (to the pits, or onto the grid)."""
    hz = run.rate('SPEED')
    v, s = run.get('SPEED').astype('f8'), run.get('SPLINE_POSITION').astype('f8')
    n = min(len(v), len(s))
    v, s, t = v[:n], s[:n], np.arange(n) / hz
    out = []
    for a, b in zip(*(lambda cuts: (cuts[:-1], cuts[1:]))(np.r_[0, np.where(np.abs(np.diff(s)) > 0.02)[0] + 1, n])):
        ss, tt, vv = s[a:b], t[a:b], v[a:b]
        if len(ss) < 2:
            continue
        ahead = np.r_[True, np.diff(np.maximum.accumulate(ss)) > 0]     # time spent stopped or rolling back still counts
        ss, tt, vv = ss[ahead], tt[ahead], vv[ahead]
        if len(ss) < 2:
            continue
        lo = ss[0]
        if vv[0] < ROLLING:
            top = np.maximum.accumulate(vv)
            lifted = np.where((top >= ROLLING) & (vv <= top - LIFT))[0]
            if not len(lifted):
                continue
            lo = ss[lifted[0]]
        if ss[-1] - lo > 0.05:
            out.append(Stretch(ss, tt, vv, float(lo), float(ss[-1])))
    return out


def best_stretch(run):
    """The quickest of the stretches that cover about as much of the lap as the longest one does."""
    found = stretches(run)
    assert found, 'there is no stretch of driving long enough to time'
    most = max(x.hi - x.lo for x in found)
    return min((x for x in found if x.hi - x.lo >= 0.9 * most), key=lambda x: x.seconds() / (x.hi - x.lo))


def lap_compare(first, second, slices=10):
    """Time for each run over the part of the lap both drove, split by how fast the first is going and by
    section of track. None if they share too little track."""
    a, b = best_stretch(first), best_stretch(second)
    lo, hi = max(a.lo, b.lo), min(a.hi, b.hi)
    if hi - lo < 0.1:
        return None
    grid = np.linspace(lo, hi, 2001)
    ta, tb = np.interp(grid, a.s, a.t), np.interp(grid, b.s, b.t)
    va, vb = np.interp(grid, a.s, a.v) * 3.6, np.interp(grid, b.s, b.v) * 3.6
    da, db, ref = np.diff(ta), np.diff(tb), (va[:-1] + va[1:]) / 2
    km = (a.metres_per_lap + b.metres_per_lap) / 2 / 1000
    bands = []
    for low, high in BANDS:
        m = (ref >= low) & (ref < (high or np.inf))
        bands.append((low, high, float(da[m].sum()), float(db[m].sum())))
    parts = []
    for i, j in zip(*(lambda e: (e[:-1], e[1:]))(np.linspace(0, len(da), slices + 1).astype(int))):
        parts.append((grid[i] * km, grid[j] * km, float(da[i:j].sum()), float(db[i:j].sum()),
                      float(va[i:j + 1].min()), float(vb[i:j + 1].min()), float(va[i:j + 1].max()), float(vb[i:j + 1].max())))
    return dict(km=(lo * km, hi * km), total=(float(ta[-1] - ta[0]), float(tb[-1] - tb[0])), bands=bands, parts=parts)


def _clock(seconds):
    return f'{int(seconds // 60)}:{seconds % 60:04.1f}'


def lap_report(names, cmp):
    first, second = names
    (ta, tb), w = cmp['total'], max(9, len(first) + 3, len(second) + 3)
    gap = ta - tb
    who = 'the two are level' if abs(gap) < 0.05 else f'{second if gap > 0 else first} is {abs(gap):.1f} s quicker'
    head = f'{first + ", s":>{w}}{second + ", s":>{w}}{second + " gains, s":>{w + 9}}'
    lines = [f'Lap time over the stretch both drove (about km {cmp["km"][0]:.1f} to {cmp["km"][1]:.1f}): '
             f'{first} {_clock(ta)}, {second} {_clock(tb)}: {who}',
             f'{"where " + first + " is doing":34}' + head]
    for low, high, a, b in cmp['bands']:
        title = f'under {high} km/h' if not low else f'over {low} km/h' if not high else f'{low} to {high} km/h'
        lines.append(f'{title:34}{a:>{w}.1f}{b:>{w}.1f}{a - b:>+{w + 9}.1f}')
    lines.append(f'{"section of track":34}' + head + f'{"slowest, km/h":>16}{"fastest, km/h":>16}')
    for k0, k1, a, b, la, lb, ha, hb in cmp['parts']:
        lines.append(f'{f"km {k0:.1f} to {k1:.1f}":34}{a:>{w}.1f}{b:>{w}.1f}{a - b:>+{w + 9}.1f}'
                     f'{f"{la:.0f} / {lb:.0f}":>16}{f"{ha:.0f} / {hb:.0f}":>16}')
    lines.append(f'Speeds are {first} / {second}. Distances are worked out from speed, so they are approximate.')
    return '\n'.join(lines)


# ---------------------------------------------------------------- reports

def describe(run, a):
    return f'{run.car} at {run.track}: {a["seconds"] / 60:.1f} min, top speed {a["top_kmh"]:.0f} km/h'


def table(runs, speeds=(100, 150, 200)):
    """runs: [(label, analysis, estimate or None)]. One column per run under each axle."""
    labels = [r[0] for r in runs]
    width = max(9, *(len(x) + 1 for x in labels))
    lines = [f'{"":34}' + ''.join(f'{"front " + x:>{width + 7}}' for x in labels) + ''.join(f'{"rear " + x:>{width + 7}}' for x in labels)]

    def row(title, fn, fmt='{:.1f}'):
        cells = []
        for key in AXLES:
            for _, an, est in runs:
                val = fn(an, an['axles'][key], est, key)
                cells.append(f'{"-" if val is None else fmt.format(val):>{width + 7}}')
        lines.append(f'{title:34}' + ''.join(cells))

    row('travel at rest, mm', lambda an, a, e, k: a['fit']['rest'] if a['fit'] else a.get('rest'))
    for kmh in speeds:
        row(f'travel at a steady {kmh} km/h, mm',
            lambda an, a, e, k, kmh=kmh: a['travel'](kmh) if a['fit'] and kmh <= an['top_kmh'] * 1.1 else None)
    row('most compressed in the run, mm', lambda an, a, e, k: a['max'])
    row('limit (bump stop or packers), mm', lambda an, a, e, k: a['limit'])
    row('share of the run on the stops, %', lambda an, a, e, k: a['on_stops_pct'])
    row('downforce at 200 km/h, springs, kg', lambda an, a, e, k: a['down_kg'](200) if a['fit'] else None, '{:+.0f}')
    row("editor's estimate, kg", lambda an, a, e, k: e[0][k == 'rear'] if e else None, '{:+.0f}')
    row('  with the pitch from drag, kg', lambda an, a, e, k: e[1][k == 'rear'] if e else None, '{:+.0f}')
    return '\n'.join(lines)


def verdict(an):
    """Plain sentences about whether the suspension is being worked hard in this run."""
    out = []
    for key, a in an['axles'].items():
        room = a['limit'] - a['max']
        if a['on_stops_pct'] > 1:
            out.append(f'The {key} is on its stops for {a["on_stops_pct"]:.0f}% of the run: it has run out of travel.')
        elif room < 5:
            out.append(f'The {key} comes within {max(room, 0):.0f} mm of its stops: it is close to running out of travel.')
        else:
            out.append(f'The {key} keeps at least {room:.0f} mm of travel in hand.')
        if not a['fit']:
            out.append(f'Not enough driving at speed to work out the {key} downforce (needs about 10 s above 90 km/h).')
    return out


def car_files(run, car_dir=None):
    d = Path(car_dir) if car_dir else ac_root() / 'content' / 'cars' / run.car
    assert d.is_dir(), f'cannot find the car {run.car} to read its suspension limits: pass --car-dir'
    return acd.load_data(d)         # the car as the game ran it, kit included: not its backed-up originals


def resolve(name):
    for p in (Path(name), KEEP / f'{name}.act'):
        if p.is_file():
            return p
    raise AssertionError(f'no recording called {name}: save one first, or give a path to a .act file')


def load(name, car_dir=None):
    run = read_dump(resolve(name) if name else live_dump())
    files = car_files(run, car_dir)
    return run, analyse(run, suspension(files)), estimate(files)


def main():
    ap = argparse.ArgumentParser(prog='acaero.telemetry', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('save', help='keep the session just driven under a name')
    s.add_argument('name')
    s = sub.add_parser('show', help='one run on its own (default: the session just driven)')
    s.add_argument('name', nargs='?')
    s.add_argument('--car-dir', type=Path)
    s = sub.add_parser('compare', help='two saved runs side by side, e.g. stock then aero')
    s.add_argument('first')
    s.add_argument('second')
    s.add_argument('--car-dir', type=Path, nargs=2, metavar=('FIRST', 'SECOND'))
    a = ap.parse_args()

    if a.cmd == 'save':
        src = live_dump()
        assert src.is_file(), f'{src} does not exist: drive a session first (EXPORT_ENTIRE_SESSION=1 must be set)'
        run = read_dump(src)
        KEEP.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, KEEP / f'{a.name}.act')
        return print(f'saved as {a.name}: {run.car} at {run.track}, {run.seconds / 60:.1f} min, top speed {run.get("SPEED").max() * 3.6:.0f} km/h')
    if a.cmd == 'show':
        run, an, est = load(a.name, a.car_dir)
        print(describe(run, an), table([('', an, est)]), *verdict(an), sep='\n')
    else:
        dirs = a.car_dir or (None, None)
        loaded = [load(n, d) for n, d in zip((a.first, a.second), dirs)]
        names = [Path(n).stem for n in (a.first, a.second)]         # a path given instead of a saved name
        for n, (run, an, _) in zip(names, loaded):
            print(f'{n}: {describe(run, an)}')
        if loaded[0][0].track != loaded[1][0].track:
            print('These runs are on different tracks: bumps and kerbs differ, so compare the travel limits with care.')
        print(table([(n, an, est) for n, (_, an, est) in zip(names, loaded)]))
        for n, (_, an, _) in zip(names, loaded):
            print(f'{n}:', *verdict(an), sep='\n  ')
        runs = [x[0] for x in loaded]
        if runs[0].track == runs[1].track and all('SPLINE_POSITION' in r.channels for r in runs):
            cmp = lap_compare(*runs)
            print('', lap_report(names, cmp) if cmp else 'The two runs share too little of the lap to compare lap time.', sep='\n')


if __name__ == '__main__':
    try:
        main()
    except AssertionError as e:
        raise SystemExit(f'Stopped: {e}')
