"""Make Fenryr's Nurburgring (fn_nurburgring) use replay cameras that suit each layout.

The mod ships Kunos' Nordschleife cameras in every layout. A camera comes on at a fraction of the lap, so wherever
the lap is not the one the cameras were made for, the wrong one is showing. This works out the right fractions from
the AI lines and brings in the cameras of Kunos' GP track for the parts the Nordschleife ones never covered.

Everything is made from Kunos' own files, never from what is in the mod, so it can be run again at any time.
"""
import argparse
import datetime
import hashlib
import json
import re
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from acrhd.paths import ac_root

MOD, NORDS, GP = 'fn_nurburgring', 'ks_nordschleife', 'ks_nurburgring'
BACKUP, MANIFEST = '.actools_backup', 'manifest.json'

# Kunos' GP track -> the Nordschleife's coordinates, which the mod uses: turn about the vertical axis, then shift.
# Fitted to the edges of the asphalt in both tracks' collision meshes. The mod's AI lines are up to 2 m off this.
GP_TURN, GP_SHIFT = 44.9357, (-1252.957, 74.532, 3136.030)

# Cameras the mod's own scenery gets in the way of: position in Kunos' GP track -> how far to move it in the mod
NUDGES = {(-15.259, 65.0142, -433.97): (1.45, 0, 1.37)}    # a post 3 m in front of it on the start/finish straight

# layout -> where its cameras come from, best first; a later one only fills what the earlier ones leave open
E, T = (NORDS, 'endurance'), (NORDS, 'touristenfahrten')
GP_A, GP_B, SPRINT_A, SPRINT_B = ((GP, f'layout_{x}') for x in ('gp_a', 'gp_b', 'sprint_a', 'sprint_b'))
LAYOUTS = {
    'nordschleife_gp_arena': (E, GP_B),
    'nordschleife_sprint_arena': (E, SPRINT_B),
    'touristenfahrten': (T,),
    'gp': (GP_B,),
    'gp_chicane': (GP_A,),
    'layout_no_arena': (GP_B, E),
    'layout_no_arena_f1chicane': (GP_A, E),
    'sprint_chicane': (SPRINT_A,),
    'sprint_chicane_no_arena': (SPRINT_A, E),
    'sprint_fast': (SPRINT_B,),
    'sprint_fast_no_arena': (SPRINT_B, E),
}
SETS = ('cameras.ini', 'cameras_1.ini', 'cameras_2.ini')

REACH = 32.      # m: as far apart as two lines can be and still be the same piece of road (a chicane is 28)
SHORT = 60.      # m: a stretch without cameras up to this long goes to the cameras on either side
SLIVER = 40.     # m: what is left of a camera after cutting is not worth a shot below this


# ---------------------------------------------------------------- reading

@dataclass
class Line:
    pos: np.ndarray       # n x 3
    at: np.ndarray        # fraction of the lap
    length: float

    def heading(self):
        d = np.roll(self.pos, -3, 0) - np.roll(self.pos, 3, 0)
        return d / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]


def read_line(path):
    d = Path(path).read_bytes()
    version, n = struct.unpack_from('<2i', d)
    assert version == 7, f'{path}: AI line version {version}, expected 7'
    a = np.frombuffer(d, np.dtype([('p', '<f4', 3), ('l', '<f4'), ('i', '<i4')]), n, 16)
    along = a['l'].astype(float)
    assert n > 10 and (np.diff(along) > 0).all(), f'{path}: the distances along this AI line do not increase'
    return Line(a['p'].astype(float), along / along[-1], along[-1])


@dataclass
class Camera:
    text: str             # its section, without the header line
    start: float
    end: float
    pos: np.ndarray

    def get(self, key):
        return re.search(rf'^{key}=(.*?)\s*$', self.text, re.M).group(1)

    def put(self, key, value):
        self.text, n = re.subn(rf'^{key}=.*$', lambda _: f'{key}={value}', self.text, flags=re.M)
        assert n == 1, f'{key} found {n} times in a camera'


def vec(s):
    return np.array([float(x) for x in s.split(',')])


def read_cameras(path):
    """(set name, cameras) of a camera file."""
    text = Path(path).read_bytes().decode('latin-1').replace('\r\n', '\n')
    head, *parts = re.split(r'^\[CAMERA_\d+\][ \t]*\n', text, flags=re.M)
    cams = []
    for p in parts:
        c = Camera(p.strip() + '\n', 0, 0, None)
        c.start, c.end, c.pos = float(c.get('IN_POINT')), float(c.get('OUT_POINT')), vec(c.get('POSITION'))
        cams.append(c)
    assert int(re.search(r'CAMERA_COUNT=(\d+)', head).group(1)) == len(cams), f'{path}: wrong CAMERA_COUNT'
    return re.search(r'SET_NAME=(.*)', head).group(1).strip(), cams


def write_cameras(name, cams):
    out = [f'[HEADER]\nVERSION=3\nCAMERA_COUNT={len(cams)}\nSET_NAME={name}\n']
    for i, c in enumerate(cams):
        c.put('NAME', i + 1)
        c.put('IN_POINT', f'{c.start:.6g}')
        c.put('OUT_POINT', f'{c.end:.6g}')
        out.append(f'[CAMERA_{i}]\n{c.text}')
    return '\n'.join(out).replace('\n', '\r\n').encode('latin-1')


# ---------------------------------------------------------------- from Kunos' GP track to the mod

def turn(v):
    a = np.radians(GP_TURN)
    z = (v[..., 0] + 1j * v[..., 2]) * np.exp(1j * a)
    return np.stack([z.real, v[..., 1], z.imag], -1)


def place(v, track):
    return turn(v) + GP_SHIFT if track == GP else v


def place_camera(c, track):
    if track == GP:
        c.pos = place(c.pos, track) + NUDGES.get(tuple(c.pos.tolist()), 0)
        c.put('POSITION', ' ,'.join(f'{x:.6g}' for x in c.pos))
        for k in ('FORWARD', 'UP'):
            c.put(k, ' ,'.join(f'{x:.6g}' for x in turn(vec(c.get(k)))))
    return c


# ---------------------------------------------------------------- fitting cameras to a lap

def runs(mask):
    """[(first, last + 1)] of each stretch of True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def match(lap, src):
    """Where each point of the lap is on another line, as a fraction of that line; NaN where it does not go there."""
    d, i = cKDTree(src.pos).query(lap.pos, k=40, distance_upper_bound=REACH)
    i = np.where(np.isinf(d), 0, i)
    same_way = np.einsum('ij,ikj->ik', lap.heading(), src.heading()[i]) > .3
    d = np.where(same_way, d, np.inf)
    best = d.argmin(1)
    row = np.arange(len(d))
    at = np.where(np.isinf(d[row, best]), np.nan, src.at[i[row, best]])
    for a, b in runs(np.isnan(at)):                 # bridge the odd missed point, if the other line runs on
        if a and b < len(at) and (lap.at[b] - lap.at[a]) * lap.length < SHORT and \
                0 <= (at[b] - at[a - 1]) * src.length < 2 * SHORT:
            at[a:b] = np.linspace(at[a - 1], at[b], b - a + 2)[1:-1]
    return at


def fit(lap, sources):
    """The cameras for a lap from [(line, cameras)], best first. Returns (cameras, metres each source was used for)."""
    n = len(lap.at)
    edge = np.r_[0, (lap.at[1:] + lap.at[:-1]) / 2, 1]                  # a stretch a:b of points is edge[a]:edge[b]
    metres = lambda a, b: (edge[b] - edge[a]) * lap.length
    covered, out, used = np.zeros(n, bool), [], []
    for rank, (line, cams) in enumerate(sources):
        at, was, got = match(lap, line), covered.copy(), []
        if rank:                                                        # only the real holes, not the seams
            for a, b in runs(~was):
                if metres(a, b) < SHORT:
                    was[a:b] = True
        for c in cams:
            if c.start < 0:
                if not rank:
                    got.append([c, None, None])                         # never shown by position; carried along
                continue
            on = (at >= c.start) & ((at < c.end) | (c.end >= 1)) & ~was
            for a, b in runs(on):
                if metres(a, b) >= min(SLIVER, .7 * (c.end - c.start) * line.length):
                    got.append([c, a, b])
                    covered[a:b] = True
        out += got
        used.append(sum(metres(a, b) for a, b in runs(covered & ~was)))

    live = [x for x in out if x[1] is not None]
    assert live, 'no camera covers any of this lap'
    for a, b in runs(~covered):                     # what is still open goes to the neighbours, split where it is best
        before = next((x for x in live if x[2] == a), None)
        after = next((x for x in live if x[1] == b), None)
        if before and after:
            far = [np.linalg.norm(lap.pos[a:b] - x[0].pos, axis=1) for x in (before, after)]
            cost = np.r_[0, np.cumsum(far[0])] + np.r_[np.cumsum(far[1][::-1])[::-1], 0]
            m = a + int(cost.argmin())
        else:
            m = b if before else a
        if before:
            before[2] = m
        if after:
            after[1] = m
    cams = []
    for c, a, b in out:
        new = Camera(c.text, -1, -1, c.pos)
        if a is not None:
            if b <= a:
                continue
            new.start, new.end = float(edge[a]), float(edge[b])
        cams.append(new)
    return cams, used


def showing(lap, cams):
    """Distance from the car to the camera that is on, all along the lap; NaN where none is."""
    d = np.full(len(lap.at), np.nan)
    for c in reversed(cams):                        # the first in the file wins
        on = (lap.at >= c.start) & (lap.at <= c.end) & (c.start >= 0)
        d[on] = np.linalg.norm(lap.pos[on] - c.pos, axis=1)
    return d


def describe(lap, cams):
    d = showing(lap, cams)
    gap = np.isnan(d).mean() * lap.length
    return f'{np.nanmedian(d):5.0f} m typical, {np.nanpercentile(d, 95):5.0f} m at most for 95% of the lap' + \
        (f', none for {gap:.0f} m' if gap > 5 else '')


def build(tracks, layout):
    """{path inside the mod: new contents} for one layout, and a report."""
    data = f'{layout}/data'
    lap = read_line(tracks / MOD / layout / 'ai/fast_lane.ai')
    lines = {}
    for track, name in LAYOUTS[layout]:
        line = read_line(tracks / track / name / 'ai/fast_lane.ai')
        line.pos = place(line.pos, track)
        lines[track, name] = line
    first = LAYOUTS[layout][0]
    on = ~np.isnan(match(lap, lines[first]))
    near = cKDTree(lines[first].pos).query(lap.pos[on])[0]
    if on.mean() < .5 or np.median(near) > 5:
        raise SystemExit(f'{layout}: its lap no longer lines up with {"/".join(first)} ({on.mean():.0%} shared). '
                         'Has the track been moved in an update? Nothing was changed.')
    files, report = {}, [f'{layout} ({lap.length:.0f} m)']
    sets = {}
    for track, name in lines:
        for f in SETS:
            title, cams = read_cameras(tracks / track / name / 'data' / f)
            sets[track, name, title.lower()] = f, title, [place_camera(c, track) for c in cams]
    for f in SETS:
        key = next(k for k, v in sets.items() if k[:2] == first and v[0] == f)
        _, title, _ = sets[key]
        cams, used = fit(lap, [(lines[s], sets[*s, key[2]][2]) for s in lines])
        files[f'{data}/{f}'] = write_cameras(title, cams)
        old = tracks / MOD / data / f
        if old.exists():
            report.append(f'  {title:6} now    {describe(lap, read_cameras(old)[1])}')
        parts = ', '.join(f'{u:.0f} m from {s[1]}' for s, u in zip(lines, used) if u)
        report.append(f'  {title:6} fitted {describe(lap, cams)} ({len(cams)} cameras; {parts})')
        for c in cams:                              # a crane shot: a path relative to the camera
            path = c.get('SPLINE')
            if path:
                src = next(p for t, n in lines if (p := tracks / t / n / 'data' / path).exists())
                files[f'{data}/{path}'] = src.read_bytes()
    if first[0] == GP:                              # the shots before the lights go out
        title, cams = read_cameras(tracks / GP / first[1] / 'data/cameras_start.ini')
        files[f'{data}/cameras_start.ini'] = write_cameras(title, [place_camera(c, GP) for c in cams])
    return files, report


# ---------------------------------------------------------------- changing the mod, and putting it back

def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + '.new')
    new.write_bytes(data)
    new.replace(path)


def load_manifest(mod):
    f = mod / BACKUP / MANIFEST
    return json.loads(f.read_text('utf-8')) if f.exists() else {}


def save_manifest(mod, m):
    replace(mod / BACKUP / MANIFEST, json.dumps(m, indent=1).encode())


def install(mod, files):
    """Write the files, keeping what was there. Returns how many were (backed up, written).

    A file this tool wrote is never taken for an original. One that has changed since (an update of the mod) is the
    new original, and the one kept before moves to older/."""
    m, kept, todo = load_manifest(mod), 0, {}
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    for rel, data in files.items():
        path, entry = mod / rel, m.get(rel)
        now = path.read_bytes() if path.exists() else None
        was = sha(now) if now is not None else None
        if entry is None or was not in (entry['written'], entry['original']):
            save = mod / BACKUP / rel
            if save.exists():
                old = mod / BACKUP / 'older' / stamp / rel
                old.parent.mkdir(parents=True, exist_ok=True)
                save.replace(old)
            if now is not None:
                replace(save, now)
                assert sha(save.read_bytes()) == was, f'the backup of {rel} did not come out the same'
                kept += 1
            entry = {'original': was}
        m[rel] = {**entry, 'written': sha(data)}
        if was != sha(data):
            todo[rel] = data
    save_manifest(mod, m)                           # before the files: an original not yet replaced is recognised
    for rel, data in todo.items():
        replace(mod / rel, data)
    return kept, len(todo)


def restore(mod):
    """Put the originals back. Returns (files restored, files left alone because something else changed them)."""
    m, done, left = load_manifest(mod), [], []
    for rel, entry in list(m.items()):
        path, save = mod / rel, mod / BACKUP / rel
        was = sha(path.read_bytes()) if path.exists() else None
        if was not in (entry['written'], entry['original']):
            left.append(rel)
            continue
        if entry['original'] is None:
            path.unlink(missing_ok=True)
        elif was != entry['original']:
            data = save.read_bytes()
            assert sha(data) == entry['original'], f'the backup of {rel} is damaged; {rel} was left as it is'
            replace(path, data)
        done.append(rel)
    return done, left


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('layouts', nargs='*', metavar='layout', help=f'only these: {", ".join(LAYOUTS)}')
    p.add_argument('--tracks', type=Path, default=ac_root() / 'content/tracks', help="the game's content/tracks folder")
    p.add_argument('--dry-run', action='store_true', help='show what would change and write nothing')
    p.add_argument('--restore', action='store_true', help="put the mod's own camera files back")
    a = p.parse_args(argv)
    mod = a.tracks / MOD
    if a.restore:
        done, left = restore(mod)
        print(f'{len(done)} files put back' + ''.join(f'\n  left alone, changed by something else: {x}' for x in left))
        return
    if unknown := set(a.layouts) - set(LAYOUTS):
        p.error(f'no such layout: {", ".join(sorted(unknown))}')
    files = {}
    for layout in a.layouts or LAYOUTS:             # all worked out before anything is written
        if not (mod / layout / 'ai/fast_lane.ai').exists():
            print(f'{layout}: not in this version of the mod, skipped')
            continue
        new, report = build(a.tracks, layout)
        files |= new
        print('\n'.join(report), flush=True)
    if a.dry_run:
        print(f'\n{len(files)} files worked out, nothing written')
    else:
        kept, written = install(mod, files)
        print(f'\n{kept} files backed up to {mod / BACKUP}\n{written} files written, {len(files) - written} already right')


if __name__ == '__main__':
    sys.exit(main())
