"""Numeric checks on a finished build. Run `python -m acrhd renault_sport_megane_rs_trophy_2012` first."""
import json
import re
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest

from acrhd import formats as F
from acrhd.build import output_name
from acrhd.cockpit import components, in_box, world_pos
from acrhd.driver import LEG, partner, pose
from acrhd.derive import settings
from acrhd.paths import ac_root

ROOT = Path(__file__).parent.parent
SRC = ac_root() / 'content' / 'cars' / 'renault_sport_megane_rs_trophy_2012'
DST = ROOT / 'build' / (output_name(dict(source=str(SRC))) if SRC.is_dir() else 'no game')
if not DST.exists():
    pytest.skip('no build yet, or no game', allow_module_level=True)
CFG = settings(SRC)                 # worked out afresh: the build must come from the same rules, not an edited file
S = np.array([-1, 1, 1])


@pytest.fixture(scope='module')
def rigs():
    return [(F.read_knh(d / 'driver_base_pos.knh'),
             *(F.read_ksanim(d / f'animations/{a}.ksanim') for a in ('steer', 'shift'))) for d in (SRC, DST)]


def check_pose(old, new, legs=True):
    for b in old:
        if LEG.search(b) and not legs:
            continue
        if LEG.search(b):   # legs slide with the seat, sides not swapped
            want = old[b][3, :3] - [2 * CFG['driver_seat_x'], 0, 0]
            assert np.abs(new[b][3, :3] - want).max() < 1e-3, b
        else:
            assert np.abs(new[partner(b)][3, :3] - old[b][3, :3] * S).max() < 2e-3, b


def test_base_pose(rigs):
    check_pose(pose(rigs[0][0]), pose(rigs[1][0]))


def test_steer_every_frame(rigs):
    n = len(rigs[0][1].tracks[0][1])
    for f in range(n):  # played backwards
        check_pose(pose(rigs[0][0], rigs[0][1], f), pose(rigs[1][0], rigs[1][1], n - 1 - f))


def test_shift_every_frame(rigs):
    assert not any(re.search(r'_R(_|$)|[456]$', n) for n, _ in rigs[1][2].tracks)
    for f in range(len(rigs[0][2].tracks[0][1])):
        # the shift file's trunk tracks are not a real seated pose, so slid legs are meaningless on it
        check_pose(pose(rigs[0][0], rigs[0][2], f), pose(rigs[1][0], rigs[1][2], f), legs=False)


def test_shift_hand_reaches_gear_lever(rigs):
    best = []
    for (base, steer, shift), side in zip(rigs, 'RL'):
        trunk = ('DRIVER:DRIVER', 'DRIVER:RIG_Center', 'DRIVER:RIG_Hips', 'DRIVER:RIG_Cest')
        arm = dict((n, fr) for n, fr in shift.tracks if n not in trunk)
        n = len(next(iter(arm.values())))
        mix = [F.Anim(2, [(k, arm[k][f:f + 1] if k in arm else fr[:1]) for k, fr in steer.tracks]) for f in range(n)]
        p = np.array([pose(base, m)[f'DRIVER:RIG_HAND_{side}'][3, :3] for m in mix])
        best.append(np.linalg.norm(p - [0, 0.48, 0.30], axis=1).min())
    print('closest wrist-to-knob distance, before/after:', best)
    assert best[1] < 0.2 and abs(best[0] - best[1]) < 0.02


def test_hands_on_wheel_and_same_turn_direction(rigs):
    k = F.read_kn5(DST / f'{DST.name}.kn5')
    hub = next(w for n, w, _ in k.root.walk() if n.name == 'STEER_HR')
    old = next(w for n, w, _ in F.read_kn5(SRC / f'{SRC.name}.kn5').root.walk() if n.name == 'STEER_HR')
    turns, radii = [], []
    for (base, steer, _), w in zip(rigs, (old, hub)):
        n = len(steer.tracks[0][1])
        # wheel space: Z is the column axis, so (x, y) is the position around the rim
        q = np.array([[(pose(base, steer, f)[f'DRIVER:RIG_HAND_{s}'][3] @ np.linalg.inv(w))[:2] for s in 'LR']
                      for f in range(n)])
        radii.append(np.linalg.norm(q, axis=2))
        turns.append(np.sign(np.diff(np.unwrap(np.arctan2(q[:, 0, 1], q[:, 0, 0])))[:10].sum()))
    # wrists sit exactly as far from the hub as the other hand did before (reversed in time)
    assert np.abs(radii[1] - radii[0][::-1, ::-1]).max() < 3e-3
    assert 0.15 < radii[1][0].min() and radii[1][0].max() < 0.25  # straight ahead: both on the rim
    assert turns[0] == turns[1]


def test_geometry():
    a = F.read_kn5(SRC / f'{SRC.name}.kn5')
    b = F.read_kn5(DST / f'{DST.name}.kn5')
    assert a.head == b.head
    interior = 0
    for (n, w, p), (m, mw, _) in zip(a.root.walk(), b.root.walk()):
        assert (n.name, n.cls) == (m.name, m.cls)
        if n.cls == 1:
            assert np.isclose(np.linalg.det(mw[:3, :3]), np.linalg.det(w[:3, :3]))
            continue
        roots = {q.name for q in p} | {n.name}
        inside = any(r.startswith(('COCKPIT_', 'MIRROR_C', 'WIPER_1', 'WIPER_2')) or 'interior_glass' in r for r in roots)
        if not inside:
            assert n.verts.tobytes() == m.verts.tobytes() and n.idx.tobytes() == m.idx.tobytes() and np.array_equal(w, mw)
            continue
        interior += 1
        # triangle winding must still agree with the vertex normals as well as it did before
        def agree(x, xw):
            P, N = x.verts['pos'] @ xw[:3, :3] + xw[3, :3], x.verts['nrm'] @ xw[:3, :3]
            t = x.idx.reshape(-1, 3)
            return np.mean((np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]) * N[t[:, 0]]).sum(1) >= 0)
        assert abs(agree(n, w) - agree(m, mw)) < 0.02, n.name
        lo, hi = m.verts['pos'].min(0) - m.center, m.verts['pos'].max(0) - m.center
        assert max(np.abs(lo).max(), np.abs(hi).max()) <= m.radius + 1e-4
    assert interior > 90
    eye = next(l for l in (DST / 'data/car.ini').read_text('latin-1').splitlines() if l.startswith('DRIVEREYES'))
    hub = next(w for n, w, _ in b.root.walk() if n.name == 'STEER_HR')
    assert abs(float(eye.split('=')[1].split(',')[0]) - hub[3, 0]) < 0.005


def test_no_text_is_mirrored():
    """Every triangle with a readable texture keeps its UV handedness (as seen from its front side)."""
    a, b = (F.read_kn5(d / f'{d.name}.kn5') for d in (SRC, DST))
    gone = [np.array(bx) for g in CFG['groups'] if g.get('action') == 'remove' for bx in g['boxes']]
    checked = 0
    for (n, w, p), (m, _, _) in zip(a.root.walk(), b.root.walk()):
        if n.cls != 2 or not any(q.name in CFG['interior_roots'] or q.name == 'MIRROR_C' for q in p):
            continue
        if not any(fnmatch(a.materials[n.material][2].get('txDiffuse', ''), t) for t in CFG['text_textures']):
            continue

        def uv_sign(x):
            t = x.idx.reshape(-1, 3).astype(int)
            u = x.verts['uv'][t].astype('f8')
            e, f = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]
            d = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
            return np.sign(np.where(np.abs(d) < 1e-7, 0, d))  # winding already follows the front side
        s, r = uv_sign(n), uv_sign(m)
        if len(s) != len(r):        # a piece was taken out (the footrest's plate): the rest keeps its order
            pos, comp = world_pos(n, w), components(n)
            out = np.isin(comp, [c for c in range(comp.max() + 1) if any(in_box(pos[comp == c], bx) for bx in gone)])
            s = s[~out[n.idx.reshape(-1, 3)[:, 0]]]
        assert len(s) == len(r) and np.all((s == r) | (s == 0) | (r == 0)), n.name
        checked += len(s)
    assert checked > 1000


def test_wipers():
    a, b = (dict(F.read_ksanim(d / 'animations/car_wiper.ksanim').tracks) for d in (SRC, DST))
    assert a['WIPER_R'].tobytes() == b['WIPER_R'].tobytes()
    R = np.diag([-1.0, 1, 1, 1])
    for w in CFG['wiper_nodes']:
        assert np.allclose(F.frames_to_mats(b[w]), R @ F.frames_to_mats(a[w]) @ R, atol=1e-6)


def test_folder():
    old, new = SRC.name, DST.name
    assert not list(DST.glob('*.acd')) and (DST / f'sfx/{new}.bank').exists()
    for f in [DST / 'data/lods.ini', DST / 'sfx/GUIDs.txt']:
        t = f.read_text('latin-1')
        assert t.count(new) == t.count(old) >= 4
    ui = json.loads((DST / 'ui/ui_car.json').read_text('utf-8-sig'), strict=False)
    assert new == old + '_rhd' and ui['parent'] == old and ui['name'].endswith(' RHD')
    assert (DST / 'ui/upgrade.png').read_bytes()[16:24] == (64).to_bytes(4, 'big') * 2    # PNG width, height
    same = {'kn5', 'ksanim', 'knh', 'bank'}
    changed = sorted(str(p.relative_to(DST)) for p in DST.rglob('*') if p.is_file() and p.suffix[1:] not in same
                     and (SRC / p.relative_to(DST)).exists() and p.read_bytes() != (SRC / p.relative_to(DST)).read_bytes())
    assert changed == [str(Path(x)) for x in ('data/cameras.ini', 'data/car.ini', 'data/dash_cam.ini', 'data/driver3d.ini',
                                              'data/lods.ini', 'sfx/GUIDs.txt', 'ui/ui_car.json')]
