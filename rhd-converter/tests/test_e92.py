"""Numeric checks on a finished build of the BMW M3 E92 Step1, a Kunos car: packed data, models named after its
base car, version 1 animations, paddles. Run `python -m acrhd bmw_m3_e92_s1` first."""
import json
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from acrhd import acd
from acrhd import formats as F
from acrhd.build import model_files, output_name
from acrhd.cockpit import components, face_normal, group_move, in_box, standoff, surfaces, world_pos
from acrhd.driver import LEG, partner, pose
from acrhd.derive import settings
from acrhd.paths import ac_root

ROOT = Path(__file__).parent.parent
SRC = ac_root() / 'content' / 'cars' / 'bmw_m3_e92_s1'
DST = ROOT / 'build' / (output_name(dict(source=str(SRC))) if SRC.is_dir() else 'no game')
if not DST.exists():
    pytest.skip('no build yet, or no game', allow_module_level=True)
CFG = settings(SRC)                 # worked out afresh: the build must come from the same rules, not an edited file
S = np.array([-1, 1, 1])
R = np.diag([-1.0, 1, 1, 1])


def anim(d, name):
    return F.read_ksanim(d / f'animations/{name}.ksanim')


def mats(a):
    return {n: F.track_mats(a, fr) for n, fr in a.tracks}


@pytest.fixture(scope='module')
def models():
    names = [p.name for p in model_files(SRC)]
    return {n[len(names[0]) - 4:-4] or 'main': (F.read_kn5(SRC / n), F.read_kn5(DST / n)) for n in names}


@pytest.fixture(scope='module')
def bases():
    return [F.read_knh(d / 'driver_base_pos.knh') for d in (SRC, DST)]


def paired(a, b):
    """The same node in both models. Not by position in the tree: the door cards change parent."""
    def index(k):
        out, seen = {}, {}
        for n, w, p in k.root.walk():
            seen[n.name, n.cls] = i = seen.get((n.name, n.cls), -1) + 1
            out[n.name, n.cls, i] = (n, w, p)
        return out
    x, y = index(a), index(b)
    assert x.keys() == y.keys()
    return [(x[key], y[key]) for key in x]


def node(k, name):
    return next((n, w) for n, w, _ in k.root.walk() if n.name == name)


def under(k, name):
    """World positions of every mesh below a node."""
    return np.concatenate([world_pos(n, w) for n, w, p in k.root.walk() if n.cls == 2 and any(a.name == name for a in p)])


def same_shape(p, q, tol=1e-4):
    return len(p) == len(q) and max(cKDTree(p).query(q)[0].max(), cKDTree(q).query(p)[0].max()) < tol


def check_pose(old, new, legs=True):
    for b in old:
        if LEG.search(b) and not legs:
            continue
        if LEG.search(b):   # legs slide with the seat, sides not swapped
            want = old[b][3, :3] - [2 * CFG['driver_seat_x'], 0, 0]
            assert np.abs(new[b][3, :3] - want).max() < 1e-3, b
        else:
            assert np.abs(new[partner(b)][3, :3] - old[b][3, :3] * S).max() < 2e-3, b


def test_base_pose(bases):
    check_pose(pose(bases[0]), pose(bases[1]))


def test_steer_every_frame(bases):
    a, b = anim(SRC, 'steer'), anim(DST, 'steer')
    assert a.version == b.version == 1      # matrices per frame, unlike the Megane's quaternion frames
    n = len(a.tracks[0][1])
    for f in range(n):  # played backwards
        check_pose(pose(bases[0], a, f), pose(bases[1], b, n - 1 - f))


def test_paddle_hands_change_over(bases):
    """Paddles keep their sides, so the upshift is still pulled by the right hand: each file holds the mirror
    image of the other one's motion, and the game's flag for which hand shifts is left alone."""
    moving = {}
    for d in (SRC, DST):
        for name in ('shift_up', 'shift_dw'):
            moving[d, name] = {n for n, m in mats(anim(d, name)).items() if np.abs(m - m[:1]).max() > 1e-4}
    assert moving[SRC, 'shift_up'] and moving[SRC, 'shift_up'].isdisjoint(moving[SRC, 'shift_dw'])
    for name, other in (('shift_up', 'shift_dw'), ('shift_dw', 'shift_up')):
        assert moving[DST, name] == moving[SRC, name] == {partner(n) for n in moving[SRC, other]}
        a, b = anim(SRC, other), anim(DST, name)
        for f in range(0, len(a.tracks[0][1]), 7):
            check_pose(pose(bases[0], a, f), pose(bases[1], b, f), legs=False)
    assert (DST / 'data/driver3d.ini').read_bytes() == acd.load_data(SRC)['driver3d.ini']


def test_hands_on_wheel_and_same_turn_direction(models, bases):
    turns, radii = [], []
    for k, base, d in zip(models['main'], bases, (SRC, DST)):
        w, steer = node(k, 'STEER_HR')[1], anim(d, 'steer')
        # wheel space: Z is the column axis, so (x, y) is the position around the rim
        q = np.array([[(pose(base, steer, f)[f'DRIVER:RIG_HAND_{s}'][3] @ np.linalg.inv(w))[:2] for s in 'LR']
                      for f in range(len(steer.tracks[0][1]))])
        radii.append(np.linalg.norm(q, axis=2))
        turns.append(np.sign(np.diff(np.unwrap(np.arctan2(q[:, 0, 1], q[:, 0, 0])))[:10].sum()))
    assert np.abs(radii[1] - radii[0][::-1, ::-1]).max() < 3e-3
    mid = len(radii[1]) // 2
    assert 0.12 < radii[1][mid].min() and radii[1][mid].max() < 0.25  # straight ahead: both on the rim
    assert turns[0] == turns[1]


def test_everything_outside_the_cabin_is_untouched(models):
    for key, (a, b) in models.items():
        assert a.head == b.head
        extra = CFG['lod_interior'].get(key, [])
        parts = CFG.get('lod_parts', {}).get(key, {})
        cabin = 0
        for (n, w, p), (m, mw, _) in paired(a, b):
            if n.cls == 1:
                assert np.isclose(np.linalg.det(mw[:3, :3]), np.linalg.det(w[:3, :3]))
                continue
            roots = {q.name for q in p} | {n.name}
            if n.name in parts:     # a mesh that spans the car: only the cabin pieces baked into it may move
                cabin += 1
                pos, comp = world_pos(n, w), components(n)
                held = np.isin(comp, [c for c in range(comp.max() + 1) if any(in_box(pos[comp == c], bx) for bx in parts[n.name])])
                assert held.any() and not held.all()
                assert n.verts[~held].tobytes() == m.verts[~held].tobytes()
                assert same_shape(world_pos(m, mw)[held], pos[held] * S)
            elif roots & {*CFG['interior_roots'], *CFG['wiper_nodes'], *CFG['wiper_meshes'], *extra}:
                cabin += 1
                lo, hi = m.verts['pos'].min(0) - m.center, m.verts['pos'].max(0) - m.center
                assert max(np.abs(lo).max(), np.abs(hi).max()) <= m.radius + 1e-4
            else:
                assert n.verts.tobytes() == m.verts.tobytes() and n.idx.tobytes() == m.idx.tobytes() and np.array_equal(w, mw)
        assert cabin > 1 or key == '_LOD_3', key          # the last one is a bare shell
    assert (DST / 'bmw_m3_e92_LOD_3.kn5').read_bytes() == (SRC / 'bmw_m3_e92_LOD_3.kn5').read_bytes()
    assert (DST / 'collider.kn5').read_bytes() == (SRC / 'collider.kn5').read_bytes()


def test_wheel_cluster_and_pedals_cross_as_units(models):
    a, b = models['main']
    hub = [node(k, 'STEER_HR')[1][3, :3] for k in (a, b)]
    assert np.abs(hub[1] - hub[0] * S).max() < 1e-3
    eye = next(l for l in (DST / 'data/car.ini').read_text('latin-1').splitlines() if l.startswith('DRIVEREYES'))
    assert abs(float(eye.split('=')[1].split(',')[0]) - hub[1][0]) < 0.005
    for k, h in zip((a, b), hub):       # +X is the car's left
        x = {n: node(k, n)[1][3, 0] for n in ('ARROW_SPEED', 'ARROW_RPM', 'SHIFT_SX', 'SHIFT_DX')}
        assert x['ARROW_SPEED'] > x['ARROW_RPM'], 'speedometer stays on the left of the rev counter'
        assert abs((x['ARROW_SPEED'] + x['ARROW_RPM']) / 2 - h[0]) < 0.005, 'dials centred on the column'
        assert x['SHIFT_SX'] > h[0] > x['SHIFT_DX'], 'paddles keep their sides'
    # a pedal is an upright piece the pedals box holds (it also holds the mat lying under them): the long
    # throttle stays right of the two square pads, and the set lands on the mirror image of where it stood
    box = np.array(next(g for g in CFG['groups'] if g['name'] == 'pedals')['boxes'][0])
    shift = 2 * next(g for g in CFG['groups'] if g['name'] == 'pedals')['center']
    spans = []
    for k, off in ((a, 0), (b, shift)):
        n, w = node(k, 'COCKPIT_HR_mesh_SUB9')
        p, comp = world_pos(n, w) + [off, 0, 0], components(n)
        pedals = [p[comp == c] for c in range(comp.max() + 1) if in_box(p[comp == c], box) and np.ptp(p[comp == c][:, 1]) > 0.05]
        assert len(pedals) == 3
        throttle = max(pedals, key=lambda q: np.ptp(q[:, 1]))
        assert all(throttle[:, 0].mean() <= q[:, 0].mean() for q in pedals)
        x = np.concatenate(pedals)[:, 0] - off
        spans.append((x.min(), x.max()))
    assert abs(spans[1][0] + spans[0][1]) < 2e-3 and abs(spans[1][1] + spans[0][0]) < 2e-3


def test_footrest_is_gone(models):
    """It sat by the door, left of the clutch. Mirrored it would be right of the throttle, and beside the
    tunnel, where a right-hand-drive car has it, there is no room once the pedals are across."""
    box = np.array(next(g for g in CFG['groups'] if g.get('action') == 'remove')['boxes'][0])
    found = []
    for k, sx in zip(models['main'], (1, -1)):
        hits = 0
        for n, w, p in k.root.walk():
            if n.cls == 2 and len(n.idx) and any(q.name in CFG['interior_roots'] for q in p):
                pos, comp = world_pos(n, w) * [sx, 1, 1], components(n)
                hits += sum(in_box(pos[comp == c], box) for c in range(comp.max() + 1))
        found.append(hits)
    assert found == [2, 0]      # the full-detail one and the low-detail cockpit's


def test_no_text_is_mirrored(models):
    """Every triangle with a readable texture keeps its UV handedness (as seen from its front side).

    That holds for two textures the tool does not recognise as lettered too, the pedal rubbers (BMW, M) and
    the wheel's badge: they are photographs on solid parts, and those parts all cross whole."""
    a, b = models['main']
    gone = [np.array(bx) for g in CFG['groups'] if g.get('action') == 'remove' for bx in g['boxes']]
    lettered = [*CFG['text_textures'], 'INT_textured_D.dds', 'INT_logo_D.dds']
    checked = 0
    for (n, w, p), (m, _, _) in paired(a, b):
        if n.cls != 2 or not any(q.name in CFG['interior_roots'] for q in p):
            continue
        if not any(fnmatch(a.materials[n.material][2].get('txDiffuse', ''), t) for t in lettered):
            continue

        def uv_sign(x):
            t = x.idx.reshape(-1, 3).astype(int)
            u = x.verts['uv'][t].astype('f8')
            e, f = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]
            d = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
            return np.sign(np.where(np.abs(d) < 1e-7, 0, d))  # winding already follows the front side
        s, r = uv_sign(n), uv_sign(m)
        if len(s) != len(r):        # a piece was taken out: the rest keeps its order
            pos, comp = world_pos(n, w), components(n)
            out = np.isin(comp, [c for c in range(comp.max() + 1) if any(in_box(pos[comp == c], bx) for bx in gone)])
            s = s[~out[n.idx.reshape(-1, 3)[:, 0]]]
        assert len(s) == len(r) and np.all((s == r) | (s == 0) | (r == 0)), n.name
        checked += len(s)
    assert checked > 1000


def labels(k, lo, hi):
    """Lettered pieces of the cabin whose middle lies in a box: (middle, UV middle, stand-off from the face)."""
    tris, out = surfaces(k, CFG), []
    for n, w, p in k.root.walk():
        if n.cls != 2 or not len(n.idx) or not any(q.name in CFG['interior_roots'] for q in p):
            continue
        if not any(fnmatch(k.materials[n.material][2].get('txDiffuse', ''), t) for t in CFG['text_textures']):
            continue
        pos, comp = world_pos(n, w), components(n)
        for c in range(comp.max() + 1):
            mask = comp == c
            mid = pos[mask].mean(0)
            if np.all(mid >= lo) and np.all(mid <= hi):
                out.append((mid, n.verts['uv'][mask].mean(0), standoff(tris, pos[mask], face_normal(n, w, mask))))
    return out


def unit_holding(points):
    """The one lettering unit of the settings whose boxes hold all these points."""
    found = [g for g in CFG['groups'] if g.get('text_only')
             and all(any(np.all(pt >= bx[0]) and np.all(pt <= bx[1]) for bx in g['boxes']) for pt in points)]
    assert len(found) == 1, [g['name'] for g in found]
    return found[0]


def test_centre_stack_keeps_its_own_layout(models):
    """The dash is mirrored, but what is printed on the heater and radio still runs left to right as before,
    and no label ends up sunk into (or floating off) the mirrored face behind it."""
    a, b = models['main']
    for name, tall in (('radio_presets', (0.700, 0.720)), ('climate', (0.745, 0.810))):
        rows = []
        for k in (a, b):
            got = labels(k, [-0.12, tall[0], 0.49], [0.12, tall[1], 0.55])
            rows.append(sorted(got, key=lambda g: -g[0][0]))       # left to right as the driver sees them
        assert len(rows[0]) == len(rows[1]) >= 8, name
        if name == 'radio_presets':         # one row of buttons: 1 2 3 4 5 6 FM/AM MODE
            assert np.abs(np.array([g[1] for g in rows[0]]) - [g[1] for g in rows[1]]).max() < 1e-4
        move = group_move(unit_holding([g[0] for g in rows[0]]))     # the tool found each as one unit
        for g in rows[1]:                   # each label is the one the unit carried there, not its mirror twin
            near = min(rows[0], key=lambda h: np.linalg.norm(h[0] @ move[:3, :3] + move[3, :3] - g[0]))
            assert np.linalg.norm(near[0] @ move[:3, :3] + move[3, :3] - g[0]) < 0.003
            assert np.abs(near[1] - g[1]).max() < 1e-4
    before, after = (sorted(g[2] for g in labels(k, [-0.17, 0.55, 0.44], [0.17, 0.90, 0.62]) if g[2] is not None)
                     for k in (a, b))
    assert len(before) == len(after) > 30
    assert np.abs(np.array(before) - after).max() < 1e-4


def test_door_cards_change_doors(models):
    """Each card's geometry now hangs from the node, and so the hinge, of the door it ended up on."""
    a, b = models['main']
    for x, y in CFG['swap_nodes']:
        for name in (x, y):
            assert np.array_equal(node(a, name)[0].matrix, node(b, name)[0].matrix)
        old = {n: under(a, n) for n in (x, y)}
        new = {n: under(b, n) for n in (x, y)}
        for here, there in ((x, y), (y, x)):
            assert np.sign(new[here][:, 0].mean()) == np.sign(old[here][:, 0].mean())
            assert len(new[here]) == len(old[there])
            d = cKDTree(old[there] * S).query(new[here])[0]
            assert np.percentile(d, 99) < 1e-4 and d.max() < 0.02     # all but a few switch labels, slid in place
    for f in ('car_door_L', 'car_door_R'):
        assert (DST / f'animations/{f}.ksanim').read_bytes() == (SRC / f'animations/{f}.ksanim').read_bytes()


def wiper_tree(k):
    return {n.name for n, _, p in k.root.walk() if n.cls == 1 and ({n.name} | {q.name for q in p}) & set(CFG['wiper_nodes'])}


def test_wipers(models):
    a, b = (mats(anim(d, 'car_wiper')) for d in (SRC, DST))
    swept = wiper_tree(models['main'][0])
    assert len(swept & set(a)) >= 2
    for n in swept & set(a):
        assert np.allclose(b[n], R @ a[n] @ R, atol=1e-6)
    for key in ('main', '_LOD_1'):
        for n in CFG['wiper_nodes']:
            assert same_shape(under(models[key][1], n), under(models[key][0], n) * S)


def test_low_detail_cabins(models):
    for key, names in CFG['lod_interior'].items():
        for name in names:
            (n, w), (m, mw) = node(models[key][0], name), node(models[key][1], name)
            assert not same_shape(world_pos(n, w), world_pos(n, w) * S, 0.01), 'nothing to convert'
            assert same_shape(world_pos(m, mw), world_pos(n, w) * S)
    a, b = models['main']       # the main model's own low-detail cockpit, shown from outside
    assert abs(node(b, 'STEER_LR')[1][3, 0] + node(a, 'STEER_LR')[1][3, 0]) < 1e-3


def test_animated_parts_that_moved(models):
    """A track is a node's whole local matrix, so a node that was slid needs every animation naming it redone."""
    a, b = models['main']
    moved = {n.name: (n.matrix.astype('f8'), m.matrix.astype('f8')) for (n, _, _), (m, _, _) in paired(a, b)
             if n.cls == 1 and not np.allclose(n.matrix, m.matrix, atol=1e-7) and n.name not in wiper_tree(a)}
    assert 'STEER_HR' in moved
    seen = 0
    for f in sorted((SRC / 'animations').glob('car_*.ksanim')):
        old, new = mats(F.read_ksanim(f)), mats(F.read_ksanim(DST / 'animations' / f.name))
        for name, (was, now) in moved.items():
            if name in old:
                seen += 1
                assert np.allclose(new[name], old[name] @ np.linalg.inv(was) @ now, atol=1e-5), (f.name, name)
    assert seen


def test_folder():
    old, new = SRC.name, DST.name
    files = acd.load_data(SRC)
    assert not list(DST.glob('*.acd')) and sorted(p.name for p in (DST / 'data').iterdir()) == sorted(files)
    assert new == old + '_rhd' and sorted(p.name for p in DST.glob('*.kn5')) == sorted(p.name for p in SRC.glob('*.kn5'))
    assert [p.name for p in (DST / 'sfx').glob('*.bank')] == [f'{new}.bank']
    guids = (DST / 'sfx/GUIDs.txt').read_text('latin-1')
    assert guids.count(f'event:/cars/{new}/') >= 4 and f'bank:/{new}' in guids and f'/{old}/' not in guids
    ui = json.loads((DST / 'ui/ui_car.json').read_text('utf-8-sig'), strict=False)
    assert ui['parent'] == 'bmw_m3_e92' and ui['name'].endswith(' RHD')      # a sibling of the Step1 under the stock car
    assert (DST / 'ui/upgrade.png').read_bytes()[16:24] == (64).to_bytes(4, 'big') * 2    # PNG width, height
    changed = sorted(n for n in files if (DST / 'data' / n).read_bytes() != files[n])
    assert changed == ['cameras.ini', 'car.ini', 'dash_cam.ini']
    same = {'.kn5', '.ksanim', '.knh', '.bank'}
    other = sorted(str(p.relative_to(DST)) for p in DST.rglob('*') if p.is_file() and p.suffix not in same
                   and (SRC / p.relative_to(DST)).is_file() and p.read_bytes() != (SRC / p.relative_to(DST)).read_bytes())
    assert other == [str(Path(x)) for x in ('ui/ui_car.json', 'ui/upgrade.png')]
