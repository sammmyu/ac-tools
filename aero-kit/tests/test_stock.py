"""Taking the car's own rear wing off: on a small made-up car, where every piece is known, and on the Kunos
Cayman GT4 where the game has it."""
import json

import numpy as np
import pytest
from acrhd import formats as F
from acrhd.paths import ac_root

from acaero import acd, physics
from acaero import fit as FIT
from acaero import model as M
from acaero import stock as S
from acaero.build import NO_STOCK_WING, build
from acaero.kit import Kit

E92 = 'bmw_m3_e92_s1'
BODY = ((0, 0.5, 0), (0.9, 0.25, 2.2))                     # centre, half size: its top, the boot, is at y = 0.75
BLADE = ((0, 1.0, -1.9), (0.7, 0.02, 0.15))
UPRIGHTS = [((x, 0.86, -1.9), (0.02, 0.13, 0.08)) for x in (-0.4, 0.4)]     # from inside the boot into the blade
BADGE = ((0, 0.755, -1.9), (0.1, 0.005, 0.05))             # lies on the boot between the uprights


def mesh(name, boxes, material=0):
    """One mesh of closed boxes, each a loose piece, with a vertex set per face the way exporters split hard edges."""
    pos, nrm, idx = [], [], []
    for centre, half in boxes:
        c, h = np.array(centre, float), np.array(half, float)
        for axis in range(3):
            for sign in (1, -1):
                n = np.zeros(3)
                n[axis] = sign
                u, w = np.roll(n, 1), np.roll(n, 2)
                if np.cross(u, w) @ n < 0:
                    u, w = w, u
                k = len(pos)
                pos += [c + (n + su * u + sw * w) * h for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                nrm += [n] * 4
                idx += [k, k + 1, k + 2, k, k + 2, k + 3]
    v = np.zeros(len(pos), F.VERT)
    v['pos'], v['nrm'] = pos, nrm
    return M.mesh_node(name, v, np.array(idx).reshape(-1, 3), material)


def car(*meshes, front=1.0):
    def at(name, x, y, z, children=()):
        m = np.eye(4, dtype='f4')
        m[3, :3] = x, y, z
        return F.Node(1, name, 1, matrix=m, children=list(children))
    wheels = [at(f'WHEEL_{s}{e}', x, 0.3, z * front) for s, x in (('L', 0.8), ('R', -0.8)) for e, z in (('F', 1.3), ('R', -1.3))]
    paint = M.Material('EXT_Car_Paint', 'ksPerPixel', 0, 0, 0, [], [('txDiffuse', 0, 'paint.dds')])
    glass = M.Material('EXT_GLASS', 'ksPerPixel', 1, 0, 0, [], [('txDiffuse', 0, 'glass.dds')])
    return M.Model(6, 0, [], [paint, glass], at('car', 0, 0, 0, wheels + list(meshes)))


def triangles(m):
    return sum(len(n.idx) // 3 for n, *_ in m.root.walk() if n.cls == 2)


def top(m, x, z):
    """How high the bodywork reaches at (x, z). Works on the far models too, which have no wheels to measure from."""
    return max(float(y) for n, w, *_ in S.body_meshes(m)
               for y in S._heights((n.verts['pos'].astype('f8') @ w[:3, :3] + w[3, :3])[n.idx.reshape(-1, 3).astype(int)], x, z))


def moved(box, dy=0.0, dz=0.0, wide=None):
    (x, y, z), (hx, hy, hz) = box
    return (x, y + dy, z + dz), (wide or hx, hy, hz)


def test_finds_the_blade_and_what_holds_it_up():
    m = car(mesh('GEO_Chassis', [BODY, BLADE, *UPRIGHTS, BADGE]))
    w = S.find_wing(m)
    assert (w.blades, w.pieces, w.kept) == (1, 3, []) and w.span == pytest.approx(1.4)
    before = triangles(m)
    assert S.remove(m, w.boxes) == 3 * 12 and triangles(m) == before - 36
    left = m.root.find('GEO_Chassis')
    assert len(left.verts) == 2 * 24, 'the vertices of the pieces that went are still in the mesh'
    assert left.verts['pos'][:, 1].max() == pytest.approx(0.76), 'the badge on the boot went with the wing'
    assert left.radius == pytest.approx(np.linalg.norm(left.verts['pos'] - left.center, axis=1).max())
    assert S.find_wing(m) is None and S.remove(m, w.boxes) == 0


def test_a_car_facing_the_other_way():
    flip = lambda b: ((b[0][0], b[0][1], -b[0][2]), b[1])
    m = car(mesh('GEO_Chassis', [BODY, flip(BLADE), *map(flip, UPRIGHTS)]), front=-1.0)
    assert S.find_wing(m).pieces == 3
    assert S.find_wing(car(mesh('GEO_Chassis', [BODY, flip(BLADE)]))) is None, 'a wing over the bonnet is not a rear wing'


@pytest.mark.parametrize('what, meshes', [
    ('a strip lying on the boot', [mesh('GEO_Chassis', [BODY, moved(BLADE, dy=-0.23)])]),
    ('too narrow to be a wing', [mesh('GEO_Chassis', [BODY, moved(BLADE, wide=0.3)])]),
    ('under a roof', [mesh('GEO_Chassis', [BODY, BLADE, moved(BODY, dy=0.9)])]),
    ('a lamp', [mesh('GEO_Chassis', [BODY]), mesh('LIGHT_BRAKE_BAR', [BLADE])]),
    ('over the cabin', [mesh('GEO_Chassis', [BODY, moved(BLADE, dz=0.8)])]),
    ('glass', [mesh('GEO_Chassis', [BODY]), mesh('GEO_Lens', [BLADE], material=1)]),
    ('part of the body', [mesh('GEO_Chassis', [BODY, moved(BLADE, dy=-0.2), moved(BLADE, dy=-0.24)])]),
])
def test_what_is_not_a_wing(what, meshes):
    assert S.find_wing(car(*meshes)) is None, what


def test_heater_lines_are_no_wing_but_a_sticker_goes_with_one():
    def sheer(name, boxes):
        n = mesh(name, boxes)
        n.flags = b'\x01\x01\x01'                              # castShadows, visible, transparent
        return n
    assert S.find_wing(car(mesh('GEO_Chassis', [BODY]), sheer('GEO_Rear_Lines', [BLADE]))) is None
    sticker = ((0.703, 1.0, -1.9), (0.001, 0.015, 0.1))         # on the end of the blade
    m = car(mesh('GEO_Chassis', [BODY, BLADE, *UPRIGHTS]), sheer('GEO_Decals', [sticker]))
    w = S.find_wing(m)
    assert w.pieces == 4 and not w.kept
    S.remove(m, w.boxes)
    assert [n.name for n in m.root.children if n.cls == 2] == ['GEO_Chassis']


def test_a_deck_panel_under_the_uprights_stays_but_a_bar_between_them_goes():
    panel = ((0, 0.76, -1.9), (0.55, 0.02, 0.12))               # a pop-up spoiler lying in the boot
    bar = ((0, 0.88, -1.9), (0.42, 0.01, 0.03))                 # ties the uprights together, clear of the boot
    m = car(mesh('GEO_Chassis', [BODY, BLADE, *UPRIGHTS, bar]), mesh('GEO_Spoiler', [panel]))
    w = S.find_wing(m)
    assert (w.blades, w.pieces, w.kept) == (1, 4, [])
    assert S.remove(m, w.boxes) == 4 * 12
    assert len(m.root.find('GEO_Spoiler').idx) == 36, 'the boot has a hole where the wing stood'
    assert top(m, 0, -1.9) == pytest.approx(0.78)


def test_a_lamp_on_the_wing_stays():
    lamp = ((0, 1.0, -2.06), (0.2, 0.01, 0.01))                 # on the blade's trailing edge
    m = car(mesh('GEO_Chassis', [BODY, BLADE, *UPRIGHTS]), mesh('LIGHT_BRAKE_3', [lamp]))
    w = S.find_wing(m)
    assert w.pieces == 3 and w.kept == ['LIGHT_BRAKE_3']
    S.remove(m, w.boxes)
    assert len(m.root.find('LIGHT_BRAKE_3').idx) == 36


def test_nothing_is_taken_from_a_mesh_of_unjoined_triangles():
    """Some mods export a mesh with no shared vertices. Its triangles under the wing are boot lid, not brackets."""
    lid = mesh('GEO_Lid', [((0, 0.76, -1.9), (0.6, 0.004, 0.14))])
    lid.verts = lid.verts[lid.idx.astype(int)]                  # every triangle gets three vertices of its own...
    lid.verts['pos'] += (np.arange(len(lid.verts)) // 3 * 2e-4)[:, None]    # ...that meet no other triangle's
    lid.idx = np.arange(len(lid.verts), dtype='<u2')
    m = car(mesh('GEO_Chassis', [BODY, BLADE, *UPRIGHTS]), lid)
    w = S.find_wing(m)
    assert w.pieces == 3 and w.kept == ['GEO_Lid']
    S.remove(m, w.boxes)
    assert len(m.root.find('GEO_Lid').idx) == 36


def test_other_levels_of_detail_lose_the_same_wing(tmp_path):
    """They cut it up differently: here its blade is a mesh of its own, and slimmer, and so are its uprights."""
    main = car(mesh('GEO_Chassis', [BODY, BLADE, *UPRIGHTS, BADGE]))
    slim = (BLADE[0], (0.69, 0.015, 0.14))
    thin = [(c, (0.01, 0.12, 0.07)) for c, _ in UPRIGHTS]
    bar = ((0, 0.90, -1.9), (0.41, 0.01, 0.07))                 # a strip whose two ends are where the uprights were
    lod = car(mesh('GEO_Chassis', [BODY, BADGE]), mesh('GEO_Wing', [slim]), mesh('GEO_Trim', [BODY]),
              mesh('GEO_Mounts', [*thin, bar]))
    boxes = S.find_wing(main).boxes
    assert S.remove(lod, boxes) == 36, 'the blade and both uprights go; the bar is no piece of the wing and stays'
    assert [n.name for n in lod.root.children if n.cls == 2] == ['GEO_Chassis', 'GEO_Trim', 'GEO_Mounts'], 'an emptied mesh must go'
    assert len(lod.root.find('GEO_Mounts').idx) == 36
    p = tmp_path / 'lod.kn5'
    p.write_bytes(M.model_bytes(lod))
    assert triangles(M.read_model(p)) == triangles(lod)


def test_blade_alone_when_its_uprights_are_part_of_the_body():
    welded = [((x, 0.86, -1.9), (0.02, 0.11, 0.08)) for x in (-0.4, 0.4)]      # stop just short of the blade
    m = car(mesh('GEO_Chassis', [BODY, BLADE]), mesh('GEO_Mounts', welded))
    w = S.find_wing(m)
    assert (w.blades, w.pieces) == (1, 3), 'uprights within a centimetre of the blade belong to it'
    far = car(mesh('GEO_Chassis', [BODY, BLADE]))
    assert (S.find_wing(far).blades, S.find_wing(far).pieces) == (1, 1)


# ---------------------------------------------------------------- physics

def made_up_aero():
    flat = lambda v: np.array([(0.0, v), (10.0, v)])
    W = physics.WingDef
    wings = [W('BODY', 1, 2, (0, 0.1, -0.1), 0, flat(0.0), flat(0.3), index=0),
             W('FRONT', 1, 2, (0, -0.3, 2.0), 0, flat(0.1), flat(0.0), index=1),
             W('DIFFUSER', 1, 2, (0, -0.3, -1.5), 0, flat(0.2), flat(0.0), index=2),
             W('REAR', 1, 2, (0, 0.45, -1.7), 7, np.array([(0, 0.06), (7, 0.10)]), np.array([(0, 0.005), (7, 0.08)]), index=3)]
    return physics.CarAero(wings, [], (0, 0, 0), 2.5, 0.46, 0.45)


def each(car_aero, wings=()):
    return {name: (down, drag) for name, down, drag in physics.balance(car_aero, wings, speeds=(200,))[0]['wings']}


def test_the_share_comes_off_the_highest_rear_section():
    a = made_up_aero()
    assert physics.stock_rear(a).name == 'REAR'
    less, cut = physics.less_stock_wing(a, 0.7)
    assert cut == dict(index=3, name='REAR', keep=pytest.approx(0.3))
    was, now = each(a), each(less)
    assert now['REAR'] == pytest.approx((was['REAR'][0] * 0.3, was['REAR'][1] * 0.3))
    assert {k: v for k, v in now.items() if k != 'REAR'} == {k: v for k, v in was.items() if k != 'REAR'}
    assert each(a) == was, 'the car as read was changed'
    assert each(physics.less_stock_wing(a, 0)[0]) == was
    assert each(physics.less_stock_wing(a, 5)[0])['REAR'] == (0, 0), 'a share above 100% is 100%'


def test_a_rear_that_lifts_is_left_alone():
    a = made_up_aero()
    a.wings[3].cl[:, 1] *= -1
    a.wings[2].cl[:, 1] *= -1
    assert physics.less_stock_wing(a, 0.7) == (a, None)


FILES = {
    'aero.ini': b'[HEADER]\r\nVERSION=2\r\n\r\n[WING_0]\r\nNAME=BODY\r\nCHORD=1\r\nSPAN=2\r\nPOSITION=0,0.1,-0.1\r\n'
                b'LUT_AOA_CL=(|0=0|10=0|)\r\nLUT_AOA_CD=(|0=0.3|10=0.3|)\r\nCL_GAIN=1\r\nCD_GAIN=1\r\nANGLE=0\r\n\r\n'
                b'[WING_1]\r\nNAME=REAR\t\t; name of the wing\r\nCHORD=1\r\nSPAN=2\r\nPOSITION=0,0.45,-1.7\r\n'
                b'LUT_AOA_CL=(|0=0.06|7=0.10|)\r\nCL_GAIN=0.9\t\t\t; Coefficient of Lift multiplier\r\n'
                b'LUT_AOA_CD=(|0=0.005|7=0.08|)\r\nANGLE=7\r\n',
    'setup.ini': b'[WING_1]\r\nSHOW_CLICKS=2\r\nTAB=AERO\r\nNAME=Rear wing\r\nMIN=4\r\nMAX=7\r\nSTEP=1\r\nPOS_X=0.5\r\nPOS_Y=6\r\n'
                 b'HELP=HELP_REAR_WING\r\n\r\n//////////////\r\n;TYRES\r\n//////////////\r\n\r\n'
                 b'[PRESSURE_LF]\r\nTAB=TYRES\r\nNAME=Left front\r\nPOS_X=0\r\nPOS_Y=0\r\n',
    'suspensions.ini': b'[BASIC]\r\nWHEELBASE=2.5\r\nCG_LOCATION=0.46\r\n[FRONT]\r\nBASEY=-0.15\r\n[REAR]\r\nBASEY=-0.15\r\n',
    'tyres.ini': b'[FRONT]\r\nRADIUS=0.33\r\n[REAR]\r\nRADIUS=0.33\r\n',
    'car.ini': b'[BASIC]\r\nGRAPHICS_OFFSET=0,-0.3,0.1\r\n',
}


def test_the_cut_is_written_to_the_car_data():
    files = acd.Data(FILES)
    a = physics.CarAero.from_data(files)
    less, cut = physics.less_stock_wing(a, 0.7)
    kit = Kit()
    wings = physics.kit_wings(a, kit, {'wing': physics_anchor()})
    out = physics.apply(files, wings, cut)
    aero, setup = out['aero.ini'].decode(), out['setup.ini'].decode()
    assert 'CL_GAIN=0.27\t\t\t; Coefficient of Lift multiplier\r\n' in aero, 'the gain it had is scaled and its comment kept'
    assert '[WING_1]\r\nCD_GAIN=0.3\r\nNAME=REAR' in aero, 'a gain the section left out counts as 1'
    again = physics.CarAero.from_data(out)
    got, want = physics.balance(again)[2], physics.balance(less, wings)[2]
    assert got['down_kg'] == pytest.approx(want['down_kg']) and got['drag_n'] == pytest.approx(want['drag_n'])
    # the car's own wing is no longer adjustable in the pits; the kit's wing is, where the old one was
    assert setup.count('[WING_') == 1 and '[WING_2]' in setup and 'MIN=4' not in setup
    assert 'POS_Y=6' in setup.split('[WING_2]')[1]
    assert ';TYRES' in setup and '[PRESSURE_LF]' in setup, 'the banner below the old entry went with it'
    assert files['aero.ini'] == FILES['aero.ini'], 'the data as read was changed'


def test_without_a_cut_the_car_data_is_as_before():
    files = acd.Data(FILES)
    a = physics.CarAero.from_data(files)
    out = physics.apply(files, physics.kit_wings(a, Kit(), {'wing': physics_anchor()}))
    assert out['aero.ini'].startswith(FILES['aero.ini']) and out['setup.ini'].startswith(FILES['setup.ini'])
    assert 'POS_Y=7' in out['setup.ini'].decode().split('[WING_2]')[1], 'below the car\'s own entry, which stays'


def physics_anchor():
    from acaero.kit import Anchor
    return Anchor((0, 0.9, -1.85), span=1.5, chord=0.28, angle=5)


def test_old_kit_files_keep_the_cars_own_wing():
    old = Kit().to_dict()
    del old['wing']['replace_stock'], old['wing']['stock_share']
    k = Kit.from_dict(json.loads(json.dumps(old)))
    assert k.wing.replace_stock is False and k.wing.stock_share == 0.7


# ---------------------------------------------------------------- real cars

@pytest.fixture(scope='module')
def gt4():
    p = ac_root() / 'content' / 'cars' / 'ks_porsche_cayman_gt4_std'
    if not p.is_dir():
        pytest.skip(f'the Kunos Cayman GT4 is not installed: {p}')
    return p


def test_a_car_without_a_wing(car_dir, tmp_path):
    m = M.read_model(M.car_models(car_dir)[0])
    if car_dir.name != E92:
        pytest.skip('only known for the BMW')
    assert S.find_wing(m) is None
    kit = Kit()
    kit.wing.replace_stock = True
    said = []
    dst, report = build(car_dir, kit, tmp_path, say=said.append)
    assert report['stock_wing'] == dict(notes=[NO_STOCK_WING], removed=False, cut=None)
    assert any(NO_STOCK_WING in s for s in said)
    plain = physics.balance(physics.CarAero.from_data(acd.load_data(car_dir)))
    assert report['balance']['stock'] == plain, 'a car that keeps its bodywork keeps its physics'
    assert b'[WING_3]' in (dst / 'data/aero.ini').read_bytes()


def test_gt4_wing_is_found_and_comes_off_cleanly(gt4):
    paths = M.car_models(gt4, acd.load_data(gt4))
    main = M.read_model(paths[0])
    w = S.find_wing(main)
    assert w.blades == 1 and w.pieces == 13 and w.span == pytest.approx(1.42, abs=0.01) and not w.kept
    feet = [(x, z) for x in (-0.42, 0.42) for z in (-1.72, -1.80, -1.90)]       # where its uprights stand on the boot
    for p in paths:
        m = main if p == paths[0] else M.read_model(p)
        assert top(m, 0, -2.0) > 0.78 and max(top(m, *f) for f in feet) > 0.78, f'{p.name}: no wing to begin with'
        assert S.remove(m, w.boxes) > 0, p.name
        assert top(m, 0, -2.0) < 0.70 and top(m, 0.65, -1.9) < 0.75, f'{p.name}: the blade is still over the tail'
        for f in feet:
            assert 0.60 < top(m, *f) < 0.76, f'{p.name}: the boot is not closed where an upright stood, at {f}'
    assert S.find_wing(main) is None
    soup = FIT.analyse(main).soup                               # and as the part generators will see it
    assert all(0.60 < soup.cast((x, 2.0, z), (0, -1, 0))[0][1] < 0.76 for x, z in feet)


def test_gt4_built_with_its_wing_replaced(gt4, tmp_path):
    kit = Kit()
    kit.wing.replace_stock, kit.splitter.enabled, kit.canards.enabled = True, False, False
    dst, report = build(gt4, kit, tmp_path, say=lambda *a: None)
    assert report['parts'] == ['wing'] and not report['problems']
    assert report['stock_wing']['removed'] and report['stock_wing']['cut']['name'] == 'REAR'
    assert len(report['models']) == 4, 'the far models carry no kit, but must lose the old wing too'
    for name in report['models']:
        assert top(M.read_model(dst / name), 0.65, -1.95) < 0.75, f'{name}: the old blade is still there'
    stock, kitted = (next(r for r in report['balance'][t] if r['kmh'] == 200) for t in ('stock', 'kit'))
    own = dict((n, d) for n, d, _ in stock['wings'])['REAR']
    now = dict((n, d) for n, d, _ in kitted['wings'])
    assert now['REAR'] == pytest.approx(own * 0.3) and now['REAR_WING'] > own
    again = physics.CarAero.from_data(acd.load_data(dst))
    assert physics.balance(again, speeds=(200,))[0]['down_kg'] == pytest.approx(kitted['down_kg'], abs=0.2)
    setup = (dst / 'data/setup.ini').read_text('latin-1')
    assert '[WING_2]' not in setup and 'POS_Y=6' in setup.split('[WING_3]')[1]


def test_gt4_far_model_loses_the_wing_though_it_carries_no_kit(gt4, tmp_path):
    kit = Kit()
    kit.wing.replace_stock = True
    dst, report = build(gt4, kit, tmp_path, say=lambda *a: None)
    far = M.read_model(dst / report['models'][-1])
    assert len(report['models']) == 4 and not any(c.name == M.GROUP for c in far.root.children)
    assert top(far, 0.65, -1.95) < 0.75
