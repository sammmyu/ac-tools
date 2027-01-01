"""The rules that work a car's settings out. No settings are kept in the repo: the tool writes a car's file
when it converts the car, and the tests work the settings out again each run.

Most tests run anywhere, on made-up pieces. The last needs the game's cars and is skipped without them."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from acrhd import formats as F
from acrhd.build import model_key
from acrhd.cockpit import components, convert, islands, lettered
from acrhd.derive import (BAKED, CLEAR, EVEN, Box, Piece, Station, _balanced, _screens, cabin_extra, column_unit, cover, cowl_line, dumps, footwell,
                          glyph_mask, in_front, instrument_names, keep_footrest, label_units, outside_instruments, settings, word_units)
from acrhd.driver import retarget_anim
from acrhd.paths import ac_root


def axis(yaw):
    return np.array([np.cos(np.radians(yaw)), 0, np.sin(np.radians(yaw))])


def label(at, yaw=0.0, size=0.006):
    """A square label at a point of a panel that is turned `yaw` degrees at the driver."""
    a, up = axis(yaw) * size / 2, np.array([0, size / 2, 0])
    at = np.asarray(at, float)
    normal = np.array([np.sin(np.radians(yaw)), 0, -np.cos(np.radians(yaw))])
    return Piece(node=None, path=(), tex='letters.dds', p=np.array([at - a - up, at + a - up, at + a + up, at - a + up]),
                 normal=normal, area=size * size, flatness=1.0, upos=1.0, uneg=0.0, cutout=False, text=True)


def row(centre, yaw, offsets):
    return [label(np.asarray(centre) + s * axis(yaw), yaw) for s in offsets]


def test_evenly_spaced_buttons_cross_about_their_own_middle():
    """Eight radio buttons mirror onto each other about several lines; only the row's own middle keeps all
    eight on the panel. The panel is off the car's centre and angled, and both are measured."""
    centre, yaw = np.array([-0.011, 0.71, 0.52]), 4.0
    units = label_units(row(centre, yaw, (np.arange(8) - 3.5) * 0.024))
    assert len(units) == 1 and len(units[0]['pieces']) == 8
    assert abs(units[0]['mid'][0] - centre[0]) < 1e-4 and abs(units[0]['yaw'] - yaw) < 0.05


def test_rows_on_one_line_are_one_panel_and_others_are_not():
    centre, yaw = np.array([-0.011, 0.71, 0.52]), 4.0
    buttons = row(centre, yaw, (np.arange(8) - 3.5) * 0.024)
    below = row(centre - [0, 0.02, 0], yaw, (-0.05, -0.03, 0.03, 0.05))            # same line: same panel
    arrows = row(centre - [0, 0.04, 0] - 0.05 * axis(yaw), yaw, (-0.011, 0.011))    # a line of their own
    units = sorted(label_units(buttons + below + arrows), key=lambda u: len(u['pieces']))
    assert [len(u['pieces']) for u in units] == [2, 12]
    assert abs(units[0]['mid'][0] - (centre - 0.05 * axis(yaw))[0]) < 1e-4
    assert abs(units[1]['mid'][0] - centre[0]) < 1e-4


def test_marks_at_the_two_ends_of_a_dash_are_no_unit():
    """Two labels alone in their row belong together when they sit together, not 29 cm apart."""
    assert label_units(row([0, 0.83, 0.54], 4.0, (-0.145, 0.145))) == []
    assert len(label_units(row([0, 0.83, 0.54], 4.0, (-0.011, 0.011)))) == 1


def test_lopsided_rows_need_two_pairs_to_agree():
    """Labels that do not mirror onto each other as a row: any two could pass for a pair, so one pair is
    not believed and two that share a line are."""
    assert label_units(row([0, 0.6, 0.5], 0.0, (-0.06, -0.01, 0.03))) == []
    units = label_units(row([0.02, 0.6, 0.5], 0.0, (-0.06, -0.02, 0.02, 0.06, 0.075)))
    assert len(units) == 1 and abs(units[0]['mid'][0] - 0.02) < 1e-4


def test_part_of_a_longer_row_is_no_unit():
    """Four of a row's six labels agree on a line, but the two beyond them on the same buttons do not: carried
    about that line, each would land on a neighbour's button."""
    assert label_units(row([0, 0.6, 0.5], 0.0, (-0.07, -0.045, 0.005, 0.03))) != []
    assert label_units(row([0, 0.6, 0.5], 0.0, (-0.07, -0.045, 0.005, 0.03, 0.052, 0.063))) == []


def test_a_word_in_several_pieces_crosses_as_one():
    """Letters that touch, and run along a sill as well as across a badge. A word that is one of a panel's
    labels is left to the panel, and buttons, with gaps between them, are no word."""
    badge = row([0.36, 0.92, -0.38], 0.0, (np.arange(5) - 2) * 0.006)
    sill = row([0.75, 0.33, 0.06], 88.0, (np.arange(5) - 2) * 0.006)
    buttons = row([0.0, 0.70, 0.50], 0.0, (np.arange(4) - 1.5) * 0.012)
    panel = row([0.0, 0.60, 0.50], 0.0, (-0.03, 0.0, 0.006, 0.012, 0.018))
    units = sorted(word_units(badge + sill + buttons + panel), key=lambda u: u['mid'][0])
    assert [len(u['pieces']) for u in units] == [5, 5]
    assert abs(units[0]['mid'][0] - 0.36) < 1e-4 and units[0]['yaw'] == 0
    assert abs(units[1]['mid'][0] - 0.75) < 1e-4 and abs(units[1]['yaw'] - 88) < 0.5


def test_boxes_hold_their_pieces_and_nothing_else():
    def box(lo, hi):
        return Box(np.array([lo, hi], float))
    mine = [box([0, 0, 0], [0.01, 0.01, 0.01]), box([0.03, 0, 0], [0.04, 0.01, 0.01]), box([0.2, 0, 0], [0.21, 0.01, 0.01])]
    others = [box([0.1, 0, 0], [0.11, 0.01, 0.01])]
    boxes = [np.array(b) for b in cover(mine, others)]
    assert len(boxes) == 2                  # the first two merge; the third would swallow the stranger
    for q in mine:
        assert any(np.all(q.lo >= b[0]) and np.all(q.hi <= b[1]) for b in boxes)
    assert not any(np.all(others[0].lo >= b[0]) and np.all(others[0].hi <= b[1]) for b in boxes)


def test_models_not_named_after_the_main_one_keep_their_own_names():
    """Each lower-detail model needs a name of its own in the settings, whatever its file is called."""
    main = Path('bmw_m3_e92.kn5')
    assert model_key(main, main) == 'main' and model_key(main, Path('bmw_m3_e92_LOD_1.kn5')) == '_LOD_1'
    assert [model_key(Path('car_lod_a.kn5'), Path(f'car_lod_{x}.kn5')) for x in 'abc'] == ['main', 'car_lod_b', 'car_lod_c']
    assert model_key(Path('lotus_elise_sc.kn5'), Path('LOD_001.kn5')) == 'LOD_001'


def test_letters_in_a_row_are_shapes_of_their_own():
    """A line of print is many small shapes. The gaps between the letters are small shapes too, of the
    other shade; taken together with the letters they would make one big blob, and blobs are not print."""
    from PIL import Image
    a = np.zeros((1024, 1024, 4), 'u1')
    a[..., :3], a[..., 3] = 150, 0                      # the print is cut out of the alpha, as on a decal sheet
    for i in range(60):
        a[500:540, 100 + 12 * i:106 + 12 * i, 3] = 255
    data = io.BytesIO()
    Image.fromarray(a, 'RGBA').save(data, 'PNG')
    count, mask = glyph_mask(data.getvalue(), True)
    assert count >= 60 and mask[520, 103] and mask[520, 463] and not mask[200, 200]
    assert glyph_mask(data.getvalue(), False)[1] is None    # unseen, the alpha is not looked at


def test_a_steering_wheel_beside_the_cabin_node_is_moved_too():
    """Some cars hang the wheel next to COCKPIT_HR, not under it: it is then a cabin node of its own, and slides."""
    v = np.zeros(3, F.VERT)
    v['pos'], v['nrm'], v['tan'] = [[-0.1, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], [0, 0, 1], [1, 0, 0]
    at = np.eye(4, dtype='f4')
    at[3, 0] = 0.36
    mesh = F.Node(2, 'RIM', 1, flags=bytes(3), verts=v, idx=np.array([0, 1, 2], 'u2'), material=0)
    wheel, cockpit = F.Node(1, 'STEER_HR', 1, children=[mesh], matrix=at), F.Node(1, 'COCKPIT_HR', 1, children=[], matrix=np.eye(4, dtype='f4'))
    kn5 = SimpleNamespace(root=F.Node(1, 'CAR', 1, children=[cockpit, wheel], matrix=np.eye(4, dtype='f4')),
                          materials=[('RIM', 'ksPerPixel', {'txDiffuse': 'rim.dds'}, 0)], textures={})
    convert(kn5, dict(interior_roots=['COCKPIT_HR', 'STEER_HR'], interior_extra=[], text_textures=[],
                      groups=[dict(name='wheel_column', center=0.36, nodes=['STEER_HR'])]), [])
    assert abs(wheel.matrix[3, 0] + 0.36) < 1e-5 and np.allclose(mesh.verts['pos'][:, 0], [-0.1, 0.1, 0], atol=1e-6)


def test_a_distant_body_with_the_cabin_in_it_gives_up_the_whole_cabin():
    """A few lopsided pieces are a driver and a wheel, and go alone. Many are a whole cabin: the seats, the same
    on both sides, go with it. The outside of the car never does, be it in front or beside the seats."""
    def body(count):
        at = [(0.10 + 0.03 * i, 0.7, 0.30) for i in range(count)] + [(0.35, 0.5, 0.0), (-0.35, 0.5, 0.0), (0.0, 0.6, 2.0), (0.66, 0.9, -0.5)]
        v = np.zeros(3 * len(at), F.VERT)
        v['pos'] = np.concatenate([np.add([[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0]], a) for a in at])
        mesh = F.Node(2, 'BODY', 1, flags=bytes(3), verts=v, idx=np.arange(len(v), dtype='u2'), material=0)
        kn5 = SimpleNamespace(root=F.Node(1, 'CAR', 1, children=[mesh], matrix=np.eye(4, dtype='f4')))
        detailed = np.concatenate([np.add(a, [0.01, 0.01, 0]) for a in at[:-2]] + [[-0.7, 0.2, -1], [0.7, 1.2, 1]]).reshape(-1, 3)
        whole, parts = cabin_extra(kn5, ['COCKPIT_HR'], set(), station(), 1, (), detailed)
        assert whole == []
        inside = [all(any(np.all(p >= b[0]) and np.all(p <= b[1]) for b in parts['BODY']) for p in np.add(a, [[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0]]))
                  for a in at]
        return inside[:count], inside[count:]
    few, many = body(3), body(BAKED + 2)
    assert all(few[0]) and few[1] == [False] * 4
    assert all(many[0]) and many[1] == [True, True, False, False]


def test_an_outside_meshs_cabin_part_is_in_front_and_not_a_door_window():
    screen, window = [[-0.12, 0.93, 0.56], [0.10, 1.01, 0.62]], [[0.55, 0.98, -0.70], [0.70, 1.37, 0.25]]
    assert in_front([screen], station()) and not in_front([window], station())


def plate(x0, x1, y0=0.80, y1=0.90):
    p = np.array([[x0, y0, 0.5], [x1, y0, 0.5], [x1, y1, 0.5], [x0, y1, 0.5]], float)
    return Piece(node=None, path=(), tex='dials.dds', p=p, normal=np.array([0, 0, -1.0]), area=(x1 - x0) * (y1 - y0),
                 flatness=1.0, upos=1.0, uneg=0.0, cutout=False)


def test_dials_keep_their_order_only_where_they_would_fit():
    """Two dials of a size either side of the column can cross over as they stand. A big one on one side
    and a small one on the other cannot: the holes mirrored for them have changed sides."""
    line = 0.35
    assert _balanced([plate(0.22, 0.32), plate(0.38, 0.48)], line) >= EVEN
    assert _balanced([plate(0.20, 0.50)], line) >= EVEN                       # one plate under all the dials
    assert _balanced([plate(0.20, 0.32, 0.78, 0.90), plate(0.30, 0.40), plate(0.42, 0.46, 0.83, 0.87)], line) < EVEN


def button():
    """A button as one solid piece: its printed face, cut from a symbol sheet, and one of its sides."""
    v = np.zeros(8, F.VERT)
    v['pos'] = [[0.30, 0.70, 0.50], [0.32, 0.70, 0.50], [0.32, 0.71, 0.50], [0.30, 0.71, 0.50],       # the face
                [0.30, 0.71, 0.50], [0.32, 0.71, 0.50], [0.32, 0.71, 0.52], [0.30, 0.71, 0.52]]       # the top side
    v['nrm'] = [[0, 0, -1]] * 4 + [[0, 1, 0]] * 4
    v['uv'] = [[0.10, 0.20], [0.20, 0.20], [0.20, 0.15], [0.10, 0.15],
               [0.60, 0.60], [0.70, 0.60], [0.70, 0.55], [0.60, 0.55]]
    v['tan'] = [[1, 0, 0]] * 8
    mesh = F.Node(2, 'BUTTON', 1, flags=bytes(3), verts=v, idx=np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], 'u2'))
    root = F.Node(1, 'COCKPIT_HR', 1, children=[mesh], matrix=np.eye(4, dtype='f4'))
    return SimpleNamespace(root=root, materials=[(None, 'ksPerPixel', {'txDiffuse': 'symbols.dds'}, 0)], textures={}), mesh


def test_a_solid_button_is_mirrored_and_its_printed_face_turned_back():
    kn5, mesh = button()
    cfg = dict(interior_roots=['COCKPIT_HR'], interior_extra=[], text_textures=[], groups=[],
               text_regions={'symbols.dds': dict(way=-1, boxes=[[[0.09, 0.14], [0.21, 0.21]]])})
    assert components(mesh).max() == 0 and islands(mesh).max() == 1         # one piece on the car, two on the sheet
    assert not lettered(kn5, cfg, mesh, components(mesh)).any()             # the piece as a whole is no label
    face = lettered(kn5, cfg, mesh, islands(mesh), whole=False)[islands(mesh)]
    assert face[:4].all() and not face[4:].any()
    before, log = mesh.verts.copy(), []
    convert(kn5, cfg, log)
    assert np.allclose(mesh.verts['pos'], before['pos'] * [-1, 1, 1])       # all of it goes across as a mirror image
    assert np.allclose(mesh.verts['uv'][:4, 0], 0.30 - before['uv'][:4, 0]) and np.allclose(mesh.verts['uv'][4:], before['uv'][4:])
    assert log[0]['action'] == 'mirror' and log[0]['faces'] == 1
    cfg['text_regions']['symbols.dds']['way'] = 1                           # drawn the other way round: not this sheet's print
    assert not lettered(kn5, cfg, mesh, islands(mesh), whole=False).any()


def station():
    """A driver on +X with a level column: wheel hub at x 0.36, feet at z 0.6 to 0.72."""
    st = Station.__new__(Station)
    st.hub, st.axis, st.rim = np.array([0.36, 0.85, 0.30]), np.array([0, 0, 1.0]), 0.18
    st.feet = np.array([[0.28, 0.33, 0.60], [0.42, 0.40, 0.72]])
    return st


def block(lo, hi, flatness=0.0, **more):
    """A solid part, as a grid of points filling its box."""
    p = np.stack(np.meshgrid(*(np.linspace(a, b, 5) for a, b in zip(lo, hi))), -1).reshape(-1, 3)
    return Piece(node=None, path=(), tex='plastic.dds', p=p, normal=np.array([0, 0, -1.0]), area=0.01, flatness=flatness,
                 upos=1.0, uneg=0.0, cutout=False, **more)


THROTTLE, HOUSING = block([0.22, 0.25, 0.74], [0.29, 0.45, 0.80]), block([0.24, 0.24, 0.79], [0.35, 0.44, 0.97])
BRAKE, ARM = block([0.34, 0.38, 0.75], [0.41, 0.45, 0.79]), block([0.37, 0.44, 0.78], [0.41, 0.74, 0.90])
CLUTCH = block([0.46, 0.38, 0.75], [0.53, 0.45, 0.79])
FOOTREST = block([0.58, 0.26, 0.73], [0.66, 0.48, 0.88])


def feet_of(*parts):
    parts = [*parts]
    for q in parts:
        q.unit = None
    return footwell(parts, station(), np.concatenate([q.p for q in parts]))


def has(some, q):
    return any(x is q for x in some)


def test_a_pedal_is_moved_with_its_arm_and_its_housing():
    """The arm is too long for a pedal and the housing lies deeper than one; they belong to what they touch.
    A panel under the dash is wider than any part of a pedal, though the arm passes through it."""
    panel = block([0.20, 0.60, 0.70], [0.62, 0.62, 0.95])
    pedals, rest = feet_of(THROTTLE, HOUSING, BRAKE, ARM, panel)
    assert all(has(pedals, q) for q in (THROTTLE, HOUSING, BRAKE, ARM)) and not has(pedals, panel) and not rest


def test_levers_by_the_door_and_badges_on_the_mat_are_left_alone():
    lever = block([0.69, 0.38, 0.65], [0.71, 0.49, 0.70])           # the bonnet release, where a footrest might be
    switch = block([0.56, 0.58, 0.55], [0.64, 0.62, 0.62])          # wide enough, but no plate for a foot
    badge = block([0.25, 0.25, 0.58], [0.26, 0.255, 0.63])
    pedals, rest = feet_of(THROTTLE, BRAKE, FOOTREST, lever, switch, badge)
    assert len(pedals) == 2 and has(rest, FOOTREST) and len(rest) == 1


def test_the_footrest_stays_when_there_is_no_clutch():
    """Two pedals: the footrest takes the place mirrored for the throttle, and the pedals stand clear of it
    on the door's side. Three: the clutch is there already."""
    pedals, rest = feet_of(THROTTLE, BRAKE, FOOTREST)
    at, place = keep_footrest(pedals, rest)
    near, far = FOOTREST.hi[0] - 2 * place, FOOTREST.lo[0] - 2 * place
    assert abs(near + THROTTLE.lo[0]) < 1e-9                        # beside the tunnel, where the throttle was mirrored from
    assert BRAKE.hi[0] - 2 * at <= far - CLEAR + 1e-9 and THROTTLE.hi[0] - 2 * at < BRAKE.lo[0] - 2 * at   # right of it, in order
    pedals, rest = feet_of(THROTTLE, BRAKE, CLUTCH, FOOTREST)
    assert len(pedals) == 3 and len(rest) == 1 and keep_footrest(pedals, rest) is None


def test_both_stalks_follow_the_column_and_the_dash_keeps_its_switches():
    """The left stalk ends a little outside the rim; a label sits on it. The switch's ring behind it lies
    deeper, in the dash, and a ring round the column is the same left to right: both stay with the dash."""
    st = station()
    right, left = block([0.16, 0.82, 0.38], [0.29, 0.86, 0.44]), block([0.43, 0.82, 0.38], [0.57, 0.86, 0.44])
    label = block([0.52, 0.85, 0.379], [0.53, 0.86, 0.38], 1.0, text=True)
    switch, ring = block([0.48, 0.80, 0.441], [0.53, 0.84, 0.46]), block([0.30, 0.79, 0.38], [0.42, 0.91, 0.40])
    parts = [right, left, label, switch, ring]
    column = column_unit(parts, st, 0.25)
    assert all(has(column, q) for q in (right, left, label)) and len(column) == 3
    for q in column:
        q.unit = 'column'
    assert cowl_line(parts, column, st) == st.hub[0]                # the ring is centred on the wheel
    off = block([0.29, 0.79, 0.38], [0.42, 0.91, 0.44])             # a cowl centred 5 mm nearer the middle of the car
    assert abs(cowl_line([right, left, off], column, st) - 0.355) < 1e-9


def needle(name, at):
    """A needle: a node at its pivot holding a small mesh."""
    v = np.zeros(3, F.VERT)
    v['pos'], v['nrm'], v['tan'] = [[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0]], [0, 0, 1], [1, 0, 0]
    m = np.eye(4, dtype='f4')
    m[3, :3] = at
    return F.Node(1, name, 1, matrix=m, children=[F.Node(2, name + '_mesh', 1, flags=bytes(3), verts=v, idx=np.array([0, 1, 2], 'u2'), material=0)])


def test_needles_the_patch_turns_are_instruments(tmp_path):
    (tmp_path / 'extension').mkdir()
    (tmp_path / 'extension' / 'ext_config.ini').write_text('[ANALOG_INDICATOR_...]\nINPUT = ENGINE_POWER\nNAME = POWER ; the needle\n'
                                                           '[WOBBLY_BIT_0]\nNAME = PIPE\n[ANALOG_INDICATOR_1]\nNAME=TORQUE\n')
    files = {'analog_instruments.ini': b'[RPM_INDICATOR]\nOBJECT_NAME=ARROW_RPM\n'}
    assert instrument_names(files, tmp_path) == {'ARROW_RPM', 'POWER', 'TORQUE'} and instrument_names(files) == {'ARROW_RPM'}


def test_a_needle_under_the_body_is_the_cabins_when_it_lies_in_the_cabin():
    """A screen added to a car may hang under its body, not its cabin: its needles are found all the same, a
    needle of that name out in the boot is not, and one under the cabin's node needs no finding."""
    eye = np.eye(4, dtype='f4')
    body = F.Node(1, 'BODY', 1, matrix=eye, children=[needle('POWER', [0.02, 0.76, 0.78]), needle('BOOST', [0.0, 0.6, -1.9])])
    cabin = F.Node(1, 'COCKPIT_HR', 1, matrix=eye, children=[needle('ARROW_RPM', [0.4, 0.9, 0.6])])
    kn5 = SimpleNamespace(root=F.Node(1, 'CAR', 1, matrix=eye, children=[cabin, body]))
    inside = np.array([[-0.8, 0.1, -0.9], [0.8, 1.2, 1.0]])
    assert outside_instruments(kn5, ['COCKPIT_HR'], {'POWER', 'BOOST', 'ARROW_RPM'}, inside, 1) == (['POWER'], ['POWER_mesh'])


def test_a_screen_under_the_body_crosses_with_its_needles_pivots():
    """Moved as a node, a screen takes its needles along as they hang in it, so each still turns about its own middle."""
    eye = np.eye(4, dtype='f4')
    power = needle('POWER', [0.04, 0, 0])
    at = eye.copy()
    at[3, :3] = [-0.02, 0.76, 0.78]
    screen = F.Node(1, 'SCREEN', 1, matrix=at, children=[power])
    kn5 = SimpleNamespace(root=F.Node(1, 'CAR', 1, matrix=eye, children=[F.Node(1, 'COCKPIT_HR', 1, matrix=eye, children=[]),
                                                                       F.Node(1, 'BODY', 1, matrix=eye, children=[screen])]),
                          materials=[(None, 'ksPerPixel', {'txDiffuse': 'screen.dds'}, 0)], textures={})
    moved, alone = {}, {}
    convert(kn5, dict(interior_roots=['COCKPIT_HR'], interior_extra=['SCREEN', 'POWER', 'POWER_mesh'], text_textures=[],
                      groups=[dict(name='display', center=-0.02, yaw=8.0, z=0.78, nodes=['SCREEN'])]), [], moved, alone)
    assert np.allclose(screen.matrix[3, :3], [0.02, 0.76, 0.78], atol=1e-6) and list(moved) == list(alone) == ['SCREEN']
    assert np.allclose(power.matrix[3, :3], [0.04, 0, 0]) and np.allclose(power.children[0].verts['pos'][1], [0.02, 0, 0])

    # the screen comes up out of the dash, 7 mm to one side and 20 cm up and back: in the mirrored cabin that is
    # 7 mm to the other side, whatever angle the screen is built in at
    up = at.astype('f8').copy()
    up[3, :3] += [0.007, 0.2, -0.2]
    was = F.Anim(1, [('SCREEN', np.array([at, up], '<f4')), ('POWER', np.array([power.matrix] * 2, '<f4'))])
    now = dict(retarget_anim(was, moved, alone).tracks)
    assert np.allclose(now['SCREEN'][0], screen.matrix, atol=1e-6) and np.allclose(now['SCREEN'][1][:3, :3], screen.matrix[:3, :3], atol=1e-6)
    assert np.allclose(now['SCREEN'][1][3, :3], [0.013, 0.96, 0.58], atol=1e-6) and np.allclose(now['POWER'], power.matrix)
    turned = dict(retarget_anim(was, moved).tracks)['SCREEN'][1][3, :3]     # a part inside a unit keeps its own motion
    assert abs(turned[0] - 0.013) > 0.04


def test_a_blank_screen_goes_with_the_dial_it_mirrors():
    dial, screen, other = plate(0.42, 0.50), plate(0.22, 0.30), plate(0.22, 0.26)
    assert [q is screen for q in _screens([dial, screen, other], [dial], 0.36)] == [True]


@pytest.mark.parametrize('car', ['bmw_m3_e92_s1', 'renault_sport_megane_rs_trophy_2012'])
def test_settings_are_worked_out_and_come_back_from_a_file_unchanged(car):
    """What the tool writes for a car is what it reads back, and holds the units every car has."""
    src = ac_root() / 'content' / 'cars' / car
    if not src.is_dir():
        pytest.skip('car not installed')
    cfg = settings(src)
    assert json.loads(dumps(cfg)) == json.loads(json.dumps(cfg))
    assert {'wheel_column', 'cluster', 'pedals'} <= {g['name'] for g in cfg['groups']}
    assert cfg['text_textures'] and cfg['wiper_nodes'] and cfg['interior_roots']
    assert settings(src) == cfg and settings(src) is not cfg        # worked out once a run, handed out as copies
