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
from acrhd.derive import EVEN, Box, Piece, _balanced, cover, dumps, glyph_mask, label_units, settings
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
