"""Moving the cabin, on made-up geometry: no game needed."""
from types import SimpleNamespace

import numpy as np

from acrhd import formats as F
from acrhd.cockpit import convert, world_pos
from acrhd.driver import mirror_wiper_anim
from acrhd.previews import views


def quads(name, material, *plates):
    """A mesh of upright rectangles (x0, x1, y0, y1, z) that face the driver."""
    v, idx = np.zeros(4 * len(plates), F.VERT), []
    for i, (x0, x1, y0, y1, z) in enumerate(plates):
        v['pos'][4 * i:4 * i + 4] = [[x0, y0, z], [x0, y1, z], [x1, y1, z], [x1, y0, z]]
        v['uv'][4 * i:4 * i + 4] = [[x0, -y0], [x0, -y1], [x1, -y1], [x1, -y0]]
        idx += [4 * i + k for k in (0, 1, 2, 0, 2, 3)]
    v['nrm'], v['tan'] = [0, 0, -1], [1, 0, 0]
    return F.Node(2, name, 1, flags=bytes(3), verts=v, idx=np.array(idx, 'u2')), material


def cabin(*meshes):
    nodes = []
    for i, (n, _) in enumerate(meshes):
        n.material = i
        nodes.append(n)
    root = F.Node(1, 'COCKPIT_HR', 1, children=nodes, matrix=np.eye(4, dtype='f4'))
    return SimpleNamespace(root=root, materials=[(None, 'ksPerPixel', {'txDiffuse': m}, 0) for _, m in meshes], textures={})


def settings(**more):
    return dict(interior_roots=['COCKPIT_HR'], interior_extra=[], text_textures=['letters.dds'], groups=[], **more)


def carried(*shells):
    """Where a label 0.2 mm in front of a face at z = 0.5 ends up, carried from x = 0.3 over to -0.2. What lies
    there afterwards is the mirror image of what was at 0.2."""
    label, _ = mesh = quads('LABEL', 'letters.dds', (0.298, 0.302, 0.70, 0.704, 0.4998))
    cfg, log = settings(), []
    cfg['groups'] = [dict(name='row', center=0.25, reseat=True, text_only=True, boxes=[[[0.29, 0.69, 0.49], [0.31, 0.71, 0.51]]])]
    convert(cabin(quads('DASH', 'trim.dds', (0.1, 0.4, 0.6, 0.8, 0.5), *shells), mesh), cfg, log)
    assert np.allclose(label.verts['pos'][:, 0].mean(), -0.2)
    return float(label.verts['pos'][:, 2].mean())


def test_a_label_is_not_left_under_an_outer_shell():
    assert abs(carried() - 0.4998) < 1e-6
    assert abs(carried((0.15, 0.25, 0.65, 0.75, 0.4988)) - 0.4986) < 1e-6       # back to 0.2 mm, over the outer one


def test_a_shell_that_covers_part_of_a_label_does_not_move_it():
    assert abs(carried((0.15, 0.1995, 0.65, 0.75, 0.4988)) - 0.4998) < 1e-6


def test_the_inside_mirror_keeps_its_picture_the_right_way_round(tmp_path):
    """The glass is known by its name in the car's data, not by its texture, and its picture runs over all of it."""
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/car.ini').write_text('')
    (tmp_path / 'data/mirrors.ini').write_text('[MIRROR_0]\nNAME=GLASS ; inside\n')
    glass, trim = (quads(n, 'chrome.dds', (-0.10, 0.02, 1.1, 1.2, 0.3), (0.03, 0.12, 1.1, 1.2, 0.3)) for n in ('GLASS', 'TRIM'))
    convert(cabin(glass, trim), settings(source=str(tmp_path)), [])
    for (n, _), way in ((glass, 1), (trim, -1)):
        x, u = n.verts['pos'][:, 0], n.verts['uv'][:, 0]
        assert np.allclose(np.diff(u), way * np.diff(x), atol=1e-6)     # one picture, still across both panes
    assert np.allclose(np.sort(glass[0].verts['uv'][:, 0]), np.sort(trim[0].verts['uv'][:, 0])[::-1] * -1 + 0.02, atol=1e-6)


def test_the_dials_are_looked_at_from_the_drivers_eye():
    eye, hub = (0.35, 1.0, -0.2), (0.36, 0.75, 0.3)
    assert views(eye, hub, (0, 1, 1), {})['cluster'][0] == eye


def turn(deg, axis):
    """A 4x4 that turns row vectors about one of the axes."""
    c, s_, m = np.cos(np.radians(deg)), np.sin(np.radians(deg)), np.eye(4)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, s_, -s_, c
    return m


def test_a_switch_that_turns_keeps_its_pivot_when_it_is_mirrored():
    """A knob by the driver's door turns when the lights go on. Mirrored piece by piece it would land on the other
    side with its pivot left behind, and swing across the car; with its frame reflected it turns in place, as the
    mirror image of what it did."""
    knob, _ = mesh = quads('KNOB_MESH', 'trim.dds', (-0.01, 0.02, -0.01, 0.01, 0.0))
    at = turn(20, 0) @ turn(-15, 1)
    at[3, :3] = [0.58, 0.57, 0.40]
    node = F.Node(1, 'KNOB', 1, matrix=at.astype('f4'), children=[knob])
    car = cabin(mesh)
    car.root.children = [node]
    on = (turn(75, 2) @ at).astype('f4')                    # lights on: the knob turned about its own axis
    anim = F.Anim(1, [('KNOB', np.array([at, on], '<f4'))])
    local = knob.verts['pos'].astype('f8').copy()
    was = [np.c_[local, np.ones(4)] @ m.astype('f8') for m in (at, on)]

    turned = set()
    convert(car, settings(mirror_nodes=['KNOB']), [], reflected=turned)
    assert turned == {'KNOB'} and np.linalg.det(node.matrix[:3, :3]) > 0
    assert np.allclose(node.matrix[3, :3], [-0.58, 0.57, 0.40], atol=1e-6)
    now = np.c_[knob.verts['pos'].astype('f8'), np.ones(4)]
    for frame, before in zip(dict(mirror_wiper_anim(anim, turned).tracks)['KNOB'], was):
        assert np.allclose((now @ frame.astype('f8'))[:, :3], before[:, :3] * [-1, 1, 1], atol=1e-5)
    assert np.allclose(world_pos(knob, node.matrix.astype('f8')), was[0][:, :3] * [-1, 1, 1], atol=1e-5)

