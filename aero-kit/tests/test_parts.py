import copy
import time

import numpy as np
import pytest
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from acaero import fit as FIT
from acaero import model as M
from acaero import parts as P
from acaero.kit import Kit


@pytest.fixture(scope='module')
def main(car_dir):
    return M.read_model(M.car_models(car_dir)[0])


@pytest.fixture(scope='module')
def fit(main):
    return FIT.analyse(main)


def full_kit():
    """Every part switched on: the floor is off in a plain Kit()."""
    kit = Kit()
    kit.floor.enabled = True
    return kit


@pytest.fixture(scope='module')
def built(fit):
    return P.generate(fit, full_kit())


def by_kind(parts):
    return {m.kind: m for m in parts.meshes}


def test_analyse(fit):
    lo, hi = fit.bbox
    assert set(fit.wheels) >= {'WHEEL_LF', 'WHEEL_RF', 'WHEEL_LR', 'WHEEL_RR'}
    assert (lo < [-0.6, 0.05, -1.5]).all() and (hi > [0.6, 1.0, 1.5]).all(), 'bbox spans a car'
    assert fit.front_axle_z > fit.rear_axle_z and 0.25 < fit.tyre_r < 0.45 and abs(fit.ground_y) < 0.02
    front_z = np.mean([p[2] for n, p in fit.wheels.items() if n.endswith('F')])
    assert np.sign(front_z) == fit.front_sign, 'wheels are in model space'


def test_grid_cast_matches_brute_force(fit):
    soup, rng = fit.soup, np.random.default_rng(1)
    every = np.arange(len(soup.T))
    rays = [((x, 3.0, z), (0, -1, 0)) for x, z in rng.uniform([-0.9, -2.2], [0.9, 2.2], (40, 2))]
    rays += [((2.0, y, z), (-1, 0, 0)) for y, z in rng.uniform([0.2, -2.0], [1.2, 2.0], (40, 2))]
    rays += [((np.cos(a) * 3, y, np.sin(a) * 3), (-np.cos(a), 0, -np.sin(a))) for a, y in rng.uniform([0, 0.2], [6.28, 1.2], (40, 2))]
    for o, d in rays:
        fast = soup.cast(o, d)
        soup.candidates, keep = (lambda o, d: every), soup.candidates
        try:
            slow = soup.cast(o, d)
        finally:
            soup.candidates = keep
        assert (fast is None) == (slow is None)
        if fast:
            assert np.allclose(fast[0], slow[0], atol=1e-9)


def test_default_kit_has_no_floor(fit):
    r = P.generate(fit, Kit())
    assert [m.kind for m in r.meshes] == ['wing', 'splitter', 'canards'] == list(r.anchors) and r.problems == []
    assert Kit.from_dict({'wing': {'span': 1.2}}).floor.enabled is False, 'a kit file from before the floor existed'


def test_full_kit_places_everything(built):
    assert built.problems == []
    assert [m.kind for m in built.meshes] == list(Kit.PARTS) == list(built.anchors)
    for m in built.meshes:
        assert m.pos.dtype == m.normal.dtype == m.uv.dtype == np.float32 and m.idx.dtype == np.uint32
        assert m.pos.shape == m.normal.shape == (len(m.uv), 3) and m.idx.ndim == 1 and len(m.idx) % 3 == 0
        assert m.idx.max() < len(m.pos) < 65536


def test_wing_stands_on_the_boot(fit, built):
    wing, q = by_kind(built)['wing'], Kit().wing
    p = wing.pos.astype('f8')
    feet = p[p[:, 1] < p[:, 1].min() + 0.03]
    assert len(feet) >= 8 and np.allclose(np.abs(feet[:, 0]), q.upright_spacing / 2, atol=q.plate_t)
    for x, y, z in feet:
        surface = fit.soup.cast((x, 3.0, z), (0, -1, 0), solid_only=True)[0][1]
        assert 0.001 < surface - y < 0.012, 'feet are sunk a few mm into the boot, never floating'
    top = built.anchors['wing']
    assert top.pos[1] == pytest.approx(p[:, 1].min() + q.height, abs=0.05) and top.pos[2] < fit.rear_axle_z
    assert (top.span, top.chord, top.angle) == (q.span, q.chord, q.angle)
    assert np.ptp(p[:, 0]) == pytest.approx(q.span + 2 * q.plate_t, abs=1e-3)


def test_splitter_leads_the_bumper(fit, built):
    sp, q = by_kind(built)['splitter'], Kit().splitter
    p = sp.pos.astype('f8')
    nose = fit.soup.hi[:, 2].max()
    assert p[:, 2].max() - nose == pytest.approx(q.protrusion, abs=0.015)
    assert p[:, 1].min() > fit.ground_y + 0.05, 'clear of the ground'
    assert built.log['splitter']['ground_clearance'] == pytest.approx(p[:, 1].min() - fit.ground_y, abs=1e-4)
    plate = p[p[:, 1] < p[:, 1].min() + q.thickness + 1e-4]
    body_low = built.log['splitter']['lip_y']
    assert plate[:, 1].max() <= body_low + 1e-6, 'the plate passes under the lowest bodywork'
    a = built.anchors['splitter']
    assert a.pos[2] > fit.front_axle_z + fit.tyre_r and 1.2 < a.span < 2.1 and 0.15 < a.chord <= q.depth + q.protrusion
    assert a.span * a.chord == pytest.approx(0.65, abs=0.25), 'planform area in m2'


def test_canards_sit_on_the_bumper(fit, built):
    q, log = Kit().canards, built.log['canards']
    assert len(log['heights']) == q.count
    made = [v for k, v in log.items() if '@' in k]
    assert len(made) == 2 * q.count and all(isinstance(v, dict) for v in made)
    assert all(v['length'] == pytest.approx(q.length, abs=0.02) for v in made), 'full length, round the corner'
    assert all(np.abs(np.diff(v['root_x'])).max() < 0.05 for v in made), 'root line is continuous'
    a = built.anchors['canards']
    assert a.chord == pytest.approx(q.length, abs=0.02) and a.span == pytest.approx(2 * q.count * q.width * (1 + q.taper) / 2)
    assert a.pos[2] > fit.front_axle_z and a.angle == q.rise


def test_meshes_are_symmetric_closed_and_outward(built):
    solid(built.meshes)


def solid(meshes):
    for m in meshes:
        p, n, tri = m.pos.astype('f8'), m.normal.astype('f8'), m.idx.reshape(-1, 3)
        d, _ = cKDTree(p).query(p * (-1, 1, 1))
        assert d.max() < 2e-3, f'{m.name} left/right'
        assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4), f'{m.name} normals'
        face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        solid = np.linalg.norm(face, axis=1) > 1e-12
        assert ((face * n[tri].sum(1)).sum(1) > 0)[solid].mean() > 0.999, f'{m.name} winding agrees with normals'
        volume = (np.cross(p[tri[:, 0]], p[tri[:, 1]]) * p[tri[:, 2]]).sum() / 6
        assert volume > 1e-5, f'{m.name} is a closed solid facing outward'
        assert np.ptp(m.uv, axis=0).max() > 1 and np.isfinite(m.uv).all()


def test_disabling_a_part(fit):
    for off in Kit.PARTS:
        kit = full_kit()
        getattr(kit, off).enabled = False
        r = P.generate(fit, kit)
        want = [k for k in Kit.PARTS if k != off]
        assert [m.kind for m in r.meshes] == want == list(r.anchors) and r.problems == []
        assert P.generate_part(fit, kit, off).meshes == []


def test_generate_part_equals_generate(fit, built):
    for kind, whole in by_kind(built).items():
        one = P.generate_part(fit, full_kit(), kind)
        assert list(one.anchors) == [kind] and np.array_equal(one.meshes[0].pos, whole.pos)


def test_settings_move_the_parts(fit, built):
    base = by_kind(built)
    kit = Kit()
    kit.wing.height, kit.wing.span, kit.splitter.protrusion, kit.splitter.drop, kit.canards.heights = 0.4, 1.2, 0.12, 0.02, [0.45]
    r = P.generate(fit, kit)
    now = by_kind(r)
    assert r.problems == []
    assert now['wing'].pos[:, 1].max() - base['wing'].pos[:, 1].max() == pytest.approx(0.14, abs=1e-3)
    assert np.ptp(now['wing'].pos[:, 0]) == pytest.approx(1.2 + 2 * kit.wing.plate_t, abs=1e-3)
    assert now['splitter'].pos[:, 2].max() - base['splitter'].pos[:, 2].max() == pytest.approx(0.05, abs=0.005)
    assert now['splitter'].pos[:, 1].min() - base['splitter'].pos[:, 1].min() == pytest.approx(-0.02, abs=1e-4)
    assert len(now['canards'].pos) == len(base['canards'].pos) // 2


def test_fit_failures_are_reported_not_raised(fit):
    kit = full_kit()
    kit.wing.upright_spacing, kit.splitter.drop, kit.canards.heights, kit.floor.drop = 3.0, 0.5, [1.3], 0.5
    r = P.generate(fit, kit)
    assert r.meshes == [] and r.anchors == {}
    assert [p.split(':')[0] for p in r.problems] == list(Kit.PARTS)


def test_a_canard_that_cannot_be_mounted_is_left_out(fit):
    kit = Kit()
    kit.canards.heights = [0.45, 1.3]
    r = P.generate_part(fit, kit, 'canards')
    assert len(r.meshes) == 1 and len(r.problems) == 1 and '1.30' in r.problems[0]
    assert r.anchors['canards'].span == pytest.approx(2 * kit.canards.width * (1 + kit.canards.taper) / 2)


def test_exclude_nodes(main):
    kit = Kit(exclude_nodes=['plate_', 'polymsh_detached1'])
    fit = FIT.analyse(main, exclude=kit.exclude_nodes)
    assert not any(n.lower().startswith(('plate_', 'polymsh_detached1')) for n in fit.soup.names)
    r = P.generate(fit, kit)
    assert r.problems == [] and len(r.meshes) == 3


def test_model_facing_backwards(main, fit, built):
    """The same car turned half a turn about Y: parts must come out turned with it, in model space."""
    m = copy.deepcopy(main)
    assert m.root.cls == 1
    m.root.matrix = (m.root.matrix.astype('f8') @ np.diag([-1.0, 1, -1, 1])).astype('f4')
    turned = FIT.analyse(m)
    assert turned.front_sign == -fit.front_sign
    r = P.generate(turned, Kit())
    assert r.problems == []
    for a, b in zip(r.meshes, built.meshes):
        assert np.allclose(a.pos, b.pos * (-1, 1, -1), atol=2e-3) and np.allclose(a.normal, b.normal * (-1, 1, -1), atol=2e-2)
        assert np.array_equal(a.idx, b.idx)
    for kind, a in r.anchors.items():
        assert np.allclose(a.pos, np.array(built.anchors[kind].pos) * (-1, 1, -1), atol=2e-3)


# ------------------------------------------------------------------ rear wing styles

E92 = 'bmw_m3_e92_s1'
STYLES = [(mount, elements, endplate) for mount in ('standard', 'swan') for elements in (1, 2)
          for endplate in ('rect', 'cut', 'swept', 'none')]


def wing(fit, **settings):
    kit = Kit()
    for k, v in settings.items():
        setattr(kit.wing, k, v)
    return P.generate_part(fit, kit, 'wing'), kit.wing


def section(mesh, element=0):
    """The outline of a wing element where it crosses the centreline, as generated: (z, y) of the pressure side
    then the suction side, both leading edge to trailing edge. Each element's skin comes first in the mesh."""
    loop = mesh.pos[141 * element:141 * (element + 1)].astype('f8')[1::3]
    assert np.allclose(loop[:, 0], 0, atol=1e-6)
    return loop[23::-1, [2, 1]], loop[23:, [2, 1]]


def open_edges(mesh):
    """Edges not shared by exactly two triangles once vertices at the same spot are joined: (points a, points b, uses)."""
    p, where = np.unique(mesh.pos, axis=0, return_inverse=True)
    tri = where.ravel()[mesh.idx.reshape(-1, 3)]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    e, n = np.unique(e, axis=0, return_counts=True)
    return p[e[n != 2, 0]].astype('f8'), p[e[n != 2, 1]].astype('f8'), n[n != 2]


def necks(mesh, q):
    p = mesh.pos.astype('f8')
    return p[np.abs(np.abs(p[:, 0]) - q.upright_spacing / 2) < 0.012]


def feet(mesh):
    p = mesh.pos.astype('f8')
    return p[p[:, 1] < p[:, 1].min() + 0.03]


def test_defaults_are_pinned(built, car_dir):
    """The default kit on the test car, as it was before the wing styles were added."""
    if car_dir.name != E92:
        pytest.skip('numbers are for the E92')
    want = {'wing': (317, 312, 128784, [0.0, 380.2612, -649.7949], [-0.758, 0.9937, -2.2207], [0.758, 1.3191, -1.8807], [9774.2, 3961.84]),
            'splitter': (2180, 2392, 7282860, [0.0, 359.7672, 4592.3604], [-0.8567, 0.143, 1.862], [0.8567, 0.2496, 2.3775], [165987.57, 16414.52]),
            'canards': (672, 848, 829320, [0.0, 331.5974, 1364.3707], [-0.9367, 0.3942, 1.8623], [0.9367, 0.6085, 2.1695], [7812.04, 1504.29])}
    for kind, m in by_kind(built).items():
        if kind not in want:        # parts added since: they have tests of their own
            continue
        verts, tris, idx_sum, pos_sum, lo, hi, uv_sum = want[kind]
        assert (len(m.pos), len(m.idx) // 3, int(m.idx.astype('i8').sum())) == (verts, tris, idx_sum), kind
        assert m.pos.astype('f8').sum(0) == pytest.approx(pos_sum, abs=2e-3), kind
        assert m.pos.min(0) == pytest.approx(lo, abs=1e-4) and m.pos.max(0) == pytest.approx(hi, abs=1e-4), kind
        assert m.uv.astype('f8').sum(0) == pytest.approx(uv_sum, rel=1e-5), kind
    anchors = {'wing': ((0.0, 1.2630379, -1.9809363), 1.5, 0.28, 5.0),
               'splitter': ((0.0, 0.1490189, 2.0821674), 1.7133907, 0.3859731, 0.0),
               'canards': ((0.0, 0.484, 2.0115778), 0.29, 0.3, 14.0)}
    for kind, (pos, span, chord, angle) in anchors.items():
        a = built.anchors[kind]
        assert (*a.pos, a.span, a.chord, a.angle) == pytest.approx((*pos, span, chord, angle), abs=1e-6), kind
    assert built.log['wing']['upright_foot_y']['L'] == [1.0126, 1.0094, 1.0062, 1.0031, 1.0, 0.9968, 0.9937]
    assert 'foot_z' not in built.log['wing'] and 'warnings' not in built.log['wing']


@pytest.mark.parametrize('mount,elements,endplate', STYLES)
def test_every_wing_style_is_a_sound_mesh(fit, mount, elements, endplate):
    r, q = wing(fit, mount=mount, elements=elements, endplate=endplate)
    assert r.problems == [] and len(r.meshes) == 1
    m = r.meshes[0]
    p, n, tri = m.pos.astype('f8'), m.normal.astype('f8'), m.idx.reshape(-1, 3)
    assert len(p) < 65536 and np.isfinite(p).all() and np.isfinite(m.uv).all()
    d, _ = cKDTree(p).query(p * (-1, 1, 1))
    assert d.max() < 2e-3, 'left/right'
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4)
    face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    solid = np.linalg.norm(face, axis=1) > 1e-12
    assert ((face * n[tri].sum(1)).sum(1) > 0)[solid].mean() > 0.999, 'winding agrees with normals'
    assert (np.cross(p[tri[:, 0]], p[tri[:, 1]]) * p[tri[:, 2]]).sum() / 6 > 1e-5, 'encloses volume, facing outward'

    a, b, uses = open_edges(m)
    assert (uses < 2).all(), 'no edge is shared by more than two triangles'
    if endplate == 'none':
        assert len(a) == 0, 'without endplates the whole wing is closed'
    else:
        # the blades end open inside the endplates, so the plates have to cover every blade end
        tip = np.isclose(np.abs(a[:, 0]), q.span / 2, atol=1e-5) & np.isclose(np.abs(b[:, 0]), q.span / 2, atol=1e-5)
        assert tip.all() and len(a) == 2 * 46 * elements, 'nothing is open but the two ends of each blade'
        plate = p[np.abs(p[:, 0]) > q.span / 2 + 1e-4][:, [2, 1]]
        hull = Delaunay(plate)
        for e in range(elements):
            ends = np.concatenate(section(m, e))
            assert (hull.find_simplex(ends) >= 0).all(), 'an element pokes out of its endplate'


def test_endplate_styles_differ(fit):
    area = {}
    for style in ('rect', 'cut', 'swept'):
        r, q = wing(fit, endplate=style)
        p = r.meshes[0].pos.astype('f8')
        plate = p[p[:, 0] > q.span / 2 + 1e-4][:, [2, 1]]
        area[style] = ConvexHull(plate).volume          # the area, for a 2D hull
        lo, hi = plate.min(0), plate.max(0)
        low_rear = ((plate[:, 0] < lo[0] + 0.02) & (plate[:, 1] < lo[1] + 0.02)).any()
        assert low_rear == (style == 'rect'), 'only the plain plate keeps its rear lower corner'
    assert area['cut'] < 0.9 * area['rect'] and area['swept'] == pytest.approx(area['rect'], rel=0.25)
    none, q = wing(fit, endplate='none')
    assert np.abs(none.meshes[0].pos[:, 0]).max() == pytest.approx(q.span / 2, abs=1e-6), 'nothing beyond the blade tips'


def test_swan_neck_is_low_lands_on_top_and_leaves_the_underside_clean(fit):
    for settings in ({}, dict(mount_offset=-0.1), dict(mount_offset=0.04), dict(elements=2, angle=12.0),
                     dict(chord=0.2, height=0.4), dict(chord=0.4, angle=0.0)):
        r, q = wing(fit, mount='swan', **settings)
        assert r.problems == [], settings
        m = r.meshes[0]
        top, bottom = section(m)
        nose, c = top[:, 0].max(), q.chord
        neck = necks(m, q)
        assert len(neck) > 100
        over = neck[(neck[:, 2] > top[:, 0].min() + 0.005) & (neck[:, 2] < nose - 0.005)]
        station = (nose - over[:, 2]) / (c * np.cos(np.radians(q.angle)))
        y_top = np.interp(over[:, 2], top[::-1, 0], top[::-1, 1])
        y_bot = np.interp(over[:, 2], bottom[::-1, 0], bottom[::-1, 1])
        inside = (over[:, 1] < y_top - 1e-4) & (over[:, 1] > y_bot + 1e-4)
        below = over[:, 1] <= y_bot + 1e-4
        above = np.where(below, -1.0, over[:, 1] - y_top)       # height over the top skin; the stem under the blade does not count
        station = np.where(below, 0.0, station)

        # low: it stands 12-18% of the chord above the top skin, a couple of centimetres at least
        rise = above[station > 0.05].max()
        assert max(0.02, 0.12 * c) - 0.002 < rise < max(0.02, 0.18 * c) + 0.002, settings
        assert neck[:, 1].max() - top[top[:, 0] > nose - 0.5 * c, 1].max() < max(0.02, 0.18 * c) + 0.01, 'no hoop standing over the blade'
        # swept: it lies down along the skin and is nearly flush where it ends
        assert above[station > 0.40].max() < 0.25 * rise and above[station > 0.30].max() < 0.6 * rise
        assert station.max() == pytest.approx(0.475, abs=0.02) and above[station > 0.46].max() < 0.002
        # it lands on a pad a quarter of the chord long around 35% chord (measured here between vertices, so a
        # little short), buried in the blade but not through it
        pad = station[inside]
        assert inside.sum() >= 12 and 0.17 < np.ptp(pad) < 0.30 and 0.30 < (pad.min() + pad.max()) / 2 < 0.42
        assert (y_bot[inside] < over[inside, 1] - 0.004).all(), 'and stops well short of the suction side'
        assert (y_bot[below] - over[below, 1] > 0.015).all(), 'whatever passes under the blade keeps clear of it'
        assert neck[:, 2].max() > nose + 0.02, 'the neck passes round the front of the leading edge'
        # the stem is wide at the foot and narrows on the way up to the nose
        low = feet(m)
        waist = neck[np.abs(neck[:, 1] - (low[:, 1].max() + top[:, 1].min()) / 2) < 0.03]
        assert np.ptp(low[:, 2]) == pytest.approx(q.upright_len, abs=0.005) and np.ptp(waist[:, 2]) < 0.85 * q.upright_len
        for x, y, z in low:
            surface = fit.soup.cast((x, 3.0, z), (0, -1, 0), solid_only=True)[0][1]
            assert 0.001 < surface - y < 0.012, 'feet are sunk a few mm into the boot, never floating'


def test_swan_neck_stem_rakes_forward_from_under_the_nose(fit):
    r, q = wing(fit, mount='swan')
    m = r.meshes[0]
    nose = section(m)[0][:, 0].max()
    low = feet(m)
    assert low[:, 2].min() < nose - 0.05 < nose < low[:, 2].max(), 'the foot straddles the nose line'
    neck = necks(m, q)
    rear_edge = [neck[np.abs(neck[:, 1] - y) < 0.02][:, 2].min() for y in np.linspace(low[:, 1].max() + 0.03, neck[:, 1].max() - 0.08, 5)]
    assert (np.diff(rear_edge) > 0.005).all(), 'the edge facing the blade leans forward all the way up'


def test_dual_element(fit):
    one, q = wing(fit)
    two, q2 = wing(fit, elements=2)
    a, b = one.meshes[0], two.meshes[0]
    assert len(b.idx) > len(a.idx) + 300 and np.array_equal(a.pos[:141], b.pos[:141]), 'the main blade does not move'
    (top, bottom), (ftop, fbottom) = section(b), section(b, 1)
    te = top[-1]
    assert np.ptp(ftop[:, 0]) == pytest.approx(q2.flap_chord * q2.chord * np.cos(np.radians(q2.angle + q2.flap_angle)), abs=0.01)
    assert ftop[0, 0] > te[0] and ftop[-1, 0] < te[0] - 0.5 * np.ptp(ftop[:, 0]), 'the flap overlaps the trailing edge and runs on behind'
    gap = cKDTree(np.concatenate([top, bottom])).query(np.concatenate([ftop, fbottom]))[0].min()
    assert 0.005 < gap < 0.03, 'a slot between the two, not a collision'
    assert fbottom[:, 1].min() > te[1] and ftop[-1, 1] > ftop[0, 1] + 0.03, 'the flap sits above and tilts up more steeply'
    wa, wb = one.anchors['wing'], two.anchors['wing']
    assert wb.chord == pytest.approx(q2.chord * (1 + q2.flap_chord)) and (wb.span, wb.angle) == (wa.span, wa.angle)
    assert wb.pos[2] < wa.pos[2] - 0.02 and wb.pos[1] > wa.pos[1], 'the centre of lift moves back and up'
    assert np.ptp(b.pos[:, 2]) > np.ptp(a.pos[:, 2]) and b.pos[:, 1].max() > a.pos[:, 1].max(), 'endplates grew to cover the flap'


def test_mount_offset_moves_the_feet_not_the_blade(fit):
    base, q = wing(fit)
    for mount in ('standard', 'swan'):
        still, _ = wing(fit, mount=mount)
        for offset in ((0.08, -0.02) if mount == 'standard' else (0.04, -0.10)):
            moved, _ = wing(fit, mount=mount, mount_offset=offset)
            assert moved.problems == []
            a, b = still.meshes[0], moved.meshes[0]
            assert np.array_equal(a.pos[:141], b.pos[:141]) and np.array_equal(a.pos[:141], base.meshes[0].pos[:141])
            assert feet(b)[:, 2].mean() - feet(a)[:, 2].mean() == pytest.approx(offset, abs=0.012)
            if mount == 'standard':
                high = [m.pos[m.pos[:, 1] > m.pos[:, 1].min() + 0.15] for m in (a, b)]
                assert np.array_equal(*high), 'the top of the uprights stays in the blade'
            for x, y, z in feet(b):
                surface = fit.soup.cast((x, 3.0, z), (0, -1, 0), solid_only=True)[0][1]
                assert 0.001 < surface - y < 0.012
            assert moved.log['wing']['foot_z'] - still.log['wing'].get('foot_z', still.log['wing']['z_anchor']) == pytest.approx(offset)


@pytest.mark.parametrize('mount', ['standard', 'swan'])
def test_mount_offset_stops_at_the_edge_of_the_deck(fit, mount):
    log = wing(fit)[0].log['wing']
    for offset, edge in ((0.6, log['deck_front_z']), (-0.6, log['deck_rear_z'])):
        r, q = wing(fit, mount=mount, mount_offset=offset)
        assert len(r.problems) == 1 and 'boot deck' in r.problems[0] and r.problems[0].startswith('wing: ')
        m = r.meshes[0]
        low = feet(m)
        assert low[:, 2].max() <= log['deck_front_z'] and low[:, 2].min() >= log['deck_rear_z']
        assert abs((low[:, 2].max() if offset > 0 else low[:, 2].min()) - edge) < 0.03, 'as far as the deck goes'
        for x, y, z in low:
            surface = fit.soup.cast((x, 3.0, z), (0, -1, 0), solid_only=True)[0][1]
            assert 0.001 < surface - y < 0.012
        assert (open_edges(m)[2] < 2).all() and (np.cross(*(m.pos.astype('f8')[m.idx.reshape(-1, 3)][:, i] for i in (0, 1)))
                                                 * m.pos.astype('f8')[m.idx.reshape(-1, 3)][:, 2]).sum() > 0


def test_wing_settings_across_their_ranges(fit):
    """Every corner of the sliders either builds a sound wing or says why not; nothing raises."""
    built = 0
    for mount in ('standard', 'swan'):
        for height in (0.12, 0.5):
            for chord in (0.18, 0.45):
                for angle in (0.0, 15.0):
                    for extra in (dict(), dict(elements=2, flap_chord=0.6, flap_angle=40.0, endplate='swept'),
                                  dict(elements=2, flap_chord=0.25, flap_angle=10.0, endplate='cut', mount_offset=-0.1),
                                  dict(endplate='none', mount_offset=0.1, upright_spacing=1.2)):
                        r, q = wing(fit, mount=mount, height=height, chord=chord, angle=angle, **extra)
                        if not r.meshes:
                            assert len(r.problems) == 1 and 'raise it' in r.problems[0], (mount, height, chord, angle, extra)
                            continue
                        built += 1
                        m = r.meshes[0]
                        p, tri = m.pos.astype('f8'), m.idx.reshape(-1, 3)
                        assert np.isfinite(p).all() and (open_edges(m)[2] < 2).all()
                        assert (np.cross(p[tri[:, 0]], p[tri[:, 1]]) * p[tri[:, 2]]).sum() > 0
                        if mount == 'swan':
                            top, bottom = section(m)
                            neck = necks(m, q)
                            over = neck[(neck[:, 2] > top[:, 0].min() + 0.005) & (neck[:, 2] < top[:, 0].max() - 0.005)]
                            y_bot = np.interp(over[:, 2], bottom[::-1, 0], bottom[::-1, 1])
                            under = over[:, 1] <= y_bot + 1e-4
                            assert (y_bot[under] - over[under, 1] > 0.012).all(), (height, chord, angle, extra)
    assert built >= 44, built


def test_unknown_styles_are_reported(fit):
    for bad in (dict(mount='gooseneck'), dict(endplate='round')):
        r, _ = wing(fit, **bad)
        assert r.meshes == [] and len(r.problems) == 1 and 'unknown' in r.problems[0]


def test_wing_rebuild_stays_quick(fit):
    wing(fit, mount='swan', elements=2, endplate='swept')
    t = time.perf_counter()
    for i in range(10):
        wing(fit, mount='swan', elements=2, endplate='swept', height=0.26 + 0.01 * i, mount_offset=-0.01 * i)
    assert (time.perf_counter() - t) / 10 < 0.015


# ------------------------------------------------------------------ floor and diffuser

def floor_only(**settings):
    kit = Kit()
    kit.wing.enabled = kit.splitter.enabled = kit.canards.enabled = False
    kit.floor.enabled = True
    for k, v in settings.items():
        setattr(kit.floor, k, v)
    return kit


def clear_of_the_body(fit, mesh, tol=0.004, step=17):
    """No sampled vertex of the part (or of the car-frame points given) is inside the bodywork above it."""
    p = mesh if isinstance(mesh, np.ndarray) else mesh.pos.astype('f8') * fit.rot
    for x, y, z in p[::step]:
        hit = fit.soup.cast((x, fit.ground_y - 0.5, z), (0, 1, 0))
        if hit and hit[0][1] < y - tol:
            return False
    return True


def test_floor_hangs_under_the_belly(fit, built):
    q, log, a = Kit().floor, built.log['floor'], built.anchors['floor']
    p = by_kind(built)['floor'].pos.astype('f8') * fit.rot
    tail = fit.soup.lo[:, 2].min()
    assert p[:, 2].max() == pytest.approx(fit.front_axle_z + fit.tyre_r + 0.03, abs=0.01), 'starts where a deep splitter ends'
    assert p[:, 2].min() == pytest.approx(tail - q.overhang, abs=0.01)
    assert p[:, 1].min() - fit.ground_y == pytest.approx(log['ground_clearance'], abs=1e-3) and log['ground_clearance'] > 0.05
    flat = p[p[:, 2] > log['z_kick'] + 0.01]
    assert np.ptp(flat[:, 1]) == pytest.approx(q.thickness, abs=1e-3), 'level ahead of the kick'
    assert flat[:, 1].max() < log['belly_low_y'], 'under the lowest of the belly'
    assert clear_of_the_body(fit, by_kind(built)['floor'])
    assert np.abs(p[:, 0]).max() == pytest.approx(log['floor_half_width_max'], abs=1e-3) and 0.5 < log['floor_half_width_max'] < 1.0
    rear = p[np.abs(p[:, 2] - fit.rear_axle_z) < 0.1]
    assert np.abs(rear[:, 0]).max() < fit.half_track - 0.1, 'narrow enough to pass between the rear tyres'
    front = p[np.abs(p[:, 2] - fit.front_axle_z) < 0.1]
    assert np.abs(front[:, 0]).max() < fit.half_track - 0.1, 'and between the front ones'
    x = a.extra
    assert a.pos == pytest.approx((0, log['plate_top_y'] - q.thickness, log['z_kick'] * fit.front_sign))
    assert a.span * a.chord == pytest.approx(x['floor_area'] + x['ramp_area']) and 2.5 < x['floor_area'] < 6 and 0.3 < x['ramp_area'] < 1.2
    assert x['ramp_len'] == q.diffuser_len and x['clearance'] == pytest.approx(log['ground_clearance']) and 0.4 < x['fed'] <= 1


def test_diffuser_rises_behind_the_kick(fit, built):
    q, log, a = Kit().floor, built.log['floor'], built.anchors['floor']
    p = by_kind(built)['floor'].pos.astype('f8') * fit.rot
    assert 0 < a.angle <= q.diffuser_angle and log['fences'] == q.strakes
    rise = q.diffuser_len * np.tan(np.radians(a.angle))
    assert p[:, 1].max() - p[:, 1].min() == pytest.approx(rise + q.thickness, abs=0.006)
    assert log['exit_height'] == pytest.approx(log['ground_clearance'] + rise, abs=1e-6)
    exit_ = p[p[:, 2] < p[:, 2].min() + 2e-3]
    fence_x = np.abs(exit_[exit_[:, 1] < p[:, 1].min() + 0.01][:, 0])
    assert len(np.unique(fence_x.round(1))) == q.strakes // 2, 'fences reach down to floor level at the exit, evenly spread'
    assert fence_x.max() == pytest.approx(log['diffuser_half_width'], abs=0.005), 'the outer two are the ramp\'s walls'


def test_a_steep_diffuser_is_held_back_by_the_body(fit):
    r = P.generate(fit, floor_only(diffuser_angle=18.0, diffuser_len=1.0))
    a = r.anchors['floor']
    assert a.angle < 18 and clear_of_the_body(fit, r.meshes[0])
    assert len(r.problems) == 1 and f'held to {a.angle:g} degrees' in r.problems[0]
    free = P.generate(fit, floor_only(diffuser_angle=3.0))
    assert free.anchors['floor'].angle == 3.0 and free.problems == []


def test_floor_settings(fit, built):
    base = by_kind(built)['floor']
    narrow = P.generate(fit, floor_only(width=0.5))
    assert narrow.log['floor']['diffuser_half_width'] == pytest.approx(built.log['floor']['diffuser_half_width'] / 2, abs=1e-6)
    assert narrow.anchors['floor'].extra['fed'] < built.anchors['floor'].extra['fed']
    bare = P.generate(fit, floor_only(strakes=0))
    assert len(bare.meshes[0].pos) < len(base.pos) and bare.anchors['floor'].extra['fences'] == 0
    flat = P.generate(fit, floor_only(diffuser_angle=0.0))
    assert np.ptp(flat.meshes[0].pos[:, 1]) == pytest.approx(Kit().floor.thickness, abs=1e-4) and flat.log['floor']['fences'] == 0
    low = P.generate(fit, floor_only(drop=0.03))
    assert low.meshes[0].pos[:, 1].min() - base.pos[:, 1].min() == pytest.approx(-0.03, abs=1e-4)
    long_ = P.generate(fit, floor_only(overhang=0.12))
    assert long_.meshes[0].pos[:, 2].min() * fit.front_sign - (base.pos[:, 2] * fit.front_sign).min() == pytest.approx(-0.10, abs=1e-3)
    for bad, why in ((dict(drop=0.5), 'closer than 4 cm'), (dict(diffuser_len=4.5), 'as long as the car')):
        r = P.generate(fit, floor_only(**bad))
        assert r.meshes == [] and why in r.problems[0]


def test_belly_scan_is_kept(fit):
    P.generate(fit, floor_only())
    t = time.perf_counter()
    P.generate(fit, floor_only(diffuser_angle=5.0))
    assert time.perf_counter() - t < 0.5, 'moving a slider must not rescan the underside'


def test_flat_floor_without_a_diffuser(fit, built):
    r = P.generate(fit, floor_only(rear='flat', diffuser_angle=14.0, strakes=6, width=0.5, overhang=0.12))
    log, a = r.log['floor'], r.anchors['floor']
    p = r.meshes[0].pos.astype('f8') * fit.rot
    assert r.problems == [] and a.angle == 0 and log['fences'] == 0 and a.extra['fences'] == 0
    assert np.ptp(p[:, 1]) == pytest.approx(Kit().floor.thickness, abs=1e-4), 'level from end to end'
    tail, end = fit.soup.lo[:, 2].min(), p[:, 2].min()
    assert tail + P.FLAT_SHORT - 1e-3 <= end < fit.rear_axle_z - 0.2, 'runs on past the rear axle, and stops short of the tail'
    above = lambda z: fit.soup.cast((0.0, fit.ground_y - 0.5, z), (0, 1, 0))
    assert above(end + 0.03)[0][1] - log['plate_top_y'] <= P.FLAT_COVER + 0.02, 'its end is tucked under the body'
    if end > tail + 0.15:
        gone = above(end - 0.12)
        assert gone is None or gone[0][1] - log['plate_top_y'] > P.FLAT_COVER, 'and it ends where the body lifts away'
    assert log['z_kick'] == pytest.approx(max(fit.rear_axle_z - fit.tyre_r, end + 0.1), abs=1e-3), 'narrow until clear of the rear tyres'
    assert log['diffuser_half_width'] == pytest.approx(built.log['floor']['diffuser_half_width'], abs=1e-6), 'full width: the diffuser\'s width setting is ignored'
    assert log['exit_height'] == pytest.approx(log['ground_clearance']) and clear_of_the_body(fit, r.meshes[0])
    assert len(p) < len(by_kind(built)['floor'].pos), 'no fences'
    ramped = built.anchors['floor']
    assert a.pos[1] == ramped.pos[1] and a.span * a.chord == pytest.approx(ramped.span * ramped.chord, rel=0.08)
    with pytest.raises(AssertionError, match='must be one of diffuser, flat'):
        P.generate(fit, floor_only(rear='stepped'))


# ------------------------------------------------------------------ splitter tunnels

def raised(fit, mesh, by=0.003):
    """The part of a tunnelled splitter's plate that is lifted clear of the plain plate's level."""
    plate = (mesh.pos.astype('f8') * fit.rot)[:13 * 121 * 2]    # its two skins; the air dam reaches into the bumper by design
    return plate, plate[plate[:, 1] > plate[:, 1].min() + Kit().splitter.thickness + by]


def under_the_bumper(fit, pts, level, tol=0.002):
    """Every third point is below whatever bodywork lies above `level`, the top of the plain plate there."""
    for x, y, z in pts[::3]:
        hit = fit.soup.cast((x, level + 1e-4, z), (0, 1, 0))
        if hit is None or hit[0][1] < y - tol:
            return False
    return True


def tunnelled(**settings):
    kit = Kit()
    kit.wing.enabled = kit.canards.enabled = False
    kit.splitter.underside = 'tunnels'
    for k, v in settings.items():
        setattr(kit.splitter, k, v)
    return kit


def test_tunnels_ramp_up_ahead_of_the_wheels(fit, built):
    plain = by_kind(built)['splitter']
    r = P.generate(fit, tunnelled(drop=0.06))
    log, a, m = r.log['splitter'], r.anchors['splitter'], r.meshes[0]
    p, q = m.pos.astype('f8') * fit.rot, Kit().splitter
    assert r.problems == [] and log['tunnel_rise'] == q.tunnel_rise, 'lowered 6 cm there is room for the full height'
    solid(r.meshes)
    low = p[:, 1].min()
    assert low - fit.ground_y == pytest.approx(log['ground_clearance'], abs=1e-4)
    plate, up = raised(fit, m)
    assert plate[:, 1].max() - low == pytest.approx(q.thickness + q.tunnel_rise, abs=1e-3)
    assert len(up) > 200 and under_the_bumper(fit, up, low + q.thickness), 'the tunnels stay under the bumper: nothing shows from outside'
    assert np.abs(up[:, 0]).min() > fit.half_track - 0.32 and up[:, 2].max() < plate[:, 2].max() - 0.08, 'ahead of the wheels, behind the lip'
    back = plate[plate[:, 2] < plate[:, 2].min() + 0.01]
    centre, outer = back[np.abs(back[:, 0]) < 0.3], back[np.abs(np.abs(back[:, 0]) - fit.half_track) < 0.25]
    assert np.ptp(centre[:, 1]) == pytest.approx(q.thickness, abs=1e-4), 'level between the tunnels'
    assert outer[:, 1].max() - low - q.thickness == pytest.approx(q.tunnel_rise, abs=2e-3), 'raised by the tunnel height ahead of each wheel'
    lip = plate[plate[:, 2] > plate[:, 2].max() - 0.05]
    assert np.ptp(lip[:, 1]) == pytest.approx(q.thickness, abs=1e-4), 'the leading edge stays level'
    assert np.abs(p[:, 0]).max() == pytest.approx(np.abs(plain.pos[:, 0]).max(), abs=1e-3) and p[:, 2].max() == pytest.approx(plain.pos[:, 2].max(), abs=1e-3), 'same outline as the plain plate'
    x = a.extra
    assert x['tunnel_rise'] == q.tunnel_rise and 0.15 < x['tunnel_share'] < 0.6 and x['clearance'] == pytest.approx(log['ground_clearance'])
    assert 0.1 < log['tunnel_width_each'] < 0.5 and P.TUNNEL_MIN <= log['tunnel_len_max'] <= P.TUNNEL_LEN + 1e-9


def test_tunnels_are_held_by_the_bumper(fit, built):
    r = P.generate(fit, tunnelled(tunnel_rise=0.10))
    rise = r.anchors['splitter'].extra['tunnel_rise']
    assert 0.01 <= rise < 0.10 and r.problems == [f'splitter: the tunnels are held to {rise * 100:.1f} cm by the bumper above them']
    plate, up = raised(fit, r.meshes[0])
    assert len(up) > 100 and under_the_bumper(fit, up, plate[:, 1].min() + Kit().splitter.thickness)
    lower = P.generate(fit, tunnelled(tunnel_rise=0.10, drop=0.05))
    assert rise + 0.03 < lower.anchors['splitter'].extra['tunnel_rise'] <= rise + 0.05 + 1e-3, 'lowering the plate opens up room above it'
    high = P.generate(fit, tunnelled(drop=-0.03))
    assert high.anchors['splitter'].extra is None and 'too close above the splitter' in high.problems[0] and len(high.meshes) == 1
    assert len(high.meshes[0].pos) == len(by_kind(built)['splitter'].pos), 'no room at all: the plain plate is made'


def test_plain_splitter_is_unchanged_by_the_tunnel_settings(fit, built):
    kit = Kit()
    kit.splitter.tunnel_rise = 0.09
    r = P.generate_part(fit, kit, 'splitter')
    assert np.array_equal(r.meshes[0].pos, by_kind(built)['splitter'].pos) and r.anchors['splitter'].extra is None
    with pytest.raises(AssertionError, match='must be one of plain, tunnels, cut'):
        P.generate(fit, tunnelled(underside='slots'))


def test_tunnels_cut_into_the_bumper_get_their_height_without_lowering(fit, built):
    held = P.generate(fit, tunnelled())
    r = P.generate(fit, tunnelled(underside='cut'))
    log, a, m = r.log['splitter'], r.anchors['splitter'], r.meshes[0]
    q = Kit().splitter
    assert r.problems == [] and log['tunnel_rise'] == q.tunnel_rise > 2 * held.log['splitter']['tunnel_rise']
    assert log['ground_clearance'] == pytest.approx(built.log['splitter']['ground_clearance']), 'the plate hangs no lower'
    solid(r.meshes)
    plain = by_kind(built)['splitter'].pos
    assert np.abs(m.pos[:, 0]).max() == pytest.approx(np.abs(plain[:, 0]).max(), abs=1e-3) and m.pos[:, 2].max() == pytest.approx(plain[:, 2].max(), abs=1e-3)
    plate, up = raised(fit, m)
    assert plate[:, 1].max() - plate[:, 1].min() == pytest.approx(q.thickness + q.tunnel_rise, abs=1e-3) and len(up) > 200
    # the raised plate is through the bumper's underside skin, and inside it: roofed over, and walled in ahead of it
    # and to the side everywhere but at its exit into the wheel arch
    level = plate[:, 1].min() + q.thickness
    skin = lambda x, z: fit.soup.cast((x, level + 1e-4, z), (0, 1, 0))[0][1]
    inside = np.array([p for p in up[::3] if p[1] > skin(p[0], p[2]) + 0.003])
    assert len(inside) > 20, 'this car has less room under its bumper than the tunnels take'
    exit_z = plate[:, 2].min()
    for x, y, z in inside[inside[:, 2] > exit_z + 0.05]:
        assert fit.soup.cast((x, y, z), (0, 1, 0)) is not None, 'roofed over'
        for d in ((0, 0, 1), (np.sign(x), 0, 0)):
            assert fit.soup.cast((x, y, z), d) is not None, f'open to the outside at {x:.2f}, {y:.2f}, {z:.2f}'
    assert a.extra['tunnel_rise'] == q.tunnel_rise and a.extra['tunnel_share'] == pytest.approx(held.anchors['splitter'].extra['tunnel_share'], rel=0.3)


def test_cut_tunnels_trade_width_for_height_only_when_it_pays(fit):
    tall = P.generate(fit, tunnelled(underside='cut', tunnel_rise=0.10))
    x6, x10 = (P.generate(fit, tunnelled(underside='cut', tunnel_rise=h)).anchors['splitter'].extra for h in (0.06, 0.10))
    assert x10['tunnel_rise'] >= x6['tunnel_rise'] and x10['tunnel_share'] * x10['tunnel_rise'] >= x6['tunnel_share'] * x6['tunnel_rise'] - 1e-9
    if x10['tunnel_rise'] < 0.10 - 1e-4:
        assert 'by the space inside the bumper' in tall.problems[0]
