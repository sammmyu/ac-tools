"""Fitting to real cars from the install, on a copy; skipped when they are not there."""
import hashlib
import re
import shutil

import numpy as np
import pytest
from acaero import model as AM
from acrhd import layers
from acrhd.paths import ac_root

from acwheels import build, wheels

CARS = [('mby_bmw_e46_m3_rhd', 'split_mesh', .120), ('mby_bmw_e46_m3_rhd', 'six_spoke', .120), ('renault_sport_megane_rs_trophy_2012_rhd', 'ten_spoke', .1143)]


def digest(d):
    return {str(p.relative_to(d)): hashlib.sha1(p.read_bytes()).hexdigest() for p in sorted(d.rglob('*')) if p.is_file()}


@pytest.fixture(scope='module', params=CARS, ids=lambda c: c[1])
def fitted(request, tmp_path_factory):
    name, wheel, pcd = request.param
    src = ac_root() / 'content' / 'cars' / name
    if not src.is_dir():
        pytest.skip(f'test car not found: {src}')
    car = tmp_path_factory.mktemp('car') / name
    car.mkdir()
    orig, made = layers.originals(src), layers._manifest(src)[1] or dict(created=[])
    shutil.copytree(orig / 'data' if (orig / 'data').is_dir() else src / 'data', car / 'data')
    for p in src.glob('*.kn5'):
        if p.name not in made['created']:
            shutil.copy2(orig / p.name if (orig / p.name).is_file() else p, car / p.name)
    before = digest(car)
    report = build.apply(car, wheel, pcd, say=lambda *a: None)
    assert report['size'] == 18 and report['finish'] == wheels.FINISHES[wheel][0]
    return car, before, report


def corner_meshes(m, c):
    node = next(n for n, _, _ in m.root.walk() if n.name == f'WHEEL_{c}')
    return [(n, w) for n, w, _ in build._inside(node)]


def test_every_corner_carries_the_wheel(fitted):
    car, _, report = fitted
    for file in report['models']:
        m = AM.read_model(car / file)
        for c in build.CORNERS:
            got = [n for n, _ in corner_meshes(m, c)]
            ours = [n for n in got if n.name.startswith('WHEEL_')]
            assert ours and len(got) - len(ours) in (1, 2)      # only the tyre, and a disc where it turns with the wheel
            side = 1 if c[0] == 'L' else -1
            for n in ours:                                      # faces point the way their normals do
                t, p = n.idx.reshape(-1, 3), n.verts['pos']
                f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
                assert ((f * n.verts['nrm'][t[:, 0]]).sum(1) > 0).mean() > .97, n.name
            lip = max(float((n.verts['pos'][:, 0] * side).max()) for n in ours)
            assert lip == pytest.approx(report['axles'][c[1]]['lip'], abs=.001)


def test_clears_the_caliper(fitted):
    """The wheel as written, against the brakes as written: at every radius its nearest metal is further out."""
    car, _, report = fitted
    m = AM.read_model(car / next(iter(report['models'])))
    nodes = {n.name: (n, w) for n, w, _ in m.root.walk() if n.cls == 1}
    for c in build.CORNERS:
        side, (susp, sw), (_, ww) = 1 if c[0] == 'L' else -1, nodes[f'SUSP_{c}'], nodes[f'WHEEL_{c}']
        cal = build._profile([(n, w @ sw @ np.linalg.inv(ww)) for n, w, _ in build._inside(susp)], side)
        rim = build._profile([(n, w) for n, w in corner_meshes(m, c) if n.name.startswith('WHEEL_') and 'blur' not in n.name], side)
        for r in np.arange(.085, .2, .005):
            a, b = cal[abs(cal[:, 1] - r) < .0035, 0], rim[abs(rim[:, 1] - r) < .0035, 0]
            b = b[b > -.02] if r > .195 else b
            if len(a) and len(b):
                assert b.min() - a.max() > .002, (c, r)


def test_tyre_meets_the_rim(fitted):
    car, _, report = fitted
    for file in report['models']:
        m = AM.read_model(car / file)
        for c in build.CORNERS:
            tyre = build._profile([(n, w) for n, w in corner_meshes(m, c) if build.kind_of(m, n) == 'tyre'], 1)
            assert .19 < tyre[:, 1].min() < wheels.FLANGE_R and .31 < tyre[:, 1].max() < .34


def test_switches_to_the_blurred_disc(fitted):
    car, _, report = fitted
    wanted = re.findall(r'(?m)^NAME=(RIM_\w+)', (car / 'data/blurred_objects.ini').read_text('latin-1'))
    m = AM.read_model(car / next(iter(report['models'])))
    nodes = {n.name: n for n, _, _ in m.root.walk() if n.cls == 1}
    for name in wanted:
        assert nodes[name].children, f'{name} is empty'
    assert all(t.data[:4] == b'DDS ' for t in m.textures if t.name.startswith('wheel_'))


def test_comes_off_without_a_trace(fitted):
    car, before, _ = fitted
    assert digest(car) != before
    assert build.revert(car)
    assert digest(car) == before
