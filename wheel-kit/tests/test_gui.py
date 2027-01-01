"""The window's work, checked without opening it: what it shows is what gets put on."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from acaero import model as AM
from acrhd import layers, pictures
from acrhd.paths import ac_root
from PySide6 import QtWidgets

from acwheels import build, gui, wheels

CAR = 'mby_bmw_e46_m3_rhd'


@pytest.fixture(scope='module')
def car(tmp_path_factory):
    """A copy of a real car as it came, whatever is on the installed one."""
    src = ac_root() / 'content' / 'cars' / CAR
    if not src.is_dir():
        pytest.skip(f'test car not found: {src}')
    dst = tmp_path_factory.mktemp('car') / CAR
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('skins', 'sfx', 'extension', 'texture', 'animations'))
    layers.restore(dst)
    return dst


def test_every_choice_has_a_name():
    assert set(gui.WHEEL_NAMES) == set(wheels.WHEELS) == set(wheels.FINISHES)
    assert set(gui.FINISH_NAMES) == {f for fs in wheels.FINISHES.values() for f in fs}


def test_guesses_the_bolt_circle(tmp_path):
    assert gui.guess_pcd(tmp_path) == .1143
    (tmp_path / 'ui').mkdir()
    for brand, pcd in (('BMW', .120), ('Porsche', .130), ('Nobody', .1143)):
        (tmp_path / 'ui/ui_car.json').write_text(json.dumps(dict(brand=brand)), 'utf-8')
        assert gui.guess_pcd(tmp_path) == pcd and pcd in gui.PCDS
    assert set(gui.BRAND_PCD.values()) <= set(gui.PCDS)


def test_shows_what_it_puts_on(car):
    c = gui.load_car(car)
    assert c.settings == dict(wheel='split_mesh', size=18, finish='gold', pcd=.120)
    stock = [d[0].copy() for d in c.own]
    want = dict(wheel='six_spoke', size=18, finish='bronze', pcd=.120)
    gui.wheel_draws(c, want)
    want['finish'] = 'white'                                    # repainted from the bronze one, and the same as made afresh
    shown, tex, lines = gui.wheel_draws(c, want)
    assert 'wheel_white.dds' in tex and 'wheel_bronze.dds' not in tex and len(lines) == 2
    assert all(np.array_equal(a, d[0]) for a, d in zip(stock, c.own, strict=True))      # the car's own are still there to go back to
    build.apply(car, want['wheel'], want['pcd'], want['size'], want['finish'], say=lambda *a: None)
    m = AM.read_model(AM.car_models(car, layers.below(car, 'wheels').files)[0])
    fitted = gui.draws(m, gui.is_wheel)
    key = lambda d: (d[2], len(d[0]), len(d[1]), round(float(d[0][:, 0].mean()), 3), round(float(d[0][:, 2].mean()), 3))
    for a, b in zip(sorted(shown, key=key), sorted(fitted, key=key), strict=True):
        assert a[2:5] == b[2:5] and np.array_equal(a[1], b[1]) and np.allclose(a[0], b[0], atol=2e-5)

    again = gui.load_car(car)                                   # opens on the wheels it carries, and still knows its own
    assert again.settings == want
    assert not any(d[2].startswith('wheel_') for d in again.own + again.body)
    assert build.revert(car)


def test_says_why_wheels_do_not_fit(car):
    c = gui.load_car(car)
    for axle in 'FR':
        f, seen = c.cache['space', axle, 18]
        c.cache['space', axle, 18] = build.replace(f, clear=.232), seen | dict(caliper_radius=.229)
    with pytest.raises(AssertionError, match='front caliper reaches 229.0 mm .* use --size 19'):
        gui.wheel_draws(c, c.settings)


@pytest.fixture
def window(tmp_path, monkeypatch):
    """The window, never shown, on a made-up car; and the cars it asks new preview pictures for."""
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    asked = []
    monkeypatch.setattr(pictures, 'update', lambda car: asked.append(car) or 'asked for pictures')
    win = gui.Window(True)
    win.car = SimpleNamespace(dir=tmp_path)
    yield win, asked
    win.deleteLater()
    app.processEvents()


def test_new_pictures_are_asked_for_only_when_ticked(window, tmp_path, monkeypatch):
    win, asked = window
    monkeypatch.setattr(win, 'sync', lambda: None)
    done = dict(wheel='six_spoke', finish='white', size=18, models=['car.kn5'])
    win.applied(done)
    win.reverted(True)
    assert not win.redraw.isChecked() and asked == []
    win.redraw.setChecked(True)
    win.applied(AssertionError('no room'))
    assert asked == []
    win.applied(done)
    assert asked == [tmp_path] and 'asked for pictures' in win.result.toPlainText()
    for kit_left in (False, True):                              # undone: only an aero kit left on still has to be drawn
        monkeypatch.setattr(layers, 'shows', lambda car, left=kit_left: left)
        win.reverted(True)
        assert len(asked) == 1 + kit_left
