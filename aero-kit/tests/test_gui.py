"""The editor's tables of settings, checked without opening a window."""
from dataclasses import fields
from types import SimpleNamespace

import pytest
from acrhd import layers, pictures
from PySide6 import QtWidgets

from acaero import gui
from acaero.gui import NAMES, SPEC
from acaero.kit import Kit


def drop_downs():
    return [(kind, name, values) for kind, (title, rows) in SPEC.items() for name, label, *rest in rows
            if len(rest) == 1 for values in rest]


def test_every_setting_shown_exists_on_its_part():
    for kind, (title, rows) in SPEC.items():
        have = {f.name for f in fields(getattr(Kit(), kind))}
        assert {name for name, *rest in rows} <= have, kind


def test_every_drop_down_has_its_own_label_for_each_value():
    """Two settings may use the same word: the wing's 'cut' endplate is not the splitter's 'cut' underside."""
    assert len(drop_downs()) == len(NAMES) and len({name for kind, name, values in drop_downs()}) == len(NAMES)
    for kind, name, values in drop_downs():
        labels = [NAMES[name][v] for v in values]
        assert set(NAMES[name]) == set(values) and len(set(labels)) == len(labels), name
    assert NAMES['endplate']['cut'] == 'Cut corner' and 'bumper' in NAMES['underside']['cut']


@pytest.fixture
def window(tmp_path, monkeypatch):
    """The window, never shown, on a made-up car; and the cars it asks new preview pictures for."""
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    asked = []
    monkeypatch.setattr(pictures, 'update', lambda car: asked.append(car) or 'asked for pictures')
    win = gui.Window(Kit(), tmp_path / 'build', True)
    win.car = SimpleNamespace(dir=tmp_path)
    yield win, asked
    win.deleteLater()
    app.processEvents()


def report(**kw):
    row = dict(kmh=200, down_kg=1, drag_n=1, front_pct=None)
    return dict(parts=['wing'], balance=dict(stock=[row], kit=[row]), stock_wing=dict(removed=False), **kw)


def test_new_pictures_are_asked_for_only_when_ticked_and_only_for_a_car_in_the_game(window, tmp_path):
    win, asked = window
    installed = tmp_path / 'car_aero'
    runs = ((tmp_path, report(in_place=True), None), (tmp_path / 'build', report(), installed))
    for r in runs:
        win.built(r)
    assert not win.redraw.isChecked() and asked == []
    win.redraw.setChecked(True)
    for r in runs:
        win.built(r)
        assert 'asked for pictures' in win.result.toPlainText()
    assert asked == [tmp_path, installed]
    win.built((tmp_path / 'build', report(), None))                         # only built, not in the game
    win.built((tmp_path / 'build', report(), AssertionError('not ours')))   # not installed
    win.built(AssertionError('no part fits'))
    assert asked == [tmp_path, installed]


@pytest.mark.parametrize('wheels_left', [False, True])
def test_undo_asks_for_pictures_only_if_something_still_shows(window, tmp_path, monkeypatch, wheels_left):
    win, asked = window
    monkeypatch.setattr(layers, 'shows', lambda car: wheels_left)
    win.reverted(True)
    assert asked == []
    win.redraw.setChecked(True)
    win.reverted(False)
    win.reverted(OSError('in use'))
    assert asked == []
    win.reverted(True)
    assert asked == [tmp_path] * wheels_left
