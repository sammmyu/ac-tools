"""Preview pictures of a car changed in place: drawn again on request, and put back by undo. Content Manager is
played by the test: no game install is needed."""
import pytest
from test_layers import QUIET, aero, parts, snapshot

from acrhd import acd, layers, pictures

CARD = b'{"specs": {"weight": "1605kg"}}'


def wheels(state, settings, say):
    state.extra['rim.dds'] = b'rim'


@pytest.fixture
def car(tmp_path, monkeypatch):
    """A car in a made-up game folder, with one skin that has a picture and one that has none."""
    monkeypatch.setenv('AC_ROOT', str(tmp_path))
    monkeypatch.setattr(layers, 'LAYERS', {'parts': parts, 'aero': aero, 'wheels': wheels})
    monkeypatch.setattr(pictures, 'has_content_manager', lambda: True)
    d = tmp_path / 'content' / 'cars' / 'test car'
    for rel, data in {'body.kn5': b'model', 'ui/ui_car.json': CARD, 'skins/red/preview.jpg': b'red', 'skins/blue/skin.ini': b''}.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(data)
    acd.save_data(d, acd.Data({'car.ini': b'[BASIC]\r\nTOTALMASS=1680\r\n'}))
    asked = []

    def content_manager(url):
        asked.append(url)
        for skin in (d / 'skins').iterdir():
            (skin / 'preview.jpg').write_bytes(b'%s drawn %d' % (skin.name.encode(), len(asked)))
    monkeypatch.setattr(pictures, 'open_link', content_manager)
    return d, asked


def shown(d):
    return {p.parent.name: p.read_bytes() for p in d.glob('skins/*/preview.jpg')}


def test_undo_puts_the_old_pictures_back(car):
    d, asked = car
    before = snapshot(d)
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    assert pictures.update(d) == pictures.SENT and asked == ['acmanager://tool/update-car-preview?car=test%20car&preset=Kunos']
    assert shown(d) == dict(red=b'red drawn 1', blue=b'blue drawn 1')
    assert layers.remove(d, 'aero', **QUIET) and snapshot(d) == before      # the picture a skin never had is gone again


def test_drawing_twice_still_keeps_the_first_ones(car):
    d, _ = car
    before = snapshot(d)
    for span in (140, 160):
        layers.apply(d, 'aero', dict(span=span), **QUIET)
        pictures.update(d)
    assert shown(d)['red'] == b'red drawn 2'
    assert layers.restore(d) and snapshot(d) == before


def test_another_tool_leaves_the_new_pictures_and_the_kept_ones_alone(car):
    d, _ = car
    before = snapshot(d)
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    pictures.update(d)
    layers.apply(d, 'parts', dict(mass=1580), **QUIET)
    layers.apply(d, 'wheels', {}, **QUIET)
    assert shown(d) == dict(red=b'red drawn 1', blue=b'blue drawn 1')
    layers.remove(d, 'aero', **QUIET)
    assert layers.shows(d) and shown(d)['red'] == b'red drawn 1', 'the wheels are still on'
    layers.remove(d, 'wheels', **QUIET)
    assert not layers.shows(d) and shown(d) == dict(red=b'red'), 'only parts are left, and those do not show'
    assert layers.remove(d, 'parts', **QUIET) and snapshot(d) == before


def test_a_change_without_new_pictures_touches_none(car):
    d, _ = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    (d / 'skins/red/preview.jpg').write_bytes(b'my own')
    layers.apply(d, 'aero', dict(span=150), **QUIET)
    assert layers.restore(d) and shown(d) == dict(red=b'my own')


def test_a_skin_deleted_since_stays_deleted(car):
    d, _ = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    pictures.update(d)
    (d / 'skins/red/preview.jpg').unlink()
    (d / 'skins/red').rmdir()
    layers.apply(d, 'aero', dict(span=150), **QUIET)
    assert layers.restore(d) and not (d / 'skins/red').exists()


def test_a_new_car_made_from_it_gets_the_cars_own_pictures(car, tmp_path):
    d, _ = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    pictures.update(d)
    copy = tmp_path / 'copy'
    for rel, data in snapshot(d).items():
        if not rel.startswith((layers.BACKUP, 'data')):
            (copy / rel).parent.mkdir(parents=True, exist_ok=True)
            (copy / rel).write_bytes(data)
    layers.unchange(d, copy)
    assert shown(copy) == dict(red=b'red')


def test_a_new_car_is_drawn_without_a_backup(car):
    d, asked = car
    assert pictures.update(d) == pictures.SENT and len(asked) == 1 and not (d / layers.BACKUP).exists()


def test_says_why_it_cannot_and_leaves_everything_as_it_was(car, tmp_path, monkeypatch):
    d, asked = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    was = snapshot(d)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    assert 'not in the game' in pictures.update(elsewhere)
    monkeypatch.setattr(pictures, 'has_content_manager', lambda: False)
    assert 'Content Manager is not set up' in pictures.update(d)
    assert not asked and snapshot(d) == was
