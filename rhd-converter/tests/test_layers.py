"""In-place changes kept as layers over one backup, on a made-up car folder: no game install is needed."""
import json

import pytest

from acrhd import acd, layers
from acrhd.layers import BACKUP, LEGACY, MANIFEST

CAR_INI = b'[HEADER]\r\nVERSION=1\r\n[BASIC]\r\nTOTALMASS=1680\r\n'
QUIET = dict(say=lambda *a: None)


def snapshot(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob('*') if p.is_file()}


def parts(state, settings, say):
    """Stands in for the parts tool: changes a data file and the car's showroom card."""
    state.files['car.ini'] = state.files['car.ini'].replace(b'1680', str(settings['mass']).encode())
    state.extra['ui/ui_car.json'] = state.read('ui/ui_car.json').replace(b'1605kg', b'%dkg' % (settings['mass'] - 75))
    return dict(mass=settings['mass'])


def aero(state, settings, say):
    """Stands in for acaero: rewrites the model, adds a data file and a file the car did not come with."""
    assert settings.get('fits', True), 'no part could be fitted'
    state.extra['body.kn5'] = state.original('body.kn5').read_bytes() + b'+wing%d' % settings['span']
    state.extra['aero_kit.json'] = json.dumps(settings).encode()
    state.files['aerokit_wing.lut'] = b'0|1\r\n'
    return dict(saw=state.files['car.ini'], card=state.read('ui/ui_car.json'))


@pytest.fixture(autouse=True)
def two_tools(monkeypatch):
    monkeypatch.setattr(layers, 'LAYERS', {'parts': parts, 'aero': aero})


@pytest.fixture(params=['folder', 'packed'])
def car(request, tmp_path):
    d = tmp_path / 'test_car'
    (d / 'ui').mkdir(parents=True)
    (d / 'body.kn5').write_bytes(b'model')
    (d / 'ui' / 'ui_car.json').write_bytes(b'{"specs": {"weight": "1605kg"}}')
    files = acd.Data({'car.ini': CAR_INI, 'aero.ini': b'[HEADER]\r\n'})
    if request.param == 'packed':
        acd.write_acd(d / 'data.acd', files, d.name)
    else:
        acd.save_data(d, files)
    return d, snapshot(d)


def test_a_layer_changes_the_car_and_keeps_what_it_replaced(car):
    d, before = car
    report = layers.apply(d, 'aero', dict(span=140), **QUIET)
    assert report['aero']['saw'] == CAR_INI
    assert (d / 'body.kn5').read_bytes() == b'model+wing140' and (d / BACKUP / 'body.kn5').read_bytes() == b'model'
    assert 'aerokit_wing.lut' in acd.load_data(d) and 'aerokit_wing.lut' not in acd.load_data(layers.originals(d), d.name)
    assert (d / 'data.acd').is_file() == ('data.acd' in before), 'a packed car stays packed, an unpacked one unpacked'
    assert layers.applied(d) == {'aero': dict(span=140)}
    assert snapshot(d)['ui/ui_car.json'] == before['ui/ui_car.json'], 'a file no layer wrote is left alone'


def test_restore_puts_back_every_byte(car):
    d, before = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    layers.apply(d, 'parts', dict(mass=1580), **QUIET)
    assert layers.restore(d) is True and snapshot(d) == before      # the file the kit added is gone too
    assert layers.restore(d) is False and layers.applied(d) == {}


@pytest.mark.parametrize('first', ['aero', 'parts'])
def test_two_tools_come_out_the_same_whichever_went_on_first(car, first):
    d, _ = car
    settings = dict(aero=dict(span=140), parts=dict(mass=1580))
    for name in (first, *(n for n in settings if n != first)):
        reports = layers.apply(d, name, settings[name], **QUIET)
    assert list(layers.applied(d)) == ['parts', 'aero']
    assert b'1580' in reports['aero']['saw'] and b'1505kg' in reports['aero']['card'], 'the aero is made for the car the parts leave'
    assert b'1580' in acd.load_data(d)['car.ini'] and (d / 'body.kn5').read_bytes() == b'model+wing140'
    assert json.loads((d / BACKUP / MANIFEST).read_text())['files'] == ['body.kn5', 'ui/ui_car.json']
    assert json.loads((d / BACKUP / MANIFEST).read_text())['created'] == ['aero_kit.json']


def test_changing_a_layer_starts_again_from_the_originals(car):
    d, _ = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    layers.apply(d, 'parts', dict(mass=1580), **QUIET)
    layers.apply(d, 'aero', dict(span=160), **QUIET)
    assert (d / 'body.kn5').read_bytes() == b'model+wing160' and (d / BACKUP / 'body.kn5').read_bytes() == b'model'
    assert layers.applied(d) == {'parts': dict(mass=1580), 'aero': dict(span=160)}


def test_taking_one_tool_off_leaves_the_other_on(car):
    d, before = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    layers.apply(d, 'parts', dict(mass=1580), **QUIET)
    assert layers.remove(d, 'aero', **QUIET) is True and layers.applied(d) == {'parts': dict(mass=1580)}
    now = snapshot(d)
    assert now['body.kn5'] == b'model' and 'aero_kit.json' not in now and not (d / BACKUP / 'body.kn5').exists()
    assert b'1580' in acd.load_data(d)['car.ini'] and b'1505kg' in now['ui/ui_car.json']
    assert layers.remove(d, 'aero', **QUIET) is False, 'it is not there to take off twice'
    assert layers.remove(d, 'parts', **QUIET) is True and snapshot(d) == before


def test_a_layer_that_cannot_be_made_leaves_the_car_as_it_was(car):
    d, _ = car
    layers.apply(d, 'parts', dict(mass=1580), **QUIET)
    with_parts = snapshot(d)
    with pytest.raises(AssertionError, match='no part could be fitted'):
        layers.apply(d, 'aero', dict(span=140, fits=False), **QUIET)
    assert snapshot(d) == with_parts


def test_a_backup_that_was_never_finished_is_not_trusted(car):
    d, before = car
    (d / BACKUP).mkdir()
    (d / BACKUP / 'body.kn5').write_bytes(b'junk')      # as if interrupted before the manifest was written
    assert layers.originals(d) == d and layers.applied(d) == {}
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    assert (d / BACKUP / 'body.kn5').read_bytes() == b'model'
    assert layers.restore(d) and snapshot(d) == before


def test_a_backup_acaero_made_on_its_own_is_one_aero_layer(car):
    d, before = car
    old = d / LEGACY
    old.mkdir()
    (old / 'body.kn5').write_bytes(b'model')
    packed = (d / 'data.acd').is_file()
    (d / ('data.acd' if packed else 'data')).rename(old / ('data.acd' if packed else 'data'))
    files = acd.load_data(old, d.name)
    (old / MANIFEST).write_text(json.dumps(dict(models=['body.kn5'], packed=packed, folder=not packed, kit=dict(span=120))))
    (d / 'body.kn5').write_bytes(b'model+wing120')
    files['aerokit_wing.lut'] = b'0|1\r\n'
    acd.write_acd(d / 'data.acd', files, d.name) if packed else acd.save_data(d, files)

    assert layers.originals(d) == old and layers.applied(d) == {'aero': dict(span=120)}
    layers.apply(d, 'parts', dict(mass=1580), **QUIET)           # the kit is made again alongside it
    assert not old.exists() and layers.applied(d) == {'parts': dict(mass=1580), 'aero': dict(span=120)}
    assert (d / 'body.kn5').read_bytes() == b'model+wing120'
    assert layers.restore(d) and snapshot(d) == before


def test_a_copy_of_a_changed_car_can_be_made_as_the_car_came(car, tmp_path):
    d, before = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    layers.apply(d, 'parts', dict(mass=1580), **QUIET)
    copy = tmp_path / 'copy'
    copy.mkdir()
    for rel, data in snapshot(d).items():
        if not rel.startswith((BACKUP, 'data')):
            (copy / rel).parent.mkdir(parents=True, exist_ok=True)
            (copy / rel).write_bytes(data)
    layers.unchange(d, copy)
    assert snapshot(copy) == {k: v for k, v in before.items() if not k.startswith('data')}


def test_a_layer_nobody_knows_is_refused(car):
    d, before = car
    with pytest.raises(AssertionError, match='unknown layer'):
        layers.apply(d, 'paint', {}, **QUIET)
    assert snapshot(d) == before


def test_a_layer_whose_tool_is_missing_stops_the_car_being_remade(car, monkeypatch):
    d, _ = car
    layers.apply(d, 'aero', dict(span=140), **QUIET)
    with_kit = snapshot(d)
    monkeypatch.setitem(layers.LAYERS, 'aero', 'no_such_tool.build:replay')
    with pytest.raises(AssertionError, match='no_such_tool, the tool that makes them, is not installed'):
        layers.apply(d, 'parts', dict(mass=1580), **QUIET)
    assert snapshot(d) == with_kit
    assert layers.restore(d), 'putting the originals back needs no tool at all'


def test_below_shows_the_car_without_a_layer_and_writes_nothing(car):
    d, _ = car
    layers.apply(d, 'parts', dict(mass=1500), **QUIET)
    layers.apply(d, 'aero', dict(span=3), **QUIET)
    was = snapshot(d)
    state = layers.below(d, 'aero')
    assert b'TOTALMASS=1500' in state.files['car.ini'] and state.read('body.kn5') == b'model'
    assert b'TOTALMASS=1680' in layers.below(d, 'parts').files['car.ini']
    assert snapshot(d) == was
