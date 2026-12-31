"""A build as a new car and on the car folder itself, on the made-up car; then on a real one where the game is installed."""
import json

import pytest
from acrhd import acd, layers

from acparts import build as B
from acparts.car import Car, facts, ini, text
from acparts.parts import Build

from conftest import make_car, snapshot

QUIET = dict(say=lambda *a: None)
CLUB = Build(coilovers=dict(part='clubsport'), anti_roll_bars=dict(part='street', holes=[None, 1]), tyres=['yokohama-advan-a052'],
             weight='clubsport', power=5)


@pytest.fixture(params=['folder', 'packed'])
def car(request, tmp_path):
    d = make_car(tmp_path / 'cars' / 'bmw_m3_e92_s1', packed=request.param == 'packed')
    return d, snapshot(d)


def test_a_new_car_is_built_beside_the_source_and_the_source_is_not_touched(car, tmp_path):
    src, before = car
    dst, report = B.build(src, CLUB, tmp_path / 'build', **QUIET)
    assert dst.name == 'bmw_m3_e92_s1_tuned' and (dst / B.MARKER).is_file() and snapshot(src) == before
    assert not (dst / 'data.acd').exists(), 'a packed file is keyed to the folder name, so the new car ships unpacked'
    new = acd.load_data(dst)
    assert facts(new)['mass'] == 1504 and b'SCREEN_NAME=Test Car Tuned' in new['car.ini']
    ui = json.loads((dst / 'ui/ui_car.json').read_text())
    assert ui['name'] == 'Test Car Tuned' and ui['parent'] == 'bmw_m3_e92_s1' and ui['specs']['bhp'] == '420bhp'
    assert (dst / 'ui/upgrade.png').is_file() and Build.load(dst / 'parts_build.json') == CLUB
    saved = json.loads((tmp_path / 'build' / 'bmw_m3_e92_s1_tuned.report.json').read_text())
    assert saved['parts']['coilovers']['basis']['kind'] == 'real kit' and saved['output'] == dst.name
    assert 'Clubsport coilovers' in B.describe(report) and 'front wheel rate' in B.summary(report)
    assert 'rear: 7 to 9.45 N/mm on hole 2 of 2' in B.describe(report) and 'roll stiffness at the front' in B.summary(report)


def test_a_built_car_knows_its_original_and_the_build_it_was_made_from(car, tmp_path):
    src, _ = car
    assert B.built_from(src) is None, 'a car this tool did not build'
    dst, _ = B.build(src, CLUB, tmp_path / 'build', **QUIET)
    assert B.built_from(dst) == ('bmw_m3_e92_s1', None, CLUB), 'in the build folder its original is not beside it'
    assert B.built_from(dst, [tmp_path / 'nowhere', src.parent]) == ('bmw_m3_e92_s1', src, CLUB), 'but is found where it is looked for'
    installed = B.install(dst, src.parent)
    assert B.built_from(installed) == ('bmw_m3_e92_s1', src, CLUB), 'installed, it sits beside it'
    copy = installed.with_name(installed.name + '_rhd')
    installed.rename(copy)
    assert B.built_from(copy) is None, 'a copy another tool made of it is a different car'


def test_a_folder_this_tool_did_not_make_is_never_replaced(car, tmp_path):
    src, _ = car
    (tmp_path / 'build' / 'bmw_m3_e92_s1_tuned').mkdir(parents=True)
    with pytest.raises(AssertionError, match='refusing'):
        B.build(src, CLUB, tmp_path / 'build', **QUIET)
    with pytest.raises(AssertionError, match='nothing is chosen'):
        B.build(src, Build(), tmp_path / 'build', **QUIET)


def test_parts_go_on_the_car_itself_and_come_off_leaving_it_as_it_came(car):
    d, before = car
    _, report = B.apply_in_place(d, CLUB, **QUIET)
    assert report['in_place'] and B.applied_build(d) == CLUB
    assert facts(acd.load_data(d))['mass'] == 1504 and facts(B.load_source(d))['mass'] == 1600
    assert (d / 'data.acd').is_file() == ('data.acd' in before), 'a packed car stays packed'
    assert b'"weight": "1429kg"' in (d / 'ui/ui_car.json').read_bytes()
    assert B.revert(d) and snapshot(d) == before
    assert not B.revert(d) and B.applied_build(d) is None


def test_changing_the_build_starts_again_from_the_car_as_it_came(car):
    d, before = car
    B.apply_in_place(d, CLUB, **QUIET)
    B.apply_in_place(d, Build(weight='gutted'), **QUIET)
    new = acd.load_data(d)
    assert facts(new)['mass'] == 1392, '13% of the original 1600, not of the clubsport car'
    assert Car.read(new).front.rate == 60000 and 'FRONT_2' not in ini(text(new, 'tyres.ini'))
    B.apply_in_place(d, Build(), **QUIET)
    assert snapshot(d) == before, 'a build with nothing in it is the car as it came'


def test_parts_and_another_tools_changes_share_the_car(car, monkeypatch):
    def aero(state, settings, say):
        """Stands in for acaero: it must see the car with the parts already on."""
        state.files['aero_seen.txt'] = b'%d' % facts(state.files)['mass']
        return {}
    monkeypatch.setattr(layers, 'LAYERS', {'parts': B.replay, 'aero': aero})
    d, before = car
    layers.apply(d, 'aero', {}, **QUIET)
    B.apply_in_place(d, CLUB, **QUIET)
    assert acd.load_data(d)['aero_seen.txt'] == b'1504' and list(layers.applied(d)) == ['parts', 'aero']
    assert B.revert(d) and acd.load_data(d)['aero_seen.txt'] == b'1600' and B.applied_build(d) is None
    layers.remove(d, 'aero', **QUIET)
    assert snapshot(d) == before


def test_the_shared_backup_knows_where_this_tool_lives():
    assert layers._function('parts') is B.replay


# ---------------------------------------------------------------- a real car

def test_a_real_car_takes_every_part(real_car, tmp_path):
    before = snapshot(real_car / 'ui')
    build = Build(coilovers=dict(part='track', ride_height_mm=[-10, -10]), tyres=['yokohama-advan-a052', 'yokohama-advan-neova-ad09'],
                  anti_roll_bars=dict(part='track', holes=[1, 2]), brake_pads='track', brake_kit='six-four',
                  weight='gutted', power=15)
    dst, report = B.build(real_car, build, tmp_path, **QUIET)
    a, b = report['before'], report['after']
    assert b['mass'] == round(a['mass'] * 0.87) and b['power_kw'] == pytest.approx(a['power_kw'] * 1.15, rel=1e-3)
    assert b['compounds'][-2:] == ['Yokohama Advan A052', 'Yokohama Advan Neova AD09']
    assert b['arb']['rear'] == pytest.approx(1.92 * a['arb']['rear'], rel=0.01) and b['arb']['front'] > 1.7 * a['arb']['front']
    assert b['front']['height_mm'] == pytest.approx(a['front']['height_mm'] - 10, abs=0.1)
    assert b['brakes']['front'] == pytest.approx(a['brakes']['front'] * 1.15 * 0.9305, rel=2e-3), 'track pads, less what the kit gives up'
    assert b['brakes']['rear'] == pytest.approx(a['brakes']['rear'] * 1.15 * 0.9737, rel=2e-3) and b['brakes']['share'] < a['brakes']['share']
    assert facts(acd.load_data(dst)) == json.loads(json.dumps(b)), 'the car on disk is the one the report describes'
    assert snapshot(real_car / 'ui') == before
