"""What each part does to a car's data, on the made-up car."""
import math

import pytest

from acparts import catalogue, sizes
from acparts.car import Car, bars, brakes, compounds, facts, grip, ini, num, pit_entry, table, text
from acparts.parts import Build, apply, brake_reach, card, default_clicks

from conftest import BRAKES, CARD, SEMIS, SETUP, STREET, TYRES_HEAD, data

E92, OTHER = 'bmw_m3_e92_s1', 'some_car'     # a car the catalogue has real springs for, and one it has never heard of
CAT = catalogue.load()


def fit(files, name=E92, **build):
    return apply(files, Build(**build), CAT, name)


def changed(a, b):
    return sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))


def ratio(axle, key):
    """A damper setting as a share of critical damping."""
    return axle.damping[key] / (2 * math.sqrt(axle.rate * axle.sprung))


# ---------------------------------------------------------------- the build

def test_an_empty_build_changes_nothing(files):
    out, report = fit(files)
    assert out == files and report['parts'] == {} and Build().empty


def test_the_car_passed_in_is_left_alone_and_the_same_build_gives_the_same_car(files):
    was = dict(files)
    build = dict(coilovers=dict(part='clubsport'), tyres=['yokohama-advan-a052'], weight='gutted', power=10)
    first, _ = fit(files, **build)
    assert dict(files) == was
    assert fit(files, **build)[0] == first


def test_a_build_survives_saving(tmp_path):
    b = Build(coilovers=dict(part='track', ride_height_mm=[-10, -5], clicks=dict(rebound=14), springs_n_mm=[150, None]), tyres=['yokohama-advan-neova-ad09'],
              anti_roll_bars=dict(part='track', holes=[None, 2]),
              weight='clubsport', power=7.5, suffix='cs')
    b.save(tmp_path / 'b.json')
    assert Build.load(tmp_path / 'b.json') == b
    with pytest.raises(AssertionError, match='unknown build settings'):
        Build.from_dict(dict(wheels='big'))


# ---------------------------------------------------------------- weight

@pytest.mark.parametrize('level, mass', [('clubsport', 1504), ('gutted', 1392)])
def test_a_weight_level_takes_a_share_of_the_cars_mass(files, level, mass):
    out, report = fit(files, weight=level)
    assert changed(files, out) == ['car.ini']
    assert facts(out)['mass'] == mass and report['parts']['weight']['change_kg'] == mass - 1600
    assert b'; total vehicle weight' in out['car.ini'], 'the comment on the line stays'


# ---------------------------------------------------------------- power

def test_power_scales_the_whole_torque_curve_and_uprates_the_clutch(files):
    out, report = fit(files, power=20)
    assert changed(files, out) == ['drivetrain.ini', 'power.lut']
    assert facts(out)['torque_nm'] == pytest.approx(340 * 1.2) and facts(out)['power_rpm'] == facts(files)['power_rpm']
    assert num(ini(text(out, 'drivetrain.ini'))['CLUTCH']['MAX_TORQUE']) == 540 == report['parts']['power']['clutch_nm']


def test_a_detuned_car_keeps_its_clutch(files):
    out, _ = fit(files, power=-10)
    assert changed(files, out) == ['power.lut'] and facts(out)['torque_nm'] == pytest.approx(306)


def test_power_outside_the_catalogues_range_is_refused(files):
    with pytest.raises(AssertionError, match='outside'):
        fit(files, power=80)


# ---------------------------------------------------------------- tyres

def test_a_tyre_is_added_as_a_new_compound_and_the_car_starts_on_it(files):
    out, report = fit(files, tyres=['yokohama-advan-neova-ad09', 'yokohama-advan-a052'])
    t = text(out, 'tyres.ini')
    assert [c['name'] for c in compounds(t)] == ['Street', 'Semislicks', 'Yokohama Advan Neova AD09', 'Yokohama Advan A052']
    assert facts(out)['default_compound'] == 2, 'the first tyre of the build'
    for sec in ('FRONT_2', 'REAR_2', 'THERMAL_FRONT_2', 'THERMAL_REAR_2', 'FRONT_3', 'THERMAL_REAR_3'):
        assert sec in ini(t)
    old = text(files, 'tyres.ini')
    assert t.startswith(old.replace('INDEX=1', 'INDEX=2').rstrip('\r\n')), 'the compounds the car came with are untouched'
    assert [x['made_from'] for x in report['parts']['tyres']] == ['Semislicks', 'Semislicks']
    assert report['parts']['tyres'][0]['sizes'] == dict(front='245/40R18', rear='265/40R18')


def test_a_tyres_grip_is_its_reference_compound_scaled_by_the_published_gap(files):
    out, _ = fit(files, tyres=['yokohama-advan-neova-ad09'])
    new, ref = ini(text(out, 'tyres.ini'))['REAR_2'], ini(text(files, 'tyres.ini'))['REAR_1']
    for key in ('DY0', 'DY1', 'DX0', 'DX1', 'DY_REF', 'DX_REF'):
        assert num(new[key]) == pytest.approx(0.98 * num(ref[key]), rel=2e-3), key
    assert new['WIDTH'] == ref['WIDTH'] and new['LS_EXPY'] == ref['LS_EXPY'], 'everything but grip is the car\'s own'


def test_a_car_with_only_a_street_compound_gets_the_tyre_scaled_up_from_that():
    files = data(tyres=TYRES_HEAD.replace('INDEX=1', 'INDEX=0') + STREET)
    out, report = fit(files, name=OTHER, tyres=['yokohama-advan-a052'])
    assert report['parts']['tyres'][0]['made_from'] == 'Street'
    assert num(ini(text(out, 'tyres.ini'))['FRONT_1']['DY_REF']) == pytest.approx(1.23 / 0.955, rel=2e-3)


def test_a_car_whose_compounds_the_catalogue_cannot_place_is_refused():
    files = data(tyres=TYRES_HEAD + STREET.replace('NAME=Street', 'NAME=Vintage 60s'))
    with pytest.raises(AssertionError, match='Vintage 60s'):
        fit(files, name=OTHER, tyres=['yokohama-advan-a052'])


def test_a_tyre_that_goes_off_when_hot_and_wears_fast_gets_its_own_tables(files):
    out, _ = fit(files, tyres=['yokohama-advan-a052'])
    new = ini(text(out, 'tyres.ini'))
    assert new['FRONT_2']['WEAR_CURVE'] == 'a52_wear_front.lut' and new['THERMAL_REAR_2']['PERFORMANCE_CURVE'] == 'a52_heat_rear.lut'
    heat = dict(tuple(map(float, r.split('|'))) for r in text(out, 'a52_heat_front.lut').split())
    assert heat[95] == 1.0 and heat[115] == pytest.approx(0.964 - 0.034, abs=2e-3) and heat[140] == pytest.approx(0.95 - 0.034)
    wear = [tuple(map(float, r.split('|'))) for r in text(out, 'a52_wear_rear.lut').split()]
    assert wear[2] == (pytest.approx(25 / 1.5, abs=1e-3), 80), 'the same wear in fewer kilometres'
    steady, _ = fit(files, tyres=['yokohama-advan-neova-ad09'])
    assert changed(files, steady) == ['tyres.ini'], 'a tyre that is steady and wears as the car\'s own needs no tables'


def test_a_tyre_not_made_in_the_cars_size_is_fitted_with_a_note():
    files = data(tyres=(TYRES_HEAD + STREET + SEMIS).replace('WIDTH=0.245', 'WIDTH=0.205'))
    _, report = fit(files, tyres=['yokohama-advan-a052'])
    assert report['parts']['tyres'][0]['sizes'] == dict(front=None, rear='265/40R18')
    assert 'not listed in this car\'s tyre size on front' in report['notes'][0]


@pytest.mark.parametrize('was, now', [(50, 75), (90, 90)])
def test_warmers_too_cool_for_the_new_tyre_are_raised_to_where_it_grips_best(was, now):
    head = TYRES_HEAD + f'[ADDITIONAL1]\nBLANKETS_TEMP={was}\n\n'
    out, report = fit(data(tyres=head + STREET + SEMIS), tyres=['yokohama-advan-a052'])
    assert num(ini(text(out, 'tyres.ini'))['ADDITIONAL1']['BLANKETS_TEMP']) == now
    assert any('warmers' in n for n in report['notes']) == (was != now)


def test_a_car_that_does_not_set_its_warmers_is_left_to_the_game(files):
    out, _ = fit(files, tyres=['yokohama-advan-a052'])
    assert 'ADDITIONAL1' not in ini(text(out, 'tyres.ini'))


def test_a_tyre_gets_its_own_pressures_and_is_as_stiff_at_any_one_pressure_as_before():
    own = 'NAME=Semislicks\nRATE=400000\nPRESSURE_STATIC=33\nPRESSURE_SPRING_GAIN=12000\nPRESSURE_IDEAL=40'
    files = data(tyres=TYRES_HEAD + STREET + SEMIS.replace('NAME=Semislicks', own))
    out, report = fit(files, tyres=['yokohama-advan-a052'])
    new = ini(text(out, 'tyres.ini'))
    for sec in ('FRONT', 'REAR'):
        x = new[f'{sec}_2']
        assert (num(x['PRESSURE_IDEAL']), num(x['PRESSURE_STATIC'])) == (31, 24)
        assert num(x['RATE']) + (31 - 24) * 12000 == 400000 + (31 - 33) * 12000
        assert new[f'{sec}_1']['PRESSURE_IDEAL'] == '40', 'the tyre the car came with is untouched'
    assert any('24 psi front' in n for n in report['notes'])


def test_pressures_that_make_no_sense_are_left_alone():
    own = 'NAME=Semislicks\nRATE=300000\nPRESSURE_STATIC=35\nPRESSURE_SPRING_GAIN=10000\nPRESSURE_IDEAL=2'
    out, _ = fit(data(tyres=TYRES_HEAD + STREET + SEMIS.replace('NAME=Semislicks', own)), tyres=['yokohama-advan-a052'])
    x = ini(text(out, 'tyres.ini'))['FRONT_2']
    assert (x['PRESSURE_IDEAL'], x['PRESSURE_STATIC'], x['RATE']) == ('2', '35', '300000')


E46 = 'mby_bmw_e46_m3'


def patch_tyres(dy='dy.lut'):
    """A car built for the patch: one named tyre, its grip in tables of grip against load, and a second heat model."""
    t = TYRES_HEAD.replace('INDEX=1', 'INDEX=0') + STREET.replace('NAME=Street', 'NAME=Kumho Ecsta')
    t = t.replace('DX_REF=1.25', f'DX_REF=1.25\nDX_CURVE=dx.lut\nDY_CURVE={dy}')
    t += '[THERMAL2_FRONT]\nCARCASS_ROLLING_K=0.25\n\n[THERMAL2_REAR]\nCARCASS_ROLLING_K=0.26'
    return data(tyres=t, **{'dy.lut': '0\t|\t1.5160\n3000\t|\t1.3288\n', 'dx.lut': '0|1.6\n3000|1.5\n'})


def test_a_tyre_that_reads_its_grip_from_tables_gets_its_own_scaled_ones():
    files = patch_tyres()
    out, report = fit(files, name=E46, tyres=['yokohama-advan-a052'])
    new, done = ini(text(out, 'tyres.ini')), report['parts']['tyres'][0]
    assert done['made_from'] == 'Kumho Ecsta' and done['grip_factor'] == pytest.approx(1 / 0.99)
    for axle, sec in (('front', 'FRONT_1'), ('rear', 'REAR_1')):
        assert new[sec]['DY_CURVE'] == f'a52_dy_{axle}.lut' and new[sec]['DX_CURVE'] == f'a52_dx_{axle}.lut'
        assert table(text(out, f'a52_dy_{axle}.lut')) == [(0, pytest.approx(1.5160 / 0.99, abs=1e-5)), (3000, pytest.approx(1.3288 / 0.99, abs=1e-5))]
    assert new['FRONT']['DY_CURVE'] == 'dy.lut' and out['dy.lut'] == files['dy.lut'], 'the tyre the car came with is untouched'
    assert done['sizes'] == dict(front=None, rear='255/40R18'), 'from the real sizes, not the tread widths in the data'


def test_a_car_on_the_patchs_heat_model_moves_to_the_games_semi_slick_one():
    files = patch_tyres()
    files['tyres.ini'] = text(files, 'tyres.ini').replace('[FRONT]', '[_EXTENSION]\r\nPRACTICAL_TEMP_RATIO=0.4\r\nLATERAL_RAYS=4\r\n\r\n'
                                                          '[THERMAL_MODEL]\r\nVERSION=2\r\n\r\n[FRONT]', 1).encode('latin-1')
    out, report = fit(files, name=E46, tyres=['yokohama-advan-a052', 'yokohama-advan-neova-ad09'])
    new = ini(text(out, 'tyres.ini'))
    assert not [s for s in new if s.startswith('THERMAL2') or s == 'THERMAL_MODEL'] and new['_EXTENSION'] == {'LATERAL_RAYS': '4'}
    for s in ('', '_1', '_2'):      # the model is one for the whole file, so the car's own tyre moves with it
        assert (new[f'THERMAL_FRONT{s}']['FRICTION_K'], new[f'THERMAL_REAR{s}']['COOL_FACTOR']) == ('0.05200', '2.54')
    assert new['THERMAL_FRONT']['PERFORMANCE_CURVE'].startswith('tcurve_street.lut'), 'its grip against temperature stays its own'
    a052, ad09 = (dict(table(text(out, new[f'THERMAL_REAR_{n}']['PERFORMANCE_CURVE']))) for n in (1, 2))
    assert a052[75] == a052[95] == ad09[75] == 1 and a052[140] == pytest.approx(0.95 - 0.034) and ad09[140] == 0.95
    assert any('semi-slicks' in n for n in report['notes'])


def test_a_size_alone_leaves_the_heat_model_be():
    out, _ = fit(patch_tyres(), name=E46, tyre_size=dict(front='245/40R18'))
    new = ini(text(out, 'tyres.ini'))
    assert new['THERMAL2_FRONT_1'] == new['THERMAL2_FRONT'] and new['THERMAL_FRONT_1'] == new['THERMAL_FRONT']


def test_a_grip_table_written_in_the_ini_itself_is_scaled_there():
    out, _ = fit(patch_tyres('(0=2.0|3000=1.5)'), name=E46, tyres=['yokohama-advan-neova-ad09'])
    assert ini(text(out, 'tyres.ini'))['FRONT_1']['DY_CURVE'] == '(0=1.9798|3000=1.48485)'
    assert 'ad9_dy_front.lut' not in out


# ---------------------------------------------------------------- tyre sizes

@pytest.mark.parametrize('typed, text, diameter', [
    ('265/35R18', '265/35R18', 642.7), (' 265/35 zr 18 ', '265/35R18', 642.7), ('265 35 18', '265/35R18', 642.7),
    ('265-35-18', '265/35R18', 642.7), ('265/645R18', '265/645R18', 645)])
def test_a_size_is_read_however_it_is_typed(typed, text, diameter):
    s = sizes.parse(typed)
    assert (s.text, s.width, s.rim) == (text, 265, 18) and s.diameter == pytest.approx(diameter)


@pytest.mark.parametrize('typed', ['wide', '265', '265/35', '26/35R18', '265/35R99', '265/99R24', '265/300R18', '265/35R18 x'])
def test_what_is_not_a_size_is_refused_with_how_to_write_one(files, typed):
    with pytest.raises(AssertionError, match='265/35R18'):
        fit(files, tyre_size=dict(front=typed))


def test_a_wider_tyre_grips_as_the_narrower_one_did_at_a_smaller_load(files):
    out, report = fit(files, tyres=['yokohama-advan-neova-ad09'], tyre_size=dict(front='295/30R19'))
    plain, _ = fit(files, tyres=['yokohama-advan-neova-ad09'])
    new, was = (ini(text(f, 'tyres.ini')) for f in (out, plain))
    carries = (295 / 245) ** sizes.WIDTH_LOAD
    for way in 'YX':
        for load in (2000, 4000, 7000):
            assert grip(out, new['FRONT_2'], load, way) == pytest.approx(grip(plain, was['FRONT_2'], load / carries, way), rel=1e-4)
    assert num(new['FRONT_2']['WIDTH']) == 0.295 and num(new['FRONT_2']['RADIUS']) == pytest.approx((19 * 25.4 + 2 * 295 * .3) / 2000, abs=1e-5)
    assert new['FRONT_2']['RIM_RADIUS'] == '0.254', 'the same 19 inch rim'
    assert new['REAR_2'] == was['REAR_2'] and new['FRONT_1'] == was['FRONT_1'], 'the other end and the car\'s own tyres are untouched'
    x = report['parts']['tyres'][0]['resized']
    assert list(x) == ['front'] and (x['front']['was'], x['front']['size']) == ('245/35R19', '295/30R19')
    assert 0.01 < x['front']['grip_gain'] < 0.04, 'a fifth more width is worth a few percent, not a fifth'


def test_a_narrower_tyre_loses_grip_and_the_same_size_changes_nothing(files):
    narrow, report = fit(files, tyre_size=dict(front='205/40R19'))
    assert report['parts']['tyres'][0]['resized']['front']['grip_gain'] < 0
    same, report = fit(files, tyre_size=dict(front='245/35R19'))
    assert report['parts']['tyres'][0]['resized']['front']['grip_gain'] == pytest.approx(0, abs=1e-4)
    assert not any('rolling radius' in n for n in report['notes'])


def test_a_size_on_its_own_resizes_the_tyre_the_car_starts_on(files):
    b = Build(tyre_size=dict(front='265/35R19', rear='295/30R19'))
    assert not b.empty and Build(tyre_size=dict(front='', rear=None)).empty
    out, report = apply(files, b, CAT, E92)
    t = text(out, 'tyres.ini')
    assert [c['name'] for c in compounds(t)] == ['Street', 'Semislicks', 'Semislicks resized'] and facts(out)['default_compound'] == 2
    assert report['parts']['tyres'][0]['grip_factor'] == 1 and not any('not listed' in n for n in report['notes'])
    assert any('lower at the' in n or 'higher at the' in n for n in report['notes'])
    with pytest.raises(AssertionError, match='front and rear'):
        Build.from_dict(dict(tyre_size=dict(left='265/35R19')))


def test_a_size_the_tyre_is_not_made_in_is_fitted_with_a_note(files):
    _, report = fit(files, tyres=['yokohama-advan-a052'], tyre_size=dict(front='265/35R18', rear='345/30R19'))
    assert report['parts']['tyres'][0]['sizes'] == dict(front='265/35R18', rear=None)
    assert any('not listed in 345/30R19 (rear)' in n for n in report['notes'])


def test_a_grip_table_is_stretched_over_load_from_the_real_size_not_the_tread_width():
    files = patch_tyres()
    out, report = fit(files, name=E46, tyres=['yokohama-advan-a052'], tyre_size=dict(front='265/35R18', rear='295/30R18'))
    carries = (265 / 225) ** sizes.WIDTH_LOAD
    assert table(text(out, 'a52_dy_front.lut'))[1] == (pytest.approx(3000 * carries, abs=1e-3), pytest.approx(1.3288 / 0.99, abs=1e-5))
    front = ini(text(out, 'tyres.ini'))['FRONT_1']
    assert num(front['WIDTH']) == pytest.approx(0.245 + 0.040), 'the car\'s own way of giving width is kept'
    assert report['parts']['tyres'][0]['resized']['front']['was'] == '225/45R18'


# ---------------------------------------------------------------- coilovers

def test_on_a_known_car_the_wheel_rates_are_a_real_kits_springs_through_its_motion_ratios(files):
    out, report = fit(files, coilovers=dict(part='clubsport'))
    car = Car.read(out)
    assert car.front.rate == pytest.approx(110e3 * 0.96 ** 2, abs=50) and car.rear.rate == pytest.approx(120e3 * 0.576 ** 2, abs=50)
    basis = report['parts']['coilovers']['basis']
    assert basis['kind'] == 'real kit' and 'KW Clubsport' in basis['based_on'] and basis['springs_n_mm'] == dict(front=110, rear=120)


def test_on_any_other_car_the_cars_own_rates_are_scaled_to_the_tiers_ride_frequency(files):
    out, report = fit(files, name=OTHER, coilovers=dict(part='track'))
    was, car = Car.read(files), Car.read(out)
    assert (car.front.frequency + car.rear.frequency) / 2 == pytest.approx(2.7, rel=5e-3)
    assert car.front.rate / car.rear.rate == pytest.approx(was.front.rate / was.rear.rate, rel=5e-3), 'the car keeps its balance'
    assert report['parts']['coilovers']['basis']['kind'] == 'derived'


@pytest.mark.parametrize('name', [E92, OTHER])
@pytest.mark.parametrize('part', ['street', 'clubsport', 'track'])
def test_new_springs_leave_the_car_at_its_height_with_its_own_share_of_critical_damping(files, name, part):
    out, _ = fit(files, name=name, coilovers=dict(part=part), weight='clubsport')
    was, car = Car.read(files), Car.read(out)
    for axle in ('front', 'rear'):
        a, b = was.axle(axle), car.axle(axle)
        assert b.height == pytest.approx(a.height, abs=1e-4), 'to the tenth of a millimetre the pit menu counts in'
        for key in a.damping:
            assert ratio(b, key) == pytest.approx(ratio(a, key), rel=5e-3), key


def test_a_kit_with_a_shorter_damper_body_gives_bump_travel_back(files):
    was = Car.read(files)
    street, club = (Car.read(fit(files, coilovers=dict(part=p))[0]) for p in ('street', 'clubsport'))
    assert street.front.bump_left == pytest.approx(was.front.bump_left, abs=2e-4), 'no figure published for this kit'
    assert club.front.bump_left == pytest.approx(was.front.bump_left + 0.010, abs=2e-4)
    assert club.rear.bump_left == pytest.approx(was.rear.bump_left + 0.015, abs=2e-4)


def test_ride_height_moves_the_car_and_its_distance_to_the_stops(files):
    was = Car.read(files)
    car = Car.read(fit(files, coilovers=dict(part='street', ride_height_mm=[-20, -10]))[0])
    assert car.front.height == pytest.approx(was.front.height - 0.020, abs=1e-4)
    assert car.rear.bump_left == pytest.approx(was.rear.bump_left - 0.010, abs=2e-4)
    with pytest.raises(AssertionError, match='ride height'):
        fit(files, coilovers=dict(part='street', ride_height_mm=[-80, 0]))


ADJUSTERS = dict(street=['DAMP_REBOUND'], clubsport=['DAMP_BUMP', 'DAMP_REBOUND'], track=['DAMP_BUMP', 'DAMP_FAST_BUMP', 'DAMP_REBOUND'])


@pytest.mark.parametrize('part', ADJUSTERS)
def test_the_pit_menu_gets_the_adjusters_the_kit_has_and_ride_height(files, part):
    out, _ = fit(files, coilovers=dict(part=part))
    setup, sus = text(out, 'setup.ini'), ini(text(out, 'suspensions.ini'))
    assert setup.startswith(text(files, 'setup.ini').rstrip('\r\n')), 'the menu the car came with is untouched'
    added = sorted({name[:-3] for name in ini(setup) if name.startswith(('DAMP_', 'ROD_'))})
    assert added == sorted(ADJUSTERS[part] + ['ROD_LENGTH'])
    clicks = {a['sets']: (a['clicks'], a['baseline']) for a in CAT.part('coilovers', part)['adjusters']}
    for key in ADJUSTERS[part]:
        for wheel, sec in (('LF', 'FRONT'), ('RF', 'FRONT'), ('LR', 'REAR'), ('RR', 'REAR')):
            lo, hi, step = pit_entry(setup, f'{key}_{wheel}')
            value = num(sus[sec][key])
            assert (hi - lo) / step == clicks[key][0], 'as many clicks as the real kit'
            assert (value - lo) / step == clicks[key][1], 'and the car sits on its baseline click'
            assert ini(setup)[f'{key}_{wheel}']['SHOW_CLICKS'] == '2', 'counted up from the softest, which the game does not round'
    lo, hi, step = pit_entry(setup, 'ROD_LENGTH_LR')
    assert (num(sus['REAR']['ROD_LENGTH']) * 1e4 - lo) / step == pytest.approx(30) and (hi - lo) / step == 40
    assert ini(setup)['ROD_LENGTH_RR']['POS_X'] == '1' and ini(setup)['ROD_LENGTH_RR']['HELP'] == 'HELP_RR_RODLENGTH'


def test_a_click_setting_moves_the_damper_the_car_starts_on(files):
    part = CAT.part('coilovers', 'clubsport')
    assert default_clicks(part) == dict(rebound=7, compression=5)
    soft, base, hard = (Car.read(fit(files, coilovers=dict(part='clubsport', clicks=dict(rebound=n)))[0]).front.damping
                        for n in (0, 7, 16))
    assert soft['DAMP_REBOUND'] < base['DAMP_REBOUND'] < hard['DAMP_REBOUND']
    assert soft['DAMP_BUMP'] == base['DAMP_BUMP'], 'one adjuster moves one setting'
    assert hard['DAMP_REBOUND'] / soft['DAMP_REBOUND'] == pytest.approx(1.5625 / 0.5625, rel=0.02), 'the span the catalogue gives'
    out, _ = fit(files, coilovers=dict(part='clubsport', clicks=dict(rebound=16)))
    lo, hi, step = pit_entry(text(out, 'setup.ini'), 'DAMP_REBOUND_LF')
    assert hi == hard['DAMP_REBOUND'], 'full hard is the top of the menu'
    with pytest.raises(AssertionError, match='no adjuster'):
        fit(files, coilovers=dict(part='street', clicks=dict(compression=3)))


RACE_MENU = SETUP + """
[SPRING_RATE_LF]
TAB=SUSPENSIONS
NAME=Wheel rate LF
MIN=40
MAX=90
STEP=5

[DAMP_FAST_REBOUND_LF]
SHOW_CLICKS=1
TAB=DAMPERS
NAME=FST Rebound
MIN=3400
MAX=4600
STEP=100

[PACKER_RANGE_LF]
TAB=SUSPENSION ADV.
NAME=Travel range
MIN=80
MAX=120
STEP=1
"""


def test_a_menu_entry_the_car_already_had_moves_with_its_value(files):
    files = data(setup=RACE_MENU)
    out, _ = fit(files, coilovers=dict(part='track'))
    setup, front = text(out, 'setup.ini'), ini(text(out, 'suspensions.ini'))['FRONT']
    assert ini(setup)['SPRING_RATE_LF']['NAME'] == 'Wheel rate LF' and 'SPRING_RATE_RF' not in ini(setup)
    for key, unit, below, above in (('SPRING_RATE', 1000, 4, 6), ('DAMP_FAST_REBOUND', 1, 6, 6), ('PACKER_RANGE', 1e-3, 20, 20)):
        lo, hi, step = pit_entry(setup, f'{key}_LF')
        on = (num(front[key]) / unit - lo) / step
        assert on == pytest.approx(below, abs=1e-6) and (hi - lo) / step == below + above, f'{key} sits on a step, with as many either side as before'
    assert num(front['DAMP_FAST_REBOUND']) % pit_entry(setup, 'DAMP_FAST_REBOUND_LF')[2], 'a value the game would round if it counted in whole steps'
    assert ini(setup)['DAMP_FAST_REBOUND_LF']['SHOW_CLICKS'] == '2', 'so the entry is made to count up from its softest instead'
    assert 'SHOW_CLICKS' not in ini(setup)['SPRING_RATE_LF'], 'an entry that was not counted in whole steps is left as it was'


def test_a_car_with_no_pit_menu_still_gets_the_kit_with_a_note():
    out, report = fit(data(setup=None), coilovers=dict(part='clubsport'))
    assert 'setup.ini' not in out and 'no pit menu' in report['notes'][0]
    assert Car.read(out).front.rate == pytest.approx(110e3 * 0.96 ** 2, abs=50)


def test_fitting_a_softer_kit_than_the_car_has_is_said():
    stiff = data()
    stiff['suspensions.ini'] = stiff['suspensions.ini'].replace(b'SPRING_RATE=60000', b'SPRING_RATE=160000').replace(b'SPRING_RATE=45000', b'SPRING_RATE=120000')
    _, report = fit(stiff, name=OTHER, coilovers=dict(part='street'))
    assert any('already stiffer' in n for n in report['notes'])


def test_springs_can_be_given_in_place_of_the_kits(files):
    out, report = fit(files, coilovers=dict(part='clubsport', springs_n_mm=[130, None]))
    was, car = Car.read(files), Car.read(out)
    assert car.front.rate == pytest.approx(130e3 * 0.96 ** 2, abs=50) and car.rear.rate == pytest.approx(120e3 * 0.576 ** 2, abs=50)
    assert car.front.height == pytest.approx(was.front.height, abs=1e-4), 'the car still sits where it did'
    assert ratio(car.front, 'DAMP_REBOUND') == pytest.approx(ratio(was.front, 'DAMP_REBOUND'), rel=5e-3), 'and the damping follows the spring'
    assert report['parts']['coilovers']['springs'] == dict(given='spring', axles=dict(front=dict(rate=130, kit=pytest.approx(110), usual=[88, 138])))
    assert not report['notes']


def test_a_spring_outside_its_tiers_range_is_fitted_and_said(files):
    out, report = fit(files, coilovers=dict(part='street', springs_n_mm=[140, 120]))
    assert Car.read(out).front.rate == pytest.approx(140e3 * 0.96 ** 2, abs=50)
    assert report['notes'] == ['a front spring rate of 140 N/mm is outside the 48 to 72 usual for street coilovers on this car']
    with pytest.raises(AssertionError, match='outside 10 to 600'):
        fit(files, coilovers=dict(part='street', springs_n_mm=[1, None]))


def test_a_car_with_no_motion_ratios_takes_the_rate_at_the_wheel(files):
    out, report = fit(files, name=OTHER, coilovers=dict(part='track', wheel_rates_n_mm=[90, 70]))
    assert (Car.read(out).front.rate, Car.read(out).rear.rate) == (90000, 70000)
    assert report['parts']['coilovers']['springs']['given'] == 'wheel'
    with pytest.raises(AssertionError, match='not known.*wheel_rates_n_mm'):
        fit(files, name=OTHER, coilovers=dict(part='track', springs_n_mm=[90, 70]))
    with pytest.raises(AssertionError, match='known.*springs_n_mm'):
        fit(files, coilovers=dict(part='track', wheel_rates_n_mm=[90, 70]))


@pytest.mark.parametrize('name', ['mby_bmw_e46_m3', 'renault_sport_megane_rs_trophy_2012', E92])
def test_each_tier_is_at_least_as_stiff_as_the_one_below_it(files, name):
    cars = [Car.read(fit(files, name=name, coilovers=dict(part=p))[0]) for p in ('street', 'clubsport', 'track')]
    for axle in ('front', 'rear'):
        rates = [c.axle(axle).rate for c in cars]
        assert rates == sorted(rates) and rates[0] < rates[-1], axle


def progressive(fixed, rate=110000):
    """The made-up car with a soft rear spring that stiffens as it is squeezed."""
    files = data()
    t = files['suspensions.ini'].replace(b'SPRING_RATE=45000\r\nPROGRESSIVE_SPRING_RATE=0', b'SPRING_RATE=27000\r\nPROGRESSIVE_SPRING_RATE=%d' % rate)
    assert t != files['suspensions.ini']
    files['suspensions.ini'] = t + (b'\r\n[_EXTENSION]\r\nFIX_PROGRESSIVE_RATE=1\r\n' if fixed else b'')
    return files


@pytest.mark.parametrize('fixed, share', [(True, 0.5), (False, 1.0)])
def test_a_progressive_spring_is_read_at_the_height_the_car_sits_at(fixed, share):
    rear = Car.read(progressive(fixed)).rear
    x, load = rear.sag, rear.sprung * 9.81
    assert 27000 * x + share * 110000 * x ** 2 == pytest.approx(load), 'the spring holds the car up'
    assert rear.rate == pytest.approx(27000 + 2 * share * 110000 * x) and x < load / 27000
    plain = Car.read(data()).rear
    assert plain.rate == 45000 and plain.sag == pytest.approx(plain.sprung * 9.81 / 45000), 'a linear spring is as it was'


def test_a_linear_kit_on_a_progressive_car_keeps_its_height_balance_and_damping():
    files = progressive(True)
    out, _ = fit(files, name=OTHER, coilovers=dict(part='track'))
    was, car = Car.read(files), Car.read(out)
    assert ini(text(out, 'suspensions.ini'))['REAR']['PROGRESSIVE_SPRING_RATE'] == '0' and car.rear.rate == car.rear.spring
    assert (car.front.frequency + car.rear.frequency) / 2 == pytest.approx(2.7, rel=5e-3)
    assert car.front.rate / car.rear.rate == pytest.approx(was.front.rate / was.rear.rate, rel=5e-3)
    assert car.rear.height == pytest.approx(was.rear.height, abs=1e-4)
    assert ratio(car.rear, 'DAMP_REBOUND') == pytest.approx(ratio(was.rear, 'DAMP_REBOUND'), rel=5e-3)


CAMBER = ''.join(f'\n[CAMBER_{w}]\nSHOW_CLICKS=0\nTAB=ALIGNMENT\nNAME=CAMBER_{w}\nMIN={{0}}\nMAX={{1}}\nSTEP=1\n' for w in ('LF', 'RF', 'LR', 'RR'))


@pytest.mark.parametrize('part, had, now', [('track', (-0.4, -0.4), (-3.5, -0.4)), ('clubsport', (-2.1, 0), (-3.5, 0)),
                                            ('street', (-0.4, -0.4), (-0.4, -0.4)), ('track', (-5, -1), (-5, -1))])
def test_top_mounts_open_the_front_camber_and_never_close_it(part, had, now):
    files = data(setup=SETUP + CAMBER.format(*had))
    out, report = fit(files, coilovers=dict(part=part))
    setup = text(out, 'setup.ini')
    assert pit_entry(setup, 'CAMBER_LF') == pit_entry(setup, 'CAMBER_RF') == (*now, 1)
    assert pit_entry(setup, 'CAMBER_LR') == pit_entry(setup, 'CAMBER_RR') == (*had, 1), 'the rear is the car\'s own'
    assert report['parts']['coilovers']['front_camber_deg'] == (now if now != had else None)


def test_a_front_end_without_struts_keeps_its_camber_range():
    files = data(setup=SETUP + CAMBER.format(-1, 0))
    files['suspensions.ini'] = files['suspensions.ini'].replace(b'TYPE=STRUT', b'TYPE=DWB')
    assert pit_entry(text(fit(files, coilovers=dict(part='track'))[0], 'setup.ini'), 'CAMBER_LF') == (-1, 0, 1)


# ---------------------------------------------------------------- anti-roll bars

def test_on_a_known_car_each_hole_is_as_much_stiffer_than_stock_as_the_bars_maker_says(files):
    out, report = fit(files, anti_roll_bars=dict(part='track', holes=[0, 2]))
    assert changed(files, out) == ['setup.ini', 'suspensions.ini']
    assert bars(out) == dict(front=30400, rear=13440), '+52% on 20000 and +92% on 7000'
    done = report['parts']['anti_roll_bars']['axles']
    assert done['front']['basis'] == dict(kind='real bar', based_on='Hotchkis Sport (22839)', bar='32 mm hollow with a 4 mm wall; 295 to 435 lb/in')
    assert (done['front']['softest'], done['front']['stiffest'], done['front']['holes']) == (30400, 44800, 4)
    assert facts(out)['arb'] == bars(out) and 'SPRING_RATE=60000' in text(out, 'suspensions.ini'), 'the springs are not touched'


def test_on_any_other_car_the_cars_own_bars_are_scaled_by_the_tiers_figures(files):
    out, report = fit(files, name=OTHER, anti_roll_bars=dict(part='street', holes=[2, 1]))
    assert bars(out) == dict(front=32000, rear=9450), 'x1.6 and x1.35'
    assert report['parts']['anti_roll_bars']['axles']['rear']['basis'] == dict(kind='derived')


@pytest.mark.parametrize('part, holes', [('street', (3, 2)), ('track', (4, 3))])
def test_the_pit_menu_gets_a_step_for_every_hole_with_the_car_on_the_one_chosen(files, part, holes):
    for at in ([0, 0], [holes[0] - 1, holes[1] - 1]):
        out, _ = fit(files, anti_roll_bars=dict(part=part, holes=at))
        setup = text(out, 'setup.ini')
        assert setup.startswith(text(files, 'setup.ini').rstrip('\r\n')), 'the menu the car came with is untouched'
        for axle, sec, n, hole in (('front', 'FRONT', holes[0], at[0]), ('rear', 'REAR', holes[1], at[1])):
            lo, hi, step = pit_entry(setup, f'ARB_{sec}')
            assert (hi - lo) / step == n - 1 and (bars(out)[axle] - lo) / step == hole
        entry = ini(setup)['ARB_REAR']
        assert (entry['TAB'], entry['POS_X'], entry['POS_Y'], entry['HELP']) == ('SUSPENSIONS', '0.5', '8', 'HELP_REAR_ARB')


def test_either_end_can_keep_the_bar_the_car_came_with(files):
    out, report = fit(files, anti_roll_bars=dict(part='track', holes=[None, 2]))
    assert bars(out) == dict(front=20000, rear=13440) and 'ARB_FRONT' not in ini(text(out, 'setup.ini'))
    assert list(report['parts']['anti_roll_bars']['axles']) == ['rear']
    assert facts(out)['roll_front_share'] < facts(files)['roll_front_share'], 'a stiffer rear bar alone moves the balance rearwards'


def test_the_front_share_of_roll_stiffness_counts_a_bar_twice_over_at_each_wheel(files):
    assert facts(files)['roll_front_share'] == pytest.approx((60 + 40) / (60 + 40 + 45 + 14))
    stiff, _ = fit(files, coilovers=dict(part='clubsport'))
    assert facts(stiff)['roll_front_share'] > 0.7, 'stiffer front springs over softer rear ones push it forwards'


def test_a_hole_the_bar_does_not_have_is_refused(files):
    with pytest.raises(AssertionError, match='4 holes'):
        fit(files, anti_roll_bars=dict(part='track', holes=[4, 0]))
    with pytest.raises(AssertionError, match='may not have'):
        Build.from_dict(dict(anti_roll_bars=dict(part='track', hole=1)))


def test_a_car_with_no_bar_at_one_end_gets_none_there_and_one_with_a_menu_keeps_its_place():
    none = data()
    none['suspensions.ini'] = none['suspensions.ini'].replace(b'REAR=7000', b'REAR=0')
    out, report = fit(none, anti_roll_bars=dict(part='street'))
    assert bars(out) == dict(front=27200, rear=0) and 'no rear anti-roll bar' in report['notes'][0]
    race = data(setup=SETUP + '\n[ARB_FRONT]\nTAB=SUSPENSIONS\nNAME=Front bar\nMIN=10000\nMAX=40000\nSTEP=5000\nPOS_X=0.5\nPOS_Y=0\n')
    out, _ = fit(race, anti_roll_bars=dict(part='street', holes=[1, 0]))
    entry = ini(text(out, 'setup.ini'))['ARB_FRONT']
    assert entry['NAME'] == 'Front bar' and pit_entry(text(out, 'setup.ini'), 'ARB_FRONT') == (27200, 31800, 2300)
    assert bars(out)['front'] == 29500
    assert text(out, 'setup.ini').count('[ARB_FRONT]') == 1


# ---------------------------------------------------------------- brakes

KIT = 'six-four'
# piston area on one side of the disc x (disc radius - half the pad's height), the kit's over the stock car's
KIT_FRONT = (27.0 ** 2 + 31.8 ** 2 + 38.1 ** 2) * (372 - 54) / (60 ** 2 * (360 - 57))
KIT_REAR = (28.6 ** 2 + 34.0 ** 2) * (340 - 42) / (46 ** 2 * (350 - 64.5))


def test_brake_torque_is_read_as_the_game_shares_it_out(files):
    assert brakes(files) == pytest.approx(dict(front=1980, rear=1020, share=0.66)), 'each front wheel, each rear wheel'
    assert facts(files)['brakes'] == brakes(files)
    assert brakes(data(**{'brakes.ini': None})) == dict(front=0, rear=0, share=0.5), 'a car without brake data has none'


@pytest.mark.parametrize('pad, friction', [('fast-road', 0.41), ('track', 0.46), ('race', 0.48)])
def test_a_pad_raises_brake_torque_by_its_friction_over_a_road_pads_on_any_car(files, pad, friction):
    assert CAT.part('brake_pads', pad)['friction']['value'] == friction and CAT.brake_pads['stock']['friction']['value'] == 0.40
    for name in (E92, OTHER):
        out, report = fit(files, name=name, brake_pads=pad)
        assert changed(files, out) == ['brakes.ini']
        t = ini(text(out, 'brakes.ini'))['DATA']
        assert num(t['MAX_TORQUE']) == round(3000 * friction / 0.40) and t['FRONT_SHARE'] == '0.66', 'the balance is not touched'
        assert 'Percentance of brake torque' in text(out, 'brakes.ini'), 'nor the comments'
        done = report['parts']['brakes']
        assert done['bite'] == pytest.approx(friction / 0.40) and done['kit'] is None and report['notes'] == []
        assert done['now']['front'] == pytest.approx(1980 * friction / 0.40, abs=1)


def test_on_a_known_car_a_kit_is_its_pistons_and_discs_against_the_cars_own(files):
    stock, kit = CAT.profile(E92)['brakes'], CAT.part('brake_kit', KIT)['fitments']['bmw-e9x-m3']
    assert brake_reach(kit['front']) / brake_reach(stock['front']) == pytest.approx(KIT_FRONT) == pytest.approx(0.9305, abs=1e-4)
    assert brake_reach(kit['rear']) / brake_reach(stock['rear']) == pytest.approx(KIT_REAR) == pytest.approx(0.9737, abs=1e-4)
    out, report = fit(files, brake_kit=KIT)
    assert changed(files, out) == ['brakes.ini']
    front, rear = 1980 * KIT_FRONT, 1020 * KIT_REAR
    now, done = brakes(out), report['parts']['brakes']
    assert now['front'] == pytest.approx(front, abs=1) and now['rear'] == pytest.approx(rear, abs=1)
    assert now['share'] == pytest.approx(front / (front + rear), abs=1e-4) and now['share'] < 0.66, 'a little more goes to the rear'
    assert done['basis'] == dict(kind='real kit', based_on='AP Racing by Essex Radi-CAL competition kit (CP9668 front, CP9449 rear)')
    assert done['bite'] == 1 and done['pads'] is None
    assert any('do not heat up' in n for n in report['notes']), 'the kit has no fade to cure on a car whose brakes stay cold'


def test_on_any_other_car_a_kit_is_taken_to_match_the_cars_own_brakes_and_says_so(files):
    out, report = fit(files, name=OTHER, brake_kit=KIT)
    assert brakes(out) == brakes(files) and report['parts']['brakes']['basis'] == dict(kind='derived')
    assert any('only pads change how hard it brakes' in n for n in report['notes'])
    assert not Build(brake_kit=KIT).empty and not Build(brake_pads='track').empty


@pytest.mark.parametrize('name', [E92, OTHER])
def test_a_kit_with_no_real_sizes_behind_it_changes_nothing_on_any_car_and_takes_pads(files, name):
    out, report = fit(files, name=name, brake_kit='four-two')
    done = report['parts']['brakes']
    assert brakes(out) == brakes(files) and done['basis'] == dict(kind='derived') and done['kit'].startswith('Big brake kit, 4-piston')
    assert any('no caliper and disc sizes for this kit on this car' in n for n in report['notes'])
    both, _ = fit(files, name=name, brake_kit='four-two', brake_pads='track')
    assert brakes(both) == brakes(fit(files, name=name, brake_pads='track')[0]), 'with pads it brakes as the pads alone do'


def test_pads_and_a_kit_multiply(files):
    out, report = fit(files, brake_pads='track', brake_kit=KIT)
    assert brakes(out)['front'] == pytest.approx(1980 * 1.15 * KIT_FRONT, abs=1)
    assert brakes(out)['rear'] == pytest.approx(1020 * 1.15 * KIT_REAR, abs=1)
    assert brakes(out)['share'] == brakes(fit(files, brake_kit=KIT)[0])['share'], 'the pads leave the kit\'s balance alone'


def test_a_car_whose_brakes_heat_up_is_not_told_they_stay_cold(files):
    hot = data(**{'brakes.ini': BRAKES + '\n[TEMPS_FRONT]\nCOOL_TRANSFER=0.05\n\n[TEMPS_REAR]\nCOOL_TRANSFER=0.05\n'})
    out, report = fit(hot, brake_kit=KIT)
    assert not any('do not heat up' in n for n in report['notes'])
    assert 'COOL_TRANSFER=0.05' in text(out, 'brakes.ini'), 'how its brakes heat and fade is left alone'


def test_a_balance_entry_in_the_pit_menu_takes_the_new_balance_on_one_of_its_steps():
    entry = '\n[FRONT_BIAS]\nSHOW_CLICKS=0\nTAB=GENERIC\nNAME=Brake bias\nMIN={}\nMAX={}\nSTEP=1\nPOS_X=0.5\nPOS_Y=2\n'
    inside, _ = fit(data(setup=SETUP + entry.format(60, 70)), brake_kit=KIT)
    assert brakes(inside)['share'] == 0.65, '64.97% lands on the 65% step'
    assert pit_entry(text(inside, 'setup.ini'), 'FRONT_BIAS') == (60, 70, 1), 'and the entry already reaches it'
    below, _ = fit(data(setup=SETUP + entry.format(66, 72)), brake_kit=KIT)
    assert brakes(below)['share'] == 0.65
    assert pit_entry(text(below, 'setup.ini'), 'FRONT_BIAS') == (65, 71, 1), 'or the game would hold the balance at 66%'
    pads, _ = fit(data(setup=SETUP + entry.format(66, 72)), brake_pads='race')
    assert 'setup.ini' not in changed(data(setup=SETUP + entry.format(66, 72)), pads), 'pads do not move the balance'


def test_a_car_with_no_brake_data_is_refused_and_an_unknown_pad_is_said_plainly(files):
    with pytest.raises(AssertionError, match='no brake torque'):
        fit(data(**{'brakes.ini': None}), brake_pads='track')
    with pytest.raises(AssertionError, match="no brake_pads part 'slicks'"):
        fit(files, brake_pads='slicks')


# ---------------------------------------------------------------- the showroom card

def test_the_showroom_card_follows_the_build(files):
    _, report = fit(files, weight='clubsport', power=10)
    t = card(CARD, report['before'], report['after'])
    assert '"bhp": "440bhp"' in t and '"torque": "440Nm"' in t and '"weight": "1429kg"' in t and '"pwratio": "3.25kg/hp"' in t
    assert '["4000","440"]' in t and '["8000","440"]' in t and '"brand": "Nobody"' in t
    assert card(CARD, report['before'], report['before']) == CARD
