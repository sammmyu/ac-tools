"""Numbers are checked against the spike's run on the BMW M3 E92 Step1; other test cars only get the general checks."""
import math
import time

import numpy as np
import pytest

from acaero import acd, physics
from acaero.kit import Anchor, Kit

E92 = 'bmw_m3_e92_s1'
# the spike's draft parts, in model space
ANCHORS = {'wing': Anchor((0, 1.25, -2.05), span=1.55, chord=0.30, angle=6),
           'splitter': Anchor((0, 0.12, 2.20), span=1.75, chord=0.45),
           'canards': Anchor((0, 0.45, 2.05), span=0.50, chord=0.22)}


@pytest.fixture(scope='module')
def files(car_dir):
    return acd.load_data(car_dir)


@pytest.fixture(scope='module')
def car(files):
    return physics.CarAero.from_data(files)


def at200(rows):
    return next(r for r in rows if r['kmh'] == 200)


def test_stock_balance(car, car_dir):
    rows = physics.balance(car)
    assert [r['kmh'] for r in rows] == [100, 150, 200, 250]
    assert rows[3]['drag_n'] == pytest.approx(rows[0]['drag_n'] * 6.25)     # no speed-dependent parts: scales with v^2
    if car_dir.name == E92:
        r = at200(rows)
        assert r['drag_n'] == pytest.approx(1326, abs=2)
        assert r['down_kg'] == pytest.approx(-33.2, abs=0.5) and r['front_pct'] is None
        assert r['front_kg'] + r['rear_kg'] == pytest.approx(r['down_kg'])


def test_model_to_physics(car, car_dir):
    if car_dir.name == E92:
        assert car.to_physics((0, 1.25, -2.05)) == pytest.approx((0, 0.78, -2.215))


def test_kit_adds_downforce(car, car_dir):
    wings = physics.kit_wings(car, Kit(), ANCHORS)
    assert [w.kind for w in wings] == ['wing', 'splitter', 'canards'] and [bool(w.setup) for w in wings] == [True, True, False]
    r = at200(physics.balance(car, wings))
    assert r['down_kg'] > at200(physics.balance(car))['down_kg'] + 100 and 20 < r['front_pct'] < 80
    if car_dir.name == E92:
        each = {n: (down, drag) for n, down, drag in r['wings']}
        assert each['REAR_WING'] == pytest.approx((89.5, 91), abs=1)
        assert each['SPLITTER'][0] == pytest.approx(60.8, abs=1)
        assert each['CANARDS'][0] == pytest.approx(14.5, abs=0.5)
        assert (r['drag_n'], r['down_kg'], r['front_pct']) == pytest.approx((1487, 131.6, 46.4), abs=1)


def test_disabled_and_missing_parts_are_left_out(car):
    kit = Kit()
    kit.splitter.enabled = False
    wings = physics.kit_wings(car, kit, {k: v for k, v in ANCHORS.items() if k != 'canards'})
    assert [w.kind for w in wings] == ['wing']


def test_more_wing_angle_moves_balance_rearward(car):
    def front_pct(angle):
        a = dict(ANCHORS, wing=Anchor(ANCHORS['wing'].pos, 1.55, 0.30, angle))
        return at200(physics.balance(car, physics.kit_wings(car, Kit(), a)))['front_pct']
    assert front_pct(0) > front_pct(6) > front_pct(12)


def test_canard_rise_scales_their_lift(car):
    flat, steep = Kit(), Kit()
    flat.canards.rise, steep.canards.rise = 7, 21
    down = [dict((n, d) for n, d, _ in at200(physics.balance(car, physics.kit_wings(car, k, ANCHORS)))['wings'])['CANARDS']
            for k in (flat, steep)]
    assert down[1] == pytest.approx(3 * down[0], rel=1e-3)


def test_balance_is_cheap(car):
    wings = physics.kit_wings(car, Kit(), ANCHORS)
    t = time.perf_counter()
    for _ in range(50):
        physics.kit_wings(car, Kit(), ANCHORS)
        physics.balance(car, wings)
    assert (time.perf_counter() - t) / 50 < 0.005


def test_apply_reparses_to_the_same_balance(files, car):
    wings = physics.kit_wings(car, Kit(), ANCHORS)
    out = physics.apply(files, wings)
    assert out is not files and 'aerokit_rear_wing_AOA_CL.lut' not in files
    assert out['aero.ini'].startswith(files['aero.ini'])                    # the car's own wings are untouched
    assert out['setup.ini'].startswith(files['setup.ini'])
    assert {n for n in out if n not in files} == {
        'aerokit_rear_wing_AOA_CL.lut', 'aerokit_rear_wing_AOA_CD.lut', 'aerokit_splitter_AOA_CL.lut',
        'aerokit_splitter_AOA_CD.lut', 'aerokit_splitter_GH_CL.lut', 'aerokit_canards_AOA_CL.lut',
        'aerokit_canards_AOA_CD.lut'}
    assert all(out[n] == d for n, d in files.items() if n.lower() not in ('aero.ini', 'setup.ini'))

    again = physics.CarAero.from_data(out)
    first = len(car.wings)
    n = max(w.index for w in car.wings) + 1
    assert [w.index for w in again.wings[first:]] == [n, n + 1, n + 2]
    for a, b in zip(physics.balance(again), physics.balance(car, wings)):
        for key in ('drag_n', 'down_kg', 'front_kg', 'rear_kg', 'front_pct'):
            assert a[key] == pytest.approx(b[key], rel=2e-3, abs=0.05)


def test_setup_entry_for_the_rear_wing(files, car):
    out = physics.apply(files, physics.kit_wings(car, Kit(), ANCHORS))
    n = max(w.index for w in car.wings) + 1
    tail = out['setup.ini'][len(files['setup.ini']):].decode('latin-1')
    wing, splitter = tail.split(f'[WING_{n + 1}]')
    assert f'[WING_{n}]' in wing and 'TAB=AERO' in wing and 'MIN=0' in wing and 'MAX=12' in wing and 'NAME=Rear wing' in wing
    assert f'[WING_{n}]' in out['aero.ini'].decode('latin-1') and tail.count('[WING_') == 2, 'the canards are fixed'
    # the pits start from the angle in aero.ini
    assert f'[WING_{n}]' in out['aero.ini'].decode('latin-1').split('ANGLE=6')[0]


def test_stale_setup_entry_is_replaced(files, car):
    n = max(w.index for w in car.wings) + 1
    stale = files.copy()
    stale['setup.ini'] = files['setup.ini'] + f'\n[WING_{n}]\nTAB=AERO\nNAME=Old\nMAX=3\n\n[WING_{n + 1}]\nNAME=Older\n'.encode()
    setup = physics.apply(stale, physics.kit_wings(car, Kit(), ANCHORS))['setup.ini'].decode('latin-1')
    assert setup.count(f'[WING_{n}]') == 1 and 'NAME=Old' not in setup and 'NAME=Rear wing' in setup
    assert setup.count(f'[WING_{n + 1}]') == 1 and 'NAME=Older' not in setup and 'NAME=Front splitter' in setup


def test_tolerates_sloppy_mod_data(files):
    sloppy = files.copy()
    sloppy['aero.ini'] = files['aero.ini'].replace(b'LUT_GH_CL=', b'LUT_GH_CL=not_there.lut', 1)
    sloppy['tyres.ini'] = files['tyres.ini'].replace(b'[FRONT]', b'[FRONT]   width, height', 1)
    a, b = physics.CarAero.from_data(sloppy), physics.CarAero.from_data(files)
    assert any('not_there.lut' in n for n in a.notes) and not b.notes
    assert at200(physics.balance(a))['down_kg'] == pytest.approx(at200(physics.balance(b))['down_kg'])
    assert physics._num('0.30.5') == 0.30 and physics._num('-0.24=5') == -0.24 and physics._num('', 7) == 7


# ---------------------------------------------------------------- rear wing styles

def styled(**settings):
    kit = Kit()
    for k, v in settings.items():
        setattr(kit.wing, k, v)
    return kit


def rear_wing(car, kit, anchors=ANCHORS):
    """(downforce kg, drag N) of the kit's rear wing at 200 km/h."""
    row = at200(physics.balance(car, physics.kit_wings(car, kit, anchors)))
    return next((down, drag) for name, down, drag in row['wings'] if name == 'REAR_WING')


def dual_anchors(kit, angle=6):
    a = ANCHORS['wing']
    return dict(ANCHORS, wing=Anchor(a.pos, a.span, a.chord * (1 + kit.wing.flap_chord), angle))


def test_single_element_tables_are_the_original_ones(car):
    """The plain wing, and the styles that do not touch the physics, give exactly what they always did."""
    span, chord = 1.55, 0.30
    k = math.pi * (span / chord) * 0.75
    cl = [(-4, 0.0), (0, 0.45), (2, 0.65), (4, 0.85), (6, 1.02), (8, 1.17), (10, 1.28), (12, 1.35), (14, 1.38),
          (16, 1.25), (20, 0.90)]
    cd = [(a, round(0.02 + c * c / k + (0.06 if a >= 16 else 0) + (0.10 if a >= 20 else 0), 4)) for a, c in cl]
    plain = physics.kit_wings(car, Kit(), ANCHORS)[0]
    assert np.array_equal(plain.cl, np.array(cl, float)) and np.array_equal(plain.cd, np.array(cd))
    for same in (styled(mount='swan'), styled(endplate='cut'), styled(endplate='swept'), styled(mount_offset=0.1),
                 styled(flap_chord=0.6, flap_angle=40.0)):
        w = physics.kit_wings(car, same, ANCHORS)[0]
        assert np.array_equal(w.cl, plain.cl) and np.array_equal(w.cd, plain.cd) and w.setup == plain.setup


def test_dual_element_makes_more_downforce_and_more_drag(car):
    kit = styled(elements=2)
    one, two = rear_wing(car, Kit()), rear_wing(car, kit, dual_anchors(kit))
    assert two[0] > 1.8 * one[0] and two[1] > 2 * one[1], 'more of both than the single blade it grew from'
    assert two[0] / two[1] < one[0] / one[1], 'and less efficient'
    same_area = rear_wing(car, Kit(), dual_anchors(kit))
    assert two[0] > 1.3 * same_area[0] and two[1] > 1.3 * same_area[1], 'more than one blade of the same total area, too'
    w = physics.kit_wings(car, kit, dual_anchors(kit))[0]
    assert w.setup and w.cl[np.argmax(w.cl[:, 1]), 0] == 16, 'still adjustable, and the slot delays the stall'
    assert (np.diff(w.cl[w.cl[:, 0] <= 16, 1]) > 0).all() and (np.diff(w.cd[:, 1]) > 0).all()
    assert 1.8 < w.cl[:, 1].max() < 2.6, 'a believable maximum for two elements'


def test_bigger_and_steeper_flaps_do_more(car):
    def down(**flap):
        kit = styled(elements=2, **flap)
        return rear_wing(car, kit, dual_anchors(kit))
    assert down(flap_angle=10.0)[0] < down(flap_angle=25.0)[0] < down(flap_angle=40.0)[0]
    assert down(flap_angle=10.0)[1] < down(flap_angle=25.0)[1] < down(flap_angle=40.0)[1]
    assert down(flap_chord=0.25)[0] < down(flap_chord=0.4)[0] < down(flap_chord=0.6)[0]
    flat = styled(elements=2, flap_angle=0.0)
    assert rear_wing(car, flat, dual_anchors(flat))[0] == pytest.approx(rear_wing(car, Kit(), dual_anchors(flat))[0], rel=0.03)


def test_no_endplates_costs_downforce_and_efficiency(car):
    for elements in (1, 2):
        with_plates, without = styled(elements=elements), styled(elements=elements, endplate='none')
        anchors = dual_anchors(with_plates) if elements == 2 else ANCHORS
        a, b = rear_wing(car, with_plates, anchors), rear_wing(car, without, anchors)
        assert 0.85 * a[0] < b[0] < 0.99 * a[0], 'a little less downforce'
        assert b[0] / b[1] < 0.95 * a[0] / a[1], 'for more drag per kilo of it'


def test_dual_element_survives_apply(files, car):
    kit = styled(elements=2, endplate='none')
    wings = physics.kit_wings(car, kit, dual_anchors(kit))
    again = physics.CarAero.from_data(physics.apply(files, wings))
    for a, b in zip(physics.balance(again), physics.balance(car, wings)):
        for key in ('drag_n', 'down_kg', 'front_kg', 'rear_kg'):
            assert a[key] == pytest.approx(b[key], rel=2e-3, abs=0.05)


# ---------------------------------------------------------------- floor and diffuser

FLOOR_X = dict(floor_area=4.4, ramp_area=0.7, floor_len=3.4, ramp_len=0.8, fed=0.7, fences=4, clearance=0.12, front_sign=1.0)


def floor_anchor(angle=9.0, **extra):
    return Anchor((0, 0.12, -1.5), span=1.2, chord=4.2, angle=angle, extra=dict(FLOOR_X, **extra))


def floor_kit():
    kit = Kit()
    kit.floor.enabled = True
    return kit


def test_floor_forces_follow_the_diffuser():
    total = lambda h=0.12, angle=9.0, **x: sum(physics.floor_forces(h, angle, dict(FLOOR_X, **x)))
    flat, shallow, good, steep = (total(angle=a) for a in (0, 5, 11, 22))
    assert 0 < flat < 0.25 * good and flat < shallow < good and steep < good, 'a ramp is what makes the floor work, until it stalls'
    assert 0.4 < total() < 0.9, 'm2 of downforce area: 75 to 170 kg at 200 km/h'
    by_height = [total(h=h) for h in (0.30, 0.20, 0.15, 0.12, 0.09, 0.07)]
    assert by_height == sorted(by_height), 'the closer to the road the more it makes'
    assert total(h=0.02) < total(h=0.07) and total(h=0.001) < 0.1 * total(), 'until the gap chokes'
    assert total(fences=0) == total(fences=1) < total(fences=2) < total(fences=6), 'outer walls first, then each fence between'
    assert total(fed=0.4) < total(fed=1.0) and total(ramp_len=0.5) < total(ramp_len=0.9)
    floor, ramp = physics.floor_forces(0.12, 9.0, FLOOR_X)
    assert floor > ramp > 0, 'most of the suction is under the floor ahead of the ramp'


def test_floor_adds_downforce_between_the_axles(car, car_dir):
    stock = at200(physics.balance(car))
    wing, = physics.kit_wings(car, floor_kit(), {'floor': floor_anchor()})
    assert wing.name == 'FLOOR' and wing.kind == 'floor' and wing.setup is None and wing.angle == 0
    r = at200(physics.balance(car, [wing]))
    gain, front = r['down_kg'] - stock['down_kg'], r['front_kg'] - stock['front_kg']
    assert 60 < gain < 200 and 0.10 < front / gain < 0.45, 'acts ahead of the rear axle, behind the middle of the car'
    assert r['drag_n'] - stock['drag_n'] < 0.12 * gain * physics.G, 'cheap in drag: better than 8 to 1'
    assert wing.gh_cl[0].tolist() == [0, 0] and wing.gh_cl[:, 1].max() > 1.2
    assert np.interp(0.12, wing.gh_cl[:, 0], wing.gh_cl[:, 1]) == pytest.approx(1.0, abs=1e-3)
    assert (np.diff(wing.gh_cl[:, 0]) > 0).all() and (wing.cl[:, 1] == wing.cl[0, 1]).all()
    steeper, = physics.kit_wings(car, floor_kit(), {'floor': floor_anchor(angle=12.0)})
    assert at200(physics.balance(car, [steeper]))['down_kg'] > r['down_kg']
    mirrored, = physics.kit_wings(car, floor_kit(), {'floor': Anchor((0, 0.12, 1.5), 1.2, 4.2, 9.0, dict(FLOOR_X, front_sign=-1.0))})
    assert mirrored.pos[2] - car.offset[2] == pytest.approx(-(wing.pos[2] - car.offset[2])), 'a model that faces the other way'


def test_floor_is_off_by_default(car):
    assert [w.kind for w in physics.kit_wings(car, Kit(), dict(ANCHORS, floor=floor_anchor()))] == ['wing', 'splitter', 'canards']


def test_floor_survives_apply(files, car):
    wings = physics.kit_wings(car, floor_kit(), dict(ANCHORS, floor=floor_anchor()))
    out = physics.apply(files, wings)
    assert {'aerokit_floor_AOA_CL.lut', 'aerokit_floor_AOA_CD.lut', 'aerokit_floor_GH_CL.lut', 'aerokit_floor_GH_CD.lut'} <= set(out)
    assert b'NAME=FLOOR' in out['aero.ini'] and b'LUT_GH_CD=aerokit_floor_GH_CD.lut' in out['aero.ini']
    for a, b in zip(physics.balance(physics.CarAero.from_data(out)), physics.balance(car, wings)):
        for key in ('drag_n', 'down_kg', 'front_kg', 'rear_kg'):
            assert a[key] == pytest.approx(b[key], rel=3e-3, abs=0.1)


def test_flat_floor_makes_little_downforce(car):
    stock = at200(physics.balance(car))
    down = lambda a: at200(physics.balance(car, physics.kit_wings(car, floor_kit(), {'floor': a})))['down_kg'] - stock['down_kg']
    flat = down(floor_anchor(angle=0.0, fences=0))
    assert 5 < flat < 0.3 * down(floor_anchor()), 'without a ramp to pull air through, the floor only takes the edge off the lift'


# ---------------------------------------------------------------- splitter pit setting

def splitter_at(car, trim):
    kit = Kit()
    kit.splitter.trim = trim
    w, = physics.kit_wings(car, kit, {'splitter': ANCHORS['splitter']})
    row = at200(physics.balance(car, [w]))
    return w, next(down for name, down, _ in row['wings'] if name == 'SPLITTER')


def test_splitter_setting_trades_front_downforce(car):
    down = [splitter_at(car, t)[1] for t in range(5)]
    assert down == sorted(down) and len(set(down)) == 5, 'each click up is more downforce'
    assert down[0] == pytest.approx(0.80 * down[2], rel=0.01) and down[4] == pytest.approx(1.10 * down[2], rel=0.01)
    w = splitter_at(car, 2)[0]
    assert w.angle == 2 and physics._look(w.cl, w.angle) == physics._look(physics.SPLITTER_CL, 0), 'setting 2 is the plate as designed'
    assert splitter_at(car, 9)[0].angle == 4 and splitter_at(car, -3)[0].angle == 0, 'held to what the pits offer'


def test_splitter_setting_is_in_the_pits(files, car):
    kit = Kit()
    kit.splitter.trim = 3
    out = physics.apply(files, physics.kit_wings(car, kit, ANCHORS))
    n = max(w.index for w in car.wings) + 2
    entry = out['setup.ini'].decode('latin-1').split(f'[WING_{n}]')[1]
    assert all(x in entry for x in ('TAB=AERO', 'NAME=Front splitter', 'MIN=0', 'MAX=4', 'STEP=1', 'HELP=HELP_FRONT_SPLITTER'))
    wing = out['setup.ini'].decode('latin-1').split(f'[WING_{n - 1}]')[1].split('[WING_')[0]
    assert 'SHOW_CLICKS=2' in entry and 'SHOW_CLICKS=0' in wing, 'the splitter shows a position, the wing its angle in degrees'
    section = out['aero.ini'].decode('latin-1').split(f'[WING_{n}]')[1].split('[WING_')[0]
    assert 'NAME=SPLITTER' in section and 'ANGLE=3' in section, 'the pits start from the angle in aero.ini'
    again = physics.CarAero.from_data(out)
    assert at200(physics.balance(again))['front_kg'] == pytest.approx(at200(physics.balance(car, physics.kit_wings(car, kit, ANCHORS)))['front_kg'], abs=0.1)


def test_a_car_with_its_own_entries_gets_the_kits_told_apart(files, car):
    n = max(w.index for w in car.wings)
    own = files.copy()
    own['setup.ini'] = files['setup.ini'] + f'\n[WING_{n}]\nTAB=AERO\nNAME=Front splitter\nMIN=0\nMAX=2\nPOS_X=0.5\nPOS_Y=2\n'.encode()
    setup = physics.apply(own, physics.kit_wings(car, Kit(), ANCHORS))['setup.ini'].decode('latin-1')
    assert setup.count('NAME=Front splitter') == 1 and 'NAME=Kit front splitter' in setup and 'NAME=Rear wing' in setup


# ---------------------------------------------------------------- splitter tunnels

def test_tunnels_add_front_downforce(car):
    tunnel = lambda **x: physics.tunnel_cl(dict(dict(tunnel_share=0.36, tunnel_rise=0.06, clearance=0.08), **x))
    assert physics.tunnel_cl(None) == 0 and tunnel(tunnel_rise=0.0) == 0
    assert 0.05 < tunnel() < 0.3, 'a useful share of the plain plate\'s 0.42, not a multiple of it'
    assert tunnel(tunnel_rise=0.02) < tunnel() and tunnel(clearance=0.14) < tunnel() < tunnel(clearance=0.06)
    assert tunnel(tunnel_share=0.2) < tunnel()
    plain, = physics.kit_wings(car, Kit(), {'splitter': ANCHORS['splitter']})
    a = ANCHORS['splitter']
    cut, = physics.kit_wings(car, Kit(), {'splitter': Anchor(a.pos, a.span, a.chord, 0.0, dict(tunnel_share=0.36, tunnel_rise=0.06, clearance=0.08))})
    shift = (physics.SPLITTER_MID, 0)
    assert np.array_equal(plain.cl, physics.SPLITTER_CL + shift) and np.array_equal(plain.cd, physics.SPLITTER_CD + shift)
    assert (cut.cl[:, 1] - plain.cl[:, 1]) == pytest.approx(tunnel(), abs=1e-4) and (cut.cd[:, 1] > plain.cd[:, 1]).all()
    stock = at200(physics.balance(car))
    gain = lambda w: at200(physics.balance(car, [w]))['front_kg'] - stock['front_kg']
    assert 1.1 * gain(plain) < gain(cut) < 2.0 * gain(plain)
