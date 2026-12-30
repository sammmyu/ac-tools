"""The telemetry reader and the suspension analysis, on recordings made up from known physics."""
import numpy as np
import pytest
from acrhd import acd

from acaero import telemetry as T

G = 9.81
SUSP = dict(front=T.Axle(rate=70400, bump=95, packer=95), rear=T.Axle(rate=50000, bump=100, packer=110))


def make_run(front_kg=40.0, rear_kg=60.0, seconds=120, top=60.0, bumps=0.3, seed=1):
    """A car lapping between 15 m/s and `top`, making the given downforce per axle at 200 km/h."""
    rng = np.random.default_rng(seed)
    t20, t200 = np.arange(seconds * 20) / 20, np.arange(seconds * 200) / 200
    # pulls away gently from rest at 3 s, so there is no jolt of acceleration the real car could not make
    speed = lambda t: np.clip((t - 3) / 5, 0, 1) * (15 + (top - 15) * (0.5 - 0.5 * np.cos(2 * np.pi * (t - 8) / 30)))
    glon = lambda t: np.gradient(speed(t), t) / G
    ch = dict(LAP_BEACON=(4, 100, np.zeros(seconds * 100, 'f4')), SPEED=(5, 20, speed(t20)), G_LON=(2, 20, glon(t20)),
              G_LAT=(2, 20, np.zeros(len(t20))))
    for key, kg, rest, pitch in (('front', front_kg, 30.0, -8.0), ('rear', rear_kg, 45.0, 9.0)):
        per_v2 = kg * G / 2 / SUSP[key].rate * 1000 / (200 / 3.6) ** 2         # mm of travel per (m/s)^2
        base = rest + per_v2 * speed(t200) ** 2 + pitch * glon(t200)
        base[t200 < 1] += 20 * (1 - t200[t200 < 1])                              # dropped on the track, then settles
        for side, name in zip((1, -1), T.AXLES[key]):
            ch[name] = (16, 200, base + side * 2.0 + bumps * rng.standard_normal(len(t200)))
    return T.Run('some_car', 'some_track', 'Driver', {k: (u, hz, np.asarray(v, 'f4')) for k, (u, hz, v) in ch.items()})


def test_dump_round_trip(tmp_path):
    run = make_run(seconds=10)
    p = tmp_path / 'x.act'
    p.write_bytes(T.dump_bytes(run))
    back = T.read_dump(p)
    assert (back.car, back.track, back.driver) == ('some_car', 'some_track', 'Driver')
    assert list(back.channels) == list(run.channels) and back.seconds == 10
    for name, (unit, hz, v) in run.channels.items():
        assert back.channels[name][:2] == (unit, hz) and np.array_equal(back.channels[name][2], v)
    assert T.dump_bytes(back) == p.read_bytes()


def test_a_file_that_is_not_a_dump_is_refused(tmp_path):
    p = tmp_path / 'junk.act'
    p.write_bytes(b'\x01' * 5000)
    with pytest.raises(AssertionError, match='not a telemetry dump'):
        T.read_dump(p)


def test_downforce_is_recovered_from_the_springs():
    an = T.analyse(make_run(front_kg=40, rear_kg=60), SUSP)
    f, r = an['axles']['front'], an['axles']['rear']
    assert f['down_kg'](200) == pytest.approx(40, abs=1.5) and r['down_kg'](200) == pytest.approx(60, abs=1.5)
    assert f['fit']['rest'] == pytest.approx(30, abs=0.2) and r['fit']['rest'] == pytest.approx(45, abs=0.2)
    assert f['fit']['per_g'] == pytest.approx(-8, abs=0.5), 'pitch under power must not be mistaken for aero'
    assert an['top_kmh'] == pytest.approx(216, abs=1) and f['on_stops_pct'] == 0


def test_lift_reads_as_negative_downforce():
    an = T.analyse(make_run(front_kg=-7, rear_kg=-26), SUSP)
    assert an['axles']['front']['down_kg'](200) == pytest.approx(-7, abs=1.5)
    assert an['axles']['rear']['down_kg'](200) == pytest.approx(-26, abs=1.5)


def test_running_out_of_travel_is_reported():
    soft = dict(front=T.Axle(rate=70400, bump=33, packer=95), rear=SUSP['rear'])
    an = T.analyse(make_run(front_kg=300, rear_kg=60), soft)
    f = an['axles']['front']
    assert f['limit'] == 33 and f['max'] > 33 and f['on_stops_pct'] > 5
    words = ' '.join(T.verdict(an))
    assert 'front is on its stops' in words and 'rear keeps at least' in words


def test_a_short_slow_run_gives_limits_but_no_downforce():
    an = T.analyse(make_run(seconds=8, top=16), SUSP)
    f = an['axles']['front']
    assert f['fit'] is None and 'down_kg' not in f and f['max'] < f['limit']
    assert 'Not enough driving at speed' in ' '.join(T.verdict(an))
    assert '-' in T.table([('', an, None)])


def test_table_lines_up_two_runs():
    stock, aero = (T.analyse(make_run(*kg), SUSP) for kg in ((-7, -26), (40, 60)))
    text = T.table([('stock', stock, ((-7, -26), (-41, 8))), ('aero', aero, ((42, 55), (4, 93)))])
    rows = {ln[:34].strip(): ln[34:].split() for ln in text.splitlines()[1:]}
    assert len(text.splitlines()[0].split()) == 8          # front stock, front aero, rear stock, rear aero
    down = [float(x) for x in rows['downforce at 200 km/h, springs, kg']]
    assert down == pytest.approx([-7, 40, -26, 60], abs=2)
    assert rows["editor's estimate, kg"] == ['-7', '+42', '-26', '+55']
    assert rows['with the pitch from drag, kg'] == ['-41', '+4', '+8', '+93']


def test_limits_and_estimate_from_a_real_car(car_dir):
    files = acd.load_data(car_dir)
    s = T.suspension(files)
    assert s['front'].rate > 10000 and 0 < s['front'].limit < 400 and 0 < s['rear'].limit < 400
    (front, rear), (front_p, rear_p) = T.estimate(files)
    assert front + rear == pytest.approx(front_p + rear_p), 'drag moves load between the axles, it adds none'
    assert front_p < front and rear_p > rear


# ---------------------------------------------------------------- lap time

LAP = 5000.0        # metres round the made-up track


def lap_run(corner=30.0, straight=55.0, start=0.06, laps=1.05, launch=6.0):
    """Put on the grid at `start`, wait 5 s, launch at `launch` m/s2, then lap: `corner` m/s between 30% and 50%
    of the lap, 40 m/s for a short lift at 15% (the first braking point), `straight` m/s elsewhere."""
    pos, v, t, launched = start, 0.0, 0.0, False
    s, speed = [0.0], [0.0]                                     # the game's first sample is at 0, before the car is placed
    while pos < laps:
        frac = pos % 1
        target = corner if 0.3 <= frac < 0.5 else 40.0 if 0.15 <= frac < 0.17 else straight
        v = 0.0 if t < 5 else target if launched else min(straight, v + launch / 20)
        launched = launched or v >= straight
        s.append(frac)
        speed.append(v)
        pos += v / 20 / LAP
        t += 1 / 20
    s += [start] * 40                                           # back to the pits
    speed += [0.0] * 40
    ch = dict(SPEED=(5, 20, np.asarray(speed, 'f4')), SPLINE_POSITION=(9, 20, np.asarray(s, 'f4')))
    return T.Run('some_car', 'some_track', 'Driver', ch)


def part_of(run, first, last):
    keep = slice(first, last)
    return T.Run(run.car, run.track, run.driver, {k: (u, hz, v[keep]) for k, (u, hz, v) in run.channels.items()})


def test_session_is_cut_at_the_line_and_at_moves():
    found = T.stretches(lap_run())
    assert [round(x.hi, 2) for x in found] == [1.0, 0.06], 'the lap, then the drive from the line back to the pits'
    lap = T.best_stretch(lap_run())
    assert lap.lo == pytest.approx(0.15, abs=0.002), 'timed from the first braking point, not the launch'
    assert lap.hi == pytest.approx(1.0, abs=0.002) and lap.metres_per_lap == pytest.approx(LAP, rel=0.01)
    assert T.best_stretch(lap_run(laps=2.05)).lo < 0.01, 'with a flying lap in the session, that is the one compared'


def test_time_gained_is_found_where_it_was_gained():
    slow, quick = lap_run(corner=30), lap_run(corner=33, launch=9)      # quicker in the corner, and a better launch
    cmp = T.lap_compare(slow, quick)
    in_corner = 0.2 * LAP / 30 - 0.2 * LAP / 33
    a, b = cmp['total']
    assert a == pytest.approx(1000 / 30 + 100 / 40 + 3150 / 55, abs=0.2)
    assert a - b == pytest.approx(in_corner, abs=0.1), 'the launch must not count'
    gains = {low: x - y for low, high, x, y in cmp['bands']}
    assert gains[100] == pytest.approx(in_corner, abs=0.1) and all(abs(gains[k]) < 0.1 for k in (0, 140, 180))
    by_part = [x - y for _, _, x, y, *_ in cmp['parts']]
    assert sum(by_part) == pytest.approx(a - b) and max(by_part) > 1 and sorted(by_part)[len(by_part) // 2] < 0.05
    assert cmp['km'][0] == pytest.approx(0.15 * 5, abs=0.05) and cmp['km'][1] == pytest.approx(5.0, abs=0.05)
    _, _, _, _, slowest_a, slowest_b, fastest_a, _ = cmp['parts'][2]      # 32% to 40% of the lap: all corner
    assert (slowest_a, slowest_b) == pytest.approx((108, 118.8), abs=0.5) and fastest_a == pytest.approx(108, abs=0.5)


def test_lap_report_says_who_is_quicker():
    text = T.lap_report(('stock', 'aero'), T.lap_compare(lap_run(corner=30), lap_run(corner=33)))
    assert 'stock 1:33.' in text and 'aero 1:30.' in text and 'aero is 3.0 s quicker' in text
    rows = {ln[:34].strip(): ln[34:].split() for ln in text.splitlines()[2:]}
    assert rows['100 to 140 km/h'][2] == '+3.0' and rows['over 180 km/h'][2] in ('+0.0', '-0.0')
    assert sum(ln.startswith('km ') for ln in text.splitlines()) == 10
    swapped = T.lap_report(('quick', 'slow'), T.lap_compare(lap_run(corner=33), lap_run(corner=30)))
    assert 'quick is 3.0 s quicker' in swapped, 'the first run is named when it is the quicker one'
    assert {ln[:34].strip(): ln[34:].split() for ln in swapped.splitlines()}['100 to 140 km/h'][2] == '-3.0'
    assert 'the two are level' in T.lap_report(('a', 'b'), T.lap_compare(lap_run(), lap_run(launch=9)))


def test_runs_that_share_too_little_track_are_not_compared():
    full = lap_run(laps=2.05)
    s = full.get('SPLINE_POSITION')
    line = int(np.argmax(np.diff(s) < -0.5)) + 1                    # the first sample of the flying lap
    to_half = part_of(full, 0, int(np.argmax(s > 0.5)))            # stops halfway round the first lap
    late = part_of(full, line + int(np.argmax(s[line:] > 0.45)), line + int(np.argmax(s[line:] > 0.9)))
    assert T.lap_compare(to_half, late) is None, 'they overlap for only 5% of the lap'
    assert T.lap_compare(full, late)['km'] == pytest.approx((0.45 * 5, 0.9 * 5), abs=0.05)
    with pytest.raises(AssertionError, match='long enough to time'):
        T.lap_compare(full, part_of(full, 0, int(np.argmax(s > 0.19))))
