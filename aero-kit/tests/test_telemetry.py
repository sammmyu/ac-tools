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
