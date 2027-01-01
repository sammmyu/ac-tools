"""The shop drives itself on the made-up car, with no screen: it picks a part in every slot, checks the car it
shows, and builds it. Run in its own process, since Qt keeps one application for the life of a process."""
import os
import subprocess
import sys

from acparts.parts import Build

from conftest import make_car, snapshot


def test_the_shop_picks_parts_shows_the_car_and_builds_it(tmp_path):
    car = make_car(tmp_path / 'cars' / 'bmw_m3_e92_s1')
    before = snapshot(car)
    run = subprocess.run([sys.executable, '-m', 'acparts', str(car), '--selftest', str(tmp_path / 'out')],
                         env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'}, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'selftest ok' in run.stdout
    built = Build.load(tmp_path / 'out' / 'build' / 'bmw_m3_e92_s1_tuned' / 'parts_build.json')
    assert built.tyre_size == dict(front='265/35 r19', rear='295/30R19')
    assert built.weight == 'gutted' and built.coilovers['part'] == 'clubsport' and built.power == 10
    assert (built.brake_pads, built.brake_kit) == ('track', 'six-four')
    assert snapshot(car) == before, 'looking round the shop and a preview build leave the car alone'
    assert {p.name for p in (tmp_path / 'out').glob('*.png')} == {'coilovers.png', 'anti_roll_bars.png', 'brake_pads.png', 'brake_kit.png', 'tyres.png', 'weight.png', 'power.png'}
