"""Applying a kit to the car folder itself, on a scratch copy of the test car: apply, re-apply, build from it, undo."""
import re
import shutil

import pytest
from acrhd import formats as F
from acrhd import layers

from acaero import acd, physics
from acaero.build import BACKUP, MANIFEST, apply_in_place, applied_kit, build, load_source, revert
from acaero.kit import Kit


def snapshot(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob('*') if p.is_file()}


@pytest.fixture(scope='module')
def car(car_dir, tmp_path_factory):
    """A copy under the same folder name, which a packed data.acd needs to stay readable."""
    dst = tmp_path_factory.mktemp('cars') / car_dir.name
    shutil.copytree(car_dir, dst, ignore=shutil.ignore_patterns('skins', 'sfx', 'texture'))
    return dst, snapshot(dst)


def kit_nodes(path):
    return [n for n in F.read_kn5(path).root.children if n.name == 'AERO_KIT']


def wings(car_dir):
    return physics.CarAero.from_data(acd.load_data(car_dir)).wings


def test_apply_changes_the_car_and_keeps_the_originals(car):
    d, before = car
    stock = len(wings(d))
    out, report = apply_in_place(d, Kit(), say=lambda *a: None)
    assert out == d and report['in_place'] and report['parts'] == ['canards', 'splitter', 'wing']
    assert len(wings(d)) == stock + 3
    for name in report['models']:
        assert len(kit_nodes(d / name)) == 1 and (d / BACKUP / name).read_bytes() == before[name]
    assert (d / 'data.acd').is_file() == ('data.acd' in before), 'a packed car stays packed, an unpacked one unpacked'
    assert applied_kit(d) == Kit()
    untouched = {k: v for k, v in snapshot(d).items() if not k.startswith(BACKUP) and k in before
                 and k not in report['models'] and not k.startswith('data')}
    assert untouched == {k: before[k] for k in untouched}


def test_applying_again_starts_from_the_originals(car):
    d, before = car
    stock = len(load_source(d)[0]['aero.ini'].split(b'[WING_')) - 1
    k = Kit()
    k.canards.enabled = False
    k.wing.mount, k.wing.elements = 'swan', 2
    _, report = apply_in_place(d, k, say=lambda *a: None)
    assert report['parts'] == ['splitter', 'wing'] and len(wings(d)) == stock + 2      # not stacked on the first kit
    main = kit_nodes(d / report['models'][0])
    assert len(main) == 1 and sorted(n.name for n in main[0].children) == ['AERO_splitter', 'AERO_wing']
    assert applied_kit(d) == k
    assert all((d / BACKUP / n).read_bytes() == before[n] for n in report['models'])


def test_a_new_car_built_from_it_starts_from_the_originals_too(car, tmp_path):
    d, _ = car
    dst, report = build(d, Kit(), tmp_path, say=lambda *a: None)
    assert not (dst / BACKUP).exists() and report['parts'] == ['canards', 'splitter', 'wing']
    assert len(wings(dst)) == len(wings(d)) + 1         # the car in place has no canards; the new one has all three
    assert len(kit_nodes(dst / report['models'][0])[0].children) == 3


def test_revert_restores_every_byte(car):
    d, before = car
    assert revert(d) is True
    assert snapshot(d) == before
    assert revert(d) is False and applied_kit(d) is None


def test_a_half_made_backup_is_not_trusted(car):
    d, before = car
    (d / BACKUP).mkdir()
    (d / BACKUP / 'junk.kn5').write_bytes(b'x')         # as if interrupted before the manifest was written
    assert not (d / BACKUP / MANIFEST).exists() and load_source(d)[1][0].parent == d
    apply_in_place(d, Kit(), say=lambda *a: None)
    assert not (d / BACKUP / 'junk.kn5').exists()
    assert revert(d) and snapshot(d) == before


def test_a_car_that_already_carries_a_built_kit_is_refused(car, tmp_path):
    d, _ = car
    dst, _ = build(d, Kit(), tmp_path, say=lambda *a: None)
    with pytest.raises(AssertionError, match='already carries a kit'):
        apply_in_place(dst, Kit(), say=lambda *a: None)


def lighter(state, settings, say):
    """Stands in for another tool that changes cars in place: it takes weight out of the car's data."""
    state.files['car.ini'] = re.sub(rb'(?m)^TOTALMASS=\d+', b'TOTALMASS=%d' % settings['mass'], state.files['car.ini'])
    return {}


def mass(car_dir):
    return int(re.search(rb'(?m)^TOTALMASS=(\d+)', acd.load_data(car_dir)['car.ini'])[1])


def test_another_tools_changes_stay_when_the_kit_is_changed_or_taken_off(car, monkeypatch):
    d, before = car
    monkeypatch.setitem(layers.LAYERS, 'parts', lighter)
    stock, quiet = len(wings(d)), dict(say=lambda *a: None)
    apply_in_place(d, Kit(), **quiet)
    layers.apply(d, 'parts', dict(mass=1580), **quiet)          # the kit is made again alongside it
    assert mass(d) == 1580 and len(wings(d)) == stock + 3 and applied_kit(d) == Kit()

    k = Kit()
    k.canards.enabled = False
    apply_in_place(d, k, **quiet)
    assert mass(d) == 1580 and len(wings(d)) == stock + 2 and applied_kit(d) == k

    assert revert(d) is True and mass(d) == 1580 and len(wings(d)) == stock and applied_kit(d) is None
    assert all(data == before[name] for name, data in snapshot(d).items() if name.endswith('.kn5'))
    assert revert(d) is False, 'the backup is still there, but only for the other tool'
    assert layers.remove(d, 'parts', **quiet) is True and snapshot(d) == before
