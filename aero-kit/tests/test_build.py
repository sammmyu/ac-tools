"""End to end: build the test car into a temp folder and check what the game and Content Manager will read."""
import json
import re

import pytest
from acrhd import formats as F

from acaero import acd, physics
from acaero.build import MARKER, build, install
from acaero.kit import Kit


def snapshot(d):
    return {p.relative_to(d).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns) for p in d.rglob('*') if p.is_file()}


@pytest.fixture(scope='module')
def built(car_dir, tmp_path_factory):
    before = snapshot(car_dir)
    dst, report = build(car_dir, Kit(), tmp_path_factory.mktemp('build'), say=lambda *a: None)
    assert snapshot(car_dir) == before, 'the source car was modified'
    return dst, report


def kit_meshes(path):
    k = F.read_kn5(path)     # the rhd-converter's reader, independent of the one that wrote the file
    kit = [n for n in k.root.children if n.name == 'AERO_KIT']
    return k, (kit[0].children if kit else [])


def test_folder_is_a_marked_copy(built, car_dir):
    dst, report = built
    assert dst.name == f'{car_dir.name}_aero' and (dst / MARKER).is_file()
    assert not (dst / 'data.acd').exists() and (dst / 'data/car.ini').is_file()
    assert report['parts'] == ['canards', 'splitter', 'wing'] and not report['problems']
    skipped = {'data.acd', 'data_backup_cm.acd'}
    for p in car_dir.iterdir():
        assert p.name in skipped or p.name == 'sfx' or (dst / p.name).exists(), f'{p.name} was not copied'


def test_models_carry_the_kit(built, car_dir):
    dst, report = built
    main, meshes = kit_meshes(dst / report['models'][0])
    assert sorted(n.name for n in meshes) == ['AERO_canards', 'AERO_splitter', 'AERO_wing']
    assert all(main.materials[n.material][0] == 'AERO_carbon' for n in meshes)
    assert 'aero_carbon.dds' in main.textures
    assert len(report['models']) >= 2, 'the kit must also be in a lower level of detail or it vanishes up close'
    for p in dst.glob('*.kn5'):
        if p.name not in report['models']:
            assert p.read_bytes() == (car_dir / p.name).read_bytes()
        elif p.name != report['models'][0]:
            assert len(kit_meshes(p)[1]) == 3


def test_physics_matches_the_report(built, car_dir):
    dst, report = built
    stock, new = (physics.CarAero.from_data(acd.load_data(d)) for d in (car_dir, dst))
    assert len(new.wings) == len(stock.wings) + 3
    for tag, car in (('stock', stock), ('kit', new)):
        for want, got in zip(report['balance'][tag], physics.balance(car)):
            assert got['down_kg'] == pytest.approx(want['down_kg'], abs=0.5)
            assert got['drag_n'] == pytest.approx(want['drag_n'], abs=1)
    at200 = report['balance']['kit'][2]
    assert at200['down_kg'] > 50 and 25 < at200['front_pct'] < 75
    setup = (dst / 'data/setup.ini').read_text('latin-1')
    n = len(stock.wings)
    assert re.search(rf'(?s)\[WING_{n}\].*?TAB=AERO.*?NAME=Rear wing', setup)


def test_nested_like_a_kunos_upgrade(built, car_dir):
    dst, _ = built
    ui = (dst / 'ui/ui_car.json').read_text('latin-1')
    src_ui = (car_dir / 'ui/ui_car.json').read_text('latin-1')
    name = re.search(r'"name"\s*:\s*"([^"]*)"', ui)[1]
    assert name == re.search(r'"name"\s*:\s*"([^"]*)"', src_ui)[1] + ' Aero'
    src_parent = re.search(r'"parent"\s*:\s*"([^"]*)"', src_ui)
    assert re.search(r'"parent"\s*:\s*"([^"]*)"', ui)[1] == (src_parent[1] if src_parent else car_dir.name)
    assert (dst / 'ui/upgrade.png').read_bytes() != (car_dir / 'ui/upgrade.png').read_bytes() if (car_dir / 'ui/upgrade.png').exists() else True
    assert re.search(r'(?m)^SCREEN_NAME=.* Aero\s*$', (dst / 'data/car.ini').read_text('latin-1'))
    assert Kit.load(dst / 'aero_kit.json') == Kit()


def test_sound_follows_the_folder_name(built, car_dir):
    dst, _ = built
    if not list((car_dir / 'sfx').glob('*.bank')):
        pytest.skip('car has no sound bank of its own')
    assert (dst / 'sfx' / f'{dst.name}.bank').is_file()
    guids = (dst / 'sfx/GUIDs.txt').read_bytes().decode('latin-1')
    assert f'bank:/{dst.name}\r\n' in guids and f'event:/cars/{dst.name}/engine_ext' in guids
    assert 'bank:/common' in guids and not re.search(rf'(?m)/{re.escape(car_dir.name)}(/|\s*$)', guids)
    others = set(re.findall(r'event:/cars/([^/\s]+)', guids)) - {dst.name}
    assert not others, f'events of other cars leaked in: {sorted(others)[:3]}'


def test_install_refuses_folders_it_did_not_make(built, tmp_path):
    dst, _ = built
    cars = tmp_path / 'cars'
    (cars / dst.name).mkdir(parents=True)
    (cars / dst.name / 'someone_elses.txt').write_text('x')
    with pytest.raises(AssertionError, match='refusing'):
        install(dst, cars)
    (cars / dst.name / MARKER).write_text('')
    out = install(dst, cars)
    assert (out / 'data/aero.ini').is_file() and not (out / 'someone_elses.txt').exists()
    assert json.loads((out / 'aero_kit.json').read_text('utf-8'))['suffix'] == 'aero'
