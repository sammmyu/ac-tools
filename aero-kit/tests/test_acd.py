import pytest

from acaero import acd


def packed(car_dir):
    p = car_dir / 'data.acd'
    if not p.is_file():
        pytest.skip('test car has no data.acd')
    return p


def test_unpacks_to_text(car_dir):
    files = acd.read_acd(packed(car_dir))
    assert 'aero.ini' in files and files['car.ini'].lstrip().startswith(b'[')
    assert all(acd._is_text(d) for n, d in files.items() if n.lower().endswith(('.ini', '.lut')) and d)


def test_repack_is_identical(car_dir, tmp_path):
    src = packed(car_dir)
    out = tmp_path / car_dir.name / 'data.acd'
    out.parent.mkdir()
    acd.write_acd(out, acd.read_acd(src), car_dir.name)
    assert out.read_bytes() == src.read_bytes()


def test_new_folder_name_has_its_own_key(car_dir, tmp_path):
    files = acd.read_acd(packed(car_dir))
    new = tmp_path / (car_dir.name + '_aero')
    new.mkdir()
    acd.write_acd(new / 'data.acd', files, new.name)
    assert acd.read_acd(new / 'data.acd') == files
    assert acd.read_acd(new / 'data.acd', car_dir.name) != files
    assert acd.load_data(new, car_dir.name + '_aero') == files
    with pytest.raises(ValueError, match='folder_name'):
        acd.load_data(new, car_dir.name)


def test_load_and_save_data(car_dir, tmp_path):
    files = acd.load_data(car_dir)
    assert files['AERO.INI'] is files['aero.ini'] and 'Car.ini' in files and files.get('nope.ini') is None
    acd.save_data(tmp_path, files)
    again = acd.load_data(tmp_path)         # no data.acd there, so this reads the folder
    assert again == files


def test_lookup_ignores_case_on_write():
    d = acd.Data({'Aero.ini': b'a'})
    d['aero.INI'] = b'b'
    assert dict(d) == {'Aero.ini': b'b'}
    assert d.copy()['AERO.ini'] == b'b'
