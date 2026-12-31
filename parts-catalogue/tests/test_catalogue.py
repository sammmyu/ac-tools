"""The catalogue files: every number says where it came from, and a car folder finds its platform by name."""
import json

import pytest

from acparts import catalogue
from acparts.catalogue import CONFIDENCE, _check


def test_the_catalogue_loads_with_every_number_sourced():
    cat = catalogue.load()
    assert [p['id'] for p in cat.coilovers['parts']] == ['street', 'clubsport', 'track']
    assert [p['id'] for p in cat.weight['parts']] == ['full', 'clubsport', 'gutted']
    assert [p['id'] for p in cat.anti_roll_bars['parts']] == ['street', 'track']
    for bar in cat.anti_roll_bars['parts']:
        for fit in bar['fitments'].values():
            assert all(fit[a]['holes'] == sorted(fit[a]['holes']) and fit[a]['holes'][0] > 1 for a in ('front', 'rear')), 'softest first'
    assert {p['short'] for p in cat.tyres['parts']} == {'A52', 'AD9'}
    for tier in cat.coilovers['parts']:
        assert tier['frequency_hz']['confidence'] == 'estimate', 'the tier targets are this tool\'s own'
        for fit in tier['fitments'].values():
            assert fit['springs_n_mm']['confidence'] == 'high', 'a fitment\'s springs come from the maker\'s own document'


def test_a_number_without_a_listed_source_or_a_known_confidence_is_refused():
    sources = dict(tuv={})
    _check(dict(a=dict(value=1, source='tuv', confidence='high')), sources, 'x')
    with pytest.raises(AssertionError, match='not listed'):
        _check(dict(a=[dict(value=1, source='forum', confidence='low')]), sources, 'x')
    with pytest.raises(AssertionError, match=str(CONFIDENCE[0])):
        _check(dict(a=dict(value=1, source='tuv', confidence='certain')), sources, 'x')


@pytest.mark.parametrize('folder, platform', [('bmw_m3_e92', 'bmw-e9x-m3'), ('bmw_m3_e92_s1', 'bmw-e9x-m3'), ('BMW_M3_E92_S1_rhd', 'bmw-e9x-m3'),
                                              ('bmw_m3_gt2', None), ('ks_porsche_cayman_gt4_std', None)])
def test_a_car_folder_finds_its_platform_by_name(folder, platform):
    p = catalogue.load().profile(folder)
    assert (p and p['platform']) == platform


def test_an_unknown_part_is_said_plainly():
    with pytest.raises(AssertionError, match="no tyres part 'slicks'"):
        catalogue.load().part('tyres', 'slicks')


def test_every_catalogue_file_is_plain_json_in_utf8():
    for p in catalogue.ROOT.rglob('*.json'):
        json.loads(p.read_text('utf-8'))
