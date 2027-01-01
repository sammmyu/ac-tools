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
    pads = [p['friction']['value'] for p in cat.brake_pads['parts']]
    assert [p['id'] for p in cat.brake_pads['parts']] == ['fast-road', 'track', 'race'] and pads == sorted(pads), 'mildest first'
    assert all(p['friction']['confidence'] == 'high' for p in cat.brake_pads['parts']), 'each tier is its maker\'s own figure'
    assert cat.brake_pads['stock']['friction']['confidence'] == 'estimate', 'and the road pad they are set against is not'
    assert [k['id'] for k in cat.brake_kit['parts']] == ['four-two', 'six-four'], 'smaller first'
    assert cat.brake_kit['parts'][0]['fitments'] == {}, 'the smaller kit has no real kit\'s sizes behind it yet'
    for kit in cat.brake_kit['parts']:
        assert kit['torque']['confidence'] == 'estimate'
        for platform, fit in kit['fitments'].items():
            stock = next(c for c in cat.cars if c['platform'] == platform)['brakes']
            for end in (fit['front'], fit['rear'], stock['front'], stock['rear']):
                assert end['pistons_mm'] and len(end['disc_mm']) == 2 and 0 < end['pad_height_mm'] < end['disc_mm'][0] / 2
    for tier in cat.coilovers['parts']:
        assert tier['frequency_hz']['confidence'] == 'estimate', 'the tier targets are this tool\'s own'
        lo, hi = tier['spring_range']['value']
        assert lo < 1 < hi, 'the kit\'s own spring is inside its tier\'s range'
        for fit in tier['fitments'].values():
            assert fit['springs_n_mm']['confidence'] in ('high', 'medium'), 'a fitment\'s springs come from the maker\'s own document or a dealer\'s listing'


def test_a_number_without_a_listed_source_or_a_known_confidence_is_refused():
    sources = dict(tuv={})
    _check(dict(a=dict(value=1, source='tuv', confidence='high')), sources, 'x')
    with pytest.raises(AssertionError, match='not listed'):
        _check(dict(a=[dict(value=1, source='forum', confidence='low')]), sources, 'x')
    with pytest.raises(AssertionError, match=str(CONFIDENCE[0])):
        _check(dict(a=dict(value=1, source='tuv', confidence='certain')), sources, 'x')


@pytest.mark.parametrize('folder, platform', [('bmw_m3_e92', 'bmw-e9x-m3'), ('bmw_m3_e92_s1', 'bmw-e9x-m3'), ('BMW_M3_E92_S1_rhd', 'bmw-e9x-m3'),
                                              ('mby_bmw_e46_m3', 'bmw-e46-m3'), ('mby_bmw_e46_m3_tuned', 'bmw-e46-m3'),
                                              ('renault_sport_megane_rs_trophy_2012_rhd', 'renault-megane-3-rs'), ('ad_renault_megane_rs', 'renault-megane-3-rs'),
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
