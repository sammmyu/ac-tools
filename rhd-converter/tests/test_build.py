"""Text edits the build makes, on made-up text: no game or car needed."""
from acrhd.build import mirror_patch_wipers

CONFIG = """[INCLUDE: common/materials_glass.ini]
[LIGHT_HEADLIGHT_0]
POSITION = 0.71, 0.66, 1.9
[ANIMATED_WIPER_...]
MESHES = blade.1, arm.1 ; GROUP_0_PIVOT = 1, 2, 3 in a comment is not a setting
GROUP_0 = 'blade.1@A=*'
GROUP_0_ANGLE_TO = 85
GROUP_0_AXIS = 0, 0.7071, 0.7071
GROUP_0_AXIS_OFFSET_0 = 0.1, 0.7, 0.7
GROUP_0_END = -0.081, 0.9017, 0.9035
GROUP_0_PIVOT=0.624, 0.8031, 0.8089
GROUP_0_RUBBER_FROM = +0.4279, 0.8598, 0.7787
GROUP_0_RUBBER_OFFSET_POS = 0.4477
GROUP_0_RUBBER_TO = -0.0915, 0.8953, 0.9001
GROUP_0_SCALE_LUT = '(|0.000=1.000|1.003=0.926|)'
  GROUP_1_ANGLE_FROM = -5
GROUP_1_PIVOT = 0.1132, 0.82, 1.0074
[WIPERS_TRACE_...]
GROUP_0_PIVOT = 0.5, 0.5, 0.5
"""


def test_patch_wipers_are_reflected_and_nothing_else_is():
    out, n = mirror_patch_wipers(CONFIG.replace('\n', '\r\n'))
    assert n == 1
    was, now = CONFIG.splitlines(), out.split('\r\n')[:-1]
    changed = {a: b for a, b in zip(was, now, strict=True) if a != b}
    assert changed == {
        'GROUP_0_ANGLE_TO = 85': 'GROUP_0_ANGLE_TO = -85',                      # the sweep turns the other way
        'GROUP_0_AXIS_OFFSET_0 = 0.1, 0.7, 0.7': 'GROUP_0_AXIS_OFFSET_0 = -0.1, 0.7, 0.7',
        'GROUP_0_END = -0.081, 0.9017, 0.9035': 'GROUP_0_END = 0.081, 0.9017, 0.9035',
        'GROUP_0_PIVOT=0.624, 0.8031, 0.8089': 'GROUP_0_PIVOT=-0.624, 0.8031, 0.8089',
        'GROUP_0_RUBBER_FROM = +0.4279, 0.8598, 0.7787': 'GROUP_0_RUBBER_FROM = -0.4279, 0.8598, 0.7787',
        'GROUP_0_RUBBER_TO = -0.0915, 0.8953, 0.9001': 'GROUP_0_RUBBER_TO = 0.0915, 0.8953, 0.9001',
        '  GROUP_1_ANGLE_FROM = -5': '  GROUP_1_ANGLE_FROM = 5',
        'GROUP_1_PIVOT = 0.1132, 0.82, 1.0074': 'GROUP_1_PIVOT = -0.1132, 0.82, 1.0074',
    }, 'an axis lying in the mirror plane, the other sections and the comment are as they were'
    assert mirror_patch_wipers(out)[0] == CONFIG.replace('\n', '\r\n').replace('+0.4279', '0.4279'), 'twice is back where it began'


def test_a_config_without_them_is_untouched():
    text = '[WIPERS]\nWIND_OFFSET = 0.03\n'
    assert mirror_patch_wipers(text) == (text, 0)
