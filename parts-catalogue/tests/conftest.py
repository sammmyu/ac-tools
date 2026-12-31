"""Most tests run on a made-up car, so no game install is needed. Its numbers are round ones of the right size, not
any real car's. The few that use a real car skip when the game is not there; set ACPARTS_TEST_CAR to use another."""
import os
from pathlib import Path

import pytest
from acrhd import acd
from acrhd.paths import ac_root

CAR_INI = """[HEADER]
VERSION=1

[INFO]
SCREEN_NAME=Test Car

[BASIC]
TOTALMASS=1600\t\t; total vehicle weight in kg with driver and no fuel
"""

SUSPENSIONS = """[HEADER]
VERSION=1

[BASIC]
WHEELBASE=2.70
CG_LOCATION=0.52\t\t; front weight share

[ARB]
FRONT=20000
REAR=7000

[FRONT]
TYPE=STRUT
TRACK=1.55
ROD_LENGTH=0.030\t\t; push rod length in meters
HUB_MASS=50
SPRING_RATE=60000\t\t; wheel rate
PROGRESSIVE_SPRING_RATE=0
BUMP_STOP_RATE=100000
BUMPSTOP_UP=0.070
BUMPSTOP_DN=0.020
PACKER_RANGE=0.100
DAMP_BUMP=5000
DAMP_FAST_BUMP=2400
DAMP_FAST_BUMPTHRESHOLD=0.055
DAMP_REBOUND=8000
DAMP_FAST_REBOUND=4000
DAMP_FAST_REBOUNDTHRESHOLD=0.130

[REAR]
TYPE=DWB
TRACK=1.55
ROD_LENGTH=0.040
HUB_MASS=55
SPRING_RATE=45000
PROGRESSIVE_SPRING_RATE=0
BUMP_STOP_RATE=100000
BUMPSTOP_UP=0.060
BUMPSTOP_DN=0.020
PACKER_RANGE=0.110
DAMP_BUMP=4400
DAMP_FAST_BUMP=2000
DAMP_FAST_BUMPTHRESHOLD=0.055
DAMP_REBOUND=7700
DAMP_FAST_REBOUND=3800
DAMP_FAST_REBOUNDTHRESHOLD=0.120
"""


def compound(sfx, name, short, grip, wear, heat):
    out = ''
    for sec, width, radius in (('FRONT', 0.245, 0.327), ('REAR', 0.265, 0.3345)):
        out += f"""[{sec}{sfx}]
NAME={name}
SHORT_NAME={short}
WIDTH={width}
RADIUS={radius}\t\t\t; tyre radius in meters
RIM_RADIUS=0.254
DY0={grip + 0.03:.4f}
DY1=-0.050
DX0={grip + 0.01:.4f}
DX1=-0.046
WEAR_CURVE={wear}_{sec.lower()}.lut\t\t; file with lookup table to call
FZ0=3200
LS_EXPY=0.83
LS_EXPX=0.90
DY_REF={grip:.2f}
DX_REF={grip + 0.02:.2f}

"""
    for sec in ('FRONT', 'REAR'):
        out += f"""[THERMAL_{sec}{sfx}]
SURFACE_TRANSFER=0.0130
FRICTION_K=0.044
PERFORMANCE_CURVE={heat}\t\t;File to use for temperature/grip relation

"""
    return out


TYRES_HEAD = """[HEADER]
VERSION=10

[COMPOUND_DEFAULT]
INDEX=1

"""
STREET = compound('', 'Street', 'ST', 1.23, 'street', 'tcurve_street.lut')
SEMIS = '; SEMISLICKS\n\n' + compound('_1', 'Semislicks', 'SM', 1.28, 'semis', 'tcurve_semis.lut')

ENGINE = """[HEADER]
VERSION=1
POWER_CURVE=power.lut

[ENGINE_DATA]
LIMITER=8000
"""
POWER = '0|100\n1000|200\n4000|340\n6000|330\n8000|300\n8500|0\n'
DRIVETRAIN = '[HEADER]\nVERSION=3\n\n[CLUTCH]\nMAX_TORQUE=450\n'
BRAKES = """[HEADER]
VERSION=1

[DATA]
MAX_TORQUE=3000\t\t\t; Maximum Brake torque in Nm
FRONT_SHARE=0.66\t\t\t; Percentance of brake torque at front axis
HANDBRAKE_TORQUE=2000
"""
SETUP = """[DISPLAY_METHOD]
SHOW_CLICKS=1

[PRESSURE_LF]
SHOW_CLICKS=0
TAB=TYRES
NAME=Pressure LF
MIN=15
MAX=40
STEP=1
POS_X=0
POS_Y=2
HELP=HELP_LF_PRESSURE
"""
WEAR = '0|100\n10|98\n25|80\n30|70\n'
HEAT = '0|0.80\n60|0.98\n75|1.0\n95|1.0\n105|0.97\n140|0.95\n160|0.88\n250|0.60\n'
CARD = """{
\t"name": "Test Car",
\t"brand": "Nobody",
\t"specs": {
\t\t"bhp": "400bhp",
\t\t"torque": "400Nm",
\t\t"weight": "1525kg",
\t\t"pwratio": "3.81kg/hp"
\t},
\t"torqueCurve": [["0","0"],["4000","400"],["8000","350"]],
\t"powerCurve": [["0","0"],["4000","225"],["8000","400"]]
}
"""


def data(tyres=TYRES_HEAD + STREET + SEMIS, setup=SETUP, **more):
    """The made-up car's data files, with Windows line ends as the game's own files have."""
    files = {'car.ini': CAR_INI, 'suspensions.ini': SUSPENSIONS, 'tyres.ini': tyres, 'engine.ini': ENGINE, 'power.lut': POWER,
             'drivetrain.ini': DRIVETRAIN, 'brakes.ini': BRAKES, 'setup.ini': setup, 'street_front.lut': WEAR, 'street_rear.lut': WEAR,
             'semis_front.lut': WEAR, 'semis_rear.lut': WEAR, 'tcurve_street.lut': HEAT, 'tcurve_semis.lut': HEAT, **more}
    return acd.Data({k: v.replace('\n', '\r\n').encode('latin-1') for k, v in files.items() if v is not None})


def make_car(folder, packed=False, **kw):
    (folder / 'ui').mkdir(parents=True)
    (folder / 'body.kn5').write_bytes(b'model')
    (folder / 'ui' / 'ui_car.json').write_bytes(CARD.replace('\n', '\r\n').encode())
    files = data(**kw)
    if packed:
        acd.write_acd(folder / 'data.acd', files, folder.name)
    else:
        acd.save_data(folder, files)
    return folder


def snapshot(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in Path(d).rglob('*') if p.is_file()}


@pytest.fixture
def files():
    return data()


@pytest.fixture(scope='session')
def real_car():
    p = Path(os.environ.get('ACPARTS_TEST_CAR') or ac_root() / 'content' / 'cars' / 'bmw_m3_e92_s1')
    if not p.is_dir():
        pytest.skip(f'test car not found: {p}')
    return p
