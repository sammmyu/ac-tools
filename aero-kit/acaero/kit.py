"""The settings for one aero kit, shared by the part generators, the physics, the builder and the GUI.

Lengths are metres, angles degrees. Model space is the .kn5's: Y up, +Z towards the front of the car.
"""
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Wing:
    enabled: bool = True
    span: float = 1.5
    chord: float = 0.28
    angle: float = 5.0              # angle of attack, used for both the mesh and the physics default
    height: float = 0.26            # above the boot deck
    fore_aft: float = 0.0           # + moves it forward from the automatically found spot
    upright_spacing: float = 0.8
    upright_len: float = 0.15
    endplate_h: float = 0.20
    endplate_len: float = 0.34
    camber: float = 0.06
    thickness: float = 0.12
    plate_t: float = 0.008
    mount: str = 'standard'         # one of WING_MOUNTS
    mount_offset: float = 0.0       # + moves the feet of the uprights forward on the boot; the blade stays put
    elements: int = 1               # 2 adds a flap behind and above the main blade
    flap_chord: float = 0.4         # as a fraction of the main chord
    flap_angle: float = 25.0        # relative to the main blade
    endplate: str = 'rect'          # one of ENDPLATES
    replace_stock: bool = False     # take the car's own fixed rear wing off first, where it has one
    stock_share: float = 0.7        # how much of the car's rear aero section that wing accounted for: a guess, as the
                                    # game's data has one figure for the whole rear of the car


WING_MOUNTS = ('standard', 'swan')              # uprights under the blade, or hung from above its top surface
ENDPLATES = ('rect', 'cut', 'swept', 'none')    # plain rectangle, rear lower corner cut away, raked back, or no plates


@dataclass
class Splitter:
    enabled: bool = True
    protrusion: float = 0.07        # how far the lip sticks out past the bumper
    depth: float = 0.45             # how far it reaches back under the car
    thickness: float = 0.012
    drop: float = 0.0               # + lowers the plate below the automatically found height
    corner_fade: float = 0.3
    band: float = 0.1
    smooth_deg: float = 4.0
    skirt_inset: float = 0.025
    skirt_max: float = 0.12
    underside: str = 'plain'        # one of SPLITTER_UNDERSIDES
    trim: int = 2                   # where its pit setting starts: 0 (least downforce) to 4 (most), 2 as designed
    tunnel_rise: float = 0.06       # how far the tunnels' roofs rise by their exits; held to what the bumper leaves room for


# a flat plate; one that ramps up ahead of each front wheel as far as the bumper above allows; or one whose ramps go
# on up inside the bumper, as if its undertray had been cut away for them
SPLITTER_UNDERSIDES = ('plain', 'tunnels', 'cut')


@dataclass
class Canards:
    enabled: bool = True
    count: int = 2                  # per side
    length: float = 0.3
    width: float = 0.1
    rise: float = 14.0
    curl: float = 0.35
    heights: list | None = None     # explicit mount heights; None lets the fit choose
    thickness: float = 0.005
    taper: float = 0.45
    gap_to_arch: float = 0.05
    min_spacing: float = 0.1
    min_side: float = 0.35


@dataclass
class Floor:
    enabled: bool = False           # off unless asked for, so kit files from before the floor existed build as they did
    rear: str = 'diffuser'          # one of FLOOR_REARS; 'flat' ignores the five diffuser settings below
    diffuser_len: float = 0.80      # length of the ramp, measured forward from its exit under the tail
    diffuser_angle: float = 9.0     # held back automatically where the bodywork above leaves less room
    width: float = 1.0              # the diffuser's width as a share of the room between the rear tyres
    strakes: int = 4                # fences under the ramp, its two outer walls included; 0 leaves it bare
    overhang: float = 0.02          # how far the diffuser's exit reaches past the tail
    drop: float = 0.0               # + lowers the floor below the automatically found height
    thickness: float = 0.006
    inset: float = 0.03             # how far the floor's edge stays inside the sills and the wheel wells


FLOOR_REARS = ('diffuser', 'flat')    # the plate ramps up under the tail, or stays level and stops just short of it


@dataclass
class Kit:
    wing: Wing = field(default_factory=Wing)
    splitter: Splitter = field(default_factory=Splitter)
    canards: Canards = field(default_factory=Canards)
    floor: Floor = field(default_factory=Floor)
    material: str = 'carbon'        # 'carbon' or 'black'
    suffix: str = 'aero'            # output folder is <car>_<suffix>
    exclude_nodes: list = field(default_factory=list)   # extra node-name prefixes to keep out of the body fit

    PARTS = ('wing', 'splitter', 'canards', 'floor')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        k = cls()
        for f in fields(cls):
            if f.name not in d:
                continue
            cur = getattr(k, f.name)
            if f.name in cls.PARTS:
                known = {x.name for x in fields(cur)}
                unknown = set(d[f.name]) - known
                assert not unknown, f'unknown {f.name} settings: {sorted(unknown)}'
                setattr(k, f.name, type(cur)(**d[f.name]))
            else:
                setattr(k, f.name, d[f.name])
        return k

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), 'utf-8')

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text('utf-8')))


@dataclass
class Anchor:
    """Where a generated part acts aerodynamically, in model space, for the physics to pick up.

    span x chord is the part's total planform area (both sides together for canards); pos is on the centreline.
    """
    pos: tuple
    span: float
    chord: float
    angle: float = 0.0
    extra: dict | None = None       # numbers only one kind of part has; the floor's are listed in parts.build_floor


@dataclass
class PartMesh:
    """One generated mesh in model space. pos/normal (N,3) and uv (N,2) float32, idx (M,) uint32 triangles."""
    name: str
    kind: str       # one of Kit.PARTS
    pos: object
    normal: object
    uv: object
    idx: object
