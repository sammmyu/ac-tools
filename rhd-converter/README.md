# rhd-converter

Converts an Assetto Corsa car mod between left- and right-hand drive by editing the mod's model, animation and config files directly. The result is a new car folder next to the original (`<car>_rhd` or `<car>_lhd`) that Content Manager nests under it, the way it does the Kunos S1 cars. The original is never modified.

Proof of concept: built and checked against one car (Renault Mégane R.S. Trophy 2012, LHD to RHD).

## Use

From the repo root, after the setup in the top-level README:

```powershell
.venv\Scripts\python.exe -m acrhd rhd-converter\cars\megane_rs_trophy_2012.json --install
```

- Without `--install` it only builds into `rhd-converter\build\` and renders before/after pictures into `build\previews\`.
- `--no-previews` skips the pictures.
- An existing output folder is only replaced if this tool created it (it contains `.acrhd_generated`).

Tests (they check a finished build, so build first):

```powershell
.venv\Scripts\python.exe -m pytest rhd-converter
```

## How it works

- **Cockpit.** Pieces whose textures carry readable text are slid across so they still read correctly; everything else is mirrored. Groups that must keep their internal layout (steering wheel, gauge cluster, pedals) move as one unit.
- **Driver.** The seated pose and the steering and shifting animations are mirrored with left and right limbs swapped.
- **Also.** Front wipers, lower-detail models, camera and eye positions, sound bank name, and the `parent` link and badge in `ui/`.

## Adding a car

Each car needs a settings file in `cars/`; see `megane_rs_trophy_2012.json`. It names the source folder (relative to the `assettocorsa` folder, which is found through Steam; set `AC_ROOT` if that fails), the interior nodes, the textures that carry text, the groups that move as one unit (by node name, mesh name or 3D box) and the driver's seat position. The car needs unencrypted `.kn5` files and an unpacked `data` folder.

## Known limits

- Baked shadows stay where the original parts were.
- Normal-mapped trim on mirrored pieces is lit slightly wrong left to right.
- Converting RHD to LHD is only wired up for naming; the cockpit logic has not been run in that direction.
