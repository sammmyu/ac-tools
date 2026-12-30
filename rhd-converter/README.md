# rhd-converter

Converts an Assetto Corsa car mod between left- and right-hand drive by editing the mod's model, animation and config files directly. The result is a new car folder next to the original (`<car>_rhd` or `<car>_lhd`) that Content Manager nests under it, the way it does the Kunos S1 cars. The original is never modified.

Built and checked against two cars, both LHD to RHD:

| Car | Settings | What it exercises |
| --- | --- | --- |
| Renault Mégane R.S. Trophy 2012 (mod) | `cars\megane_rs_trophy_2012.json` | unpacked data, models named after the folder, gear lever |
| BMW M3 E92 Step1 (Kunos) | `cars\bmw_m3_e92_s1.json` | packed `data.acd`, models named after the base car, older matrix animations, paddles, a centre stack angled at the driver |

## Use

From the repo root, after the setup in the top-level README:

```powershell
.venv\Scripts\python.exe -m acrhd rhd-converter\cars\megane_rs_trophy_2012.json --install
```

- Without `--install` it only builds into `rhd-converter\build\<car>_rhd\`, renders before/after pictures into `build\previews\<car>_rhd\` and writes what it did to every piece into `build\<car>_rhd.report.json`.
- `--no-previews` skips the pictures.
- An existing output folder is only replaced if this tool created it (it contains `.acrhd_generated`).
- Look at the pictures before installing. Each is the same view before (top) and after (bottom), the second seen through the mirrored camera, so a correct conversion looks like a mirror image in which all lettering still reads.

Tests (they check a finished build, so build first):

```powershell
.venv\Scripts\python.exe -m pytest rhd-converter
```

## How it works

- **Cockpit.** Pieces whose textures carry readable text are slid across so they still read correctly; everything else is mirrored. Groups that must keep their internal layout (steering wheel, gauge cluster, pedals, heater panel) move as one unit. A label carried across on its own is put back at the height it stood off its surface, because the mirrored surface under it rarely matches to the fraction of a millimetre that matters.
- **Driver.** The seated pose and the steering and shifting animations are mirrored with left and right limbs swapped. With a gear lever the other hand now shifts. With paddles, which keep their sides, the two hand animations are mirrored and exchanged instead, so the right hand still pulls the upshift.
- **Models.** Every model `lods.ini` names is converted, whatever it is called. Animations that carry a moved part (wipers, anything inside the steering wheel) are rewritten to match, in both the quaternion and the older matrix layout.
- **Data.** A packed `data.acd` is read directly. The result always gets an unpacked `data\` folder, because a packed file only opens under the folder name it was made for.
- **Also.** Front wipers, camera and eye positions, sound bank name, and the `parent` link and badge in `ui/`.

## Adding a car

Each car needs a settings file in `cars/`; start from the one that is closer to your car. The car needs unencrypted `.kn5` files; its data may be packed or not.

| Key | Meaning |
| --- | --- |
| `source`, `driver_dir` | Car folder and driver-model folder, relative to the `assettocorsa` folder (found through Steam; set `AC_ROOT` if that fails). |
| `interior_roots` | Nodes whose contents are the cabin. |
| `interior_extra` | Name patterns of cabin meshes that live outside those nodes. |
| `lod_interior` | The same per lower-detail model, keyed by what follows the main model's name (`"_LOD_1": ["CHASSIS_mesh_SUB7"]`), for cabins baked into meshes whose names mean something else in the other models. |
| `text_textures` | Textures that carry lettering or icons. |
| `groups` | Units that keep their own layout; see below. |
| `swap_nodes` | Pairs of mirror-image nodes that hold cabin parts and are animated, such as door cards under their door's hinge. Their meshes change node, so each card opens with the door it ends up on. |
| `mirror_wipers`, `wiper_nodes`, `wiper_meshes` | Front wipers: the nodes, and the plain meshes they are merged into in models without those nodes. |
| `driver_seat_x` | Half the distance the driver's legs slide. Normally the pedals' `center`, so the feet stay on them. |
| `views`, `preview_hide` | Extra or replacement preview views, `name: [eye, target, field of view, {options}]`, and nodes to leave out of the pictures (default: the low-detail cockpit). |

A group is selected by `nodes` (whole transform nodes, with their pivots), `meshes` (name patterns) or `boxes` (every connected piece that lies wholly inside one, optionally only if at least `min_width` wide):

| Key | Meaning |
| --- | --- |
| `center` | X of the unit's own centre line. The unit ends up the same distance the other side of the car. |
| `yaw`, `z` | For a unit built into a panel that is angled at the driver: the panel's angle in degrees, seen from above, and the depth at which `center` was measured. The unit then turns by twice that angle as it crosses and sits flush in the mirrored panel. |
| `reseat` | Put the unit's labels back at their old height over the surface behind them. For labels that are moved without the panel they are printed on. |
| `action` | `"mirror"`: leave these pieces to the default treatment after all, when a larger box would catch them. `"remove"`: delete them. |

Finding the numbers: build with a rough file, look at the pictures and the report, adjust. The report lists every piece with its bounding box, which is what boxes are made from.

## Known limits

- The dash is mirrored as a whole, so what is moulded into it changes side with it: on the E92 the handbrake and the radio's volume knob end up nearer the driver, where the real right-hand-drive car keeps them on the left. The lettering on top is put back in reading order.
- A part with no room on the other side has to go. The E92's footrest is removed: beside the tunnel, where a right-hand-drive car has it, the clutch now sits.
- The driver's legs slide with the pedals while the body is mirrored, so the two can end up a few centimetres apart at the hip.
- Baked shadows stay where the original parts were.
- Normal-mapped trim on mirrored pieces is lit slightly wrong left to right.
- Converting RHD to LHD is only wired up for naming; the cockpit logic has not been run in that direction.
