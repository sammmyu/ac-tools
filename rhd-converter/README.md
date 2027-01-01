# rhd-converter

Converts an Assetto Corsa car mod between left- and right-hand drive by editing the mod's model, animation and config files directly. The result is a new car folder next to the original (`<car>_rhd` or `<car>_lhd`) that Content Manager nests under it, the way it does the Kunos S1 cars. The original is never modified.

Built and checked against two cars, both LHD to RHD:

| Car | Folder | What it exercises |
| --- | --- | --- |
| Renault Mégane R.S. Trophy 2012 (mod) | `renault_sport_megane_rs_trophy_2012` | unpacked data, models named after the folder, gear lever |
| BMW M3 E92 Step1 (Kunos) | `bmw_m3_e92_s1` | packed `data.acd`, models named after the base car, older matrix animations, paddles, a centre stack angled at the driver |

The rules that work the settings out were also run on nine Kunos cars, six from left- to right-hand drive (Abarth 500, BMW M3 E30, Ferrari 458, Mazda MX-5 ND, Audi R8 Plus, Lotus Elise SC) and three the other way (Toyota AE86, Nissan Skyline R34, Toyota Supra Mk IV). All nine build, and were checked in the tool's before/after pictures only, not in the game. What is still wrong on them is under [Known limits](#known-limits).

## Use

From the repo root, after the setup in the top-level README, give it the car's folder name:

```powershell
.venv\Scripts\python.exe -m acrhd renault_sport_megane_rs_trophy_2012 --install
```

- A car's settings live in `cars\<folder name>.json`. If there is none the tool works one out from the car's own files and writes it, then converts; see [Where the settings come from](#where-the-settings-come-from). The file is yours to adjust and is used as it stands from then on. No settings files are kept in the repo (`cars\*.json` is git-ignored).
- Without `--install` it only builds into `rhd-converter\build\<car>_rhd\`, renders before/after pictures into `build\previews\<car>_rhd\` and writes what it did to every piece into `build\<car>_rhd.report.json`.
- `--no-previews` skips the pictures.
- An existing output folder is only replaced if this tool created it (it contains `.acrhd_generated`).
- Look at the pictures before installing. Each is the same view before (top) and after (bottom), the second seen through the mirrored camera, so a correct conversion looks like a mirror image in which all lettering still reads.
- A path to a car folder, or to a settings file, works in place of the name.

To only work the settings out, or to do it again after the rules have changed:

```powershell
.venv\Scripts\python.exe -m acrhd derive renault_sport_megane_rs_trophy_2012 --force
```

Tests. Most check a finished build of the two cars above, so build both first; they are skipped without the game or a build. They work the settings out again themselves rather than read `cars\`, so a build made from a file you have edited, or from older rules, will fail them: run `derive --force` and build again.

```powershell
.venv\Scripts\python.exe -m pytest rhd-converter
```

## How it works

- **Cockpit.** Pieces whose textures carry readable text are slid across so they still read correctly; everything else is mirrored. Groups that must keep their internal layout (steering wheel, gauge cluster, pedals, heater panel) move as one unit. A solid button with its symbol printed on it is mirrored like the rest, and the picture on its face is turned back within its own patch of the texture. The inside mirror's glass, as named in `data\mirrors.ini`, has its picture turned back too, so the view behind stays the right way round. A label carried across on its own is put back at the height it stood off its surface, because the mirrored surface under it rarely matches to the fraction of a millimetre that matters. Where two surfaces overlap and the label would end up hidden under the outer one, it goes onto that one.
- **Driver.** The seated pose and the steering and shifting animations are mirrored with left and right limbs swapped. With a gear lever the other hand now shifts. With paddles, which keep their sides, the two hand animations are mirrored and exchanged instead, so the right hand still pulls the upshift.
- **Models.** Every model `lods.ini` names is converted, whatever it is called. Animations that carry a moved part (wipers, anything inside the steering wheel) are rewritten to match, in both the quaternion and the older matrix layout.
- **Data.** A packed `data.acd` is read directly. The result always gets an unpacked `data\` folder, because a packed file only opens under the folder name it was made for.
- **Also.** Front wipers, camera and eye positions, sound bank name, and the `parent` link and badge in `ui/`.
- **Wipers that Custom Shaders Patch sweeps.** Some cars have no wiper animation and give the patch pivots, blade ends and a sweep angle under `[ANIMATED_WIPER_...]` in `extension\ext_config.ini`. Those are reflected with the wipers, and the sweep turned the other way. Nothing else in that file is changed.

## Where the settings come from

`acrhd\derive.py` reads the car and writes the settings file. It measures; it does not look at pictures. What it finds, and how:

| Setting | How it is found |
| --- | --- |
| Cabin | The `COCKPIT_HR` and `COCKPIT_LR` nodes. Outside them, any mesh with a lopsided piece at the driver's place (an inside mirror, the back of a screen). From a mesh that spans the car only those pieces are taken; when a lower-detail model has ten or more of them in one mesh, the whole cabin is baked in, and everything goes that lies where the detailed cabin has something. A steering wheel that hangs beside the cabin's node counts as cabin too. |
| Lettering | A small texture counts whole when it is only ever used one way round, sits on flat pieces, and its image shows small sharp shapes: a set of dial faces, a display. A sheet that lettering shares with trim is settled piece by piece: a lettered piece is flat, drawn one way round, and shows sharp shapes over its own patch of the sheet. On a solid piece the same goes for each face of it. A shading map has sharp creases too, so a sheet only counts when some of its pieces show a shape clear inside their patch, as a letter is and a crease is not. Two pieces that show one patch both ways round side by side are a pair of arrows, and are left alone. |
| Wheel and stalks | The `STEER_HR` and `STEER_LR` nodes, plus loose pieces that start at the column behind the rim, on either side, and the caps and labels that touch them. A button or a switch's ring beside the column stays with the dash, and so does a ring round the column that is the same left to right. When the cowl the stalks come out of is not centred on the wheel, they cross about the cowl's line, as a group of their own. |
| Instruments | The needles and displays named in `analog_instruments.ini` and `digital_instruments.ini`, and the needles Custom Shaders Patch turns (`[ANALOG_INDICATOR_...]` in the car's own `extension/ext_config.ini`), with the faces the needles sweep and the lettered faces beside those. Behind the wheel they are one unit, centred where its surround is the same left to right, so the dials keep their order. Where the dials are not laid out the same left to right (a large speedometer one side, small gauges the other), each dial is carried on its own to the hole that was mirrored for it, and their order reverses. A blank screen that the game draws on goes with the cluster when it is the twin of a dial on the other side. A display elsewhere on the dash is a unit of its own, also when it hangs under the car's body and not under its cabin (a screen added to the car): it then crosses as a node, with its needles' pivots and its animation, and a part that an animation moves on it (a marker on a screen's gauge) crosses with it. A unit that is one node and travels as a whole (a screen that comes up out of the dash) has its way mirrored, so it arrives in the mirrored place. |
| Pedals and footrest | Small pieces in the driver's footwell that the passenger's footwell lacks. Near the column's line they are pedals, with the arms and housings that touch them; further out towards the door, a plate at least 5 cm wide and 12 cm tall is a footrest. With a clutch there is no room for it and it is removed. With 10 cm or more free between brake and footrest there is no clutch: the footrest is kept, beside the tunnel, and the pedals move over to clear it. |
| Label units | Lettered pieces that mirror onto each other about a line of their own: a heater panel, a row of radio buttons. The line and the panel's angle come from where the pairs sit. Labels that agree on a line while two or more others of their row lie beyond it agree by chance, and are left to their own buttons. A word built of several pieces that touch, standing alone (a seat badge, lettering on a sill), crosses as one. |
| Wipers | The nodes `car_wiper.ksanim` actually moves, at the front of the car. |
| Door cards | Animated mirror-image node pairs inside the cabin. |
| Parts that turn | Cabin nodes that an animation of the car's own moves, with a pivot more than 2 cm from the car's middle, that no unit carries: a light switch, a gear lever beside the centre line. |
| `driver_seat_x` | Halfway between the driver's hips and the pedals' centre line. |

These are rules of thumb. They are tuned on the two cars above, the nine listed at the top and a few others, and will misjudge some others, so read what the tool prints, look at the pictures, and edit the file where a car needs it. The two reference cars are meant to be fixed in the rules, not in their files: the tests check their builds against settings worked out on the spot.

The car needs unencrypted `.kn5` files, the standard node names above, and a driver on one side (`DRIVEREYES` in `car.ini`). Its data may be packed or not.

## The settings file

| Key | Meaning |
| --- | --- |
| `source`, `driver_dir` | Car folder and driver-model folder, relative to the `assettocorsa` folder (found through Steam; set `AC_ROOT` if that fails). |
| `interior_roots` | Nodes whose contents are the cabin. |
| `interior_extra` | Name patterns of cabin meshes that live outside those nodes. |
| `lod_interior` | The same per lower-detail model, keyed by what follows the main model's name (`"_LOD_1": ["CHASSIS_mesh_SUB7"]`; by the model's whole name where it is not named after the main one), for cabins baked into meshes whose names mean something else in the other models. |
| `lod_parts` | For a mesh that spans the car with cabin parts in it, most often a lower-detail one with the wheel and driver's place baked in: `{"_LOD_2": {"mesh": [boxes]}}`, or `"main"` for the most detailed model. Only the pieces inside the boxes are converted; the rest of the mesh is left alone. |
| `text_textures` | Textures that carry lettering or icons all over. |
| `text_regions` | Lettering that shares a texture with other things: `{"sheet.dds": {"way": -1, "boxes": [[[u, v], [u, v]]]}}`. A piece, or one face of a solid piece, is lettered when its patch of the texture lies wholly inside a box and is drawn the way round that reads (`way`; the other way is a copy someone mirrored, which mirroring puts right). |
| `groups` | Units that keep their own layout; see below. |
| `swap_nodes` | Pairs of mirror-image nodes that hold cabin parts and are animated, such as door cards under their door's hinge. Their meshes change node, so each card opens with the door it ends up on. |
| `mirror_nodes` | Nodes whose frames are reflected before the cabin is mirrored, so a part that an animation turns keeps its pivot: mirrored piece by piece, it would land on the other side and swing about the pivot it left behind. Their animations are reflected with them. |
| `mirror_wipers`, `wiper_nodes`, `wiper_meshes` | Front wipers: the nodes, and the plain meshes they are merged into in models without those nodes. |
| `driver_seat_x` | Half the distance the driver's legs slide. Between the hips and the pedals' `center`, so the feet stay near the pedals and the hips near the mirrored body. |
| `views`, `preview_hide` | Extra or replacement preview views, `name: [eye, target, field of view, {options}]`, and nodes to leave out of the pictures (default: the low-detail cockpit). |

A group is selected by `nodes` (whole transform nodes, with their pivots), `meshes` (name patterns) or `boxes` (every connected piece that lies wholly inside one, optionally only if at least `min_width` wide):

| Key | Meaning |
| --- | --- |
| `center` | X of the unit's own centre line. The unit ends up the same distance the other side of the car. |
| `yaw`, `z` | For a unit built into a panel that is angled at the driver: the panel's angle in degrees, seen from above, and the depth at which `center` was measured. The unit then turns by twice that angle as it crosses and sits flush in the mirrored panel. |
| `reseat` | Put the unit's labels back at their old height over the surface behind them. For labels that are moved without the panel they are printed on. |
| `text_only` | The boxes pick up lettered pieces only, so a box drawn round a row of labels leaves the buttons under them to the mirrored dash. |
| `action` | `"mirror"`: leave these pieces to the default treatment after all, when a larger box would catch them. `"remove"`: delete them. |

Changing the numbers by hand: build, look at the pictures and the report, adjust. The report lists every piece with its bounding box, which is what boxes are made from.

## Known limits

- The dash is mirrored as a whole, so what is moulded into it changes side with it: on the E92 the handbrake and the radio's volume knob end up nearer the driver, where the real right-hand-drive car keeps them on the left. The lettering on top is put back in reading order.
- A part with no room on the other side has to go. The footrest is removed on both reference cars, as on any with a clutch: beside the tunnel, where a right-hand-drive car has it, the clutch now sits. Its baked shadow stays behind, which on the Mégane shows as a dark patch beside the throttle.
- The instrument faces cross as a unit but the housings they sit in are mirrored with the dash. Where the two outer dials sit at different heights (the Mégane), a face ends up a few millimetres off centre in its ring. Where the dials differ in size (the Supra, the Abarth's boost gauge) each crosses to its mirrored hole instead, so the speedometer and the small gauges change sides.
- Lettering on a curved piece is not recognised and stays mirrored: the shift pattern on the Abarth's and the Supra's gear knobs. So does lettering baked into a large trim texture with no piece of its own (the passenger airbag strip on the MX-5).
- A label can still end up partly under the surface it was put back on, where that surface curves or leans differently from the one it came from. Give it a group of its own, without `reseat`, and adjust `center` and `yaw` until it sits clear.
- Switches on a door can get each other's symbols, when two different ones happen to sit like a pair. And where the door's lining hangs under the outside door and not in the cabin, it is not found, and the driver's switches stay on the old side: list its nodes in `interior_extra` and `swap_nodes`.
- A throttle that stands far from the steering column and touches no other pedal is not found, and is mirrored to the wrong side of the brake (the Ferrari 458).
- Letters that are separate solid parts with a plain texture (raised chrome lettering) are not recognised and end up reading backwards: give them a group.
- A row of solid buttons is mirrored, so the buttons change order (radio presets run 6 to 1) even though each still reads.
- The settings are worked out by rules tuned on fifteen cars, all but the two reference cars checked in pictures only. A car with unusual node names or instruments that neither the data files nor the car's patch config name will need its file corrected by hand.
- The driver's legs slide with the pedals while the body is mirrored, so the two can end up a few centimetres apart at the hip.
- Baked shadows stay where the original parts were.
- Normal-mapped trim on mirrored pieces is lit slightly wrong left to right.
- Converting RHD to LHD has been run on three cars and checked in pictures only; neither reference car goes that way.
