# ac-tools

Personal tools for working with Assetto Corsa car mods. Each tool lives in its own folder.

| Tool | What it does |
|---|---|
| [rhd-converter](rhd-converter/) | Converts a car between left- and right-hand drive and installs it nested under the original. |
| [aero-kit](aero-kit/) | Fits a rear wing, front splitter and canards to a car with matching aero physics, nested under the original. |
| [parts-catalogue](parts-catalogue/) | A modding shop: fits coilovers, anti-roll bars, brake pads, a big brake kit, tyres, a weight level and a power change from a catalogue of real-world numbers. |
| [wheel-kit](wheel-kit/) | Models aftermarket 18 or 19 inch wheels (a split-rim mesh, a ten spoke and a six spoke) and puts them on a car. |
| [ffb-gain](ffb-gain/) | An in-game app that sets the current car's force feedback gain, with room for long car names. |
| [car-volume](car-volume/) | An in-game app that turns down cars that are too loud and remembers the volume for each one. |
| [auto-blip](auto-blip/) | An in-game app that blips the throttle on downshifts made with an H-pattern shifter. |
| [replay-cams](replay-cams/) | Gives every layout of Fenryr's Nürburgring replay cameras that suit it. |

## Setup

One shared virtual environment at the repo root; each tool is installed into it in editable mode.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e "rhd-converter[dev]" -e "aero-kit[dev]" -e "parts-catalogue[dev]" -e "wheel-kit[dev]"
```

`aero-kit`, `parts-catalogue` and `wheel-kit` use the car data reader and the shared backup from `rhd-converter`, so install all four: a car that carries changes from several tools needs each of them there to be made again.

No game or mod assets belong in this repo. Converted cars, previews and other generated output go to `build/` and `out/` folders, which are ignored.
