# ac-tools

Personal tools for working with Assetto Corsa car mods. Each tool lives in its own folder.

| Tool | What it does |
|---|---|
| [rhd-converter](rhd-converter/) | Converts a car between left- and right-hand drive and installs it nested under the original. |
| [aero-kit](aero-kit/) | Fits a rear wing, front splitter and canards to a car with matching aero physics, nested under the original. |
| [parts-catalogue](parts-catalogue/) | A modding shop: fits coilovers, anti-roll bars, brake pads, a big brake kit, tyres, a weight level and a power change from a catalogue of real-world numbers. |
| [ffb-gain](ffb-gain/) | An in-game app that sets the current car's force feedback gain, with room for long car names. |
| [car-volume](car-volume/) | An in-game app that turns down cars that are too loud and remembers the volume for each one. |

## Setup

One shared virtual environment at the repo root; each tool is installed into it in editable mode.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e "rhd-converter[dev]" -e "aero-kit[dev]" -e "parts-catalogue[dev]"
```

`aero-kit` and `parts-catalogue` use the car data reader and the shared backup from `rhd-converter`, so install all three: a car that carries both an aero kit and parts needs both tools there to be made again.

No game or mod assets belong in this repo. Converted cars, previews and other generated output go to `build/` and `out/` folders, which are ignored.
