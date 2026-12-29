# ac-tools

Personal tools for working with Assetto Corsa car mods. Each tool lives in its own folder.

| Tool | What it does |
|---|---|
| [rhd-converter](rhd-converter/) | Converts a car between left- and right-hand drive and installs it nested under the original. |

## Setup

One shared virtual environment at the repo root; each tool is installed into it in editable mode.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e "rhd-converter[dev]"
```

No game or mod assets belong in this repo. Converted cars, previews and other generated output go to `build/` and `out/` folders, which are ignored.
