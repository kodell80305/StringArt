# AGENTS.md

## Cursor Cloud specific instructions

This repo is the **StringArt** fabrication toolchain. It has two distinct stages and **no package dependencies / no build system** (no `package.json`, `requirements.txt`, Docker, or CI).

- **MATLAB stage** (≈45 `.m` files in the repo root, e.g. `stringArt.m`, `example_einstein.m`): the core image→pin-path optimizer. This stage is **not runnable in Cursor Cloud** — it requires a licensed MATLAB install (with the Image Processing Toolbox) and per `readme.md` does **not** work in GNU Octave. Neither MATLAB nor Octave is installed.
- **Python stage** (`python/string_post.py`, `python/drill.py`): converts a MATLAB pin sequence into CNC/GRBL G-code. Uses **only the Python 3 standard library**, so `python3` (3.12 is preinstalled) is the only runtime needed — nothing to `pip install`.

Runnable/testable scope in Cursor Cloud is the **Python G-code stage**. There are no long-running services, servers, ports, or databases.

How to run (from a scratch dir to avoid clutter — these scripts write G-code `.nc` files next to their input):

- `python3 python/string_post.py <path-to.pins>` — converts a pin file to G-code. Use the committed `ready_examples/*.pins` (e.g. `ready_examples/tesla.pins`) to test without MATLAB.
- `python3 python/drill.py` — writes `drill.nc` (pin-hole drilling G-code) in the current directory; takes no arguments.

Non-obvious gotchas:

- `python/string_post.py` hardcodes a Windows path separator (`'\\'`) when building the output filename, so on Linux it creates the output `.nc` file in the **current working directory** with a literal backslash in its name (e.g. `.\tesla.nc`) rather than alongside the input. Run from a throwaway directory.
- `python` is not on PATH; use `python3`.
- There is no lint config; `python3 -m py_compile python/*.py` is a reasonable compile/sanity check.
