# StringArt

A toolchain + hardware design for generating physical "string art" portraits. Pipeline:
1. **MATLAB stage** (`stringArt.m`, `example_*.m`) — image (`input/*.png`) → pin/edge path file (`.pins`).
2. **Python stage** (`python/string_post.py`, `python/drill.py`) — path file → CNC G-code (`.nc`).
3. **Hardware/CAD assets** (`parts/`, `STEP/`) — files to build the physical machine.

## Cursor Cloud specific instructions

- There is **no package manager, build system, lint config, or test suite** in this repo. Nothing to `pip install` — the Python scripts use the standard library only (Python 3 is preinstalled).
- **MATLAB stage cannot run in this cloud VM.** MATLAB is proprietary/license-gated and not installed, and per `readme.md` the code does **not** work in GNU Octave. Use the pre-generated path files in `ready_examples/` (`bill.pins`, `mlk.pins`, `tesla.pins`) to exercise the Python stage without MATLAB.
- **Run the Python G-code post-processor:** `python3 python/string_post.py <path-to.pins>` (e.g. `ready_examples/bill.pins`). It prints line/thread-length stats and writes a `.nc` G-code file.
  - Gotcha: `string_post.py` hardcodes a Windows path separator (`'\\'`) when building the output filename, so on Linux the output file is created in the **current working directory** with a literal backslash in its name (e.g. `.\bill.nc`), not inside the input's folder. The G-code content itself is correct. Run from a scratch dir if the odd filename is inconvenient.
- **Run the drill G-code generator:** `python3 python/drill.py` — writes `drill.nc` into the current working directory (256 pin holes by default).
- The generated `.nc` G-code is meant for a grbl/FluidNC-style CNC controller (the physical "string machine"); it cannot be executed/verified here beyond inspecting the G-code text.
