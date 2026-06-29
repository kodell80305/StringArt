#!/usr/bin/env python3
"""Example: generate string art from an Einstein portrait."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stringart import string_art


def main():
    string_art(
        input_file_path="input/einstein.png",
        output_dir_path="output/einstein",
        output_file_name_prefix="einstein",
        invert_input=True,
        invert_output=True,
        num_pins=256,
        thread_thickness=0.15,
        frame_diameter=614.4,
        pin_side_length=2,
        super_sampling_window_width=8,
        min_angle=3.141592653589793 / 8,
        data_path="./data",
    )


if __name__ == "__main__":
    main()
