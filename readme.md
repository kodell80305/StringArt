#### String Art - A fork from [Exception1984/StringArt](Exception1984/StringArt)

#### Matlab

The original software to generate the path files is written in [MatLab](https://www.mathworks.com/products/matlab.html). It will not work in [GNU Octave](https://www.gnu.org/software/octave/) yet.

Simply start one of the example files, e.g. `example_einstein.m`

#### Python

The MATLAB code has been ported to Python. The Python package lives in the [`python/stringart`](python/stringart) directory.

Install dependencies:

```bash
pip install -r python/requirements.txt
```

Run an example from the repository root:

```bash
python python/examples/example_einstein.py
```

Or call the API directly:

```python
from stringart import string_art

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
```

G-code post-processing scripts are also in the [`python`](python) folder:

- `string_post.py` converts a `.pins` / result file to machine G-code
- `drill.py` generates pin drilling G-code

#### Ready Examples

Paths that are already generated are in the [ready_examples](https://github.com/bdring/StringArt/tree/master/ready_examples) folder with low res previews.



![Bill](https://github.com/bdring/StringArt/blob/master/ready_examples/bill.png?raw=true)

##### 