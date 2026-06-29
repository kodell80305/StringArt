"""Index conversion utilities for image grids."""

import numpy as np


def index_to_row_and_col(index, image_width):
    index = np.asarray(index, dtype=np.int64)
    row = (index - 1) // image_width + 1
    col = (index - 1) % image_width + 1
    return row, col


def row_and_col_to_index(row, col, image_width):
    row = np.asarray(row, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    return image_width * (row - 1) + col


def row_and_col_span(row, col, num_rows, num_cols=None):
    if num_cols is None:
        num_cols = num_rows

    row = np.atleast_1d(row)
    col = np.atleast_1d(col)
    n = row.size

    off_rows = num_rows // 2
    off_cols = num_cols // 2

    row_min = row - off_rows
    col_min = col - off_cols

    step_rows = num_rows - 1
    step_cols = num_cols - 1
    num_entries = num_rows * num_cols

    row_shift = np.tile(np.arange(0, step_rows + 1), num_cols)
    row_shift = np.tile(row_shift, (n, 1))
    row_span = np.tile(row_min[:, None], (1, num_entries)) + row_shift

    col_shift = np.repeat(np.arange(0, step_cols + 1), num_rows)
    col_span = np.tile(col_min[:, None], (1, num_entries)) + col_shift
    return row_span, col_span


def high_res_to_low_res_index(high_res_index, high_res_width, low_res_width):
    assert high_res_width % low_res_width == 0
    filter_width = high_res_width // low_res_width

    row_high_res, col_high_res = index_to_row_and_col(high_res_index, high_res_width)
    return row_and_col_to_index(
        np.floor((row_high_res - 1) / filter_width).astype(np.int64) + 1,
        np.floor((col_high_res - 1) / filter_width).astype(np.int64) + 1,
        low_res_width,
    )


def low_res_to_high_res_index(low_res_index, low_res_width, high_res_width):
    assert high_res_width % low_res_width == 0
    filter_width = high_res_width // low_res_width

    row_low_res, col_low_res = index_to_row_and_col(low_res_index, low_res_width)
    offset = -0.5 * filter_width + 1

    row_high_res_span, col_high_res_span = row_and_col_span(
        filter_width * row_low_res + offset,
        filter_width * col_low_res + offset,
        filter_width,
        filter_width,
    )
    return row_and_col_to_index(row_high_res_span, col_high_res_span, high_res_width)


def accumarray(indices, values, size):
    """MATLAB-compatible 1-based accumarray."""
    out = np.zeros(size, dtype=np.result_type(values, np.float64))
    idx = np.asarray(indices, dtype=np.int64) - 1
    np.add.at(out, idx, np.asarray(values))
    return out
