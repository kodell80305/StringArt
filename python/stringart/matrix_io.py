"""Matrix file I/O and sparse matrix construction."""

import os
import re

import numpy as np
from scipy import sparse

from .image_utils import resize_box
from .indexing import accumarray


def matrix_dir_name(domain_width, num_pins):
    return f"matrix_{domain_width}_{num_pins}Pins"


def _read_matrix_params(file_path):
    with open(file_path, "r", encoding="utf-8") as handle:
        values = [int(match.group(1)) for line in handle for match in [re.search(r"=\s*(\d+)", line)] if match]
    return values


def matrix_from_file(file_path, data_type="double"):
    params = _read_matrix_params(f"{file_path}.txt")
    rows, cols = params[0], params[1]

    dtype_map = {
        "double": np.float64,
        "int32": np.int32,
        "uint32": np.uint32,
        "logical": np.uint8,
    }
    dtype = dtype_map.get(data_type, np.float64)

    matrix = np.fromfile(f"{file_path}.bin", dtype=dtype)
    matrix = matrix.reshape(rows, cols)

    if data_type == "logical":
        return matrix.astype(bool)
    return matrix.astype(dtype, copy=False)


def matrix_to_file(matrix, file_path, data_type="double"):
    dtype_map = {
        "double": np.float64,
        "int32": np.int32,
        "uint32": np.uint32,
        "logical": np.uint8,
    }
    dtype = dtype_map.get(data_type, np.float64)

    array = np.asarray(matrix, dtype=dtype)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    array.tofile(f"{file_path}.bin")

    with open(f"{file_path}.txt", "w", encoding="utf-8") as handle:
        handle.write(f"m = {array.shape[0]}\n")
        handle.write(f"n = {array.shape[1]}\n")
        if sparse.issparse(matrix):
            nnz_value = matrix.nnz
        else:
            nnz_value = np.count_nonzero(array)
        handle.write(f"nnz = {nnz_value}\n")
        handle.write(f"type = {data_type}")


def load_fabricatable_edges_mask(matrix_path):
    return matrix_from_file(os.path.join(matrix_path, "fabricatableEdgesMask"), "logical").ravel()


def load_full_matrix(matrix_path, image_size):
    info_path = os.path.join(matrix_path, f"A_s={image_size}.txt")
    params = _read_matrix_params(info_path)
    rows, cols, nnz = params[0], params[1], params[2]

    combined_path = os.path.join(matrix_path, f"A_s={image_size}.bin")
    if os.path.isfile(combined_path):
        data = np.fromfile(combined_path, dtype=np.float64).reshape(nnz, 3)
        return sparse.coo_matrix((data[:, 2], (data[:, 0] - 1, data[:, 1] - 1)), shape=(rows, cols)).tocsr()

    row_indices = np.fromfile(os.path.join(matrix_path, f"A_s={image_size}_i.bin"), dtype=np.uint32) - 1
    col_indices = np.fromfile(os.path.join(matrix_path, f"A_s={image_size}_j.bin"), dtype=np.uint32) - 1
    values = np.fromfile(os.path.join(matrix_path, f"A_s={image_size}_v.bin"), dtype=np.float64)
    return sparse.coo_matrix((values, (row_indices, col_indices)), shape=(rows, cols)).tocsr()


def load_a_index_matrices(matrix_path, image_size, invalid_edge_indices=None):
    base = os.path.join(matrix_path, f"A_s={image_size}")
    correspondence_edge_indices = matrix_from_file(f"{base}_CEI", "uint32").ravel()
    edge_mask = np.ones(correspondence_edge_indices.shape[0], dtype=bool)

    if invalid_edge_indices is not None and len(invalid_edge_indices) > 0:
        edge_mask = ~np.isin(correspondence_edge_indices, invalid_edge_indices)

    correspondence_edge_indices = correspondence_edge_indices[edge_mask]
    edge_pixel_indices = matrix_from_file(f"{base}_EPI", "uint32").ravel()[edge_mask]
    edge_pixel_values = matrix_from_file(f"{base}_EPV", "double").ravel()[edge_mask]

    info_path = f"{base}_ITI.txt"
    params = _read_matrix_params(info_path)
    num_columns = params[1]
    num_rows = edge_pixel_indices.size
    index_to_index = sparse.coo_matrix(
        (np.ones(num_rows), (np.arange(num_rows), edge_pixel_indices.astype(np.int64) - 1)),
        shape=(num_rows, num_columns),
    ).tocsr()

    return edge_pixel_indices, edge_pixel_values, correspondence_edge_indices, index_to_index


def build_image_vector(image, domain_width_pixels):
    assert image.shape[0] == image.shape[1]
    assert image.shape[0] <= domain_width_pixels
    image_transposed = image.T
    vector = image_transposed.ravel()
    rows = np.arange(1, domain_width_pixels * domain_width_pixels + 1)
    cols = np.ones_like(rows)
    return sparse.coo_matrix((vector, (rows - 1, cols - 1)), shape=(domain_width_pixels ** 2, 1)).tocsr()


def multi_sample_correspondence_map(domain_width, window_size):
    high_res = domain_width * window_size
    num_pixels = high_res * high_res
    num_correspondence_values = domain_width * domain_width

    row_indices = np.arange(1, num_correspondence_values + 1).reshape(domain_width, domain_width).T
    row_indices = resize_box(row_indices, high_res).T.ravel().astype(np.int64)
    col_indices = np.arange(1, num_pixels + 1)
    values = np.full(num_pixels, 1.0 / (window_size ** 2))
    return sparse.coo_matrix(
        (values, (row_indices - 1, col_indices - 1)),
        shape=(num_correspondence_values, num_pixels),
    ).tocsr()


def compute_filtered_matrices(side_length, matrix_a, vector_b=None):
    if vector_b is not None:
        assert matrix_a.shape[0] == vector_b.shape[0]

    num_pixels = matrix_a.shape[0]
    image_size = int(np.sqrt(num_pixels))
    filtered_size = side_length

    filtered_vector = None
    if vector_b is not None:
        filtered_vector = resize_box(vector_b.reshape(image_size, image_size), filtered_size).ravel()

    rows = []
    cols = []
    data = []

    for edge_index in range(matrix_a.shape[1]):
        edge_image = np.zeros((image_size, image_size), dtype=np.float64)
        pixel_indices, _, values = sparse.find(matrix_a[:, edge_index])
        edge_image.flat[pixel_indices] = values
        filtered_edge_image = resize_box(edge_image, filtered_size)

        pixel_rows, pixel_cols = np.nonzero(filtered_edge_image)
        values = filtered_edge_image[pixel_rows, pixel_cols]
        row_numbers = pixel_rows * filtered_size + pixel_cols + 1
        col_numbers = np.full(values.shape[0], edge_index + 1)

        rows.append(row_numbers)
        cols.append(col_numbers)
        data.append(values)

        if (edge_index + 1) % 1000 == 0 or edge_index + 1 == matrix_a.shape[1]:
            print(f"Iteration {edge_index + 1} of {matrix_a.shape[1]}")

    rows = np.concatenate(rows).astype(np.int64)
    cols = np.concatenate(cols).astype(np.int64)
    data = np.concatenate(data)
    filtered_rows = rows
    filtered_cols = cols
    filtered_data = data
    filtered_m = filtered_size * filtered_size
    filtered_n = matrix_a.shape[1]
    return filtered_rows, filtered_cols, filtered_data, filtered_m, filtered_n, filtered_vector
