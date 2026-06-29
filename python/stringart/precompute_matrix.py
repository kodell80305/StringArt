"""Build the arc adjacency matrix and precompute cached matrix files."""

import os

import numpy as np
from scipy import sparse

from .edge_codes import edge_codes
from .geometry import Hook, compute_edge_in_positive_domain, draw_line, pin_positions
from .matrix_io import compute_filtered_matrices, matrix_dir_name, matrix_to_file


def build_arc_adjacency_matrix(num_pins, thread_thickness, frame_diameter, pin_side_length):
    radius_millimeters = 0.5 * frame_diameter
    domain_width_pixels = int(round(frame_diameter / thread_thickness))
    string_width = 2.0 / domain_width_pixels * radius_millimeters

    print("Building Adjacency Matrix...")
    radius_pixels = 0.5 * domain_width_pixels

    hooks_unknown_dimension, hooks_angles = pin_positions(num_pins)
    radii = np.linalg.norm(hooks_unknown_dimension, axis=1)
    hooks_pixels = radius_pixels * (hooks_unknown_dimension / radii[:, None])
    real_to_image_factor = radius_pixels / radius_millimeters

    hook_indices = np.arange(1, num_pins + 1)
    pair_indices = np.array(list(__import__("itertools").combinations(hook_indices, 2)))

    hooks = []
    for index in range(num_pins):
        hooks.append(
            Hook(
                real_to_image_factor * pin_side_length,
                hooks_pixels[index],
                hooks_angles[index],
            )
        )

    num_conn = 4
    num_pairs = pair_indices.shape[0]
    x1 = np.full(num_conn * num_pairs, -domain_width_pixels, dtype=np.float64)
    y1 = x1.copy()
    x2 = x1.copy()
    y2 = x1.copy()
    fabricatable_mask = np.zeros(x1.shape[0], dtype=bool)

    edge_index = 0
    for pair_index in range(num_pairs):
        a_index = pair_indices[pair_index, 0] - 1
        b_index = pair_indices[pair_index, 1] - 1

        hook_a = hooks[a_index]
        hook_b = hooks[b_index]
        string_ab, string_ba, diag_ab, diag_ba = hook_a.compute_strings(
            hook_b, real_to_image_factor * string_width
        )

        string_segments = [string_ab, string_ba, diag_ab, diag_ba]
        neighbor_a_index = (a_index + 1) % num_pins
        neighbor_b_index = (b_index - 1) % num_pins
        neighbor_c_index = (a_index - 1) % num_pins
        neighbor_d_index = (b_index + 1) % num_pins
        neighbors = [hooks[neighbor_a_index], hooks[neighbor_b_index], hooks[neighbor_c_index], hooks[neighbor_d_index]]

        for segment in string_segments:
            if segment is None:
                edge_index += 1
                continue

            p1 = segment[0]
            p2 = segment[1]
            if all(
                not neighbor.intersects_string(p1, p2)
                for neighbor in neighbors
            ):
                x1[edge_index] = p1[0]
                y1[edge_index] = p1[1]
                x2[edge_index] = p2[0]
                y2[edge_index] = p2[1]
                fabricatable_mask[edge_index] = True
            edge_index += 1

    edge_code_matrix = np.repeat(pair_indices, 4, axis=0)
    hook_positions = radius_millimeters * (hooks_unknown_dimension / radii[:, None])

    offset = 0.5 * (domain_width_pixels + 1)
    x1 = np.round(x1 + offset)
    y1 = np.round(y1 + offset)
    x2 = np.round(x2 + offset)
    y2 = np.round(y2 + offset)

    num_edges = x1.shape[0]
    row_indices = []
    col_indices = []
    values = []

    for edge_number in range(num_edges):
        xs, ys, pixel_values = draw_line(
            x1[edge_number],
            y1[edge_number],
            x2[edge_number],
            y2[edge_number],
            domain_min=1,
            domain_max=domain_width_pixels,
            num_line=edge_number + 1,
            num_line_total=num_edges,
        )
        pixel_codes, edge_numbers = compute_edge_in_positive_domain(
            xs, ys, edge_number + 1, domain_width_pixels
        )
        row_indices.append(pixel_codes)
        col_indices.append(edge_numbers)
        values.append(pixel_values)

    row_indices = np.concatenate(row_indices).astype(np.int64)
    col_indices = np.concatenate(col_indices).astype(np.int64)
    values = np.concatenate(values)
    matrix_rows = domain_width_pixels * domain_width_pixels
    matrix_cols = edge_code_matrix.shape[0]

    print("Done...")
    return (
        hook_positions,
        fabricatable_mask,
        row_indices,
        col_indices,
        values,
        matrix_rows,
        matrix_cols,
    )


def _write_binary_file(path, content, dtype):
    np.asarray(content, dtype=dtype).tofile(path)


def _write_text_file(path, content):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def _handle_matrix_content(matrix_dir_path, resolution, matrix_a, row_indices, col_indices, values, num_rows, num_cols):
    number_of_nonzeros = row_indices.size
    base = os.path.join(matrix_dir_path, f"A_s={resolution}")
    _write_binary_file(f"{base}_i.bin", row_indices, np.uint32)
    _write_binary_file(f"{base}_j.bin", col_indices, np.uint32)
    _write_binary_file(f"{base}_v.bin", values, np.float64)

    info_text = f"m = {num_rows}\nn = {num_cols}\nnnz = {number_of_nonzeros}"
    _write_text_file(f"{base}.txt", info_text)

    edge_indices_to_pixel_codes = []
    for column_index in range(num_cols):
        column = matrix_a[:, column_index]
        pixel_rows, _, pixel_values = sparse.find(column)
        edge_indices_to_pixel_codes.append((pixel_rows.astype(np.uint32) + 1, pixel_values))

    edge_pixel_indices = np.concatenate([item[0] for item in edge_indices_to_pixel_codes])
    matrix_to_file(edge_pixel_indices, f"{base}_EPI", "uint32")
    matrix_to_file(
        np.concatenate([item[1] for item in edge_indices_to_pixel_codes]),
        f"{base}_EPV",
    )
    correspondence_edge_indices = np.concatenate(
        [
            np.repeat(index + 1, len(item[0]))
            for index, item in enumerate(edge_indices_to_pixel_codes)
        ]
    )
    matrix_to_file(correspondence_edge_indices.astype(np.uint32), f"{base}_CEI", "uint32")

    number_of_nonzeros = edge_pixel_indices.size
    matrix_m = edge_pixel_indices.size
    matrix_n = int(edge_pixel_indices.max()) if edge_pixel_indices.size else 0
    iti_base = f"{base}_ITI"
    _write_binary_file(f"{iti_base}.bin", edge_pixel_indices.astype(np.uint32), np.uint32)
    _write_text_file(
        f"{iti_base}.txt",
        f"m = {matrix_m}\nn = {matrix_n}\nnnz = {number_of_nonzeros}",
    )


def precompute_matrix(
    num_pins,
    thread_thickness,
    frame_diameter,
    pin_side_length,
    super_sampling_window_width,
    data_path,
):
    high_res = int(round(frame_diameter / thread_thickness))
    low_res = high_res // super_sampling_window_width
    matrix_dir_path = os.path.join(data_path, matrix_dir_name(high_res, num_pins))
    os.makedirs(matrix_dir_path, exist_ok=True)

    row_index_file = os.path.join(matrix_dir_path, f"A_s={high_res}_i.bin")
    col_index_file = os.path.join(matrix_dir_path, f"A_s={high_res}_j.bin")
    val_file = os.path.join(matrix_dir_path, f"A_s={high_res}_v.bin")

    if not (
        os.path.isfile(row_index_file)
        and os.path.isfile(col_index_file)
        and os.path.isfile(val_file)
    ):
        (
            pin_pos,
            fabricatable_mask,
            row_indices,
            col_indices,
            values,
            num_rows,
            num_cols,
        ) = build_arc_adjacency_matrix(
            num_pins, thread_thickness, frame_diameter, pin_side_length
        )

        matrix_to_file(pin_pos, os.path.join(matrix_dir_path, "pinPositions"), "double")
        matrix_to_file(
            fabricatable_mask.reshape(-1, 1),
            os.path.join(matrix_dir_path, "fabricatableEdgesMask"),
            "logical",
        )

        matrix_a = sparse.coo_matrix(
            (values, (row_indices - 1, col_indices - 1)),
            shape=(num_rows, num_cols),
        ).tocsr()
        _handle_matrix_content(
            matrix_dir_path, high_res, matrix_a, row_indices, col_indices, values, num_rows, num_cols
        )

        filtered_rows, filtered_cols, filtered_data, filtered_m, filtered_n, _ = compute_filtered_matrices(
            low_res, matrix_a
        )
        filtered_matrix = sparse.coo_matrix(
            (filtered_data, (filtered_rows - 1, filtered_cols - 1)),
            shape=(filtered_m, filtered_n),
        ).tocsr()
        _handle_matrix_content(
            matrix_dir_path,
            low_res,
            filtered_matrix,
            filtered_rows,
            filtered_cols,
            filtered_data,
            filtered_m,
            filtered_n,
        )

    return matrix_dir_path
