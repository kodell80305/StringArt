"""Main string art generation pipeline."""

import os

import numpy as np

from .color_gradient import ColorGradient
from .edge_codes import edge_codes
from .image_utils import (
    adapt_thread_thickness,
    load_image,
    mask_image,
    resize_box,
    resize_image,
    rmse,
    save_image,
    stretch_histogram,
)
from .matrix_io import load_full_matrix
from .optimize import optimize_strings_greedy_multi_sampling
from .path_finding import output_to_consecutive
from .precompute_matrix import precompute_matrix


def string_art(
    input_file_path,
    output_dir_path,
    output_file_name_prefix,
    invert_input=True,
    invert_output=True,
    num_pins=256,
    thread_thickness=0.15,
    frame_diameter=614.4,
    pin_side_length=2,
    super_sampling_window_width=8,
    min_angle=0.0,
    importance_map_path="",
    data_path="./data",
    image_range=1.0,
):
    if super_sampling_window_width % 2 != 0:
        raise ValueError("super_sampling_window_width must be a power of 2")

    thread_thickness = adapt_thread_thickness(thread_thickness, frame_diameter)
    image_original = load_image(input_file_path)
    if image_original.ndim == 3:
        image_original = np.mean(image_original, axis=2)

    high_res = int(round(frame_diameter / thread_thickness))
    low_res = high_res // super_sampling_window_width

    if image_original.shape[0] != low_res:
        image_original = resize_image(image_original, low_res)

    image_original = stretch_histogram(image_original)
    image_original = image_original * image_range
    image = image_original.copy()

    target_file_path = os.path.join(output_dir_path, f"{output_file_name_prefix}-target.png")
    target_image, mask = mask_image(image_original.copy(), 0.5 * image_original.shape[0])

    if invert_input ^ invert_output:
        target_image = 1 - target_image

    target_image[mask] = 1
    os.makedirs(os.path.dirname(target_file_path), exist_ok=True)
    save_image(target_file_path, target_image)

    mask = ~mask
    if invert_input:
        image = 1 - image

    importance_map = np.ones_like(image)
    image = np.flipud(image)

    if importance_map_path:
        importance_map = load_image(importance_map_path)
        if importance_map.ndim == 3:
            importance_map = np.mean(importance_map, axis=2)
        if importance_map.shape != image.shape:
            importance_map = resize_image(importance_map, image.shape[0])
        importance_map = np.flipud(importance_map)

    matrix_path = precompute_matrix(
        num_pins,
        thread_thickness,
        frame_diameter,
        pin_side_length,
        super_sampling_window_width,
        data_path,
    )

    picked_edges_sequence_path = os.path.join(
        output_dir_path,
        f"{output_file_name_prefix}_NH-{num_pins}_DW-{low_res}_WS-{super_sampling_window_width}.txt",
    )

    if os.path.isfile(picked_edges_sequence_path):
        edge_code_matrix, _ = edge_codes(num_pins)
        solution = np.zeros(edge_code_matrix.shape[0], dtype=np.int64)
        picked_edges_sequence = np.loadtxt(picked_edges_sequence_path, dtype=np.int64)
        solution[picked_edges_sequence - 1] = 1
    else:
        solution, picked_edges_sequence = optimize_strings_greedy_multi_sampling(
            image,
            low_res,
            super_sampling_window_width,
            min_angle,
            num_pins,
            importance_map,
            matrix_path,
        )

        np.savetxt(picked_edges_sequence_path, picked_edges_sequence, fmt="%d")

        high_res_image_width = low_res * super_sampling_window_width
        matrix_a = load_full_matrix(matrix_path, high_res_image_width)
        reconstruction = np.minimum(1.0, matrix_a @ solution)
        reconstruction_image_high = np.flipud(reconstruction.reshape(high_res_image_width, high_res_image_width).T)
        reconstruction_image_low = resize_box(reconstruction_image_high, low_res)

        if invert_output:
            reconstruction_image_high = 1 - reconstruction_image_high
            reconstruction_image_low = 1 - reconstruction_image_low

        recon_low_path = os.path.join(
            output_dir_path,
            f"{output_file_name_prefix}_NH-{num_pins}_DW-{low_res}_WS-{super_sampling_window_width}-LowRes.png",
        )
        recon_high_path = os.path.join(
            output_dir_path,
            f"{output_file_name_prefix}_NH-{num_pins}_DW-{low_res}_WS-{super_sampling_window_width}-HighRes.png",
        )
        save_image(recon_high_path, reconstruction_image_high)
        save_image(recon_low_path, reconstruction_image_low)

        rmse_value = rmse(reconstruction_image_low[~mask], target_image[~mask])
        with open(os.path.join(output_dir_path, f"{output_file_name_prefix}_RMSE-Value.txt"), "w", encoding="utf-8") as handle:
            handle.write(f"{rmse_value:.16f}\n")

        gradient = ColorGradient(0.0, 1.0)
        error_image = np.abs(target_image - reconstruction_image_low)
        heat_map = gradient.color_at_value(error_image)
        save_image(os.path.join(output_dir_path, f"{output_file_name_prefix}_ErrorImage.png"), heat_map)

    result_file_path = os.path.join(
        output_dir_path,
        f"{output_file_name_prefix}_NH-{num_pins}_DW-{low_res}_WS-{super_sampling_window_width}_RESULT.txt",
    )
    output_to_consecutive(solution, result_file_path, matrix_path)
    return solution
