"""Greedy multi-sampling string optimization."""

import time

import numpy as np
from scipy import sparse

from .edge_codes import edge_codes
from .image_utils import core_domain_factor, mask_image, resize_box
from .indexing import (
    accumarray,
    high_res_to_low_res_index,
    index_to_row_and_col,
    low_res_to_high_res_index,
    row_and_col_to_index,
)
from .matrix_io import (
    build_image_vector,
    load_a_index_matrices,
    load_fabricatable_edges_mask,
    matrix_from_file,
    multi_sample_correspondence_map,
)


class GreedyMultiSamplingDataObjectL2:
    def __init__(
        self,
        image,
        domain_width,
        window_size,
        max_num_strings,
        min_angle,
        num_hooks,
        importance_map,
        matrix_path,
    ):
        self.edge_to_hook, self.hook_to_edge = edge_codes(num_hooks)

        self.clamping = True
        self.hook_side_balance = True
        self.matrix_path = matrix_path

        self.create_image_vector(image, domain_width, window_size)

        if importance_map is None:
            importance_map = np.ones((domain_width, domain_width), dtype=np.float64)

        self.create_importance_map_vector(importance_map, domain_width)

        self.low_res_image_width = domain_width
        self.high_res_image_width = domain_width * window_size
        self.compute_transpose_index_maps()

        image_pixels = self.high_res_image_width * self.high_res_image_width
        self.current_recon = np.zeros(image_pixels, dtype=np.float64)
        self.current_recon_unclamped = self.current_recon.copy()
        self.current_recon_square = np.zeros((self.high_res_image_width, self.high_res_image_width))
        self.current_recon_native_res = np.zeros(self.low_res_image_width ** 2, dtype=np.float64)

        self.num_edges = self.edge_to_hook.shape[0]
        self.num_hooks = num_hooks
        self.valid_edges_mask = np.ones(self.num_edges, dtype=bool)
        self.valid_edges_mask = load_fabricatable_edges_mask(matrix_path)
        assert self.num_edges == self.valid_edges_mask.size

        self.num_left_edges_per_hook = np.zeros(self.num_hooks, dtype=np.int64)
        self.num_right_edges_per_hook = np.zeros(self.num_hooks, dtype=np.int64)
        self.init_left_and_right_edges()

        if min_angle > 0:
            self.compute_valid_edges_mask(min_angle)

        self.load_a_index_matrices()

        self.reachable_pixels_mask = np.zeros(image_pixels, dtype=bool)
        self.reachable_pixels_mask[self.high_res_edge_pixel_indices.astype(np.int64) - 1] = True

        native_pixels = self.low_res_image_width ** 2
        self.reachable_pixels_mask_native_res = np.zeros(native_pixels, dtype=bool)
        self.reachable_pixels_mask_native_res[self.low_res_edge_pixel_indices.astype(np.int64) - 1] = True

        if min_angle > 0:
            self.compute_core_zone_pixels(min_angle)

        self.filter_weight = 1.0 / (window_size * window_size)
        self.high_res_re_index_map = np.zeros(self.corr_map.shape[1], dtype=np.int64)
        self.low_res_re_index_map = np.zeros(self.corr_map.shape[0], dtype=np.int64)
        self.removal_mode = False

        self.x = np.zeros(self.num_edges, dtype=np.int64)
        self.removable_edge_indices = np.zeros(0, dtype=np.int64)
        self.hook_count = np.zeros(len(self.hook_to_edge), dtype=np.int64)
        self.picked_edges_sequence = np.zeros(0, dtype=np.int64)

        self.consecutive = False
        self.incident = np.flatnonzero(self.valid_edges_mask)

        self.max_num_strings = max_num_strings
        self.string_list = np.zeros((0, 3), dtype=np.int64)
        self.num_strings = 1
        self.min_circle_length = 1
        self.max_num_edge_usage = 1
        self.max_num_hook_usage = 100000
        self.current_hook = 0

        self.init_state_vectors()
        self.init_lately_visited_pins()
        self.init_index_maps()

    def init_left_and_right_edges(self):
        self.hook_to_left_edges = np.zeros((self.num_hooks, 2 * (self.num_hooks - 1)), dtype=np.int64)
        self.hook_to_right_edges = np.zeros((self.num_hooks, 2 * (self.num_hooks - 1)), dtype=np.int64)

        for hook_index in range(self.num_hooks):
            data = self.hook_to_edge[hook_index]
            left_mask = (data[:, 1] == 2) | (data[:, 1] == 4)
            right_mask = ~left_mask
            self.hook_to_left_edges[hook_index, :] = data[left_mask, 0]
            self.hook_to_right_edges[hook_index, :] = data[right_mask, 0]

    def compute_transpose_index_maps(self):
        high_res_indices = np.arange(1, self.high_res_image_width ** 2 + 1).reshape(
            self.high_res_image_width, self.high_res_image_width
        ).T
        self.high_res_transpose_index_map = high_res_indices.ravel()

        low_res_indices = np.arange(1, self.low_res_image_width ** 2 + 1).reshape(
            self.low_res_image_width, self.low_res_image_width
        ).T
        self.low_res_transpose_index_map = low_res_indices.ravel()

    def create_image_vector(self, image, domain_width, window_size):
        if image.shape[0] != domain_width or image.shape[1] != domain_width:
            image = resize_box(image, domain_width)
        self.b_native_res = build_image_vector(image, domain_width).toarray().ravel()
        self.corr_map = multi_sample_correspondence_map(domain_width, window_size)

    def create_importance_map_vector(self, importance_map, domain_width):
        if importance_map.shape[0] != domain_width or importance_map.shape[1] != domain_width:
            importance_map = resize_box(importance_map, domain_width)
        self.importance_map = build_image_vector(importance_map, domain_width).toarray().ravel()

    def init_index_maps(self):
        if self.low_res_image_width == self.high_res_image_width:
            self.high_res_to_low_res_map = np.arange(1, self.high_res_image_width ** 2 + 1, dtype=np.uint32)
            self.low_res_to_high_res_map = self.high_res_to_low_res_map.copy()
        else:
            self.high_res_to_low_res_map = high_res_to_low_res_index(
                np.arange(1, self.high_res_image_width ** 2 + 1),
                self.high_res_image_width,
                self.low_res_image_width,
            ).astype(np.uint32)
            self.low_res_to_high_res_map = low_res_to_high_res_index(
                np.arange(1, self.low_res_image_width ** 2 + 1),
                self.low_res_image_width,
                self.high_res_image_width,
            ).astype(np.uint32)

    def load_a_index_matrices(self):
        valid_edge_indices = np.flatnonzero(self.valid_edges_mask)
        invalid_edge_indices = np.flatnonzero(~self.valid_edges_mask)

        start = time.time()
        print("Loading High Resolution Index Matrices... ", end="")
        (
            self.high_res_edge_pixel_indices,
            self.high_res_edge_pixel_values,
            self.high_res_corresp_edge_indices,
            self.high_res_index_to_index_map,
        ) = load_a_index_matrices(self.matrix_path, self.high_res_image_width, invalid_edge_indices)
        print(f"DONE ({time.time() - start:.3f} s)")

        start = time.time()
        print("Loading Low Resolution Index Matrices... ", end="")
        (
            self.low_res_edge_pixel_indices,
            self.low_res_edge_pixel_values,
            self.low_res_corresp_edge_indices,
            self.low_res_index_to_index_map,
        ) = load_a_index_matrices(self.matrix_path, self.low_res_image_width, invalid_edge_indices)
        print(f"DONE ({time.time() - start:.3f} s)")

        start = time.time()
        print("Computing Edge-Index To Pixel-Index Matrix... ", end="")
        self.a_edge_indices_to_pixel_codes = [None] * self.num_edges
        temp_matrix = sparse.coo_matrix(
            (
                self.high_res_edge_pixel_values,
                (
                    self.high_res_edge_pixel_indices.astype(np.int64) - 1,
                    self.high_res_corresp_edge_indices.astype(np.int64) - 1,
                ),
            ),
            shape=(self.high_res_image_width ** 2, self.num_edges),
        ).tocsr()

        for edge_index in valid_edge_indices:
            column = temp_matrix[:, edge_index]
            pixel_rows, _, pixel_values = sparse.find(column)
            self.a_edge_indices_to_pixel_codes[edge_index] = (
                (pixel_rows + 1).astype(np.uint32),
                pixel_values,
            )
        print(f"DONE ({time.time() - start:.3f} s)")

    def compute_valid_edges_mask(self, min_angle):
        import os

        hooks = matrix_from_file(os.path.join(self.matrix_path, "pinPositions"), "double")
        radii = np.linalg.norm(hooks, axis=1)
        hooks = hooks / radii[:, None]

        x1 = hooks[self.edge_to_hook[:, 0] - 1, 0]
        y1 = hooks[self.edge_to_hook[:, 0] - 1, 1]
        x2 = hooks[self.edge_to_hook[:, 1] - 1, 0]
        y2 = hooks[self.edge_to_hook[:, 1] - 1, 1]
        edge_angles = np.arccos(np.clip(x1 * x2 + y1 * y2, -1.0, 1.0))
        self.valid_edges_mask[edge_angles < min_angle] = False

    def compute_core_zone_pixels(self, min_angle):
        factor = core_domain_factor(min_angle)
        if factor < 1:
            width = self.low_res_image_width ** 2
            side = int(np.sqrt(width))
            mask = np.ones((side, side), dtype=bool)
            _, circular_mask = mask_image(mask.astype(np.float64), 0.5 * factor * side)
            self.reachable_pixels_mask_native_res = np.logical_and(
                ~circular_mask.ravel(), self.reachable_pixels_mask_native_res
            )

    def init_state_vectors(self):
        self.diff_to_blank_squared_errors = (self.importance_map * self.b_native_res) ** 2
        self.diff_to_blank_squared_error_sum = np.sum(self.diff_to_blank_squared_errors)
        self.rmse_value = np.sqrt(self.diff_to_blank_squared_error_sum / self.b_native_res.size)

        importance_per_edge_pixel = self.importance_map[self.low_res_edge_pixel_indices.astype(np.int64) - 1]
        target_values = self.b_native_res[self.low_res_edge_pixel_indices.astype(np.int64) - 1]

        sum_of_squared_errors_per_edge_adding = accumarray(
            self.low_res_corresp_edge_indices,
            (importance_per_edge_pixel * (target_values - self.low_res_edge_pixel_values)) ** 2,
            self.num_edges,
        )
        sum_of_squared_errors_per_edge_removing = accumarray(
            self.low_res_corresp_edge_indices,
            (importance_per_edge_pixel * (target_values + self.low_res_edge_pixel_values)) ** 2,
            self.num_edges,
        )
        diff_to_blank_sum_per_edge = accumarray(
            self.low_res_corresp_edge_indices,
            self.diff_to_blank_squared_errors[self.low_res_edge_pixel_indices.astype(np.int64) - 1],
            self.num_edges,
        )

        self.f_adding = (
            self.diff_to_blank_squared_error_sum
            - diff_to_blank_sum_per_edge
            + sum_of_squared_errors_per_edge_adding
        )
        self.f_removing = (
            self.diff_to_blank_squared_error_sum
            - diff_to_blank_sum_per_edge
            + sum_of_squared_errors_per_edge_removing
        )

    def init_lately_visited_pins(self):
        self.lately_visited_pins = np.zeros(0, dtype=np.int64)

    def find_best_string(self):
        if self.removal_mode:
            removable = self.removable_edge_indices
            if removable.size == 0:
                return np.inf, None
            values = self.f_removing[removable - 1]
            best_index = int(np.argmin(values))
            edge_id = int(removable[best_index])
            value = float(values[best_index])
        else:
            incident = self.incident
            if incident.size == 0:
                return np.inf, None
            values = self.f_adding[incident - 1]
            best_index = int(np.argmin(values))
            edge_id = int(incident[best_index])
            value = float(values[best_index])

        print(f"\tF1 when picking edge Nr. {edge_id}: {value:16.16f}")
        return value, edge_id

    def choose_string_and_update(self, edge_id):
        edge_pixel_indices, edge_values = self.a_edge_indices_to_pixel_codes[edge_id - 1]
        edge_pixel_indices = edge_pixel_indices.astype(np.int64)
        native_res_indices = np.unique(self.high_res_to_low_res_map[edge_pixel_indices - 1])
        high_res_indices = self.low_res_to_high_res_map[native_res_indices - 1, :].ravel()

        pre_update_high_res_recon_unclamped = self.current_recon_unclamped[edge_pixel_indices - 1]
        pre_update_low_res_recon = self.current_recon_native_res[native_res_indices - 1]
        difference = 1

        if self.removal_mode:
            mask = self.removable_edge_indices == edge_id
            if not np.any(mask):
                raise RuntimeError(f"Edge {edge_id} can not be removed.")
            difference = -1
            if self.x[edge_id - 1] - 1 == 0:
                self.removable_edge_indices = self.removable_edge_indices[~mask]
            keep_mask = np.ones(self.string_list.shape[0], dtype=bool)
            first_index = np.flatnonzero(self.string_list[:, 0] == edge_id)[0]
            keep_mask[first_index] = False
            self.string_list = self.string_list[keep_mask]
            self.picked_edges_sequence = self.picked_edges_sequence[keep_mask]
        else:
            self.removable_edge_indices = np.append(self.removable_edge_indices, edge_id)
            self.string_list = np.vstack([self.string_list, [edge_id, 0, 0]])
            self.picked_edges_sequence = np.append(self.picked_edges_sequence, edge_id)

        self.x[edge_id - 1] += difference
        self.current_recon_unclamped[edge_pixel_indices - 1] += difference * edge_values

        if self.clamping:
            self.current_recon[edge_pixel_indices - 1] = np.minimum(
                1.0, self.current_recon_unclamped[edge_pixel_indices - 1]
            )
        else:
            self.current_recon[edge_pixel_indices - 1] = self.current_recon_unclamped[edge_pixel_indices - 1]

        self.current_recon_native_res[native_res_indices - 1] = (
            self.corr_map[native_res_indices - 1, :] @ self.current_recon
        )

        pre_update_errors = self.diff_to_blank_squared_errors[native_res_indices - 1]
        self.diff_to_blank_squared_error_sum -= np.sum(pre_update_errors)
        self.diff_to_blank_squared_errors[native_res_indices - 1] = (
            self.importance_map[native_res_indices - 1]
            * (self.b_native_res[native_res_indices - 1] - self.current_recon_native_res[native_res_indices - 1])
        ) ** 2
        post_update_errors = self.diff_to_blank_squared_errors[native_res_indices - 1]
        self.diff_to_blank_squared_error_sum += np.sum(post_update_errors)
        self.rmse_value = np.sqrt(self.diff_to_blank_squared_error_sum / self.b_native_res.size)

        print(
            f"\tF2 when picking edge Nr. {edge_id}: "
            f"{np.sum((self.importance_map * (self.b_native_res - self.current_recon_native_res)) ** 2):16.16f}\n"
        )

        self.update_edge_errors(
            native_res_indices,
            high_res_indices,
            pre_update_low_res_recon,
            pre_update_high_res_recon_unclamped,
            pre_update_errors,
            post_update_errors,
        )
        self.update_incidence_vector(edge_id)
        self.num_strings += difference

    def update_edge_errors(
        self,
        low_res_indices,
        high_res_indices,
        pre_update_low_res_recon,
        pre_update_high_res_recon_unclamped,
        pre_update_errors,
        post_update_errors,
    ):
        pre = np.sum(pre_update_errors)
        post = np.sum(post_update_errors)
        self.f_adding[:] = self.f_adding - pre + post
        self.f_removing[:] = self.f_removing - pre + post

        sec_mask = np.asarray(self.low_res_index_to_index_map[:, low_res_indices - 1].sum(axis=1)).ravel().astype(bool)
        trunc_high_res_indices_mask = high_res_indices <= self.high_res_index_to_index_map.shape[1]
        trunc_high_res_indices = high_res_indices[trunc_high_res_indices_mask]
        high_res_sec_mask = (
            np.asarray(self.high_res_index_to_index_map[:, trunc_high_res_indices - 1].sum(axis=1))
            .ravel()
            .astype(bool)
        )

        sec_edge_pixel_indices = self.low_res_edge_pixel_indices[sec_mask].astype(np.int64)
        self.low_res_re_index_map[low_res_indices - 1] = np.arange(1, low_res_indices.size + 1)
        re_indices = self.low_res_re_index_map[sec_edge_pixel_indices - 1]

        pre_at_indices = pre_update_errors[re_indices - 1]
        post_at_indices = post_update_errors[re_indices - 1]
        sec_corr_edge_indices = self.low_res_corresp_edge_indices[sec_mask]

        pre_corr = accumarray(sec_corr_edge_indices, pre_at_indices, self.num_edges)
        post_corr = accumarray(sec_corr_edge_indices, post_at_indices, self.num_edges)
        self.f_adding[:] = self.f_adding - post_corr + pre_corr
        self.f_removing[:] = self.f_removing - post_corr + pre_corr

        high_res_sec_edge_pixel_indices = self.high_res_edge_pixel_indices[high_res_sec_mask].astype(np.int64)
        high_res_sec_edge_pixel_values = self.high_res_edge_pixel_values[high_res_sec_mask]
        high_res_corr_edge_indices = self.high_res_corresp_edge_indices[high_res_sec_mask]
        high_res_to_low_res_indices = self.high_res_to_low_res_map[high_res_sec_edge_pixel_indices - 1]

        image_width = int(high_res_to_low_res_indices.max())
        output_ids = row_and_col_to_index(
            high_res_corr_edge_indices.astype(np.int64),
            high_res_to_low_res_indices.astype(np.int64),
            image_width,
        )
        unique_output_ids = np.unique(output_ids)
        filtered_corr_edge_indices, filtered_pixel_indices = index_to_row_and_col(unique_output_ids, image_width)
        filtered_re_indices = self.low_res_re_index_map[filtered_pixel_indices - 1]

        _, output_re_index = np.unique(output_ids, return_inverse=True)
        output_re_index = output_re_index + 1

        self.high_res_re_index_map[high_res_indices - 1] = np.arange(1, high_res_indices.size + 1)
        high_res_re_indices = self.high_res_re_index_map[high_res_sec_edge_pixel_indices - 1]

        if self.clamping:
            pre_update_high_res_recon = np.minimum(1.0, pre_update_high_res_recon_unclamped)
        else:
            pre_update_high_res_recon = pre_update_high_res_recon_unclamped

        pre_update_high_res_values = pre_update_high_res_recon[high_res_re_indices - 1]
        pre_update_high_res_values_unclamped = pre_update_high_res_recon_unclamped[high_res_re_indices - 1]

        if self.clamping:
            pre_update_high_res_values_minus_edges = np.minimum(
                1.0, pre_update_high_res_values_unclamped - high_res_sec_edge_pixel_values
            )
            pre_update_high_res_values_plus_edges = np.minimum(
                1.0, pre_update_high_res_values_unclamped + high_res_sec_edge_pixel_values
            )
        else:
            pre_update_high_res_values_minus_edges = (
                pre_update_high_res_values_unclamped - high_res_sec_edge_pixel_values
            )
            pre_update_high_res_values_plus_edges = (
                pre_update_high_res_values_unclamped + high_res_sec_edge_pixel_values
            )

        filtered_pre_update_high_res_values = self.filter_weight * accumarray(
            output_re_index, pre_update_high_res_values, unique_output_ids.size
        )
        filtered_pre_update_high_res_values_minus_edges = self.filter_weight * accumarray(
            output_re_index, pre_update_high_res_values_minus_edges, unique_output_ids.size
        )
        filtered_pre_update_high_res_values_plus_edges = self.filter_weight * accumarray(
            output_re_index, pre_update_high_res_values_plus_edges, unique_output_ids.size
        )

        failure_pre_update_per_edge_adding = accumarray(
            filtered_corr_edge_indices,
            (
                self.importance_map[filtered_pixel_indices - 1]
                * (
                    self.b_native_res[filtered_pixel_indices - 1]
                    - (
                        pre_update_low_res_recon[filtered_re_indices - 1]
                        - filtered_pre_update_high_res_values
                        + filtered_pre_update_high_res_values_plus_edges
                    )
                )
            )
            ** 2,
            self.num_edges,
        )
        failure_pre_update_per_edge_removing = accumarray(
            filtered_corr_edge_indices,
            (
                self.importance_map[filtered_pixel_indices - 1]
                * (
                    self.b_native_res[filtered_pixel_indices - 1]
                    - (
                        pre_update_low_res_recon[filtered_re_indices - 1]
                        - filtered_pre_update_high_res_values
                        + filtered_pre_update_high_res_values_minus_edges
                    )
                )
            )
            ** 2,
            self.num_edges,
        )

        post_update_high_res_recon = self.current_recon[high_res_indices - 1]
        post_update_high_res_values = post_update_high_res_recon[high_res_re_indices - 1]
        post_update_high_res_recon_unclamped = self.current_recon_unclamped[high_res_indices - 1]
        post_update_high_res_values_unclamped = post_update_high_res_recon_unclamped[high_res_re_indices - 1]

        if self.clamping:
            post_update_high_res_values_minus_edges = np.minimum(
                1.0, post_update_high_res_values_unclamped - high_res_sec_edge_pixel_values
            )
            post_update_high_res_values_plus_edges = np.minimum(
                1.0, post_update_high_res_values_unclamped + high_res_sec_edge_pixel_values
            )
        else:
            post_update_high_res_values_minus_edges = (
                post_update_high_res_values_unclamped - high_res_sec_edge_pixel_values
            )
            post_update_high_res_values_plus_edges = (
                post_update_high_res_values_unclamped + high_res_sec_edge_pixel_values
            )

        post_update_low_res_recon = self.current_recon_native_res[low_res_indices - 1]
        filtered_post_update_high_res_values = self.filter_weight * accumarray(
            output_re_index, post_update_high_res_values, unique_output_ids.size
        )
        filtered_post_update_high_res_values_minus_edges = self.filter_weight * accumarray(
            output_re_index, post_update_high_res_values_minus_edges, unique_output_ids.size
        )
        filtered_post_update_high_res_values_plus_edges = self.filter_weight * accumarray(
            output_re_index, post_update_high_res_values_plus_edges, unique_output_ids.size
        )

        failure_post_update_per_edge_adding = accumarray(
            filtered_corr_edge_indices,
            (
                self.importance_map[filtered_pixel_indices - 1]
                * (
                    self.b_native_res[filtered_pixel_indices - 1]
                    - (
                        post_update_low_res_recon[filtered_re_indices - 1]
                        - filtered_post_update_high_res_values
                        + filtered_post_update_high_res_values_plus_edges
                    )
                )
            )
            ** 2,
            self.num_edges,
        )
        failure_post_update_per_edge_removing = accumarray(
            filtered_corr_edge_indices,
            (
                self.importance_map[filtered_pixel_indices - 1]
                * (
                    self.b_native_res[filtered_pixel_indices - 1]
                    - (
                        post_update_low_res_recon[filtered_re_indices - 1]
                        - filtered_post_update_high_res_values
                        + filtered_post_update_high_res_values_minus_edges
                    )
                )
            )
            ** 2,
            self.num_edges,
        )

        self.f_adding[:] = self.f_adding - failure_pre_update_per_edge_adding + failure_post_update_per_edge_adding
        self.f_removing[:] = (
            self.f_removing - failure_pre_update_per_edge_removing + failure_post_update_per_edge_removing
        )

    def update_incidence_vector(self, edge_id):
        difference = -1 if self.removal_mode else 1
        edge_type = edge_id % 4
        if edge_type == 0:
            edge_type = 4

        hooks = self.edge_to_hook[edge_id - 1]
        self.hook_count[hooks[0] - 1] += difference
        self.hook_count[hooks[1] - 1] += difference

        hook_a, hook_b = hooks[0], hooks[1]
        if edge_type == 1:
            self.num_right_edges_per_hook[hook_a - 1] += difference
            self.num_left_edges_per_hook[hook_b - 1] += difference
        elif edge_type == 2:
            self.num_left_edges_per_hook[hook_a - 1] += difference
            self.num_right_edges_per_hook[hook_b - 1] += difference
        elif edge_type == 3:
            self.num_right_edges_per_hook[hook_a - 1] += difference
            self.num_right_edges_per_hook[hook_b - 1] += difference
        else:
            self.num_left_edges_per_hook[hook_a - 1] += difference
            self.num_left_edges_per_hook[hook_b - 1] += difference

        if self.consecutive:
            raise NotImplementedError("Consecutive mode is not implemented in the Python port.")
        else:
            self.incident = self.valid_edges_mask.copy()
            self.incident[self.x >= self.max_num_edge_usage] = False

            overused_hooks_edge_indices = np.concatenate(
                [self.hook_to_edge[hook_index][:, 0] for hook_index in np.flatnonzero(self.hook_count > self.max_num_hook_usage)]
            ) if np.any(self.hook_count > self.max_num_hook_usage) else np.array([], dtype=np.int64)

            if overused_hooks_edge_indices.size:
                self.incident[overused_hooks_edge_indices.astype(np.int64) - 1] = False

            if self.hook_side_balance:
                remove_left_side_edges_mask = self.num_left_edges_per_hook - self.num_right_edges_per_hook > 0
                remove_right_side_edges_mask = self.num_right_edges_per_hook - self.num_left_edges_per_hook > 0
                self.incident[self.hook_to_left_edges[remove_left_side_edges_mask, :] - 1] = False
                self.incident[self.hook_to_right_edges[remove_right_side_edges_mask, :] - 1] = False

            self.incident = np.flatnonzero(self.incident) + 1
            self.removable_edge_indices = np.flatnonzero(self.x > 0) + 1

            if self.hook_side_balance:
                remove_left_side_edges_mask = self.num_left_edges_per_hook - self.num_right_edges_per_hook < 0
                remove_right_side_edges_mask = self.num_right_edges_per_hook - self.num_left_edges_per_hook < 0
                removable_mask = np.isin(self.removable_edge_indices, self.hook_to_left_edges[remove_left_side_edges_mask, :])
                removable_mask |= np.isin(
                    self.removable_edge_indices, self.hook_to_right_edges[remove_right_side_edges_mask, :]
                )
                self.removable_edge_indices = self.removable_edge_indices[~removable_mask]

    def get_rmse_value(self):
        return self.rmse_value

    def set_removal_mode(self, mode):
        if mode != self.removal_mode:
            self.removal_mode = mode
            if self.removal_mode and self.consecutive:
                raise RuntimeError("Removing edges in a consecutive string chain is not allowed.")


def _remove_overshoot(obj, num_edges):
    obj.set_removal_mode(True)
    for index in range(num_edges):
        print(f"Removing string {index + 1} of {num_edges}")
        edge_id = int(obj.picked_edges_sequence[-1])
        print(f"\tF1 when picking edge Nr. {edge_id}: {obj.f_removing[edge_id - 1]:16.16f}")
        obj.choose_string_and_update(edge_id)


def optimize_strings_greedy_multi_sampling(
    image,
    domain_width,
    window_size,
    min_angle,
    num_hooks,
    importance_map,
    matrix_path,
):
    obj = GreedyMultiSamplingDataObjectL2(
        image,
        domain_width,
        window_size,
        100000,
        min_angle,
        num_hooks,
        importance_map,
        matrix_path,
    )
    obj.consecutive = False
    obj.max_num_edge_usage = 1

    iterative_step_size = 1
    iteration = 0
    best_rmse_value = np.inf
    best_num_edges = 0
    num_bad_runs = 0

    while iteration < obj.max_num_strings:
        iteration += 1
        print(f"Iteration Nr. {iteration}")

        value, edge_id = obj.find_best_string()
        if edge_id is None or (isinstance(edge_id, (list, np.ndarray)) and len(edge_id) == 0):
            break

        obj.choose_string_and_update(edge_id)
        current_rmse = obj.get_rmse_value()

        if current_rmse < best_rmse_value:
            best_rmse_value = current_rmse
            best_num_edges = iteration
            num_bad_runs = 0
        else:
            num_bad_runs += 1

        if num_bad_runs == 1000:
            break

    pure_greedy_best_rmse = best_rmse_value
    picked_edges_sequence = obj.picked_edges_sequence[:best_num_edges].copy()

    if iterative_step_size > 0:
        _remove_overshoot(obj, len(obj.picked_edges_sequence) - best_num_edges)
        num_bad_runs = 0
        modes = [True, False]
        removed_edge_indices = np.zeros(iterative_step_size, dtype=np.int64)
        added_edge_indices = np.zeros(iterative_step_size, dtype=np.int64)

        while num_bad_runs < 1000:
            for mode_index, removal_mode in enumerate(modes):
                print("Iterative Removal..." if removal_mode else "Iterative Addition...")
                obj.set_removal_mode(removal_mode)
                for step in range(iterative_step_size):
                    value, edge_id = obj.find_best_string()
                    if edge_id is None:
                        break
                    obj.choose_string_and_update(edge_id)
                    if mode_index == 0:
                        removed_edge_indices[step] = edge_id
                    else:
                        added_edge_indices[step] = edge_id

            if len(np.intersect1d(added_edge_indices, removed_edge_indices)) == iterative_step_size:
                print("INFO: Breaking iterative step due to equal removed and added strings")
                break

            obj.set_removal_mode(True)
            min_l2 = obj.diff_to_blank_squared_error_sum
            print("Try to improve by Removal...")
            while True:
                value, edge_id = obj.find_best_string()
                if value < min_l2:
                    obj.choose_string_and_update(edge_id)
                    min_l2 = obj.diff_to_blank_squared_error_sum
                else:
                    break

            obj.set_removal_mode(False)
            min_l2 = obj.diff_to_blank_squared_error_sum
            print("Try to improve by Addition...")
            while True:
                value, edge_id = obj.find_best_string()
                if value < min_l2:
                    obj.choose_string_and_update(edge_id)
                    min_l2 = obj.diff_to_blank_squared_error_sum
                else:
                    break

            current_rmse = obj.get_rmse_value()
            if current_rmse < best_rmse_value:
                best_rmse_value = current_rmse
                num_bad_runs = 0
                picked_edges_sequence = obj.picked_edges_sequence.copy()
            else:
                num_bad_runs += 1

        print(
            "INFO: Iterative greedy could improve RMSE...\n"
            f"From {pure_greedy_best_rmse:16.16f}\n"
            f"To {best_rmse_value:16.16f}"
        )

    solution = np.zeros(obj.num_edges, dtype=np.int64)
    solution[picked_edges_sequence - 1] = 1
    return solution, picked_edges_sequence
