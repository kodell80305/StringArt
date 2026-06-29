"""Consecutive path finding and result file output."""

import os
import re

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .edge_codes import edge_codes
from .indexing import accumarray
from .stack import Stack


def write_result_file(string_list, outside_mask, file_path):
    data = np.column_stack([string_list, outside_mask.astype(np.int64)])
    with open(file_path, "w", encoding="utf-8") as handle:
        handle.write("FROM-Pin\tTO-Pin\tOUT-Edgetype\tIN-Edgetype\tOUTSIDE\n")
        for row in data:
            handle.write("\t".join(str(int(value)) for value in row) + "\n")


def output_to_consecutive(solution_vector, result_file_path, matrix_path):
    _, _, string_list, _, _, outside_mask = find_consecutive_path(solution_vector, matrix_path)
    write_result_file(string_list, outside_mask, result_file_path)


def _compute_outside_mask(string_list, aux_neigh):
    mask = np.zeros(string_list.shape[0], dtype=bool)
    for index in range(string_list.shape[0]):
        from_pin = int(string_list[index, 0])
        to_pin = int(string_list[index, 1])
        edge_type = int(string_list[index, 2])
        if aux_neigh[to_pin - 1, from_pin - 1, edge_type - 1] > 0:
            mask[index] = True
            aux_neigh[to_pin - 1, from_pin - 1, edge_type - 1] -= 1
            if edge_type in (3, 4):
                aux_neigh[from_pin - 1, to_pin - 1, edge_type - 1] -= 1
            elif edge_type == 1:
                aux_neigh[from_pin - 1, to_pin - 1, 1] -= 1
            elif edge_type == 2:
                aux_neigh[from_pin - 1, to_pin - 1, 0] -= 1
    return mask


def _is_connected(edge_code_matrix, solution_vector):
    num_hooks = int(edge_code_matrix.max())
    num_edges = edge_code_matrix.shape[0]
    num_hook_conn = 4
    num_point_to_point_connections = num_edges // num_hook_conn

    ext_offset = num_hooks * np.tile(np.arange(num_hook_conn), num_point_to_point_connections)
    ext_edge_codes = edge_code_matrix + np.column_stack([ext_offset, ext_offset])
    ext_edge_codes = ext_edge_codes[solution_vector == 1]

    base = np.repeat(np.arange(1, num_hooks + 1), num_hook_conn - 1)
    add = num_hooks * np.tile(np.arange(num_hook_conn - 1), num_hooks)
    add_edges = np.column_stack([base + add, base + add + num_hooks])
    ext_edge_codes = np.vstack([ext_edge_codes, add_edges])

    graph = sparse.coo_matrix(
        (np.ones(ext_edge_codes.shape[0]), (ext_edge_codes[:, 0] - 1, ext_edge_codes[:, 1] - 1)),
        shape=(num_hooks * num_hook_conn, num_hooks * num_hook_conn),
    )
    _, labels = connected_components(graph, directed=False)
    return len(np.unique(labels)) == 1


def _neighbor_matrix(edge_code_matrix, solution_vector, a_to_b_type, b_to_a_type):
    num_hooks = int(edge_code_matrix.max())
    data = np.column_stack(
        [
            np.vstack([edge_code_matrix, edge_code_matrix[:, ::-1]]),
            np.concatenate([solution_vector, solution_vector]),
            np.concatenate([a_to_b_type, b_to_a_type]),
        ]
    )
    data = data[data[:, 2] > 0]

    matrices = []
    for connection_type in range(1, 5):
        mask = data[:, 3] == connection_type
        matrices.append(
            sparse.coo_matrix(
                (data[mask, 2], (data[mask, 1] - 1, data[mask, 0] - 1)),
                shape=(num_hooks, num_hooks),
            ).toarray()
        )
    return np.stack(matrices, axis=2)


def find_consecutive_path(solution_vector, matrix_path):
    tokens = os.path.basename(matrix_path).split("_")
    num_pins = int(re.sub(r"Pins$", "", tokens[-1]))

    edge_code_matrix, _ = edge_codes(num_pins)
    solution_vector = np.asarray(solution_vector).astype(np.int64).ravel()

    if not _is_connected(edge_code_matrix, solution_vector):
        raise RuntimeError("Graph has to consist of just one connected component.")

    num_edges = edge_code_matrix.shape[0]
    num_hooks = int(edge_code_matrix.max())
    num_hook_conn = 4
    num_point_to_point_connections = num_edges // num_hook_conn

    graph_info = np.column_stack(
        [np.arange(1, num_edges + 1), edge_code_matrix, solution_vector]
    )
    graph_info_non_empty = graph_info[solution_vector > 0]

    a_to_b_type = np.tile(np.arange(1, 5), num_point_to_point_connections)
    b_to_a_type = np.tile([2, 1, 3, 4], num_point_to_point_connections)

    used_edge_codes = edge_code_matrix[solution_vector == 1]
    hook_conn_with_type = np.column_stack(
        [
            used_edge_codes.ravel(),
            np.concatenate([a_to_b_type[solution_vector == 1], b_to_a_type[solution_vector == 1]]),
        ]
    )

    hook_conn_type_one = accumarray(hook_conn_with_type[hook_conn_with_type[:, 1] == 1, 0], 1, num_hooks)
    hook_conn_type_two = accumarray(hook_conn_with_type[hook_conn_with_type[:, 1] == 2, 0], 1, num_hooks)
    hook_conn_type_three = accumarray(hook_conn_with_type[hook_conn_with_type[:, 1] == 3, 0], 1, num_hooks)
    hook_conn_type_four = accumarray(hook_conn_with_type[hook_conn_with_type[:, 1] == 4, 0], 1, num_hooks)

    hook_conn_from_left = hook_conn_type_two + hook_conn_type_four
    hook_conn_from_right = hook_conn_type_one + hook_conn_type_three
    sum_valence_per_node = hook_conn_from_left + hook_conn_from_right
    hook_conn_diff = hook_conn_from_left - hook_conn_from_right

    used_node_ids = np.unique(np.concatenate([graph_info_non_empty[:, 1], graph_info_non_empty[:, 2]]))
    num_used_node_ids = used_node_ids.size

    graph_top_right = sparse.coo_matrix(
        (graph_info[:, 3], (graph_info[:, 1] - 1, graph_info[:, 2] - 1)),
        shape=(num_hooks, num_hooks),
    ).toarray()
    graph_bottom_left = sparse.coo_matrix(
        (graph_info[:, 3], (graph_info[:, 2] - 1, graph_info[:, 1] - 1)),
        shape=(num_hooks, num_hooks),
    ).toarray()
    graph = graph_top_right + graph_bottom_left

    odd_connections = np.column_stack([np.arange(1, num_hooks + 1), sum_valence_per_node])
    odd_connections = odd_connections[hook_conn_diff != 0]

    odd_pairs = np.array(list(__import__("itertools").combinations(odd_connections[:, 0], 2)))
    if odd_pairs.size == 0:
        odd_pairs = np.zeros((0, 2), dtype=np.int64)

    if odd_pairs.shape[0] > 0:
        pair_weights = np.array([graph[int(a) - 1, int(b) - 1] for a, b in odd_pairs])
        remaining_odd_pairs = np.column_stack([odd_pairs, pair_weights])
        remaining_odd_pairs = remaining_odd_pairs[np.argsort(remaining_odd_pairs[:, 2])[::-1]]
    else:
        remaining_odd_pairs = np.zeros((0, 3), dtype=np.int64)

    cumulative = np.concatenate([[0], np.cumsum(num_hook_conn * np.arange(num_pins - 1, 1, -1))])
    if remaining_odd_pairs.shape[0] > 0:
        rop_edge_ids_min = cumulative[remaining_odd_pairs[:, 0].astype(np.int64) - 1] + 1 + (
            remaining_odd_pairs[:, 1] - remaining_odd_pairs[:, 0] - 1
        ) * num_hook_conn
        rop_edge_ids = np.tile(rop_edge_ids_min[:, None], (1, 4)) + np.arange(4)
        edge_filter = np.ones_like(rop_edge_ids, dtype=bool)
        edge_row_filter = edge_filter.any(axis=1)
        remaining_odd_pairs = remaining_odd_pairs[edge_row_filter]
        rop_edge_ids = rop_edge_ids[edge_row_filter]
        edge_filter = edge_filter[edge_row_filter]
    else:
        rop_edge_ids = np.zeros((0, 4), dtype=np.int64)
        edge_filter = np.zeros((0, 4), dtype=bool)

    aux_neigh = np.zeros((num_hooks, num_hooks, 4), dtype=np.int64)
    added = 0
    edge_id = 0

    while remaining_odd_pairs.shape[0] > 1:
        v1 = int(remaining_odd_pairs[0, 0])
        v2 = int(remaining_odd_pairs[0, 1])
        indices = np.array([v1, v2])
        edge_range = rop_edge_ids[0]
        edge_filter_row = edge_filter[0]
        could_add = False
        max_num = min(abs(hook_conn_diff[v1 - 1]), abs(hook_conn_diff[v2 - 1]))

        if hook_conn_diff[v1 - 1] < 0:
            if hook_conn_diff[v2 - 1] < 0:
                if edge_filter_row[3]:
                    could_add = True
                    edge_id = int(edge_range[3])
                    hook_conn_type_four[indices - 1] += max_num
                    hook_conn_from_left[indices - 1] += max_num
                    hook_conn_diff[indices - 1] += max_num
                    aux_neigh[v1 - 1, v2 - 1, 3] += max_num
                    aux_neigh[v2 - 1, v1 - 1, 3] += max_num
            elif edge_filter_row[1]:
                could_add = True
                edge_id = int(edge_range[1])
                hook_conn_type_two[v1 - 1] += max_num
                hook_conn_type_one[v2 - 1] += max_num
                hook_conn_from_left[v1 - 1] += max_num
                hook_conn_from_right[v2 - 1] += max_num
                hook_conn_diff[v1 - 1] += max_num
                hook_conn_diff[v2 - 1] -= max_num
                aux_neigh[v1 - 1, v2 - 1, 0] += max_num
                aux_neigh[v2 - 1, v1 - 1, 1] += max_num
        else:
            if hook_conn_diff[v2 - 1] < 0:
                if edge_filter_row[0]:
                    could_add = True
                    edge_id = int(edge_range[0])
                    hook_conn_type_one[v1 - 1] += max_num
                    hook_conn_type_two[v2 - 1] += max_num
                    hook_conn_from_right[v1 - 1] += max_num
                    hook_conn_from_left[v2 - 1] += max_num
                    hook_conn_diff[v1 - 1] -= max_num
                    hook_conn_diff[v2 - 1] += max_num
                    aux_neigh[v1 - 1, v2 - 1, 1] += max_num
                    aux_neigh[v2 - 1, v1 - 1, 0] += max_num
            elif edge_filter_row[2]:
                could_add = True
                edge_id = int(edge_range[2])
                hook_conn_type_three[indices - 1] += max_num
                hook_conn_from_right[indices - 1] += max_num
                hook_conn_diff[indices - 1] -= max_num
                aux_neigh[v1 - 1, v2 - 1, 2] += max_num
                aux_neigh[v2 - 1, v1 - 1, 2] += max_num

        if could_add:
            new_valence = graph[v1 - 1, v2 - 1] + max_num
            graph[v1 - 1, v2 - 1] = new_valence
            graph[v2 - 1, v1 - 1] = new_valence
            solution_vector[edge_id - 1] += max_num
            added += max_num

            keep = np.ones(remaining_odd_pairs.shape[0], dtype=bool)
            if hook_conn_diff[v1 - 1] == 0:
                keep &= (remaining_odd_pairs[:, 0] != v1) & (remaining_odd_pairs[:, 1] != v1)
            if hook_conn_diff[v2 - 1] == 0:
                keep &= (remaining_odd_pairs[:, 0] != v2) & (remaining_odd_pairs[:, 1] != v2)

            remaining_odd_pairs = remaining_odd_pairs[keep]
            rop_edge_ids = rop_edge_ids[keep]
            edge_filter = edge_filter[keep]
        else:
            remaining_odd_pairs = remaining_odd_pairs[1:]
            rop_edge_ids = rop_edge_ids[1:]
            edge_filter = edge_filter[1:]

    assert hook_conn_diff.max() <= 1 and hook_conn_diff.sum() <= 2

    if hook_conn_diff.sum() == 0:
        start_node = int(used_node_ids[np.random.randint(num_used_node_ids)])
    else:
        start_node = int(np.flatnonzero(hook_conn_diff)[0] + 1)

    print(f"INFO: Added {added} edges to graph to make it Eulerian")

    neighbor_matrix = _neighbor_matrix(edge_code_matrix, solution_vector, a_to_b_type, b_to_a_type)
    neighbors = np.column_stack([neighbor_matrix[:, :, index].sum(axis=1) for index in range(4)])

    if hook_conn_from_right[start_node - 1] > hook_conn_from_left[start_node - 1]:
        valid_conn_types = np.array([1, 3])
    elif hook_conn_from_right[start_node - 1] < hook_conn_from_left[start_node - 1]:
        valid_conn_types = np.array([2, 4])
    else:
        valid_conn_types = np.array([1, 2, 3, 4])

    current_vertex = None
    for conn_type in valid_conn_types:
        if neighbors[start_node - 1, conn_type - 1] != 0:
            current_vertex = np.array([start_node, 0, conn_type], dtype=np.int64)
            break

    circuit = Stack(int(solution_vector.sum()) + 1, 3)
    stack = Stack(int(solution_vector.sum()), 3)
    last_leaving_dir = np.zeros(num_hooks, dtype=np.int64)

    while neighbors[current_vertex[0] - 1, current_vertex[2] - 1] > 0 or stack.count() > 0:
        if neighbors[current_vertex[0] - 1, current_vertex[2] - 1] > 0:
            stack.push(current_vertex)
            candidates = np.flatnonzero(neighbor_matrix[:, current_vertex[0] - 1, current_vertex[2] - 1] > 0) + 1
            neighbor_index = int(candidates[np.random.randint(candidates.size)])

            neighbor_from = current_vertex[2]
            if neighbor_from == 1:
                neighbor_from = 2
            elif neighbor_from == 2:
                neighbor_from = 1

            if neighbor_from in (2, 4):
                possible_edges = np.random.permutation([1, 3])
            else:
                possible_edges = np.random.permutation([2, 4])

            if neighbors[neighbor_index - 1, possible_edges[0] - 1] > 0:
                neighbor_to = possible_edges[0]
            elif neighbors[neighbor_index - 1, possible_edges[1] - 1] > 0:
                neighbor_to = possible_edges[1]
            elif last_leaving_dir[neighbor_index - 1] > 0:
                neighbor_to = last_leaving_dir[neighbor_index - 1]
            else:
                neighbor_to = possible_edges[1]

            neighbor_vertex = np.array([neighbor_index, neighbor_from, neighbor_to], dtype=np.int64)
            neighbors[current_vertex[0] - 1, current_vertex[2] - 1] -= 1
            neighbors[neighbor_vertex[0] - 1, neighbor_vertex[1] - 1] -= 1
            neighbor_matrix[neighbor_vertex[0] - 1, current_vertex[0] - 1, current_vertex[2] - 1] -= 1
            neighbor_matrix[current_vertex[0] - 1, neighbor_vertex[0] - 1, neighbor_vertex[1] - 1] -= 1
            current_vertex = neighbor_vertex
        else:
            circuit.push(current_vertex)
            current_vertex = stack.pop()
            last_leaving_dir[current_vertex[0] - 1] = current_vertex[2]

            if neighbors[current_vertex[0] - 1, current_vertex[2] - 1] == 0:
                if current_vertex[2] == 1 and neighbors[current_vertex[0] - 1, 2] > 0:
                    current_vertex[2] = 3
                elif current_vertex[2] == 3 and neighbors[current_vertex[0] - 1, 0] > 0:
                    current_vertex[2] = 1
                elif current_vertex[2] == 2 and neighbors[current_vertex[0] - 1, 3] > 0:
                    current_vertex[2] = 4
                elif current_vertex[2] == 4 and neighbors[current_vertex[0] - 1, 1] > 0:
                    current_vertex[2] = 2

    circuit.push(current_vertex)
    data = np.flipud(circuit.data[: circuit.count()])

    string_list = np.zeros((data.shape[0] - 1, 4), dtype=np.int64)
    string_list[:, 0] = data[:-1, 0]
    string_list[:, 1] = data[1:, 0]
    string_list[:, 2] = data[:-1, 2]
    string_list[:, 3] = data[1:, 1]

    hook_sequence = data[:, 0]
    hook_approach_left_side = (data[1:, 1] == 2) | (data[1:, 1] == 4)
    outside_mask = _compute_outside_mask(string_list, aux_neigh)

    return solution_vector, edge_code_matrix, string_list, hook_sequence, hook_approach_left_side, outside_mask
