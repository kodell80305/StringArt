"""Edge code generation and hook-to-edge lookup."""

import itertools

import numpy as np


class HookToEdgeFinder:
    def __init__(self, edge_codes, connection_type=None):
        self.hook_indices = np.asarray(edge_codes, dtype=np.int64)
        self.connection_type = None if connection_type is None else np.asarray(connection_type, dtype=np.int64)

    def compute(self, hook_index):
        rows, cols = np.where(self.hook_indices == hook_index)
        indices = rows.copy()

        if self.connection_type is not None:
            connection_types = self.connection_type[rows].copy()
            switch_mask = cols == 1
            one_mask = switch_mask & (connection_types == 1)
            two_mask = switch_mask & (connection_types == 2)
            connection_types[one_mask] = 2
            connection_types[two_mask] = 1
            return np.column_stack([indices, connection_types])

        return indices


def edge_codes(num_pins):
    hook_indices = np.arange(1, num_pins + 1, dtype=np.int64)
    pairs = np.array(list(itertools.combinations(hook_indices, 2)), dtype=np.int64)
    edge_code_matrix = np.repeat(pairs, 4, axis=0)

    num_conn = 4
    num_edges = edge_code_matrix.shape[0]
    connection_type = np.tile(np.arange(1, num_conn + 1), num_edges // num_conn)

    hook_to_edge_finder = HookToEdgeFinder(edge_code_matrix, connection_type)
    hook_to_edge = [hook_to_edge_finder.compute(hook_index) for hook_index in hook_indices]
    return edge_code_matrix, hook_to_edge
