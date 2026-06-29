"""Pin geometry and line rasterization."""

import numpy as np
from scipy.spatial import ConvexHull


def rotation_matrix_z(angle_radians):
    c = np.cos(angle_radians)
    s = np.sin(angle_radians)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def pin_positions(num_pins=512, seed=0):
    max_angle = 2 * np.pi / num_pins
    min_angle = 0.95 * 2 * np.pi / num_pins
    angle_range = max_angle - min_angle

    rng = np.random.default_rng(seed)
    angles = angle_range * rng.random(num_pins + 1) + min_angle
    angles = np.cumsum(angles)
    first_hook_angle = 2 * np.pi + angles[0]
    angles = angles * (first_hook_angle / angles[-1])
    angles = angles[:-1]

    return np.column_stack([np.cos(angles), np.sin(angles)]), angles


class Hook:
    def __init__(self, width, pos2d, rot_z_angle_radians):
        self.width = width
        self.pos2d = np.asarray(pos2d, dtype=np.float64).reshape(2)
        self.rot_z_angle_radians = rot_z_angle_radians

        half_width = 0.5 * width
        canonical = np.array(
            [
                [-half_width, half_width],
                [-half_width, -half_width],
                [half_width, -half_width],
                [half_width, half_width],
            ],
            dtype=np.float64,
        ).T

        rot_matrix = rotation_matrix_z(rot_z_angle_radians)
        self.p1 = self.pos2d + rot_matrix @ canonical[:, 0]
        self.p2 = self.pos2d + rot_matrix @ canonical[:, 1]
        self.p3 = self.pos2d + rot_matrix @ canonical[:, 2]
        self.p4 = self.pos2d + rot_matrix @ canonical[:, 3]

    def compute_strings(self, hook_b, string_width):
        a_points = np.column_stack([self.p1, self.p2, self.p3, self.p4])
        b_points = np.column_stack([hook_b.p1, hook_b.p2, hook_b.p3, hook_b.p4])
        points = np.hstack([a_points, b_points])

        best_length_ab = None
        best_length_ba = None
        best_length_diag_ab = None
        best_length_diag_ba = None
        ab = ba = diag_ab = diag_ba = None

        radius = 0.5 * string_width
        radius_squared = radius * radius
        num_rem = 3
        thresh = 1.0e-8

        for i in range(4):
            b_point = b_points[:, i]
            hull_points = np.column_stack(
                [
                    np.concatenate([a_points[0], [b_point[0]]]),
                    np.concatenate([a_points[1], [b_point[1]]]),
                ]
            )
            hull = ConvexHull(hull_points)
            hull_vertices = hull.vertices
            is_a = hull_vertices < 4
            jump_indices = np.where(is_a != np.roll(is_a, -1))[0]

            if hull_vertices[jump_indices[0]] < 4:
                a_to_b_index = hull_vertices[jump_indices[0]]
                b_to_a_index = hull_vertices[(jump_indices[1] + 1) % len(hull_vertices)]
                ab_line = np.vstack([points[:, a_to_b_index], b_point])
                ba_line = np.vstack([b_point, points[:, b_to_a_index]])
            else:
                a_to_b_index = hull_vertices[jump_indices[1]]
                b_to_a_index = hull_vertices[(jump_indices[0] + 1) % len(hull_vertices)]
                ab_line = np.vstack([points[:, a_to_b_index], b_point])
                ba_line = np.vstack([b_point, points[:, b_to_a_index]])

            rem_b = np.delete(b_points, i, axis=1)

            dir_ab = ab_line[1] - ab_line[0]
            length_ab = np.linalg.norm(dir_ab)
            dir_ab = dir_ab / length_ab
            normal = np.array([dir_ab[1], -dir_ab[0]])
            d = normal @ b_points[:, i]

            indicator_b = normal @ rem_b - d
            indicator_b[np.abs(indicator_b) < thresh] = 0

            if np.sum(indicator_b >= 0) == num_rem or np.sum(indicator_b <= 0) == num_rem:
                rem_a = np.delete(a_points, a_to_b_index, axis=1)
                indicator_a = normal @ rem_a - d
                indicator_a[np.abs(indicator_a) < thresh] = 0

                if np.sum(indicator_a >= 0) == np.sum(indicator_b >= 0):
                    if best_length_ab is None or best_length_ab > length_ab:
                        best_length_ab = length_ab
                        ab = ab_line + 0.5 * string_width * normal
                else:
                    if best_length_diag_ab is None or best_length_diag_ab > length_ab:
                        best_length_diag_ab = length_ab
                        chord = np.linalg.norm(ab_line[0] - ab_line[1])
                        length = np.sqrt(0.25 * chord ** 2 - radius_squared)
                        int_point = 0.5 * np.sum(ab_line, axis=0)
                        alpha = np.arcsin(2 * radius / chord)
                        factor = np.tan(alpha)
                        diag_ab_dir = dir_ab - factor * normal
                        diag_ab_dir = diag_ab_dir / np.linalg.norm(diag_ab_dir)
                        a = int_point - length * diag_ab_dir
                        b = int_point + length * diag_ab_dir
                        diag_ab = np.vstack([a, b])

            dir_ba = ba_line[1] - ba_line[0]
            length_ba = np.linalg.norm(dir_ba)
            dir_ba = dir_ba / length_ba
            normal = np.array([dir_ba[1], -dir_ba[0]])
            d = normal @ b_points[:, i]

            indicator_b = normal @ rem_b - d
            indicator_b[np.abs(indicator_b) < thresh] = 0

            if np.sum(indicator_b >= 0) == num_rem or np.sum(indicator_b <= 0) == num_rem:
                rem_a = np.delete(a_points, b_to_a_index, axis=1)
                indicator_a = normal @ rem_a - d
                indicator_a[np.abs(indicator_a) < thresh] = 0

                if np.sum(indicator_a >= 0) == np.sum(indicator_b >= 0):
                    if best_length_ba is None or best_length_ba > length_ba:
                        best_length_ba = length_ba
                        ba = ba_line + 0.5 * string_width * normal
                else:
                    if best_length_diag_ba is None or best_length_diag_ba > length_ba:
                        best_length_diag_ba = length_ba
                        chord = np.linalg.norm(ba_line[0] - ba_line[1])
                        length = np.sqrt(0.25 * chord ** 2 - radius_squared)
                        int_point = 0.5 * np.sum(ba_line, axis=0)
                        alpha = np.arcsin(2 * radius / chord)
                        factor = np.tan(alpha)
                        diag_ba_dir = dir_ba + factor * normal
                        diag_ba_dir = diag_ba_dir / np.linalg.norm(diag_ba_dir)
                        a = int_point + length * diag_ba_dir
                        b = int_point - length * diag_ba_dir
                        diag_ba = np.vstack([b, a])

        return ab, ba, diag_ab, diag_ba

    def intersects_string(self, p1, p2):
        thresh = 1.0e-8
        string_dir = p2 - p1
        string_dir = string_dir / np.linalg.norm(string_dir)
        normal = np.array([-string_dir[1], string_dir[0]])
        d = normal @ p1

        indicator = normal @ np.column_stack([self.p1, self.p2, self.p3, self.p4]) - d
        indicator[np.abs(indicator) < thresh] = 0

        if np.sum(indicator >= 0) == 4 or np.sum(indicator <= 0) == 4:
            return False
        return True


def _ipart(value):
    if value > 0:
        return int(np.floor(value))
    return int(np.ceil(value))


def _fpart(value):
    return value - _ipart(value)


def _rfpart(value):
    return 1 - _fpart(value)


def xiaolin_wu(x1, y1, x2, y2):
    x1 = float(x1)
    y1 = float(y1)
    x2 = float(x2)
    y2 = float(y2)

    dx = x2 - x1
    dy = y2 - y1

    x_points = []
    y_points = []
    c_points = []

    swapped = False
    if abs(dx) < abs(dy):
        x1, y1 = y1, x1
        x2, y2 = y2, x2
        dx, dy = dy, dx
        swapped = True

    if x2 < x1:
        x1, x2 = x2, x1
        y1, y2 = y2, y1

    gradient = dy / dx if dx != 0 else 0.0

    xend = round(x1)
    yend = y1 + gradient * (xend - x1)
    xgap = _rfpart(x1 + 0.5)
    xpxl1 = xend
    ypxl1 = _ipart(yend)
    x_points.extend([xpxl1, xpxl1])
    y_points.extend([ypxl1, ypxl1 + 1])
    c_points.extend([_rfpart(yend) * xgap, _fpart(yend) * xgap])
    intery = yend + gradient

    xend = round(x2)
    yend = y2 + gradient * (xend - x2)
    xgap = _fpart(x2 + 0.5)
    xpxl2 = xend
    ypxl2 = _ipart(yend)
    x_points.extend([xpxl2, xpxl2])
    y_points.extend([ypxl2, ypxl2 + 1])
    c_points.extend([_rfpart(yend) * xgap, _fpart(yend) * xgap])

    for i in range(xpxl1 + 1, xpxl2):
        x_points.append(i)
        y_points.append(_ipart(intery))
        c_points.append(_rfpart(intery))
        x_points.append(i)
        y_points.append(_ipart(intery) + 1)
        c_points.append(_fpart(intery))
        intery += gradient

    x = np.asarray(x_points, dtype=np.float64)
    y = np.asarray(y_points, dtype=np.float64)
    c = np.asarray(c_points, dtype=np.float64)

    if swapped:
        x, y = y, x

    return x, y, c


def compute_pixel_code_in_positive_domain(x, y, domain_width):
    return (y - 1) * domain_width + x


def draw_line(x1, y1, x2, y2, x_offset=0, y_offset=0, num_line=None, num_line_total=None, domain_min=1, domain_max=None):
    if num_line is not None and num_line_total is not None:
        print(f"Line Nr. {num_line} of {num_line_total}")

    x, y, values = xiaolin_wu(x1 + x_offset, y1 + y_offset, x2 + x_offset, y2 + y_offset)
    x = x - x_offset
    y = y - y_offset

    mask = (x >= domain_min) & (x <= domain_max) & (y >= domain_min) & (y <= domain_max)
    mask &= values > 0

    return x[mask].astype(np.int32), y[mask].astype(np.int32), values[mask]


def compute_edge_in_positive_domain(x, y, edge_number, domain_width):
    pixel_codes = compute_pixel_code_in_positive_domain(x, y, domain_width)
    edge_numbers = np.full(x.shape[0], edge_number, dtype=np.int32)
    return pixel_codes, edge_numbers
