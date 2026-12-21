"""Affine transforms between OCR images and original scan coordinates."""

import math

Matrix = tuple[float, float, float, float, float, float]

IDENTITY = (1, 0, 0, 0, 1, 0)


def compose(outer: Matrix, inner: Matrix) -> Matrix:
    a, b, c, d, e, f = outer
    g, h, i, j, k, l = inner
    return (a * g + b * j, a * h + b * k, a * i + b * l + c,
            d * g + e * j, d * h + e * k, d * i + e * l + f)


def inverse(matrix: Matrix) -> Matrix:
    a, b, c, d, e, f = matrix
    determinant = a * e - b * d
    return (e / determinant, -b / determinant, (b * f - e * c) / determinant,
            -d / determinant, a / determinant, (d * c - a * f) / determinant)


def orientation_to_source(orientation: int, width: int, height: int) -> Matrix:
    """Map oriented edge coordinates to the original, unrotated raster."""
    return {
        2: (-1, 0, width, 0, 1, 0),
        3: (-1, 0, width, 0, -1, height),
        4: (1, 0, 0, 0, -1, height),
        5: (0, 1, 0, 1, 0, 0),
        6: (0, 1, 0, -1, 0, height),
        7: (0, -1, width, -1, 0, height),
        8: (0, -1, width, 1, 0, 0),
    }.get(orientation, IDENTITY)


def deskew_to_oriented(degrees: float, oriented: tuple[int, int], processed: tuple[int, int]) -> Matrix:
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    x, y = (dimension / 2 for dimension in processed)
    return (cos, -sin, oriented[0] / 2 - cos * x + sin * y,
            sin, cos, oriented[1] / 2 - sin * x - cos * y)


def map_box(box: list[int], transform: Matrix, size: list[int]) -> list[float]:
    """Enclose all four transformed edges and clip to the original raster."""
    a, b, c, d, e, f = transform
    left, top, right, bottom = box
    corners = [(a * x + b * y + c, d * x + e * y + f)
               for x in (left, right) for y in (top, bottom)]
    xs, ys = zip(*corners)
    width, height = size
    return [round(max(0, min(limit, value)), 3) for value, limit in
            zip((min(xs), min(ys), max(xs), max(ys)), (width, height, width, height))]
