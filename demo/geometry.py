"""Geometric transforms and point schemas for episode IR."""


def intersection(a, b):
    box = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    return box if box[2] > box[0] and box[3] > box[1] else None


def overlap_ratio(a, b):
    common = intersection(a, b)
    if common is None:
        return 0.0
    area = (common[2] - common[0]) * (common[3] - common[1])
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return area / max(1.0, min(area_a, area_b))


def normalized_center(box, width, height):
    return [
        round((box[0] + box[2]) * 500 / width),
        round((box[1] + box[3]) * 500 / height),
    ]


def point_spec(point):
    return {
        "type": "point",
        "point": point,
        "tol": 40.0,
        "key": "point_2d",
        "strict_schema": {
            "kind": "point_object_array",
            "point_key": "point_2d",
            "length": 1,
            "coordinate_dim": 2,
            "coordinate_min": 0,
            "coordinate_max": 1000,
            "allow_extra_keys": False,
        },
    }
