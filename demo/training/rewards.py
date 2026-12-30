"""Typed final-answer verification for embodied VQA rewards."""

import json
import math
import re
from collections import Counter


def final_answer(response):
    matches = re.findall(r"<answer>(.*?)</answer>", response, flags=re.DOTALL)
    if len(matches) != 1 or response.count("<answer>") != 1:
        raise ValueError("Expected exactly one final-answer block")
    if response.count("</answer>") != 1 or "<answer>" in matches[0]:
        raise ValueError("Malformed final-answer block")
    return matches[0].strip()


def normalized_text(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def token_f1(prediction, target):
    a, b = (
        Counter(normalized_text(prediction).split()),
        Counter(normalized_text(target).split()),
    )
    common = sum((a & b).values())
    return 2 * common / (sum(a.values()) + sum(b.values())) if common else 0.0


def points(value, spec, count):
    parsed = json.loads(value)
    if not isinstance(parsed, list) or len(parsed) != count:
        raise ValueError("Incorrect point cardinality")
    schema = spec.get("strict_schema", {})
    key = schema.get("point_key", spec.get("key", "point_2d"))
    result = []
    for item in parsed:
        if not isinstance(item, dict) or set(item) != {key}:
            raise ValueError("Expected a point object without extra keys")
        point = item[key]
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Expected two coordinates")
        if any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            or not 0 <= x <= 1000
            for x in point
        ):
            raise ValueError("Invalid coordinate")
        result.append(point)
    return result


def matching_error(predicted, target):
    """Find a one-to-one assignment minimizing the maximum point distance."""
    distances = [[math.dist(a, b) for b in target] for a in predicted]

    def feasible(limit):
        assigned = {}

        def augment(i, visited):
            for j, distance in enumerate(distances[i]):
                if distance > limit or j in visited:
                    continue
                visited.add(j)
                if j not in assigned or augment(assigned[j], visited):
                    assigned[j] = i
                    return True
            return False

        return all(augment(i, set()) for i in range(len(predicted)))

    candidates = sorted({distance for row in distances for distance in row})
    for candidate in candidates:
        if feasible(candidate):
            return candidate
    raise ValueError("No point matching")


def path_length(trajectory):
    return sum(math.dist(a, b) for a, b in zip(trajectory, trajectory[1:]))


def verify_value(value, spec):
    """Return format validity, strict correctness, error, and motion fraction."""
    kind = spec["type"]
    result = {"valid": True, "correct": False, "error": None, "motion_fraction": None}
    try:
        if kind == "choice":
            if value not in spec["labels"]:
                raise ValueError("Unknown choice label")
            result["correct"] = value == spec["correct_label"]
        elif kind == "point_or_no_object" and normalized_text(value) in {
            normalized_text(x)
            for x in spec.get(
                "accepted_text",
                spec.get("strict_schema", {}).get("accepted_text", ["No object"]),
            )
        }:
            result["correct"] = spec["expected_kind"] == "no_object"
        elif kind in {"point", "point_or_no_object", "traj2d"}:
            if kind == "traj2d":
                target = spec["traj"]
                count = spec["n_points"]
            else:
                target = spec.get("points", [spec["point"]] if "point" in spec else [])
                count = spec.get("strict_schema", {}).get("length", len(target) or 1)
            prediction = points(value, spec, count)
            if kind == "point_or_no_object" and spec["expected_kind"] == "no_object":
                return result
            if len(target) != count:
                raise ValueError("Invalid ground-truth cardinality")
            if kind == "traj2d":
                error = math.sqrt(
                    sum(math.dist(a, b) ** 2 for a, b in zip(prediction, target))
                    / count
                )
                motion = path_length(target)
                fraction = path_length(prediction) / motion if motion > 0 else 1.0
                result["motion_fraction"] = fraction
                result["correct"] = error <= spec.get("tol", 40) and fraction >= 0.25
            else:
                error = matching_error(prediction, target)
                result["correct"] = error <= spec.get("tol", 40)
            result["error"] = error
        elif kind in {"text", "text_phrase"}:
            targets = spec.get(
                "accepted_text", [spec.get("text", spec.get("answer", ""))]
            )
            limit = spec.get("max_words")
            if limit is not None and len(value.split()) > limit:
                raise ValueError("Text answer exceeds word limit")
            result["correct"] = any(
                normalized_text(value) == normalized_text(t)
                or token_f1(value, t) >= 0.7
                for t in targets
            )
        elif kind == "numeric_range":
            prediction = json.loads(value)
            if (
                not isinstance(prediction, list)
                or len(prediction) != 2
                or any(
                    isinstance(x, bool)
                    or not isinstance(x, (int, float))
                    or not math.isfinite(x)
                    for x in prediction
                )
                or prediction[0] > prediction[1]
            ):
                raise ValueError("Expected an ordered finite numeric range")
            error = max(abs(a - b) for a, b in zip(prediction, spec["range"]))
            result.update(error=error, correct=error <= spec["tol"])
        else:
            raise ValueError(f"Unsupported reward type: {kind}")
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        result["valid"] = False
    return result


def score_response(response, reward_spec, *, invalid_format_penalty=0.1):
    """Score a model response against its typed reward target."""
    if isinstance(reward_spec, str):
        reward_spec = json.loads(reward_spec)
    try:
        value = final_answer(response)
    except (ValueError, TypeError):
        return -invalid_format_penalty
    result = verify_value(value, reward_spec)
    if not result["valid"]:
        return -invalid_format_penalty
    fraction = result["motion_fraction"]
    if fraction is not None and fraction < 0.25:
        return -0.20 * (1.0 - fraction / 0.25)
    if result["correct"]:
        return 1.0
    error = result["error"]
    if error is None:
        return 0.0
    weight = 0.15 if reward_spec["type"] == "numeric_range" else 0.35
    return weight * math.exp(-error / reward_spec.get("tol", 40))


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Adapter for a trainer passing source, response and serialized target."""
    if data_source.casefold() not in {"droid", "robocasa"}:
        raise ValueError(f"Unknown dataset source: {data_source}")
    config = extra_info or {}
    return score_response(
        solution_str,
        ground_truth,
        invalid_format_penalty=config.get("invalid_format_penalty", 0.1),
    )
