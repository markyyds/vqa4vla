"""Regression checks for final-answer parsing and geometric reward boundaries."""

import json
import unittest

from vqa4vla.training.rewards import matching_error, score_response, verify_value


def response(value):
    return f"<think>Visual reasoning.</think><answer>{value}</answer>"


def point_value(point):
    return json.dumps([{"point_2d": point}])


class RewardTests(unittest.TestCase):
    def test_choice_and_answer_container(self):
        spec = {"type": "choice", "labels": ["A", "B"], "correct_label": "B"}
        self.assertEqual(score_response(response("B"), spec), 1)
        self.assertEqual(score_response(response("A"), spec), 0)
        for value in ["B", response("B") + response("B"), response("(B)")]:
            self.assertLess(score_response(value, spec), 0)

    def test_point_boundaries_and_partial_credit(self):
        spec = {"type": "point", "point": [500, 500], "tol": 40}
        self.assertEqual(score_response(response(point_value([540, 500])), spec), 1)
        partial = score_response(response(point_value([541, 500])), spec)
        self.assertGreater(partial, 0)
        self.assertLessEqual(partial, 0.35)
        for value in [
            point_value([True, 500]),
            point_value([1001, 500]),
            '[{"point_2d":[500,500],"label":"x"}]',
            '[{"point_2d":[NaN,500]}]',
            "[[500,500]]",
        ]:
            self.assertLess(score_response(response(value), spec), 0)

    def test_absence_and_one_to_one_matching(self):
        spec = {
            "type": "point_or_no_object",
            "expected_kind": "no_object",
            "accepted_text": ["No object"],
        }
        self.assertEqual(score_response(response("No object"), spec), 1)
        self.assertEqual(score_response(response(point_value([10, 20])), spec), 0)
        target = [[0, 0], [100, 100]]
        self.assertEqual(matching_error(target[::-1], target), 0)
        spec = {
            "type": "point_or_no_object",
            "expected_kind": "point",
            "points": target,
            "tol": 40,
            "strict_schema": {"length": 2},
        }
        value = json.dumps([{"point_2d": p} for p in target[::-1]])
        self.assertTrue(verify_value(value, spec)["correct"])
        self.assertEqual(score_response(response("No object"), spec), 0)

    def test_trajectory_collapse_and_cardinality(self):
        spec = {
            "type": "traj2d",
            "traj": [[100, 100], [200, 100]],
            "n_points": 2,
            "tol": 40,
        }
        correct = '[{"point_2d":[100,100]},{"point_2d":[200,100]}]'
        collapsed = '[{"point_2d":[150,100]},{"point_2d":[150,100]}]'
        self.assertEqual(score_response(response(correct), spec), 1)
        self.assertEqual(score_response(response(collapsed), spec), -0.20)
        self.assertLess(score_response(response(point_value([100, 100])), spec), 0)

    def test_numeric_and_text(self):
        spec = {"type": "numeric_range", "range": [1.0, 2.0], "tol": 0.0025}
        self.assertEqual(score_response(response("[1.0,2.0]"), spec), 1)
        self.assertLessEqual(score_response(response("[1.1,2.1]"), spec), 0.15)
        self.assertLess(score_response(response("[2.0,1.0]"), spec), 0)
        spec = {
            "type": "text_phrase",
            "text": "move the fish to the pan",
            "max_words": 24,
        }
        self.assertEqual(score_response(response("Move the fish to the pan."), spec), 1)
        self.assertEqual(score_response(response("open a door"), spec), 0)
        self.assertLess(score_response(response("fish " * 25), spec), 0)


if __name__ == "__main__":
    unittest.main()
