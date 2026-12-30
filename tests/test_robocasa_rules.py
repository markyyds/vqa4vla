"""Ensure plan and phase labels change with simulator state."""

import unittest

from vqa4vla.robocasa.robocasa_rules import phase, remaining_plan, task_roles


class RoboCasaRuleTests(unittest.TestCase):
    def test_plan_changes_with_progress(self):
        states = [
            {
                "finger_contact": [False, False],
                "secure_grasp": False,
                "released_in_destination": False,
            },
            {
                "finger_contact": [True, False],
                "secure_grasp": False,
                "released_in_destination": False,
            },
            {
                "finger_contact": [True, True],
                "secure_grasp": True,
                "released_in_destination": False,
            },
            {
                "finger_contact": [False, False],
                "secure_grasp": False,
                "released_in_destination": True,
            },
        ]
        plans = [remaining_plan(state, "fish", "pan") for state in states]
        self.assertEqual(len(set(plans)), 4)
        self.assertEqual(
            [phase(state) for state in states],
            ["approach", "contact", "holding", "released"],
        )
        self.assertNotIn("grasp", plans[2])
        self.assertNotIn("release", plans[3])

    def test_instruction_must_support_roles(self):
        objects = {"obj": "fish", "obj_container": "plate", "container": "pan"}
        self.assertEqual(
            task_roles(
                "Pick the fish from the plate and place it in the pan.", objects
            ),
            ("fish", "plate", "pan"),
        )
        with self.assertRaises(ValueError):
            task_roles("Open the cabinet.", objects)


if __name__ == "__main__":
    unittest.main()
