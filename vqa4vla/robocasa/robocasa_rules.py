"""State-conditioned rules for supported RoboCasa pick-and-place tasks."""

import re


def task_roles(instruction, objects):
    target = objects["obj"]
    source = objects["obj_container"]
    destination = objects["container"]
    text = instruction.casefold()
    if not re.search(r"\b(place|put)\b", text):
        raise ValueError("The rule planner supports pick-and-place instructions")
    for name in (target, source, destination):
        if not re.search(r"\b" + re.escape(name.casefold()) + r"\b", text):
            raise ValueError("Instruction does not establish the configured task roles")
    return target, source, destination


def remaining_plan(state, target, destination):
    if state["released_in_destination"]:
        return f"inspect the placement of the {target} in the {destination}"
    if state["secure_grasp"]:
        return f"move the held {target} to the {destination}, and release it"
    if any(state["finger_contact"]):
        return (
            f"securely grasp the {target}, move it to the {destination}, and release it"
        )
    return (
        f"approach and grasp the {target}, move it to the {destination}, and release it"
    )


def phase(state):
    if state["released_in_destination"]:
        return "released"
    if state["secure_grasp"]:
        return "holding"
    if any(state["finger_contact"]):
        return "contact"
    return "approach"
