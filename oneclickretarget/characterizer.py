"""Finds the body parts of a biped from the shape of its bone hierarchy, or builds them from bones picked by hand.

Ported from OneClickRetargetCharacterizer.cpp of the Unreal plugin. The plugin works in Unreal's space
(Z up, X sideways); here Y is up and X is sideways, the character's left side being +X.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from .skeleton import Skeleton, forward_kinematics

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


@dataclass
class Chain:
    name: str
    start: str
    end: str


@dataclass
class Definition:
    """Which bone is the pelvis, and the named bone chains of one character."""

    pelvis: str = ""
    chains: list[Chain] = field(default_factory=list)

    def add(self, name: str, start: str, end: str) -> None:
        self.chains.append(Chain(name, start, end))

    def chain(self, name: str) -> Chain | None:
        for chain in self.chains:
            if chain.name == name:
                return chain
        return None


@dataclass
class ManualBones:
    """The main bones of one character, picked by hand. Spine, neck and collar bones are the bones in between."""

    pelvis: str = ""
    chest: str = ""
    head: str = ""
    left_upper_arm: str = ""
    left_hand: str = ""
    right_upper_arm: str = ""
    right_hand: str = ""
    left_thigh: str = ""
    left_foot: str = ""
    right_thigh: str = ""
    right_foot: str = ""


MANUAL_BONE_LABELS = {
    "pelvis": "Pelvis",
    "chest": "Chest",
    "head": "Head",
    "left_upper_arm": "Left Upper Arm",
    "left_hand": "Left Hand",
    "right_upper_arm": "Right Upper Arm",
    "right_hand": "Right Hand",
    "left_thigh": "Left Thigh",
    "left_foot": "Left Foot",
    "right_thigh": "Right Thigh",
    "right_foot": "Right Foot",
}
assert list(MANUAL_BONE_LABELS) == [f.name for f in fields(ManualBones)]


class _Hierarchy:
    """The reference skeleton with everything the search needs precomputed."""

    def __init__(self, skeleton: Skeleton) -> None:
        self.skeleton = skeleton
        self.pos, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
        self.children = skeleton.children
        count = skeleton.num_bones
        self.depth = np.zeros(count, dtype=np.int64)  # bones on the longest path below a bone, 0 for a leaf
        self.lowest = np.zeros(count)
        self.highest = np.zeros(count)
        self.widest = np.zeros(count)  # furthest sideways distance from the centre line, bone or anything below
        self.widest_side = np.ones(count, dtype=np.int64)  # which side that furthest point is on: +1 or -1
        self.centre_x = 0.0
        self.height = float(self.pos[:, 1].max() - self.pos[:, 1].min()) if count else 0.0

    def summarize(self, centre_x: float) -> None:
        """Children come after their parents, so one pass from the back covers every subtree."""
        self.centre_x = centre_x
        for bone in range(self.skeleton.num_bones - 1, -1, -1):
            x, y = self.pos[bone, 0], self.pos[bone, 1]
            self.depth[bone] = 0
            self.lowest[bone] = y
            self.highest[bone] = y
            self.widest[bone] = abs(x - centre_x)
            self.widest_side[bone] = 1 if x >= centre_x else -1
            for child in self.children[bone]:
                if self.widest[child] > self.widest[bone]:
                    self.widest_side[bone] = self.widest_side[child]
                self.depth[bone] = max(self.depth[bone], self.depth[child] + 1)
                self.lowest[bone] = min(self.lowest[bone], self.lowest[child])
                self.highest[bone] = max(self.highest[bone], self.highest[child])
                self.widest[bone] = max(self.widest[bone], self.widest[child])

    def name(self, bone: int) -> str:
        return self.skeleton.names[bone]

    def x(self, bone: int) -> float:
        return float(self.pos[bone, 0])

    def y(self, bone: int) -> float:
        return float(self.pos[bone, 1])

    def follow(self, start: int, better, stop) -> list[int]:
        """Walks down from a bone, always into the child chosen by better(a, b), until stop says so or a leaf."""
        path: list[int] = []
        bone = start
        while bone != -1:
            path.append(bone)
            if not self.children[bone] or stop(bone):
                break
            best = -1
            for child in self.children[bone]:
                if best == -1 or better(child, best):
                    best = child
            bone = best
        return path

    def count_branches(self, bone: int, min_depth: int) -> int:
        return sum(1 for child in self.children[bone] if self.depth[child] >= min_depth)


def finger_name(bone_name: str) -> str | None:
    lower = bone_name.lower()
    if "thumb" in lower:
        return "Thumb"
    if "index" in lower:
        return "Index"
    if "middle" in lower:
        return "Middle"
    if "ring" in lower:
        return "Ring"
    if "pinky" in lower or "little" in lower:
        return "Pinky"
    return None


def _add_finger_chains(hierarchy: _Hierarchy, hand: int, side: str, definition: Definition) -> None:
    """Fingers are told apart by name; without names there is no telling which is which."""
    used: set[str] = set()
    for finger_start in hierarchy.children[hand]:
        if hierarchy.depth[finger_start] < 1:
            continue
        finger = finger_name(hierarchy.name(finger_start))
        if not finger:
            continue
        chain_name = side + finger
        if chain_name in used:
            continue
        used.add(chain_name)
        path = hierarchy.follow(finger_start, lambda a, b: hierarchy.depth[a] > hierarchy.depth[b], lambda _bone: False)
        definition.add(chain_name, hierarchy.name(path[0]), hierarchy.name(path[-1]))


def describe_hierarchy(skeleton: Skeleton) -> str:
    """Bone list with parents and positions, for the log when detection fails."""
    hierarchy = _Hierarchy(skeleton)
    lines = [f"bone hierarchy ({skeleton.num_bones} bones)"]
    for bone in range(skeleton.num_bones):
        parent = int(skeleton.parents[bone])
        x, y, z = hierarchy.pos[bone]
        lines.append(f"  {hierarchy.name(bone):<32} parent {hierarchy.name(parent) if parent >= 0 else '-':<32} at ({x:8.2f} {y:8.2f} {z:8.2f})")
    return "\n".join(lines)


def build_definition_from_hierarchy(skeleton: Skeleton) -> tuple[Definition | None, str]:
    """Returns (definition, "") or (None, why it could not be found)."""
    if skeleton.num_bones < 8:
        return None, "the skeleton has fewer than 8 bones"

    hierarchy = _Hierarchy(skeleton)
    hierarchy.summarize(0.0)
    count = skeleton.num_bones
    reach = hierarchy.height * 0.2
    if hierarchy.height <= 1e-6:
        return None, "all bones are at the same height"

    # Pelvis: the first bone from the top of the hierarchy that a spine rises from and two legs hang down from.
    # The legs may hang off the bone itself or off a single bone in between (hip > pelvis > thighs).
    pelvis = -1
    spine_start = -1
    leg_starts: list[int] = []
    for bone in range(count):
        if pelvis != -1:
            break
        up = -1
        for child in hierarchy.children[bone]:
            if (
                hierarchy.depth[child] >= 1
                and hierarchy.highest[child] > hierarchy.y(bone) + reach
                and (up == -1 or hierarchy.highest[child] > hierarchy.highest[up])
            ):
                up = child
        if up == -1:
            continue

        fork = bone
        for _step in range(3):
            down = [
                child
                for child in hierarchy.children[fork]
                if child != up and hierarchy.depth[child] >= 1 and hierarchy.lowest[child] < hierarchy.y(bone) - reach
            ]
            if len(down) >= 2:
                # the two that reach lowest are the legs (a tail or a skirt would not reach the floor)
                down.sort(key=lambda child: hierarchy.lowest[child])
                pelvis = bone
                spine_start = up
                leg_starts = [down[0], down[1]]
                break
            if len(down) != 1:
                break
            fork = down[0]
    if pelvis == -1:
        return None, "no bone was found that a spine rises from and two legs hang down from"
    hierarchy.summarize(hierarchy.x(pelvis))

    definition = Definition(pelvis=hierarchy.name(pelvis))

    # a root bone above the pelvis carries the root motion
    pelvis_parent = int(skeleton.parents[pelvis])
    if pelvis_parent != -1:
        definition.add("Root", hierarchy.name(pelvis_parent), hierarchy.name(pelvis_parent))

    # Legs: hip, knee, ankle and one foot bone. Anything further down is a toe tip.
    # Not in the Unreal plugin: a foot often carries a heel helper next to the toe bone, and the heel reaches lower.
    # A bone that is named as the toe wins over one that is not.
    def lower_or_toe(a: int, b: int) -> bool:
        a_is_toe, b_is_toe = (any(word in hierarchy.name(bone).lower() for word in ("toe", "ball")) for bone in (a, b))
        if a_is_toe != b_is_toe:
            return a_is_toe
        return hierarchy.lowest[a] < hierarchy.lowest[b]

    # Not in the Unreal plugin: some skeletons (BVH files from Poser or DAZ) put a short "buttock" bone above the
    # thigh, and some put a short stub above the upper arm. Such a bone is a fraction of the length of the next one.
    def starts_with_stub(path: list[int]) -> bool:
        first = float(np.linalg.norm(hierarchy.pos[path[1]] - hierarchy.pos[path[0]]))
        second = float(np.linalg.norm(hierarchy.pos[path[2]] - hierarchy.pos[path[1]]))
        return first < 0.25 * second

    first_is_left = hierarchy.x(leg_starts[0]) > hierarchy.x(leg_starts[1])
    for leg_index in range(2):
        path = hierarchy.follow(leg_starts[leg_index], lower_or_toe, lambda _bone: False)
        if len(path) >= 4 and starts_with_stub(path):
            path = path[1:]
        if len(path) < 3:
            return None, f"the leg starting at '{hierarchy.name(leg_starts[leg_index])}' has fewer than 3 bones"
        # Not in the Unreal plugin: some skeletons put a short helper between the ankle and the toe bone (a "fore foot"
        # that drops straight down to the sole). The leg ends at the toe bone, not at that helper.
        toe = next((bone for bone in path[3:] if any(word in hierarchy.name(bone).lower() for word in ("toe", "ball"))), -1)
        path = path[: path.index(toe) + 1] if toe >= 0 else path[:4]
        left = (leg_index == 0) == first_is_left
        definition.add("LeftLeg" if left else "RightLeg", hierarchy.name(path[0]), hierarchy.name(path[-1]))

    # An arm is a branch of at least three bones that reaches well out to one side.
    # Bones for clothes, breasts or pockets branch off the spine too, but stay close to the body.
    def find_arms(bone: int) -> tuple[int, int]:
        left = -1
        right = -1
        for child in hierarchy.children[bone]:
            if hierarchy.depth[child] < 2 or hierarchy.widest[child] < hierarchy.height * 0.12:
                continue
            if hierarchy.widest_side[child] > 0:
                if left == -1 or hierarchy.widest[child] > hierarchy.widest[left]:
                    left = child
            else:
                if right == -1 or hierarchy.widest[child] > hierarchy.widest[right]:
                    right = child
        return left, right

    def has_arms(bone: int) -> bool:
        left, right = find_arms(bone)
        return left != -1 and right != -1

    # Spine: up from the pelvis to the chest, the bone both arms are attached to.
    spine_path = hierarchy.follow(spine_start, lambda a, b: hierarchy.highest[a] > hierarchy.highest[b], has_arms)
    chest = spine_path[-1]
    left_arm_start, right_arm_start = find_arms(chest)
    if left_arm_start == -1 or right_arm_start == -1:
        return None, f"no bone above '{hierarchy.name(pelvis)}' has an arm on each side"
    definition.add("Spine", hierarchy.name(spine_path[0]), hierarchy.name(chest))

    # the neck is whatever else rises highest from the chest
    neck_start = -1
    for child in hierarchy.children[chest]:
        if child in (left_arm_start, right_arm_start) or hierarchy.highest[child] < hierarchy.y(chest) + hierarchy.height * 0.03:
            continue
        if neck_start == -1 or hierarchy.highest[child] > hierarchy.highest[neck_start]:
            neck_start = child

    # Neck and head
    if neck_start != -1:
        neck_path = hierarchy.follow(
            neck_start, lambda a, b: hierarchy.highest[a] > hierarchy.highest[b], lambda bone: len(hierarchy.children[bone]) >= 2
        )
        head_at = next((i for i, bone in enumerate(neck_path) if "head" in hierarchy.name(bone).lower()), -1)
        if head_at == -1:
            # without a name to go by: the last bone, unless it is just the tip of the head
            ends_in_tip = not hierarchy.children[neck_path[-1]] and len(neck_path) >= 3
            head_at = len(neck_path) - 2 if ends_in_tip else len(neck_path) - 1
        if head_at > 0:
            definition.add("Neck", hierarchy.name(neck_path[0]), hierarchy.name(neck_path[head_at - 1]))
        definition.add("Head", hierarchy.name(neck_path[head_at]), hierarchy.name(neck_path[head_at]))

    # Arms: down the longest path until the hand, the bone the fingers spread out from (or the last bone).
    # Not in the Unreal plugin: a shoulder or an upper arm can carry several helper chains too (twist and aim bones,
    # sleeves; VRM characters do). Fingers are all about as long as each other, while the arm itself goes on much
    # further than the helpers next to it: a bone with one branch far deeper than the rest is not the hand yet.
    def is_hand(bone: int) -> bool:
        depths = sorted((int(hierarchy.depth[child]) for child in hierarchy.children[bone] if hierarchy.depth[child] >= 1), reverse=True)
        return len(depths) >= 3 and depths[0] < depths[1] + 2

    for arm_start in (left_arm_start, right_arm_start):
        path = hierarchy.follow(arm_start, lambda a, b: hierarchy.depth[a] > hierarchy.depth[b], is_hand)
        if len(path) < 3:
            return None, f"the arm starting at '{hierarchy.name(arm_start)}' has fewer than 3 bones"
        side = "Left" if arm_start == left_arm_start else "Right"

        # with four or more bones the first one is the collar bone; with three, only when it is a short stub
        arm_first = 1 if len(path) >= 4 or starts_with_stub(path) else 0
        if arm_first == 1:
            definition.add(side + "Clavicle", hierarchy.name(path[0]), hierarchy.name(path[0]))
        definition.add(side + "Arm", hierarchy.name(path[arm_first]), hierarchy.name(path[-1]))
        _add_finger_chains(hierarchy, path[-1], side, definition)

    return definition, ""


def manual_bones_from_definition(definition: Definition | None) -> ManualBones:
    """The hand-pick fields filled with what a definition already knows."""
    bones = ManualBones()
    if definition is None:
        return bones

    def start(name: str) -> str:
        chain = definition.chain(name)
        return chain.start if chain else ""

    def end(name: str) -> str:
        chain = definition.chain(name)
        return chain.end if chain else ""

    bones.pelvis = definition.pelvis
    bones.chest = end("Spine")
    bones.head = start("Head")
    bones.left_upper_arm = start("LeftArm")
    bones.left_hand = end("LeftArm")
    bones.right_upper_arm = start("RightArm")
    bones.right_hand = end("RightArm")
    bones.left_thigh = start("LeftLeg")
    bones.left_foot = end("LeftLeg")
    bones.right_thigh = start("RightLeg")
    bones.right_foot = end("RightLeg")
    return bones


def build_definition_from_manual_bones(skeleton: Skeleton, bones: ManualBones) -> tuple[Definition | None, str]:
    """Returns (definition, "") or (None, why the picks cannot be used, naming the bone that is the problem)."""
    hierarchy = _Hierarchy(skeleton)
    hierarchy.summarize(0.0)

    def find(bone_name: str, label: str, required: bool) -> tuple[int, str]:
        index = skeleton.index(bone_name)
        if index != -1:
            return index, ""
        if not bone_name:
            return -1, f"no bone was picked for {label}" if required else ""
        return -1, f"'{bone_name}', picked for {label}, is not a bone of this skeleton"

    pelvis, why = find(bones.pelvis, "Pelvis", True)
    if why:
        return None, why
    chest, why = find(bones.chest, "Chest", True)
    if why:
        return None, why
    head, why = find(bones.head, "Head", False)
    if why:
        return None, why

    definition = Definition(pelvis=hierarchy.name(pelvis))
    pelvis_parent = int(skeleton.parents[pelvis])
    if pelvis_parent != -1:
        definition.add("Root", hierarchy.name(pelvis_parent), hierarchy.name(pelvis_parent))

    spine_path = skeleton.path_below(pelvis, chest)
    if not spine_path:
        return None, (
            f"the chest '{bones.chest}' has to be a bone below the pelvis '{bones.pelvis}' in the bone hierarchy "
            "(a child, grandchild, ...)"
        )
    definition.add("Spine", hierarchy.name(spine_path[0]), hierarchy.name(chest))

    if head != -1:
        neck_path = skeleton.path_below(chest, head)
        if not neck_path:
            return None, f"the head '{bones.head}' has to be a bone below the chest '{bones.chest}' in the bone hierarchy"
        if len(neck_path) >= 2:
            definition.add("Neck", hierarchy.name(neck_path[0]), hierarchy.name(neck_path[-2]))
        definition.add("Head", hierarchy.name(head), hierarchy.name(head))

    limbs = (
        ("Left", "Arm", bones.left_upper_arm, bones.left_hand, "Left Upper Arm", "Left Hand"),
        ("Right", "Arm", bones.right_upper_arm, bones.right_hand, "Right Upper Arm", "Right Hand"),
        ("Left", "Leg", bones.left_thigh, bones.left_foot, "Left Thigh", "Left Foot"),
        ("Right", "Leg", bones.right_thigh, bones.right_foot, "Right Thigh", "Right Foot"),
    )
    for side, part, start_name, end_name, start_label, end_label in limbs:
        start, why = find(start_name, start_label, True)
        if why:
            return None, why
        end, why = find(end_name, end_label, True)
        if why:
            return None, why
        if not skeleton.path_below(start, end):
            return None, f"{end_label} '{end_name}' has to be a bone below {start_label} '{start_name}' in the bone hierarchy"

        if part == "Arm":
            # whatever sits between the chest and the upper arm is the collar bone
            from_chest = skeleton.path_below(chest, start)
            if len(from_chest) >= 2:
                definition.add(side + "Clavicle", hierarchy.name(from_chest[0]), hierarchy.name(from_chest[-2]))
        definition.add(side + part, hierarchy.name(start), hierarchy.name(end))
        if part == "Arm":
            _add_finger_chains(hierarchy, end, side, definition)
    return definition, ""


def named_side(bone_name: str) -> int:
    """+1 when the name says left, -1 when it says right, 0 when it says neither or both."""
    name = bone_name.lower()
    left = "left" in name or name.startswith("l_") or name.endswith("_l") or "_l_" in name or name.endswith(".l")
    right = "right" in name or name.startswith("r_") or name.endswith("_r") or "_r_" in name or name.endswith(".r")
    if left == right:
        return 0
    return 1 if left else -1


def faces_backwards(skeleton: Skeleton, definition: Definition) -> bool:
    """True when the bone names say the limbs found on the +X side are the character's right ones.

    Detection calls the +X side "left", which is right for a character facing +Z. A character whose names
    disagree was exported facing the other way and has to be turned around first.
    """
    votes = 0
    for chain in definition.chains:
        if chain.name not in ("LeftArm", "RightArm", "LeftLeg", "RightLeg"):
            continue
        expected = 1 if chain.name.startswith("Left") else -1
        for bone in skeleton.chain_bones(chain.start, chain.end):
            votes += named_side(skeleton.names[bone]) * expected
    return votes < 0
