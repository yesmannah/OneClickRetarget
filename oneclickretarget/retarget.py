"""The retargeter: pose alignment and per-frame transfer of an animation from a source to a target skeleton.

The Unreal plugin drives the engine's IK Retargeter. That is not available here, so the transfer is done
directly, in the world space both characters share:

1. Both characters stand in a "retarget pose". The source keeps its reference pose; the target's reference pose
   is turned until its chains point like the source's (this removes an A-pose / T-pose difference).
2. For every frame, each mapped source bone has turned by some world space rotation since its retarget pose.
   The matching target bone is turned by the same rotation from its own retarget pose.
3. Chains with the same bone count copy bone by bone. Chains with different counts take the source rotation at
   the same relative position along the chain, so the first and the last bone always match the source.
4. The pelvis moves like the source pelvis, scaled by the ratio of the leg lengths.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .characterizer import Definition
from .mathutil import angle_between, normalize, qbetween, qinv, qmul, qnormalize, qrot, qslerp
from .skeleton import Skeleton, forward_kinematics

# the part cut off by "Match Chain Bone Counts" may be at most this much of the chain's length
MAX_TAIL_FRACTION = 0.25
# Pose alignment: beyond this the two bones are probably not the same body part.
# The Unreal plugin stops at 60 degrees. Here the limit is wider: characters whose reference pose has the arms hanging
# down or the fingers curled are 60 to 120 degrees away from a T-pose and are still the same body parts.
MAX_ALIGN_DEGREES = 150.0
# from here on the log mentions how far a chain had to be turned
NOTABLE_ALIGN_DEGREES = 60.0
# per-frame direction pass: beyond this it is not a leftover of moved or scaled bones
MAX_FRAME_CORRECTION_DEGREES = 30.0
# a foot within this share of the leg length of its lowest height stands on the floor
STANDING_SHARE = 0.02
# Lock Standing Feet: in leg lengths (per second). Slower than the first number a foot stands for sure, faster than the
# second it certainly does not; the same for how high it is above its lowest stand. A foot is never moved further than
# FOOT_REACH.
FOOT_SPEED = (0.10, 0.28)
FOOT_HEIGHT = (0.05, 0.12)
FOOT_REACH = 0.12
# A nearly straight leg has to bend a lot for a few millimetres, which looks like a snapping knee. The knee turns no
# further than this many degrees for the foot's sake; the rest is left as a little sliding.
FOOT_KNEE_DEGREES = 6.0
LOCKED_FLOOR_PERCENTILE = 40.0
# how firmly the foot is drawn back to where the transfer put it, against standing still
FOOT_RETURN = 1e-5


@dataclass
class Options:
    """The defaults are meant to work without touching anything. Same meaning as in the Unreal plugin."""

    use_t_pose: bool = False
    exact_bone_alignment: bool = True
    match_chain_bone_counts: bool = True
    match_bone_directions_per_frame: bool = True
    enable_ik: bool = False
    overwrite_existing: bool = True
    key_all_bones: bool = True
    # not in the Unreal plugin: twist bones and other bones outside the chains follow the source bone of the same name
    move_twist_and_extra_bones: bool = True
    # not in the Unreal plugin: each animation is raised or lowered as a whole until the target's feet come as close
    # to the floor as the source's feet do
    keep_feet_on_floor: bool = True
    # not in the Unreal plugin: while a foot of the source stands still, the target's foot stands still too
    lock_standing_feet: bool = True
    verify: bool = True
    samples_per_animation: int = 12
    tolerance_degrees: float = 1.0
    prefix: str = ""
    suffix: str = "_RTG"
    # not in the Unreal plugin: the target can be moved, turned and scaled as a whole in the saved animations.
    # Y is up and +Z is where the character faces; location is in the target's own units, rotation in degrees.
    apply_target_transform: bool = False
    target_location: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_scale: float = 1.0


@dataclass
class Segment:
    """Two bones on each skeleton whose connecting line should point the same way."""

    source_from: int
    source_to: int
    target_from: int
    target_to: int
    limited: bool = True  # skip corrections that are implausibly large


@dataclass
class ChainPair:
    name: str
    source_bones: list[int]
    target_bones: list[int]
    one_to_one: bool = False
    bridged: bool = False
    # for interpolated chains: where each bone sits along its chain, 0 at the start and 1 at the end
    source_params: np.ndarray | None = None
    target_params: np.ndarray | None = None
    # what gets aligned in the retarget pose and (when one_to_one or bridged) corrected per frame
    segments: list[Segment] = field(default_factory=list)
    # the trunk: its one segment runs from the lowest spine bone to the neck and is turned as one piece
    whole: bool = False


class RetargetError(Exception):
    pass


def _chain_lengths(positions: np.ndarray, bones: list[int]) -> np.ndarray:
    if len(bones) < 2:
        return np.zeros(0)
    return np.linalg.norm(positions[bones[1:]] - positions[bones[:-1]], axis=-1)


def _chain_params(positions: np.ndarray, bones: list[int]) -> np.ndarray:
    lengths = _chain_lengths(positions, bones)
    total = float(lengths.sum())
    if len(bones) == 1:
        return np.zeros(1)
    if total <= 1e-9:
        return np.linspace(0.0, 1.0, len(bones))
    return np.concatenate([[0.0], np.cumsum(lengths) / total])


class Retargeter:
    """Built once per source/target pair; retarget() can then be called for any number of frames."""

    def __init__(
        self,
        source: Skeleton,
        target: Skeleton,
        source_definition: Definition,
        target_definition: Definition,
        options: Options | None = None,
    ) -> None:
        self.source = source
        self.target = target
        self.options = options or Options()
        self.messages: list[str] = []
        self.unmapped_target_chains: list[str] = []
        self.pairs: list[ChainPair] = []

        # chains as bone index lists; the definitions themselves are left untouched
        self.source_chains = self._resolve_chains(source, source_definition)
        self.target_chains = self._resolve_chains(target, target_definition)
        self.source_pelvis = source.index(source_definition.pelvis)
        self.target_pelvis = target.index(target_definition.pelvis)
        if self.source_pelvis < 0 or self.target_pelvis < 0:
            raise RetargetError("Both characters need a pelvis bone.")

        self.source_pose_r = source.ref_r.copy()
        self.target_pose_r = target.ref_r.copy()

        self._skip_foot_helpers()
        # with IK on, the chains keep their full length: the IK goals sit at their ends
        if self.options.exact_bone_alignment and self.options.match_chain_bone_counts and not self.options.enable_ik:
            self._match_chain_bone_counts()
        self._map_chains()
        if not self.pairs:
            raise RetargetError(
                "No chain of the target could be matched to a chain of the source. "
                "These two skeletons are too different to retarget automatically."
            )

        if self.options.use_t_pose:
            self.source_pose_r = self._apply_t_pose(source, self.source_chains, self.source_pelvis, self.source_pose_r)
            self.target_pose_r = self._apply_t_pose(target, self.target_chains, self.target_pelvis, self.target_pose_r)
            self.note("Both characters were put into a T-pose (arms out to the side, legs straight down) as their common starting pose.")
        else:
            self.note("The source keeps its reference pose. The target was turned into the same pose as its starting point.")

        self._build_segments()
        self._align_target_pose()
        self._finish_setup()

    # ------------------------------------------------------------------ setup

    def note(self, message: str) -> None:
        self.messages.append(message)

    def warn(self, message: str) -> None:
        self.messages.append("WARNING: " + message)

    @staticmethod
    def _resolve_chains(skeleton: Skeleton, definition: Definition) -> dict[str, list[int]]:
        chains: dict[str, list[int]] = {}
        for chain in definition.chains:
            bones = skeleton.chain_bones(chain.start, chain.end)
            if bones and chain.name not in chains:
                chains[chain.name] = bones
        return chains

    def _skip_foot_helpers(self) -> None:
        """A leg is hip, knee, ankle and toe. A skeleton that has more bones between the ankle and the toe than the
        other one (a short helper that drops from the ankle to the sole) would have that helper lined up with the other
        skeleton's whole foot, which stands the character on its toes. The helper is left out of the chain instead."""
        for name in ("LeftLeg", "RightLeg"):
            source_bones, target_bones = self.source_chains.get(name), self.target_chains.get(name)
            if not source_bones or not target_bones:
                continue
            for chains, skeleton, bones, other, role in (
                (self.source_chains, self.source, source_bones, target_bones, "source"),
                (self.target_chains, self.target, target_bones, source_bones, "target"),
            ):
                if len(other) < 4 or len(bones) <= len(other):
                    continue
                kept = bones[:3] + bones[len(bones) - (len(other) - 3):]
                skipped = [skeleton.names[bone] for bone in bones if bone not in kept]
                chains[name] = kept
                self.note(
                    f"Chain '{name}': the {role} has {len(skipped)} extra foot bone(s) between the ankle and the toe "
                    f"({', '.join(skipped)}). The foot is matched from the ankle to '{skeleton.names[kept[-1]]}'."
                )

    def _match_chain_bone_counts(self) -> None:
        """A leg that ends at the ankle on one skeleton and at the toes on the other is the same leg with one bone
        more. When the extra bones are only a short tail, the longer chain is cut so every bone gets a partner."""
        source_pos, _, _ = forward_kinematics(self.source, self.source.ref_r)
        target_pos, _, _ = forward_kinematics(self.target, self.target.ref_r)
        for name, target_bones in self.target_chains.items():
            source_bones = self.source_chains.get(name)
            if not source_bones or len(source_bones) == len(target_bones) or min(len(source_bones), len(target_bones)) < 2:
                continue
            target_is_longer = len(target_bones) > len(source_bones)
            longer = target_bones if target_is_longer else source_bones
            keep = min(len(source_bones), len(target_bones))
            lengths = _chain_lengths(target_pos if target_is_longer else source_pos, longer)
            total = float(lengths.sum())
            kept = float(lengths[: keep - 1].sum())
            if total <= 1e-9 or 1.0 - kept / total > MAX_TAIL_FRACTION:
                continue
            skeleton = self.target if target_is_longer else self.source
            (self.target_chains if target_is_longer else self.source_chains)[name] = longer[:keep]
            long_side, short_side = ("target", "source") if target_is_longer else ("source", "target")
            self.note(
                f"Chain '{name}': {long_side} has {len(longer)} bones, {short_side} has {keep}. The {long_side} chain now ends at "
                f"'{skeleton.names[longer[keep - 1]]}' so every bone has a partner ('{skeleton.names[longer[keep]]}' and below keep their own pose)."
            )

    def _map_chains(self) -> None:
        """Chains are mapped by exact name only. Fuzzy matching causes accidents such as toes attached to fingers."""
        for name, target_bones in self.target_chains.items():
            source_bones = self.source_chains.get(name)
            if not source_bones:
                self.unmapped_target_chains.append(name)
                continue
            self.pairs.append(ChainPair(name, list(source_bones), list(target_bones)))
        # parents first: turning a bone moves everything below it
        self.pairs.sort(key=lambda pair: pair.target_bones[0])
        if self.unmapped_target_chains:
            self.warn(
                f"{len(self.unmapped_target_chains)} target chains have no counterpart on the source and will stay in their "
                f"retarget pose: {', '.join(self.unmapped_target_chains)}."
            )

    @staticmethod
    def _apply_t_pose(skeleton: Skeleton, chains: dict[str, list[int]], pelvis: int, pose_r: np.ndarray) -> np.ndarray:
        """Arms and fingers straight out to the side, legs straight down. Returns the new local rotations."""
        pose_r = pose_r.copy()
        pos, _, _ = forward_kinematics(skeleton, pose_r)
        centre_x = pos[pelvis, 0]
        posed: list[tuple[int, list[int], np.ndarray, int]] = []
        for name, bones in chains.items():
            left = name.startswith("Left")
            if not left and not name.startswith("Right"):
                continue
            part = name[4:] if left else name[5:]
            if len(bones) < 2 or part not in ("Arm", "Leg", "Index", "Middle", "Ring", "Pinky"):
                continue
            if part == "Leg":
                # thigh and shin only: the foot keeps pointing forward
                direction = np.array([0.0, -1.0, 0.0])
                segments = min(2, len(bones) - 1)
            else:
                # out to whichever side the arm is on
                side_x = pos[bones[-1], 0] - centre_x
                sign = (1.0 if left else -1.0) if abs(side_x) < 1e-4 else np.sign(side_x)
                direction = np.array([sign, 0.0, 0.0])
                segments = len(bones) - 1
            posed.append((bones[0], bones, direction, segments))
        posed.sort(key=lambda item: item[0])
        for _key, bones, direction, segments in posed:
            for index in range(segments):
                pos, rot, _ = forward_kinematics(skeleton, pose_r)
                current, valid = normalize(pos[bones[index + 1]] - pos[bones[index]])
                if not valid or float(np.dot(current, direction)) > 0.9999995:
                    continue
                Retargeter._turn_bone(skeleton, pose_r, rot, bones[index], qbetween(current, direction))
        return pose_r

    @staticmethod
    def _turn_bone(skeleton: Skeleton, pose_r: np.ndarray, global_rot: np.ndarray, bone: int, world_turn: np.ndarray) -> None:
        """Turns one bone by a world space rotation, by changing its local rotation in pose_r."""
        parent = int(skeleton.parents[bone])
        parent_rot = skeleton.world_rot if parent < 0 else global_rot[parent]
        new_global = qmul(world_turn, global_rot[bone])
        pose_r[bone] = qnormalize(qmul(qinv(parent_rot), new_global))

    def _find_next_pair(self, pair: ChainPair) -> ChainPair | None:
        """The mapped chain that hangs directly off the end of this one on both skeletons."""
        source_end = pair.source_bones[-1]
        target_end = pair.target_bones[-1]
        for other in self.pairs:
            if other is pair:
                continue
            if self.source.parents[other.source_bones[0]] == source_end and self.target.parents[other.target_bones[0]] == target_end:
                return other
        return None

    def _build_segments(self) -> None:
        source_pos, _, _ = forward_kinematics(self.source, self.source_pose_r)
        target_pos, _, _ = forward_kinematics(self.target, self.target_pose_r)
        exact = self.options.exact_bone_alignment
        num_exact = 0
        for pair in self.pairs:
            source_bones, target_bones = pair.source_bones, pair.target_bones
            pair.source_params = _chain_params(source_pos, source_bones)
            pair.target_params = _chain_params(target_pos, target_bones)

            trunk = self._trunk_segment(pair, source_pos, target_pos) if exact else None
            if trunk is not None:
                pair.whole = True
                pair.one_to_one = len(source_bones) == len(target_bones)
                pair.segments.append(trunk)
                continue

            if len(target_bones) == 1:
                # A chain of one bone has no direction of its own, but it has one towards the chain that hangs off
                # it (neck -> head, clavicle -> upper arm). On the source the same stretch runs from the first bone
                # of the chain to the first bone of the matching next chain.
                pair.one_to_one = len(source_bones) == 1
                following = self._find_next_pair(pair) if exact else None
                if following is not None:
                    pair.bridged = len(source_bones) > 1
                    pair.segments.append(
                        Segment(source_bones[0], following.source_bones[0], target_bones[0], following.target_bones[0], limited=not pair.bridged)
                    )
                continue

            if exact and len(source_bones) == len(target_bones):
                pair.one_to_one = True
                num_exact += 1
                for index in range(len(target_bones) - 1):
                    pair.segments.append(Segment(source_bones[index], source_bones[index + 1], target_bones[index], target_bones[index + 1]))
                continue

            # different bone counts: each target bone is lined up with the source bone at the same place along the chain
            if len(source_bones) < 2:
                continue
            for index in range(len(target_bones) - 1):
                middle = 0.5 * (pair.target_params[index] + pair.target_params[index + 1])
                at = int(np.clip(np.searchsorted(pair.source_params, middle, side="right") - 1, 0, len(source_bones) - 2))
                pair.segments.append(Segment(source_bones[at], source_bones[at + 1], target_bones[index], target_bones[index + 1]))
        if exact:
            if any(pair.whole for pair in self.pairs):
                self.note("The trunk is lined up as one piece, from the lowest spine bone to the neck; the spine keeps its own curve.")
            self.note(f"{num_exact} chains have the same bone count on both skeletons and were aligned bone by bone.")

    def _trunk_segment(self, pair: ChainPair, source_pos: np.ndarray, target_pos: np.ndarray) -> Segment | None:
        """The line from the lowest spine bone to the neck, for a spine that has a neck on both skeletons.

        Not in the Unreal plugin. Spines differ in where their joints sit: a motion capture skeleton has a spine bone of
        5 cm that points 40 degrees forward, where a game character has one of 15 cm. Copying the direction of each bone
        gives that angle to the long bone and bends the whole character over, although every single bone "matches".
        What has to agree is the trunk, so the spine keeps its own curve and is lined up as one piece.
        """
        if pair.name != "Spine" or len(pair.target_bones) < 2:
            return None
        for name in ("Neck", "Head"):
            source_bones, target_bones = self.source_chains.get(name), self.target_chains.get(name)
            if not source_bones or not target_bones:
                continue
            segment = Segment(pair.source_bones[0], source_bones[0], pair.target_bones[0], target_bones[0], limited=False)
            below = bool(self.source.path_below(pair.source_bones[-1], segment.source_to)) and bool(self.target.path_below(pair.target_bones[-1], segment.target_to))
            _, source_ok = normalize(source_pos[segment.source_to] - source_pos[segment.source_from])
            _, target_ok = normalize(target_pos[segment.target_to] - target_pos[segment.target_from])
            if below and source_ok and target_ok:
                return segment
        return None

    def _align_target_pose(self) -> None:
        """Turns the target's retarget pose until every segment points like its source segment."""
        source_pos, _, _ = forward_kinematics(self.source, self.source_pose_r)
        far: list[str] = []
        for pair in self.pairs:
            furthest = 0.0
            for segment in pair.segments:
                target_pos, target_rot, _ = forward_kinematics(self.target, self.target_pose_r)
                source_dir, source_ok = normalize(source_pos[segment.source_to] - source_pos[segment.source_from])
                target_dir, target_ok = normalize(target_pos[segment.target_to] - target_pos[segment.target_from])
                if not source_ok or not target_ok:
                    continue
                degrees = float(angle_between(source_dir, target_dir))
                if degrees < 0.001:
                    continue
                if degrees > MAX_ALIGN_DEGREES:
                    self.warn(
                        f"Chain '{pair.name}': '{self.target.names[segment.target_from]}' points {degrees:.0f} degrees away from the source bone "
                        f"'{self.source.names[segment.source_from]}'. That is too far to be the same body part, so it was left as it is. "
                        "Check the detected bones (Pick Bones By Hand)."
                    )
                    continue
                furthest = max(furthest, degrees)
                self._turn_bone(self.target, self.target_pose_r, target_rot, segment.target_from, qbetween(target_dir, source_dir))
            if furthest > NOTABLE_ALIGN_DEGREES:
                far.append(f"{pair.name} ({furthest:.0f})")
        if far:
            self.note(
                "The two reference poses are far apart in these chains (degrees the target bones were turned to match the source): "
                + ", ".join(far) + ". That is normal when one character rests with its arms down and the other in a T-pose. "
                "If the preview looks wrong there, check the detected bones (Pick Bones By Hand)."
            )

    def _finish_setup(self) -> None:
        self.source_pose_pos, self.source_pose_rot, _ = forward_kinematics(self.source, self.source_pose_r)
        self.target_pose_pos, self.target_pose_rot, self.target_pose_scale = forward_kinematics(self.target, self.target_pose_r)

        # Not in the Unreal plugin: many BVH files keep the hips at the origin in their reference pose, with the feet far
        # below the floor, while their animations stand on the floor at height zero. Pelvis movement is measured from
        # the reference pose, so such a character is first lifted until its reference pose stands on the floor too.
        if self.options.move_twist_and_extra_bones and self.target.constraints:
            self.note(
                f"{len(self.target.constraints)} helper bones of the target follow other bones as its file describes "
                "(VRM roll, aim and rotation constraints)."
            )
        self.source_lift = self._lift_to_floor(self.source_pose_pos, "Source")
        self.target_lift = self._lift_to_floor(self.target_pose_pos, "Target")

        # Not in the Unreal plugin: foot bones (ankle and below) and the height each one has when the character stands
        # on the floor, for the floor match in retarget(). A source whose reference pose is not on the floor says
        # nothing about that height: there the lowest point its feet reach in an animation counts as standing.
        self.source_floor_known = not np.any(self.source_lift)
        source_ref_pos, _, _ = forward_kinematics(self.source, self.source.ref_r)
        target_ref_pos, _, _ = forward_kinematics(self.target, self.target.ref_r)
        target_ref_lowest = float(target_ref_pos[:, 1].min())
        target_ref_lift = 0.0 if abs(target_ref_lowest) < 0.1 * float(np.ptp(target_ref_pos[:, 1])) else -target_ref_lowest
        self.source_feet: list[int] = []
        self.target_feet: list[int] = []
        for name in ("LeftLeg", "RightLeg"):
            if len(self.source_chains.get(name, ())) >= 3 and len(self.target_chains.get(name, ())) >= 3:
                self.source_feet += self.source_chains[name][2:]
                self.target_feet += self.target_chains[name][2:]
        self.source_stand = source_ref_pos[self.source_feet, 1] if self.source_feet else np.zeros(0)
        self.target_stand = target_ref_pos[self.target_feet, 1] + target_ref_lift if self.target_feet else np.zeros(0)

        # pelvis travel is scaled by leg length, which keeps the feet from sliding
        source_leg = self.source_leg = self._leg_length(self.source_chains, self.source_pose_pos)
        target_leg = self._leg_length(self.target_chains, self.target_pose_pos)
        if source_leg > 1e-9 and target_leg > 1e-9:
            self.translation_scale = target_leg / source_leg
        else:
            source_height = np.ptp(self.source_pose_pos[:, 1])
            target_height = np.ptp(self.target_pose_pos[:, 1])
            self.translation_scale = float(target_height / source_height) if source_height > 1e-9 else 1.0
        units = ""
        if not 0.2 <= self.translation_scale <= 5.0:
            units = " The two files use different units (for example metres and centimetres); that is part of this number."
        self.note(f"Pelvis movement is scaled by {self.translation_scale:.3f} (target leg length / source leg length).{units}")

        # root motion: a "Root" chain is the bone above the pelvis
        self.root_pair = next((pair for pair in self.pairs if pair.name == "Root"), None)
        self.generated_root = -1
        if self.root_pair is None and "Root" in self.target_chains:
            # the source has no dedicated root bone, so root motion is derived from the retargeted pelvis:
            # the root follows the pelvis along the ground and turns with it
            self.generated_root = self.target_chains["Root"][0]
            if "Root" in self.unmapped_target_chains:
                self.unmapped_target_chains.remove("Root")
            self.note("Source has no root bone above the pelvis: root motion is generated from the pelvis.")

        # legs whose standing foot can be held still: hip, knee, ankle and, if both have it, the toes
        self.lock_legs: list[tuple[list[int], list[int]]] = []
        if self.options.lock_standing_feet and not self.options.enable_ik:
            for pair in self.pairs:
                if pair.name in ("LeftLeg", "RightLeg") and len(pair.source_bones) >= 3 and len(pair.target_bones) >= 3:
                    count = 4 if min(len(pair.source_bones), len(pair.target_bones)) >= 4 else 3
                    self.lock_legs.append((list(pair.source_bones[:count]), list(pair.target_bones[:count])))

        # IK: arms and legs as two-bone limbs (start, middle, end), the goal sitting at the end bone
        self.ik_limbs: list[tuple[int, int, int, int, int, float]] = []
        if self.options.enable_ik:
            for pair in self.pairs:
                if pair.name not in ("LeftArm", "RightArm", "LeftLeg", "RightLeg"):
                    continue
                if len(pair.source_bones) < 3 or len(pair.target_bones) < 3:
                    self.warn(f"Chain '{pair.name}' has fewer than 3 bones on one side: no IK for it.")
                    continue
                source_length = float(_chain_lengths(self.source_pose_pos, pair.source_bones[:3]).sum())
                target_length = float(_chain_lengths(self.target_pose_pos, pair.target_bones[:3]).sum())
                if source_length <= 1e-9 or target_length <= 1e-9:
                    continue
                self.ik_limbs.append((pair.source_bones[0], pair.source_bones[2], *pair.target_bones[:3], target_length / source_length))
            self.note(
                f"IK is on for {len(self.ik_limbs)} limbs: hands and feet are placed where the source has them, measured from the shoulder "
                "or hip and scaled by limb length. Bone directions match less exactly."
            )

        # IK helper bones (ik_foot_l, ik_hand_r, ...) stay glued to the bones they shadow
        self.pins: list[tuple[int, int]] = []
        target = self.target
        for bone, name in enumerate(target.names):
            lower = name.lower()
            if not lower.startswith("ik_"):
                continue
            shadowed = {"ik_hand_gun": "hand_r"}.get(lower, lower[3:])
            other = next((index for index, other_name in enumerate(target.names) if other_name.lower() == shadowed), -1)
            if other >= 0 and other != bone:
                self.pins.append((bone, other))
        if self.pins:
            self.note(f"{len(self.pins)} IK helper bones are pinned to the bones they shadow: " + ", ".join(target.names[bone] for bone, _ in self.pins) + ".")
        self._find_extra_bones()

    @staticmethod
    def _plain_name(name: str) -> str:
        """Lower case, without a namespace such as 'mixamorig:'."""
        return re.split(r"[:|]", name)[-1].lower()

    def _lift_to_floor(self, pose_pos: np.ndarray, role: str) -> np.ndarray:
        """How far the reference pose has to be raised to stand on the floor; zero when it (nearly) does already."""
        lowest = float(pose_pos[:, 1].min())
        height = float(np.ptp(pose_pos[:, 1]))
        if height <= 0.0 or abs(lowest) < 0.1 * height:
            return np.zeros(3)
        self.note(
            f"{role}: the reference pose does not stand on the floor (its lowest bone is at height {lowest:.4g}). "
            "Pelvis heights are measured as if it did, which is how files like this (most BVH files) store their animations."
        )
        return np.array([0.0, -lowest, 0.0])

    def _find_extra_bones(self) -> None:
        """Twist bones and other target bones below the pelvis that no chain drives, matched to a source bone by name."""
        self.extras: list[tuple[int, int, int]] = []  # target bone, source bone, source parent (-1: follow the plain world turn)
        if not self.options.move_twist_and_extra_bones:
            return
        source, target = self.source, self.target
        taken = {self.target_pelvis} | {bone for bone, _ in self.pins}
        for bones in self.target_chains.values():
            taken.update(bones)
        source_by_name: dict[str, int] = {}
        for bone, name in enumerate(source.names):
            source_by_name.setdefault(self._plain_name(name), bone)
        below_pelvis = {self.target_pelvis}
        for bone in range(target.num_bones):
            parent = int(target.parents[bone])
            if parent not in below_pelvis:
                continue
            below_pelvis.add(bone)
            if bone in taken:
                continue
            source_bone = source_by_name.get(self._plain_name(target.names[bone]), -1)
            if source_bone < 0:
                continue
            source_parent = int(source.parents[source_bone])
            same_parent = source_parent >= 0 and self._plain_name(source.names[source_parent]) == self._plain_name(target.names[parent])
            self.extras.append((bone, source_bone, source_parent if same_parent else -1))
        if self.extras:
            names = [target.names[bone] for bone, _, _ in self.extras]
            shown = ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")
            self.note(f"{len(names)} bones outside the chains (twist bones and the like) follow the source bone of the same name: {shown}.")

    @staticmethod
    def _leg_length(chains: dict[str, list[int]], positions: np.ndarray) -> float:
        lengths = []
        for name in ("LeftLeg", "RightLeg"):
            bones = chains.get(name)
            if bones and len(bones) >= 3:
                lengths.append(float(_chain_lengths(positions, bones[:3]).sum()))
        return float(np.mean(lengths)) if lengths else 0.0

    @property
    def num_mapped_chains(self) -> int:
        return len(self.pairs)

    # ---------------------------------------------------------------- runtime

    def retarget(self, source_t: np.ndarray, source_r: np.ndarray, source_s: np.ndarray | None = None, fps: float = 30.0) -> dict[str, np.ndarray]:
        """Transfers source local transforms [F, B_source, ...] to the target.

        Returns local 't', 'r', 's' [F, B_target, ...], the target's global 'pos' and 'rot', the source's global
        'source_pos', 'source_rot' and 'source_scale', and 'largest_correction' (degrees) of the per-frame direction pass.
        fps only tells how fast a foot moves (Lock Standing Feet).
        """
        source, target = self.source, self.target
        source_r = np.asarray(source_r, dtype=np.float64)
        if source_r.ndim == 2:
            source_r = source_r[None]
            source_t = np.asarray(source_t)[None]
            source_s = None if source_s is None else np.asarray(source_s)[None]
        frames = source_r.shape[0]
        source_pos, source_rot, source_scale = forward_kinematics(source, source_r, source_t, source_s)

        def delta(source_bone: int) -> np.ndarray:
            """World space rotation of a source bone since the retarget pose, per frame."""
            return qmul(source_rot[:, source_bone], qinv(self.source_pose_rot[source_bone]))

        # where every driven target bone has to point, in world space
        wanted_rot: dict[int, np.ndarray] = {}
        wanted_pos: dict[int, np.ndarray] = {}

        wanted_rot[self.target_pelvis] = qmul(delta(self.source_pelvis), self.target_pose_rot[self.target_pelvis])
        wanted_pos[self.target_pelvis] = self.target_pose_pos[self.target_pelvis] + self.target_lift + self.translation_scale * (
            source_pos[:, self.source_pelvis] - self.source_pose_pos[self.source_pelvis] - self.source_lift
        )
        if self.root_pair is not None:
            source_root = self.root_pair.source_bones[0]
            target_root = self.root_pair.target_bones[0]
            wanted_pos[target_root] = self.target_pose_pos[target_root] + self.translation_scale * (
                source_pos[:, source_root] - self.source_pose_pos[source_root]
            )

        for pair in self.pairs:
            if pair.one_to_one:
                for source_bone, target_bone in zip(pair.source_bones, pair.target_bones):
                    wanted_rot[target_bone] = qmul(delta(source_bone), self.target_pose_rot[target_bone])
                continue
            deltas = [delta(bone) for bone in pair.source_bones]
            for index, target_bone in enumerate(pair.target_bones):
                param = float(pair.target_params[index])
                if len(deltas) == 1 or param <= 0.0:
                    turn = deltas[0]
                elif param >= 1.0:
                    turn = deltas[-1]
                else:
                    at = int(np.clip(np.searchsorted(pair.source_params, param, side="right") - 1, 0, len(deltas) - 2))
                    span = pair.source_params[at + 1] - pair.source_params[at]
                    alpha = 0.0 if span <= 1e-12 else (param - pair.source_params[at]) / span
                    turn = qslerp(deltas[at], deltas[at + 1], alpha)
                wanted_rot[target_bone] = qmul(turn, self.target_pose_rot[target_bone])

        # The transfer copies rotations. A source animation that also moves or scales its bones bends its limbs
        # without any rotation, and a bridged bone stands for several source bones. Turn those bones by the
        # remaining angle so each one points exactly like its source stretch. Bones further down keep the world
        # orientation they were given, so nothing else moves.
        largest_correction = 0.0
        # with IK on, the user chose hand and foot positions over bone directions: do not undo that
        if self.options.exact_bone_alignment and self.options.match_bone_directions_per_frame and not self.options.enable_ik:
            for pair in self.pairs:
                if pair.whole:
                    largest_correction = max(largest_correction, self._straighten_trunk(pair, wanted_rot, source_pos))
                    continue
                if not (pair.one_to_one or pair.bridged):
                    continue
                for segment in pair.segments:
                    bone = segment.target_from
                    offset = self.target_pose_scale[bone] * target.ref_t[segment.target_to]
                    target_dir, target_ok = normalize(qrot(wanted_rot[bone], offset))
                    source_dir, source_ok = normalize(source_pos[:, segment.source_to] - source_pos[:, segment.source_from])
                    degrees = angle_between(source_dir, target_dir)
                    apply = target_ok & source_ok & (degrees >= 0.0005)
                    if segment.limited:
                        apply &= degrees <= MAX_FRAME_CORRECTION_DEGREES
                    if not np.any(apply):
                        continue
                    corrected = qnormalize(qmul(qbetween(target_dir, source_dir), wanted_rot[bone]))
                    wanted_rot[bone] = np.where(apply[:, None], corrected, wanted_rot[bone])
                    largest_correction = max(largest_correction, float(degrees[apply].max()))

        out_t, out_r, out_s, pos, rot = self._solve(frames, wanted_rot, wanted_pos)

        # Floor match. Pelvis heights carry over scaled by leg length, but feet differ in height, hips in width and
        # soles in thickness, which leaves the target hovering or sunk in by a few centimetres. The whole animation
        # is moved up or down by one amount so its feet come as close to the floor as the source's feet do. The frames
        # in which the source stands decide, not the single lowest one: one deep step would leave all others hovering.
        floor_shift = 0.0
        if self.options.keep_feet_on_floor and frames >= 2 and self.source_feet and not self.options.enable_ik:
            source_gap = (source_pos[:, self.source_feet, 1] - self.source_stand).min(axis=1)
            target_gap = (pos[:, self.target_feet, 1] - self.target_stand).min(axis=1)
            standing = source_gap <= source_gap.min() + STANDING_SHARE * self.source_leg
            if not self.source_floor_known:
                source_gap = source_gap - source_gap.min()
            missing = self.translation_scale * source_gap - target_gap
            # three of four standing frames end up at or above the source's height: a sole that dips in is seen more
            # than one that is as much too high. With standing feet locked each foot is put on its height afterwards; the
            # body then stays low enough for both legs to reach the floor.
            floor_shift = float(np.percentile(missing[standing], LOCKED_FLOOR_PERCENTILE if self.lock_legs else 75.0))
            if abs(floor_shift) > 1e-9:
                wanted_pos[self.target_pelvis] = wanted_pos[self.target_pelvis] + np.array([0.0, floor_shift, 0.0])
                out_t, out_r, out_s, pos, rot = self._solve(frames, wanted_rot, wanted_pos)

        foot_shift = 0.0
        if self.lock_legs and frames >= 3:
            for source_leg, target_leg in self.lock_legs:
                offset = self._foot_offset(source_leg, target_leg, source_pos, pos, source_r, fps)
                start, middle, end = target_leg[:3]
                goal = _ease_knee(pos[:, start], pos[:, middle], pos[:, end], pos[:, end] + offset, FOOT_KNEE_DEGREES)
                wanted_rot[start], wanted_rot[middle] = _two_bone_ik(pos[:, start], pos[:, middle], pos[:, end], rot[:, start], rot[:, middle], goal)
                wanted_rot[end] = rot[:, end].copy()  # the foot keeps the orientation the transfer gave it
                foot_shift = max(foot_shift, float(np.linalg.norm(offset, axis=1).max()))
            out_t, out_r, out_s, pos, rot = self._solve(frames, wanted_rot, wanted_pos)

        if self.generated_root >= 0:
            # root motion from the pelvis: follow it along the ground, turn with it around the vertical axis
            root = self.generated_root
            travel = pos[:, self.target_pelvis] - self.target_pose_pos[self.target_pelvis]
            travel[:, 1] = 0.0
            wanted_pos[root] = self.target_pose_pos[root] + travel
            turn = qmul(rot[:, self.target_pelvis], qinv(self.target_pose_rot[self.target_pelvis]))
            yaw = qnormalize(np.stack([np.zeros(frames), turn[:, 1], np.zeros(frames), turn[:, 3]], axis=1))
            wanted_rot[root] = qmul(yaw, self.target_pose_rot[root])
            out_t, out_r, out_s, pos, rot = self._solve(frames, wanted_rot, wanted_pos)

        if self.ik_limbs:
            for source_start, source_end, start, middle, end, ratio in self.ik_limbs:
                goal = pos[:, start] + ratio * (source_pos[:, source_end] - source_pos[:, source_start])
                new_start, new_middle = _two_bone_ik(pos[:, start], pos[:, middle], pos[:, end], rot[:, start], rot[:, middle], goal)
                wanted_rot[start] = new_start
                wanted_rot[middle] = new_middle
                wanted_rot[end] = rot[:, end].copy()  # the hand or foot keeps the orientation the transfer gave it
            out_t, out_r, out_s, pos, rot = self._solve(frames, wanted_rot, wanted_pos)

        if self.extras:
            # a twist bone takes over what its source bone turned on top of its parent, so it stays right
            # even where the parent was corrected or interpolated
            for bone, source_bone, source_parent in self.extras:
                turn = delta(source_bone)
                if source_parent >= 0:
                    parent = int(target.parents[bone])
                    parent_turn = qmul(rot[:, parent], qinv(self.target_pose_rot[parent]))
                    turn = qmul(qmul(turn, qinv(delta(source_parent))), parent_turn)
                wanted_rot[bone] = qnormalize(qmul(turn, self.target_pose_rot[bone]))
                rot[:, bone] = wanted_rot[bone]  # an extra bone further down may hang on this one
            out_t, out_r, out_s, pos, rot = self._solve(frames, wanted_rot, wanted_pos)

        if self.pins:
            for bone, shadowed in self.pins:
                wanted_rot[bone] = rot[:, shadowed].copy()
                wanted_pos[bone] = pos[:, shadowed].copy()
            out_t, out_r, out_s, pos, rot = self._solve(frames, wanted_rot, wanted_pos)

        if self.options.move_twist_and_extra_bones and target.constraints:
            self._apply_constraints(out_r, out_t, out_s)
            pos, rot, _ = forward_kinematics(target, out_r, out_t, out_s)

        # keep neighbouring keys on the same side of the quaternion sphere so interpolation does not flip
        if frames > 1:
            dots = np.sum(out_r[1:] * out_r[:-1], axis=-1)
            signs = np.cumprod(np.where(dots < 0.0, -1.0, 1.0), axis=0)
            out_r[1:] *= signs[..., None]

        return {
            "t": out_t,
            "r": out_r,
            "s": out_s,
            "pos": pos,
            "rot": rot,
            "source_pos": source_pos,
            "source_rot": source_rot,
            "source_scale": source_scale,
            "largest_correction": np.float64(largest_correction),
            "floor_shift": np.float64(floor_shift),
            "foot_shift": np.float64(foot_shift),
        }

    def _foot_offset(self, source_leg: list[int], target_leg: list[int], source_pos: np.ndarray, pos: np.ndarray, source_r: np.ndarray, fps: float) -> np.ndarray:
        """How far the foot has to move in each frame [F, 3] so that it stands still, at the right height, while the
        source's foot does. Between two stands the offset runs smoothly from one to the other, so nothing jumps.

        Legs of other proportions swing a little further or less far than the source's, and hips of another width turn
        on a wider circle. The bones then point the same way, but the foot slides by some centimetres.
        """
        leg = self.source_leg
        scale = self.translation_scale
        frames = pos.shape[0]
        pull = np.zeros(frames - 1)  # how firmly the step from one frame to the next is given, and which step
        step = np.zeros((frames - 1, 2))
        hold = np.zeros(frames)
        height = np.zeros(frames)
        for source_bone, target_bone in zip(source_leg[2:], target_leg[2:]):
            at = self.source_feet.index(source_bone)
            path = source_pos[:, source_bone]
            speed = np.linalg.norm(np.gradient(path, axis=0), axis=1) * fps / leg
            speed = np.convolve(np.pad(speed, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            above = path[:, 1] - self.source_stand[at]
            floor = 0.0 if self.source_floor_known else float(np.percentile(above, 2.0))
            above = above - floor
            stands = _fade(speed, *FOOT_SPEED) * _fade(above / leg, *FOOT_HEIGHT)
            firm = np.minimum(stands[1:], stands[:-1])
            wanted = scale * np.diff(path[:, [0, 2]], axis=0) - np.diff(pos[:, target_bone][:, [0, 2]], axis=0)
            pull += firm
            step += firm[:, None] * wanted
            hold += stands
            height += stands * (scale * above - (pos[:, target_bone, 1] - self.target_stand[self.target_feet.index(target_bone)]))
        if not np.any(pull > 0.0):
            return np.zeros((frames, 3))
        limit = FOOT_REACH * leg * scale
        # an animation made to loop has to end where it starts
        loop = bool(np.abs(np.sum(source_r[0] * source_r[-1], axis=-1)).min() > 0.99995)
        level = np.divide(step, pull[:, None], out=np.zeros_like(step), where=pull[:, None] > 1e-9)
        ground = _smooth_path(pull + 0.02, pull[:, None] * level / (pull + 0.02)[:, None], np.full(frames, FOOT_RETURN), np.zeros((frames, 2)), loop)
        up = _smooth_path(np.full(frames - 1, 5.0), np.zeros((frames - 1, 1)), hold + 1e-3, np.clip(height, -2 * limit, 2 * limit)[:, None], loop)
        offset = np.stack([ground[:, 0], up[:, 0], ground[:, 1]], axis=1)
        length = np.linalg.norm(offset, axis=1, keepdims=True)
        return offset * np.where(length > 1e-12, limit * np.tanh(length / limit) / np.maximum(length, 1e-12), 1.0)

    def _straighten_trunk(self, pair: ChainPair, wanted_rot: dict[int, np.ndarray], source_pos: np.ndarray) -> float:
        """Turns all spine bones by one rotation per frame so the line from the lowest one to the neck points like the
        source's. Returns the largest turn in degrees."""
        segment = pair.segments[0]
        stops = [*pair.target_bones, segment.target_to]
        line = np.zeros_like(source_pos[:, 0])
        for bone, following in zip(stops[:-1], stops[1:]):
            offset = qrot(qinv(self.target_pose_rot[bone]), self.target_pose_pos[following] - self.target_pose_pos[bone])
            line = line + qrot(wanted_rot[bone], offset)
        target_dir, target_ok = normalize(line)
        source_dir, source_ok = normalize(source_pos[:, segment.source_to] - source_pos[:, segment.source_from])
        degrees = angle_between(source_dir, target_dir)
        apply = target_ok & source_ok & (degrees >= 0.0005) & (degrees <= MAX_ALIGN_DEGREES)
        if not np.any(apply):
            return 0.0
        turn = qbetween(target_dir, source_dir)
        for bone in pair.target_bones:
            wanted_rot[bone] = np.where(apply[:, None], qnormalize(qmul(turn, wanted_rot[bone])), wanted_rot[bone])
        return float(degrees[apply].max())

    def _apply_constraints(self, out_r: np.ndarray, out_t: np.ndarray, out_s: np.ndarray) -> None:
        """Turns the target's constrained helper bones (VRM roll, aim and rotation constraints) the way the file asks.

        Not in the Unreal plugin. Follows the VRMC_node_constraint 1.0 specification; everything is in local space
        except the aim direction. Parents come first, so a helper hanging on another helper sees it already turned.
        """
        target = self.target
        frames = out_r.shape[0]
        for constraint in sorted(target.constraints, key=lambda item: item.bone):
            bone, source, axis = constraint.bone, constraint.source, constraint.axis
            rest = target.ref_r[bone]
            source_rest = target.ref_r[source]
            source_local = out_r[:, source]
            if constraint.kind == "rotation":
                wanted = qmul(rest, qmul(qinv(source_rest), source_local))
            elif constraint.kind == "roll":
                # what the source turned, seen from this bone, with everything but the roll around the axis removed
                in_parent = qmul(source_local, qinv(source_rest))
                in_bone = qmul(qinv(rest), qmul(in_parent, rest))
                swing = qbetween(axis, qrot(in_bone, axis))
                wanted = qmul(rest, qmul(qinv(swing), in_bone))
            else:  # aim
                pos, rot, _ = forward_kinematics(target, out_r, out_t, out_s)
                parent = int(target.parents[bone])
                parent_rot = rot[:, parent] if parent >= 0 else np.broadcast_to(target.world_rot, (frames, 4))
                pointing = qrot(qmul(parent_rot, rest), axis)
                towards, ok = normalize(pos[:, source] - pos[:, bone])
                turn = qbetween(pointing, towards)
                wanted = qmul(qinv(parent_rot), qmul(turn, qmul(parent_rot, rest)))
                wanted = np.where(np.reshape(ok, (-1, 1)), wanted, rest)
            resting = np.broadcast_to(rest, (frames, 4))
            weight = float(np.clip(constraint.weight, 0.0, 1.0))
            out_r[:, bone] = qnormalize(wanted) if weight >= 1.0 else qslerp(resting, qnormalize(wanted), np.full(frames, weight))

    def _solve(self, frames: int, wanted_rot: dict[int, np.ndarray], wanted_pos: dict[int, np.ndarray]):
        """Walks down the target skeleton and turns the wanted world transforms into local ones.

        Bones without a wanted transform keep their local retarget pose and follow their parent.
        Returns local t, r, s and global pos, rot.
        """
        target = self.target
        out_r = np.broadcast_to(self.target_pose_r, (frames, target.num_bones, 4)).copy()
        out_t = np.broadcast_to(target.ref_t, (frames, target.num_bones, 3)).copy()
        out_s = np.broadcast_to(target.ref_s, (frames, target.num_bones, 3)).copy()
        pos = np.empty((frames, target.num_bones, 3))
        rot = np.empty((frames, target.num_bones, 4))
        for bone in range(target.num_bones):
            parent = int(target.parents[bone])
            if parent < 0:
                parent_rot = np.broadcast_to(target.world_rot, (frames, 4))
                parent_pos = np.zeros((frames, 3))
                parent_scale = np.ones(3)
            else:
                parent_rot = rot[:, parent]
                parent_pos = pos[:, parent]
                parent_scale = self.target_pose_scale[parent]
            if bone in wanted_rot:
                rot[:, bone] = wanted_rot[bone]
                out_r[:, bone] = qnormalize(qmul(qinv(parent_rot), wanted_rot[bone]))
            else:
                rot[:, bone] = qmul(parent_rot, out_r[:, bone])
            if bone in wanted_pos:
                pos[:, bone] = wanted_pos[bone]
                out_t[:, bone] = qrot(qinv(parent_rot), wanted_pos[bone] - parent_pos) / np.where(np.abs(parent_scale) > 1e-12, parent_scale, 1.0)
            else:
                pos[:, bone] = parent_pos + qrot(parent_rot, parent_scale * out_t[:, bone])
        return out_t, out_r, out_s, pos, rot

    def retarget_pose_locals(self) -> tuple[np.ndarray, np.ndarray]:
        """Local rotations of (source, target) standing in their retarget poses."""
        return self.source_pose_r, self.target_pose_r


def _fade(value: np.ndarray, full: float, none: float) -> np.ndarray:
    """1 up to full, 0 from none on, a smooth step in between."""
    x = np.clip((none - value) / (none - full), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smooth_path(stiff: np.ndarray, step: np.ndarray, weight: np.ndarray, pulled: np.ndarray, loop: bool) -> np.ndarray:
    """The path o [F, D] with the least  sum stiff (o[t+1] - o[t] - step[t])^2 + sum (weight o[t]^2 - 2 pulled[t] o[t]).

    A tridiagonal system, solved from both ends in one pass. loop ties the last frame to the first.
    """
    frames = len(weight)
    main = weight.copy()
    main[:-1] += stiff
    main[1:] += stiff
    right = pulled.astype(np.float64).copy()
    right[:-1] -= stiff[:, None] * step
    right[1:] += stiff[:, None] * step
    dims = right.shape[1]
    tie = np.zeros((frames, 1))
    if loop:
        tie[0], tie[-1] = 1.0, -1.0
    rows = np.concatenate([right, tie], axis=1)
    above = np.empty(frames - 1)
    main = main.tolist()
    side = (-stiff).tolist()
    pivot = main[0]
    rows[0] /= pivot
    for t in range(1, frames):
        above[t - 1] = side[t - 1] / pivot
        pivot = main[t] - side[t - 1] * above[t - 1]
        rows[t] = (rows[t] - side[t - 1] * rows[t - 1]) / pivot
    for t in range(frames - 2, -1, -1):
        rows[t] -= above[t] * rows[t + 1]
    path = rows[:, :dims]
    if loop:  # Sherman-Morrison: one more stiff spring from the last frame to the first
        spring = 1e4
        reply = rows[:, dims]
        gap = path[0] - path[-1]
        path = path - np.outer(reply, gap) * (spring / (1.0 + spring * (reply[0] - reply[-1])))
    return path


def _ease_knee(start: np.ndarray, middle: np.ndarray, end: np.ndarray, goal: np.ndarray, degrees: float) -> np.ndarray:
    """The goal, brought nearer to or further from the hip so that reaching it turns the knee by less than `degrees`."""
    a = np.linalg.norm(middle - start, axis=-1)
    b = np.linalg.norm(end - middle, axis=-1)
    product = np.where(a * b > 1e-12, 2.0 * a * b, 1.0)
    inner = lambda distance: np.arccos(np.clip((a * a + b * b - distance * distance) / product, -1.0, 1.0))
    way = goal - start
    reach = np.linalg.norm(way, axis=-1)
    now = inner(np.linalg.norm(end - start, axis=-1))
    limit = np.radians(degrees)
    knee = np.clip(now + limit * np.tanh((inner(reach) - now) / limit), 0.0, np.pi)
    distance = np.sqrt(np.maximum(a * a + b * b - product * np.cos(knee), 0.0))
    return start + way * (distance / np.maximum(reach, 1e-12))[..., None]


def _two_bone_ik(
    start: np.ndarray, middle: np.ndarray, end: np.ndarray, start_rot: np.ndarray, middle_rot: np.ndarray, goal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Moves the end of a two-bone limb onto a goal. All arguments are per frame, in world space.

    The elbow or knee keeps bending in the plane the transfer left it in: first the middle joint opens or closes
    until the limb is as long as the goal is far, then the whole limb swings onto the goal.
    Returns the new world rotations of the start and the middle bone.
    """
    upper = middle - start
    lower = end - middle
    a = np.linalg.norm(upper, axis=-1)
    b = np.linalg.norm(lower, axis=-1)
    to_goal = goal - start
    reach = np.linalg.norm(to_goal, axis=-1)
    # never fully straight and never folded flat: both make the bend direction undefined
    distance = np.clip(reach, np.abs(a - b) + 1e-4 * (a + b), (a + b) * 0.9999)

    upper_dir, _ = normalize(-upper)
    lower_dir, _ = normalize(lower)
    current = np.arccos(np.clip(np.sum(upper_dir * lower_dir, axis=-1), -1.0, 1.0))
    wanted = np.arccos(np.clip((a * a + b * b - distance * distance) / np.where(a * b > 1e-12, 2.0 * a * b, 1.0), -1.0, 1.0))
    axis, has_axis = normalize(np.cross(upper_dir, lower_dir), 1e-6)
    # a perfectly straight limb has no bend plane: pick any axis square to it
    fallback, _ = normalize(np.cross(upper_dir, np.where(np.abs(upper_dir[..., 0:1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])))
    axis = np.where(has_axis[..., None], axis, fallback)
    half = (wanted - current) * 0.5
    bend = np.concatenate([axis * np.sin(half)[..., None], np.cos(half)[..., None]], axis=-1)

    new_end = middle + qrot(bend, lower)
    old_dir, _ = normalize(new_end - start)
    goal_dir, goal_ok = normalize(to_goal)
    swing = np.where(goal_ok[..., None], qbetween(old_dir, np.where(goal_ok[..., None], goal_dir, old_dir)), [0.0, 0.0, 0.0, 1.0])
    return qnormalize(qmul(swing, start_rot)), qnormalize(qmul(swing, qmul(bend, middle_rot)))
