"""Detection of body parts from the hierarchy, and the manual fallback."""
import numpy as np

from conftest import sample
from oneclickretarget.characterizer import (
    ManualBones, build_definition_from_hierarchy, build_definition_from_manual_bones, manual_bones_from_definition, named_side,
)
from oneclickretarget.formats import load_character
from oneclickretarget.mathutil import IDENTITY_QUAT, qfrom_axis_angle, qmul, qrot
from oneclickretarget.session import characterize
from oneclickretarget.skeleton import Skeleton


def chains_of(path):
    character = load_character(sample(path))
    definition, why = build_definition_from_hierarchy(character.skeleton)
    assert definition is not None, why
    return character, definition, {chain.name: (chain.start, chain.end) for chain in definition.chains}


def test_alpha_unreal_style_names():
    _, definition, chains = chains_of("alpha.glb")
    assert definition.pelvis == "pelvis"
    assert chains["Root"] == ("root", "root")
    assert chains["Spine"] == ("spine_01", "spine_05")
    assert chains["Neck"] == ("neck_01", "neck_02")
    assert chains["Head"] == ("head", "head")
    assert chains["LeftClavicle"] == ("clavicle_l", "clavicle_l")
    assert chains["LeftArm"] == ("upperarm_l", "hand_l")
    assert chains["RightArm"] == ("upperarm_r", "hand_r")
    assert chains["LeftLeg"] == ("thigh_l", "ball_l")
    assert chains["RightLeg"] == ("thigh_r", "ball_r")
    for side, letter in (("Left", "l"), ("Right", "r")):
        for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            assert chains[side + finger] == (f"{finger.lower()}_01_{letter}", f"{finger.lower()}_03_{letter}")


def test_beta_other_names_and_bone_counts():
    _, definition, chains = chains_of("beta.glb")
    assert definition.pelvis == "Hips"
    assert "Root" not in chains
    assert chains["Spine"] == ("Spine", "Spine2")
    assert chains["Neck"] == ("Neck", "Neck")
    assert chains["Head"] == ("Head", "Head")
    assert chains["LeftClavicle"] == ("LeftShoulder", "LeftShoulder")
    assert chains["LeftArm"] == ("LeftArm", "LeftHand")
    assert chains["RightLeg"] == ("RightUpLeg", "RightToeBase")
    assert chains["RightPinky"] == ("RightHandPinky1", "RightHandPinky4")


def test_gamma_meaningless_names():
    character, definition, chains = chains_of("gamma.bvh")
    skeleton = character.skeleton
    assert definition.pelvis == "node_00"
    assert len(skeleton.chain_bones(*chains["Spine"])) == 4
    assert len(skeleton.chain_bones(*chains["Neck"])) == 1
    assert len(skeleton.chain_bones(*chains["LeftLeg"])) == 4
    assert len(skeleton.chain_bones(*chains["LeftArm"])) == 4  # upper arm, forearm, hand, hand tip
    assert "LeftClavicle" in chains and "RightClavicle" in chains
    assert not any(name.endswith(("Thumb", "Index", "Middle", "Ring", "Pinky")) for name in chains)
    # without names, the side comes from the position: +X is the character's left
    from oneclickretarget.skeleton import forward_kinematics

    positions, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
    assert positions[skeleton.index(chains["LeftArm"][1]), 0] > 0 > positions[skeleton.index(chains["RightArm"][1]), 0]


def test_too_few_bones():
    skeleton = Skeleton(["a", "b"], np.array([-1, 0]), np.zeros((2, 3)), np.tile(IDENTITY_QUAT, (2, 1)), np.ones((2, 3)))
    definition, why = build_definition_from_hierarchy(skeleton)
    assert definition is None and "fewer than 8 bones" in why


def test_not_a_biped():
    # a straight chain of ten bones going up: nothing hangs down
    count = 10
    ref_t = np.tile([0.0, 1.0, 0.0], (count, 1))
    skeleton = Skeleton([f"b{i}" for i in range(count)], np.arange(-1, count - 1), ref_t, np.tile(IDENTITY_QUAT, (count, 1)), np.ones((count, 3)))
    definition, why = build_definition_from_hierarchy(skeleton)
    assert definition is None and "two legs" in why


def test_manual_bones_reproduce_detection():
    character, definition, chains = chains_of("alpha.glb")
    bones = manual_bones_from_definition(definition)
    assert bones.pelvis == "pelvis" and bones.chest == "spine_05" and bones.head == "head"
    assert bones.left_upper_arm == "upperarm_l" and bones.left_hand == "hand_l" and bones.right_foot == "ball_r"
    manual, why = build_definition_from_manual_bones(character.skeleton, bones)
    assert manual is not None, why
    assert {chain.name: (chain.start, chain.end) for chain in manual.chains} == chains


def test_manual_bones_foot_at_ankle():
    character, definition, _ = chains_of("alpha.glb")
    bones = manual_bones_from_definition(definition)
    bones.left_foot = "foot_l"
    manual, _ = build_definition_from_manual_bones(character.skeleton, bones)
    assert (manual.chain("LeftLeg").start, manual.chain("LeftLeg").end) == ("thigh_l", "foot_l")


def test_manual_bones_errors_name_the_bone():
    character, definition, _ = chains_of("alpha.glb")
    skeleton = character.skeleton

    bones = manual_bones_from_definition(definition)
    bones.chest = "thigh_l"
    bones.pelvis = "spine_03"
    _, why = build_definition_from_manual_bones(skeleton, bones)
    assert "'thigh_l'" in why and "'spine_03'" in why and "below the pelvis" in why

    bones = manual_bones_from_definition(definition)
    bones.left_hand = "hand_r"
    _, why = build_definition_from_manual_bones(skeleton, bones)
    assert "Left Hand 'hand_r'" in why and "Left Upper Arm 'upperarm_l'" in why

    bones = manual_bones_from_definition(definition)
    bones.right_thigh = ""
    _, why = build_definition_from_manual_bones(skeleton, bones)
    assert why == "no bone was picked for Right Thigh"

    bones = manual_bones_from_definition(definition)
    bones.head = "nose"
    _, why = build_definition_from_manual_bones(skeleton, bones)
    assert "'nose', picked for Head, is not a bone of this skeleton" == why

    bones = manual_bones_from_definition(definition)
    bones.head = ""  # the head is optional
    manual, why = build_definition_from_manual_bones(skeleton, bones)
    assert manual is not None and manual.chain("Head") is None and manual.chain("Neck") is None


def test_characterize_reports_manual_error():
    character = load_character(sample("beta.glb"))
    result = characterize(character, "Target", ManualBones(pelvis="Hips", chest="Head", head="Neck"))
    assert result.definition is None
    assert "the head 'Neck' has to be a bone below the chest 'Head'" in result.error


def test_named_side():
    assert named_side("upperarm_l") == 1 and named_side("RightHand") == -1 and named_side("L_Foot") == 1
    assert named_side("spine_01") == 0 and named_side("thigh.R") == -1


def test_character_facing_backwards_is_turned_around():
    character = load_character(sample("alpha.glb"))
    skeleton = character.skeleton
    # save the same character turned half way around the vertical axis
    turn = qfrom_axis_angle([0, 1, 0], 180.0)
    skeleton.ref_r[0] = qmul(turn, skeleton.ref_r[0])
    skeleton.ref_t[0] = qrot(turn, skeleton.ref_t[0])
    result = characterize(character, "Source")
    assert any("faces backwards" in note for note in result.notes)
    assert result.definition.chain("LeftArm").start == "upperarm_l"
    assert result.definition.chain("RightLeg").start == "thigh_r"
