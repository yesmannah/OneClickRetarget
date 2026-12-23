"""Pose alignment, the transfer itself and the error metric."""
import numpy as np
import pytest

from conftest import sample
from oneclickretarget.formats import load_character
from oneclickretarget.mathutil import angle_between, normalize, qangle, qfrom_axis_angle, qinv, qmul, qrot
from oneclickretarget.retarget import Options
from oneclickretarget.session import Session
from oneclickretarget.skeleton import Animation, forward_kinematics
from oneclickretarget.verify import Report, verify_animations


def make_session(source="alpha.glb", target="beta.glb", **options):
    session = Session()
    session.source = load_character(sample(source))
    session.target = load_character(sample(target))
    session.options = Options(**options)
    assert session.build(), session.messages
    return session


def direction(positions, skeleton, start, end):
    return normalize(positions[..., skeleton.index(end), :] - positions[..., skeleton.index(start), :])[0]


def measure(session, pairs, samples=12):
    report = Report()
    verify_animations(session.retargeter, pairs, report, samples)
    return report, {error.target_chain: error for error in report.chain_errors}


def test_target_is_put_into_the_source_pose():
    """alpha stands in an A-pose, beta was modelled in a T-pose. The retarget pose of beta has to be the A-pose."""
    session = make_session()
    source, target = session.source.skeleton, session.target.skeleton
    source_pos, _, _ = forward_kinematics(source, source.ref_r)
    before, _, _ = forward_kinematics(target, target.ref_r)
    after, _, _ = forward_kinematics(target, session.retargeter.target_pose_r)
    pairs = [("upperarm_l", "lowerarm_l", "LeftArm", "LeftForeArm"), ("lowerarm_r", "hand_r", "RightForeArm", "RightHand"),
             ("thigh_l", "calf_l", "LeftUpLeg", "LeftLeg"), ("index_01_l", "index_02_l", "LeftHandIndex1", "LeftHandIndex2"),
             ("clavicle_r", "upperarm_r", "RightShoulder", "RightArm"), ("neck_01", "head", "Neck", "Head")]
    for s0, s1, t0, t1 in pairs:
        wanted = direction(source_pos, source, s0, s1)
        assert angle_between(wanted, direction(after, target, t0, t1)) < 1e-4, (t0, t1)
    # the arms really were somewhere else before: 45 degrees
    assert angle_between(direction(source_pos, source, "upperarm_l", "lowerarm_l"), direction(before, target, "LeftArm", "LeftForeArm")) == pytest.approx(45.0, abs=0.01)


def test_t_pose_option():
    session = make_session(use_t_pose=True)
    for skeleton, pose, arm, leg in ((session.source.skeleton, session.retargeter.source_pose_r, ("upperarm_l", "lowerarm_l", "hand_l"), ("thigh_r", "calf_r", "foot_r")),
                                     (session.target.skeleton, session.retargeter.target_pose_r, ("LeftArm", "LeftForeArm", "LeftHand"), ("RightUpLeg", "RightLeg", "RightFoot"))):
        positions, _, _ = forward_kinematics(skeleton, pose)
        for start, end in zip(arm[:-1], arm[1:]):
            assert angle_between(direction(positions, skeleton, start, end), np.array([1.0, 0, 0])) < 1e-3
        for start, end in zip(leg[:-1], leg[1:]):
            assert angle_between(direction(positions, skeleton, start, end), np.array([0, -1.0, 0])) < 1e-3


def test_every_animation_follows_the_source():
    session = make_session()
    pairs = [(animation, session.target.skeleton, session.retarget_animation(animation)[0]) for animation in session.source.animations]
    report, errors = measure(session, pairs)
    assert report.num_verified_animations == 4
    assert len(errors) == 19
    assert report.max_error_degrees < 0.01
    assert errors["Head"].ends_only and errors["Spine"].exact_comparison  # the trunk is measured from its lowest bone to the neck
    assert errors["LeftArm"].exact_comparison and errors["Neck"].exact_comparison  # the neck is bridged to the head


def test_direction_pass_is_what_fixes_moved_bones():
    """'Stretch' moves the left forearm bone. Copying rotations alone cannot follow that."""
    session = make_session(match_bone_directions_per_frame=False)
    stretch = next(animation for animation in session.source.animations if animation.name == "Stretch")
    _, errors = measure(session, [(stretch, session.target.skeleton, session.retarget_animation(stretch)[0])], samples=30)
    assert errors["LeftArm"].max_degrees > 3.0
    assert errors["RightArm"].max_degrees < 0.01

    session = make_session()
    result, correction = session.retarget_animation(stretch)
    _, errors = measure(session, [(stretch, session.target.skeleton, result)], samples=30)
    assert errors["LeftArm"].max_degrees < 0.01
    assert correction > 3.0


def test_metric_reports_an_error_that_was_put_in():
    session = make_session()
    target = session.target.skeleton
    wave = next(animation for animation in session.source.animations if animation.name == "Wave")
    result, _ = session.retarget_animation(wave)

    # turn the right forearm 5 degrees around an axis square to the bone, in every frame
    bone = target.index("RightForeArm")
    child = target.index("RightHand")
    axis = np.cross(target.ref_t[child], [0.3, 0.2, 0.9])
    spoiled = Animation("spoiled", result.fps, result.t.copy(), result.r.copy(), result.s.copy())
    spoiled.r[:, bone] = qmul(spoiled.r[:, bone], qfrom_axis_angle(axis, 5.0))
    _, errors = measure(session, [(wave, target, spoiled)])
    assert errors["RightArm"].max_degrees == pytest.approx(5.0, abs=0.01)
    assert errors["LeftArm"].max_degrees < 0.01

    # the trunk: the character leans 7 degrees more than it should at the end of the clip
    bone = target.index("Spine")
    spoiled = Animation("spoiled", result.fps, result.t.copy(), result.r.copy(), result.s.copy())
    frames = result.num_frames
    for frame in range(frames):
        spoiled.r[frame, bone] = qmul(spoiled.r[frame, bone], qfrom_axis_angle([0, 0, 1], 7.0 * frame / (frames - 1)))
    report, errors = measure(session, [(wave, target, spoiled)])
    assert errors["Spine"].max_degrees == pytest.approx(7.0, abs=0.01)
    assert not report.within_tolerance and "NOT within tolerance" in report.to_string(1.0) and "FAIL Spine" in report.to_string(1.0)


def test_a_short_forward_spine_bone_does_not_bend_the_character_over():
    """Motion capture skeletons have a short spine bone that points far forward. Its angle must not go to a long bone."""
    session = make_session()
    source = session.source.skeleton
    spine = next(pair for pair in session.retargeter.pairs if pair.name == "Spine")
    # push one spine joint of the source forward and the one above it back: the trunk as a whole stays as it was
    middle, above = spine.source_bones[-2], spine.source_bones[-1]
    for t in (source.ref_t[None], *(animation.t for animation in session.source.animations)):
        t[:, middle] += np.array([0.0, 0.0, 0.25]) * np.linalg.norm(source.ref_t[middle])
        t[:, above] += np.array([0.0, 0.0, 0.9]) * np.linalg.norm(source.ref_t[above])
    assert session.build()
    retargeter = session.retargeter
    segment = next(pair for pair in retargeter.pairs if pair.name == "Spine").segments[0]
    for animation in session.source.animations:
        out = retargeter.retarget(animation.t, animation.r, animation.s)
        source_line = out["source_pos"][:, segment.source_to] - out["source_pos"][:, segment.source_from]
        target_line = out["pos"][:, segment.target_to] - out["pos"][:, segment.target_from]
        assert angle_between(source_line / np.linalg.norm(source_line, axis=1)[:, None], target_line / np.linalg.norm(target_line, axis=1)[:, None]).max() < 0.01


def test_chains_with_different_bone_counts_match_at_both_ends():
    session = make_session()
    retargeter = session.retargeter
    spine = next(pair for pair in retargeter.pairs if pair.name == "Spine")
    assert (len(spine.source_bones), len(spine.target_bones), spine.one_to_one) == (5, 3, False)
    squat = next(animation for animation in session.source.animations if animation.name == "Squat")
    out = retargeter.retarget(squat.t, squat.r, squat.s)
    for source_bone, target_bone in ((spine.source_bones[0], spine.target_bones[0]), (spine.source_bones[-1], spine.target_bones[-1])):
        source_turn = qmul(out["source_rot"][:, source_bone], qinv(retargeter.source_pose_rot[source_bone]))
        target_turn = qmul(out["rot"][:, target_bone], qinv(retargeter.target_pose_rot[target_bone]))
        # the trunk is turned a little as one piece so the line to the neck agrees
        assert qangle(source_turn, target_turn).max() < 1.0
    # the bone in between is somewhere between its neighbours, not a copy of either
    middle = qmul(out["rot"][:, spine.target_bones[1]], qinv(retargeter.target_pose_rot[spine.target_bones[1]]))
    first = qmul(out["source_rot"][:, spine.source_bones[0]], qinv(retargeter.source_pose_rot[spine.source_bones[0]]))
    last = qmul(out["source_rot"][:, spine.source_bones[-1]], qinv(retargeter.source_pose_rot[spine.source_bones[-1]]))
    assert qangle(middle, first).max() > 1.0 and qangle(middle, last).max() > 1.0


def test_pelvis_travel_is_scaled_by_leg_length():
    session = make_session()
    retargeter = session.retargeter
    walk = session.source.animations[0]
    out = retargeter.retarget(walk.t, walk.r, walk.s)
    source_travel = out["source_pos"][:, retargeter.source_pelvis] - retargeter.source_pose_pos[retargeter.source_pelvis]
    target_travel = out["pos"][:, retargeter.target_pelvis] - retargeter.target_pose_pos[retargeter.target_pelvis]
    assert np.abs(source_travel[:, 2]).max() > 1.0  # the walk really travels
    # the floor match moves the whole animation up or down by one small amount; the rest is the scaled source travel
    target_travel[:, 1] -= out["floor_shift"]
    assert abs(out["floor_shift"]) < 0.01 * np.ptp(retargeter.target_pose_pos[:, 1])
    assert np.allclose(target_travel, source_travel * retargeter.translation_scale, atol=1e-6)
    # alpha is in metres with 0.84 m legs, beta in centimetres with 90 cm legs
    assert retargeter.translation_scale == pytest.approx(107.2, abs=0.1)
    # the result's local transforms reproduce the same world positions
    positions, _, _ = forward_kinematics(session.target.skeleton, out["r"], out["t"], out["s"])
    assert np.allclose(positions, out["pos"], atol=1e-6)


def test_match_chain_bone_counts():
    session = make_session(target="gamma.bvh")
    arm = next(pair for pair in session.retargeter.pairs if pair.name == "LeftArm")
    assert len(arm.source_bones) == len(arm.target_bones) == 3 and arm.one_to_one
    assert any("Chain 'LeftArm': target has 4 bones, source has 3" in message for message in session.messages)

    session = make_session(target="gamma.bvh", match_chain_bone_counts=False)
    arm = next(pair for pair in session.retargeter.pairs if pair.name == "LeftArm")
    assert len(arm.target_bones) == 4 and not arm.one_to_one


def test_unmapped_chains_are_reported():
    session = make_session(source="gamma.bvh", target="beta.glb")
    assert set(session.retargeter.unmapped_target_chains) == {side + finger for side in ("Left", "Right") for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")}
    animation = session.source.animations[0]
    report = Report(success=True, unmapped_target_chains=list(session.retargeter.unmapped_target_chains))
    verify_animations(session.retargeter, [(animation, session.target.skeleton, session.retarget_animation(animation)[0])], report)
    assert not report.within_tolerance
    assert "some target chains are unmapped" in report.to_string(1.0)


def test_ik_puts_hands_and_feet_where_the_source_has_them():
    """With IK on, the end of each limb sits at the source's offset from the shoulder or hip, scaled by limb length."""
    session = make_session(enable_ik=True)
    retargeter = session.retargeter
    assert len(retargeter.ik_limbs) == 4
    # as in the plugin, the two direction options are skipped with IK on
    assert not any("now ends at" in message for message in session.messages)
    squat = next(animation for animation in session.source.animations if animation.name == "Squat")
    out = retargeter.retarget(squat.t, squat.r, squat.s)
    assert np.isfinite(out["r"]).all()
    for source_start, source_end, start, middle, end, ratio in retargeter.ik_limbs:
        wanted = ratio * (out["source_pos"][:, source_end] - out["source_pos"][:, source_start])
        got = out["pos"][:, end] - out["pos"][:, start]
        limb = np.linalg.norm(retargeter.target_pose_pos[middle] - retargeter.target_pose_pos[start]) + np.linalg.norm(
            retargeter.target_pose_pos[end] - retargeter.target_pose_pos[middle]
        )
        reachable = np.linalg.norm(wanted, axis=1) < limb * 0.999
        assert reachable.sum() > 20
        assert np.abs(got - wanted)[reachable].max() < 1e-3 * limb
        # bone lengths are untouched
        assert np.allclose(np.linalg.norm(out["pos"][:, middle] - out["pos"][:, start], axis=1), np.linalg.norm(retargeter.target_pose_pos[middle] - retargeter.target_pose_pos[start]))
    # the locals reproduce the world positions
    positions, _, _ = forward_kinematics(session.target.skeleton, out["r"], out["t"], out["s"])
    assert np.allclose(positions, out["pos"], atol=1e-6)

    # without IK the same limbs are off by a visible amount: beta's forearm / upper arm ratio differs from alpha's
    plain = make_session().retargeter
    out_fk = plain.retarget(squat.t, squat.r, squat.s)
    worst = 0.0
    for source_start, source_end, start, middle, end, ratio in retargeter.ik_limbs:
        miss = out_fk["pos"][:, end] - out_fk["pos"][:, start] - ratio * (out_fk["source_pos"][:, source_end] - out_fk["source_pos"][:, source_start])
        worst = max(worst, float(np.linalg.norm(miss, axis=1).max()))
    assert worst > 0.5  # centimetres on beta (its thigh / shin ratio differs from alpha's)


def test_root_motion_is_generated_from_the_pelvis():
    """beta has no root bone, alpha has one: alpha's root follows its pelvis along the ground."""
    session = make_session(source="gamma.bvh", target="alpha.glb")
    retargeter = session.retargeter
    assert retargeter.generated_root == session.target.skeleton.index("root")
    assert any("root motion is generated from the pelvis" in message for message in session.messages)
    walk = session.source.animations[0]
    out = retargeter.retarget(walk.t, walk.r, walk.s)
    root = out["pos"][:, retargeter.generated_root]
    pelvis = out["pos"][:, retargeter.target_pelvis]
    assert np.abs(root[:, 2]).max() > 0.5  # the walk travels
    assert np.allclose(root[:, [0, 2]], pelvis[:, [0, 2]] - retargeter.target_pose_pos[retargeter.target_pelvis][[0, 2]], atol=1e-9)
    assert np.allclose(root[:, 1], 0.0, atol=1e-9)


def test_ik_helper_bones_are_pinned():
    session = make_session(source="gamma.bvh", target="alpha.glb")
    target = session.target.skeleton
    assert sorted(target.names[bone] for bone, _ in session.retargeter.pins) == ["ik_foot_l", "ik_foot_r"]
    walk = session.source.animations[0]
    out = session.retargeter.retarget(walk.t, walk.r, walk.s)
    positions, _, _ = forward_kinematics(target, out["r"], out["t"], out["s"])
    assert np.allclose(positions[:, target.index("ik_foot_l")], positions[:, target.index("foot_l")], atol=1e-9)


def with_twist_bone(character, parent_name, animated_degrees=None):
    """Adds 'upperarm_twist_02_l' below a bone, optionally turned around the arm in every animation."""
    old = character.skeleton
    parent = old.index(parent_name)
    character.skeleton = type(old)(
        old.names + ["upperarm_twist_02_l"], np.append(old.parents, parent), np.vstack([old.ref_t, [0.0, 0.0, 0.0]]),
        np.vstack([old.ref_r, [0.0, 0.0, 0.0, 1.0]]), np.vstack([old.ref_s, [1.0, 1.0, 1.0]]), old.world_rot, old.end_sites,
    )
    axis = normalize(old.ref_t[old.children[parent][0]])[0]
    for animation in character.animations:
        frames = animation.t.shape[0]
        turn = np.tile([0.0, 0.0, 0.0, 1.0], (frames, 1, 1))
        if animated_degrees is not None:
            turn[:, 0] = [qfrom_axis_angle(axis, degrees) for degrees in np.linspace(0.0, animated_degrees, frames)]
        animation.t = np.concatenate([animation.t, np.zeros((frames, 1, 3))], axis=1)
        animation.r = np.concatenate([animation.r, turn], axis=1)
        animation.s = np.concatenate([animation.s, np.ones((frames, 1, 3))], axis=1)
    return character


@pytest.mark.parametrize("enabled", [True, False])
def test_twist_bones_follow_the_source_bone_of_the_same_name(enabled):
    session = Session()
    session.source = with_twist_bone(load_character(sample("alpha.glb")), "upperarm_l", animated_degrees=60.0)
    session.target = with_twist_bone(load_character(sample("alpha.glb")), "upperarm_l")
    session.options = Options(move_twist_and_extra_bones=enabled)
    assert session.build(), session.messages
    twist = session.target.skeleton.index("upperarm_twist_02_l")
    assert (twist in [bone for bone, _, _ in session.retargeter.extras]) == enabled
    assert enabled or not session.retargeter.extras
    animation = session.source.animations[0]
    out = session.retargeter.retarget(animation.t, animation.r, animation.s)
    turned = qangle(out["r"][:, twist], animation.r[:, twist])
    if enabled:
        assert turned.max() < 1e-4  # same skeleton on both sides: the local rotation comes out the same
    else:
        assert np.allclose(qangle(out["r"][:, twist], session.target.skeleton.ref_r[twist]), 0.0, atol=1e-4)
        assert turned.max() > 59.0


def test_constrained_helper_bones_follow_their_source_bone():
    """VRM style helpers: an aim bone points at its source, a roll bone copies only the twist around its axis."""
    from oneclickretarget.mathutil import qfrom_axis_angle, qmul, qrot
    from oneclickretarget.retarget import Retargeter
    from oneclickretarget.skeleton import Constraint, Skeleton, forward_kinematics

    tilt = qfrom_axis_angle([0.0, 0.0, 1.0], 20.0)  # a reference pose that is not the identity
    skeleton = Skeleton(
        names=["shoulder", "upper", "lower", "aim", "roll", "copy"],
        parents=np.array([-1, 0, 1, 0, 1, 0]),
        ref_t=np.array([[0, 1, 0], [0.1, 0, 0], [0.3, 0, 0], [0.1, 0, 0], [0.15, 0, 0], [0, 0.1, 0]], dtype=float),
        ref_r=np.array([[0, 0, 0, 1], tilt, [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1], tilt], dtype=float),
        ref_s=np.ones((6, 3)),
    )
    skeleton.constraints = [
        Constraint("aim", 3, 2, np.array([1.0, 0.0, 0.0])),
        Constraint("roll", 4, 2, np.array([1.0, 0.0, 0.0])),
        Constraint("rotation", 5, 1, np.array([1.0, 0.0, 0.0]), 0.5),
    ]
    retargeter = object.__new__(Retargeter)
    retargeter.target = skeleton

    frames = 3
    out_r = np.broadcast_to(skeleton.ref_r, (frames, 6, 4)).copy()
    out_t = np.broadcast_to(skeleton.ref_t, (frames, 6, 3)).copy()
    out_s = np.ones((frames, 6, 3))
    swing = qfrom_axis_angle([0.0, 0.0, 1.0], -70.0)
    twist = qfrom_axis_angle([1.0, 0.0, 0.0], 40.0)
    out_r[1:, 1] = qmul(tilt, swing)  # the upper arm comes down
    out_r[2, 2] = qmul(qfrom_axis_angle([0.0, 1.0, 0.0], 30.0), twist)  # the lower arm bends and twists
    retargeter._apply_constraints(out_r, out_t, out_s)
    pos, rot, _ = forward_kinematics(skeleton, out_r, out_t, out_s)

    # aim: the helper's X axis points from the helper to the lower arm on every frame
    pointing = qrot(rot[:, 3], np.array([1.0, 0.0, 0.0]))
    towards = pos[:, 2] - pos[:, 3]
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    assert np.allclose(pointing, towards, atol=1e-6)
    assert not np.allclose(out_r[1, 3], skeleton.ref_r[3])

    # roll: nothing while the source only rests, and only the turn around X once it bends and twists
    assert np.allclose(np.abs(out_r[:2, 4] @ skeleton.ref_r[4]), 1.0)
    assert np.allclose(qrot(out_r[2, 4], np.array([1.0, 0.0, 0.0])), [1.0, 0.0, 0.0], atol=1e-6)
    assert qangle(out_r[2, 4], skeleton.ref_r[4]) > 20.0

    # rotation with weight 0.5: half of what the source turned
    assert abs(qangle(out_r[1, 5], skeleton.ref_r[5]) - 35.0) < 1e-4


def test_body_orientation_catches_a_body_that_faces_the_other_way():
    """Bone directions of the spine and legs can agree while the body is turned around; the body frame is not fooled."""
    from oneclickretarget.verify import _body_frame

    # pelvis, chest, left thigh, right thigh
    pos = np.array([[[0.0, 1.0, 0.0], [0.0, 1.5, 0.0], [0.1, 0.95, 0.0], [-0.1, 0.95, 0.0]]])
    turned = pos * [-1.0, 1.0, -1.0]  # half a turn around the vertical axis: the spine still points up
    frame, ok = _body_frame(pos, 0, 1, 2, 3)
    other, _ = _body_frame(turned, 0, 1, 2, 3)
    assert ok[0]

    def degrees(a, b):
        return np.degrees(np.arccos(np.clip((np.einsum("fij,fij->f", a, b) - 1.0) / 2.0, -1.0, 1.0)))[0]

    assert degrees(frame, frame) < 1e-4
    assert abs(degrees(frame, other) - 180.0) < 1e-4


def test_report_carries_the_body_orientation():
    session = Session()
    session.source = load_character(sample("alpha.glb"))
    session.target = load_character(sample("beta.glb"))
    assert session.build()
    report = Report()
    retargeter = session.retargeter
    animation = session.source.animations[0]
    result, _ = session.retarget_animation(animation)
    verify_animations(retargeter, [(animation, session.target.skeleton, result)], report)
    assert 0.0 <= report.body_orientation_degrees < 30.0


def with_fore_foot_bones(character):
    """Puts a helper bone between each ankle and its toe bone that drops straight down from the ankle to the sole."""
    for foot_name, toe_name, new_name in (("foot_l", "ball_l", "forefoot_l"), ("foot_r", "ball_r", "forefoot_r")):
        old = character.skeleton
        foot, toe = old.index(foot_name), old.index(toe_name)
        positions, rotations, _ = forward_kinematics(old, old.ref_r)
        drop = np.array([0.0, 0.8 * (positions[toe, 1] - positions[foot, 1]), 0.0])
        local_drop = qrot(qinv(rotations[foot]), drop)
        parents = np.where(old.parents >= toe, old.parents + 1, old.parents)
        parents = np.insert(parents, toe, foot)
        parents[toe + 1] = toe
        ref_t = np.insert(old.ref_t, toe, local_drop, axis=0)
        ref_t[toe + 1] = old.ref_t[toe] - local_drop
        character.skeleton = type(old)(
            old.names[:toe] + [new_name] + old.names[toe:], parents, ref_t, np.insert(old.ref_r, toe, [0.0, 0.0, 0.0, 1.0], axis=0),
            np.insert(old.ref_s, toe, [1.0, 1.0, 1.0], axis=0), old.world_rot, {bone + (bone >= toe) for bone in old.end_sites},
        )
        for animation in character.animations:
            animation.t = np.insert(animation.t, toe, local_drop, axis=1)
            animation.t[:, toe + 1] -= local_drop
            animation.r = np.insert(animation.r, toe, [0.0, 0.0, 0.0, 1.0], axis=1)
            animation.s = np.insert(animation.s, toe, [1.0, 1.0, 1.0], axis=1)
    return character


def test_a_helper_bone_between_ankle_and_toe_does_not_stand_the_target_on_its_toes():
    plain = make_session()
    session = Session()
    session.source = with_fore_foot_bones(load_character(sample("alpha.glb")))
    session.target = load_character(sample("beta.glb"))
    assert session.build(), session.messages
    pair = next(pair for pair in session.retargeter.pairs if pair.name == "LeftLeg")
    assert [session.source.skeleton.names[bone] for bone in pair.source_bones] == ["thigh_l", "calf_l", "foot_l", "ball_l"]
    assert any("forefoot_l" in message for message in session.messages)
    # the helper changes nothing about where the bones are, so the result is the one without it
    for name in [animation.name for animation in session.source.animations][:3]:
        animation = next(a for a in session.source.animations if a.name == name)
        reference = next(a for a in plain.source.animations if a.name == name)
        out = session.retargeter.retarget(animation.t, animation.r, animation.s)
        wanted = plain.retargeter.retarget(reference.t, reference.r, reference.s)
        assert qangle(out["r"], wanted["r"]).max() < 0.01


def _foot_slide(session, animation):
    """Mean ground speed, in leg lengths per second, of the source's and the target's ankles while the source's stand."""
    r = session.retargeter
    out = r.retarget(animation.t, animation.r, animation.s, animation.fps)
    slides = []
    for name in ("LeftLeg", "RightLeg"):
        ankle, own = r.source_chains[name][2], r.target_chains[name][2]
        path = out["source_pos"][:, ankle] / r.source_leg
        result = out["pos"][:, own] / (r.source_leg * r.translation_scale)
        speed = np.linalg.norm(np.diff(path[:, [0, 2]], axis=0), axis=1) * animation.fps
        own_speed = np.linalg.norm(np.diff(result[:, [0, 2]], axis=0), axis=1) * animation.fps
        stands = (speed < 0.08) & (path[1:, 1] < path[:, 1].min() + 0.04)
        slides.append((speed[stands].mean(), own_speed[stands].mean()))
    return np.array(slides), out


def _stepping(session, turn=0.35):
    """The source standing on its left foot while its hips turn around it and back: with hips of another width the foot slides."""
    source = session.source.skeleton
    base = session.source.animations[0]
    frames = 60
    t = np.repeat(source.ref_t[None], frames, axis=0).astype(np.float64)
    r = np.repeat(session.retargeter.source_pose_r[None], frames, axis=0).astype(np.float64)
    s = np.repeat(source.ref_s[None], frames, axis=0).astype(np.float64)
    pelvis = session.retargeter.source_pelvis
    angle = turn * np.sin(np.linspace(0.0, np.pi, frames))
    yaw = np.stack([np.zeros(frames), np.sin(angle / 2), np.zeros(frames), np.cos(angle / 2)], axis=1)
    before, rot, _ = forward_kinematics(source, r, t, s)
    ankle = session.retargeter.source_chains["LeftLeg"][2]
    from oneclickretarget.mathutil import qinv, qmul, qrot
    above = int(source.parents[pelvis])
    parent = rot[:, above] if above >= 0 else np.broadcast_to(source.world_rot, (frames, 4))
    r[:, pelvis] = qmul(qinv(parent), qmul(yaw, rot[:, pelvis]))
    after, rot, _ = forward_kinematics(source, r, t, s)
    t[:, pelvis] += qrot(qinv(parent), before[:, ankle] - after[:, ankle])  # moved so that the ankle stays where it was
    return type(base)("stand", 30.0, t, r, s)


def test_a_standing_foot_stands_still_on_other_proportions():
    free = make_session("alpha.glb", "gamma.bvh", lock_standing_feet=False)
    locked = make_session("alpha.glb", "gamma.bvh")
    motion = _stepping(free)
    before, _ = _foot_slide(free, motion)
    after, out = _foot_slide(locked, motion)
    assert before[0, 0] < 1e-6 and before[0, 1] > 1e-4  # the source's foot stands, the target's slides
    assert after[0, 1] < 0.35 * before[0, 1]
    assert out["foot_shift"] > 0.0
    # nothing jumps: the ankle moves at most a little faster than the body does
    ankle = out["pos"][:, locked.retargeter.target_chains["LeftLeg"][2]]
    assert np.abs(np.diff(ankle, n=2, axis=0)).max() < 0.01 * locked.retargeter.source_leg * locked.retargeter.translation_scale


def test_a_locked_foot_does_not_snap_the_knee():
    from oneclickretarget.retarget import _ease_knee

    # a nearly straight leg, 1 m long, asked to come 3 cm shorter: exactly that would bend the knee by some 25 degrees
    hip, knee, ankle = np.array([[0.0, 1.0, 0.0]]), np.array([[0.0, 0.5, 0.01]]), np.array([[0.0, 0.0, 0.0]])
    bend = lambda end: np.degrees(np.arccos((0.5002 - np.linalg.norm(end - hip) ** 2) / 0.5002))
    goal = _ease_knee(hip, knee, ankle, ankle + [[0.0, 0.03, 0.0]], 6.0)
    assert abs(bend(goal) - bend(ankle)) < 7.0
    # a bent leg has room and reaches the goal
    knee = np.array([[0.0, 0.7, 0.4]])
    ankle = np.array([[0.0, 0.4, 0.0]])
    goal = _ease_knee(hip, knee, ankle, ankle + [[0.01, 0.0, 0.0]], 6.0)
    assert np.linalg.norm(goal - ankle - [[0.01, 0.0, 0.0]]) < 0.001


def test_a_loop_stays_a_loop_with_locked_feet():
    session = make_session("alpha.glb", "gamma.bvh")
    motion = _stepping(session)  # ends in the pose it starts with
    out = session.retargeter.retarget(motion.t, motion.r, motion.s, motion.fps)
    assert out["foot_shift"] > 0.0
    assert np.abs(np.abs(np.sum(out["r"][0] * out["r"][-1], axis=-1)) - 1.0).max() < 1e-6


def test_floor_match_puts_the_feet_as_close_to_the_floor_as_the_source():
    session = make_session(lock_standing_feet=False)
    retargeter = session.retargeter
    walk = session.source.animations[0]
    out = retargeter.retarget(walk.t, walk.r, walk.s)
    source_gap = (out["source_pos"][:, retargeter.source_feet, 1] - retargeter.source_stand).min(axis=1)
    target_gap = (out["pos"][:, retargeter.target_feet, 1] - retargeter.target_stand).min(axis=1)
    # the frames in which the source stands decide, not its single lowest one: three of four are at or above its height
    standing = source_gap <= source_gap.min() + 0.02 * retargeter.source_leg
    above = target_gap - source_gap * retargeter.translation_scale
    assert np.percentile(above[standing], 25.0) == pytest.approx(0.0, abs=1e-6)
    assert out["floor_shift"] != 0.0
    off = make_session(keep_feet_on_floor=False)
    assert off.retargeter.retarget(walk.t, walk.r, walk.s)["floor_shift"] == 0.0
