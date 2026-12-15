"""Reading and writing files, and the whole export with verification on the files read back."""
import os

import numpy as np
import pytest

from conftest import sample
from oneclickretarget.formats import load_character, safe_file_name
from oneclickretarget.io_bvh import export_bvh, load_bvh
from oneclickretarget.io_gltf import export_gltf, load_gltf
from oneclickretarget.mathutil import qangle
from oneclickretarget.session import Session, add_animation_file
from oneclickretarget.skeleton import forward_kinematics


def test_gltf_reads_skeleton_mesh_and_animations():
    alpha = load_character(sample("alpha.glb"))
    assert alpha.skeleton.num_bones == 66  # the mesh node is not a bone
    assert [animation.name for animation in alpha.animations] == ["Walk", "Wave", "Squat", "Stretch"]
    assert alpha.animations[0].num_frames == 41 and alpha.animations[0].fps == 30
    assert len(alpha.meshes) == 1 and alpha.meshes[0].indices.shape[1] == 3
    assert np.allclose(alpha.meshes[0].weights.sum(axis=1), 1.0)


def test_gltf_round_trip(tmp_path):
    alpha = load_character(sample("alpha.glb"))
    path = str(tmp_path / "copy.glb")
    export_gltf(alpha, alpha.animations[1:3], path)
    again = load_gltf(path)
    assert again.skeleton.names == alpha.skeleton.names
    assert [animation.name for animation in again.animations] == ["Wave", "Squat"]
    for before, after in zip(alpha.animations[1:3], again.animations):
        assert after.num_frames == before.num_frames
        assert qangle(before.r, after.r).max() < 1e-3
        assert np.allclose(before.t, after.t, atol=1e-5)
    assert len(again.meshes) == 1  # the mesh is still in the file

    text_path = str(tmp_path / "copy.gltf")
    export_gltf(alpha, alpha.animations[:1], text_path)
    assert os.path.isfile(str(tmp_path / "copy.bin"))
    assert load_gltf(text_path).animations[0].num_frames == 41


def test_bvh_round_trip(tmp_path):
    gamma = load_character(sample("gamma.bvh"))
    assert gamma.skeleton.num_bones == 28 and len(gamma.skeleton.end_sites) == 5
    path = str(tmp_path / "copy.bvh")
    export_bvh(gamma, gamma.animations[0], path)
    again = load_bvh(path)
    assert again.skeleton.names == gamma.skeleton.names
    before = forward_kinematics(gamma.skeleton, gamma.animations[0].r, gamma.animations[0].t)[0]
    after = forward_kinematics(again.skeleton, again.animations[0].r, again.animations[0].t)[0]
    assert np.allclose(before, after, atol=1e-3)


def test_bvh_from_a_skeleton_with_reference_rotations(tmp_path):
    """alpha's bones have rotations in their reference pose; BVH has no such thing, so they are folded in."""
    alpha = load_character(sample("alpha.glb"))
    squat = alpha.animations[2]
    path = str(tmp_path / "alpha_squat.bvh")
    export_bvh(alpha, squat, path)
    again = load_bvh(path)
    before = forward_kinematics(alpha.skeleton, squat.r, squat.t)[0]
    after = forward_kinematics(again.skeleton, again.animations[0].r, again.animations[0].t)[0]
    for bone, name in enumerate(alpha.skeleton.names):
        assert np.allclose(before[:, bone], after[:, again.skeleton.index(name)], atol=1e-4), name


def test_z_up_file_is_stood_upright(tmp_path):
    gamma = load_character(sample("gamma.bvh"))
    # write the same skeleton lying in Z-up space: (x, y, z) -> (x, -z, y)
    skeleton = gamma.skeleton
    skeleton.ref_t = skeleton.ref_t[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    animation = gamma.animations[0]
    animation.t = np.broadcast_to(skeleton.ref_t, animation.t.shape).copy()
    animation.r[:] = [0, 0, 0, 1]
    path = str(tmp_path / "z_up.bvh")
    export_bvh(gamma, animation, path)
    loaded = load_character(path)
    assert any("Z as its up axis" in note for note in loaded.notes)
    positions, _, _ = forward_kinematics(loaded.skeleton, loaded.skeleton.ref_r)
    assert np.ptp(positions[:, 1]) > np.ptp(positions[:, 2]) * 3


@pytest.mark.parametrize("target,write_format,chains", [("beta.glb", "glb", 19), ("gamma.bvh", "bvh", 9), ("beta.glb", "bvh", 19), ("gamma.bvh", "glb", 9)])
def test_export_and_verify_on_the_written_files(tmp_path, target, write_format, chains):
    session = Session()
    session.source = load_character(sample("alpha.glb"))
    session.target = load_character(sample(target))
    session.options.prefix = "new_"
    report = session.export(session.source.animations, str(tmp_path), write_format)
    assert report.success
    assert sorted(os.path.basename(path) for path in report.exported_files) == sorted(f"new_{name}_RTG.{write_format}" for name in ("Walk", "Wave", "Squat", "Stretch"))
    assert all(os.path.isfile(path) for path in report.exported_files)
    assert report.verified_on == "measured on the files read back from disk"
    assert report.num_verified_animations == 4 and len(report.chain_errors) == chains
    # BVH stores angles as text with 6 decimals, glTF as 32 bit floats: both far below the tolerance
    assert report.max_error_degrees < 0.02
    assert report.within_tolerance
    text = report.to_string(1.0)
    assert "VERDICT: every measured chain follows the source within the tolerance." in text and "(ends)" in text


def test_add_animation_file():
    gamma = load_character(sample("gamma.bvh"))
    notes = add_animation_file(gamma, sample("gamma.bvh"))
    assert len(gamma.animations) == 2 and gamma.animations[1].name == "gamma_2" and "28 bones matched" in notes[0]
    notes = add_animation_file(gamma, sample("alpha.glb"))
    assert len(gamma.animations) == 2 and all("skipped" in note for note in notes)


def test_safe_file_name():
    assert safe_file_name('Armature|Walk: "fast"') == "Armature_Walk_ _fast_"
    assert safe_file_name("...") == "animation"


def test_overwrite_existing_off_writes_numbered_copies(tmp_path):
    session = Session()
    session.source = load_character(sample("alpha.glb"))
    session.target = load_character(sample("beta.glb"))
    session.options.overwrite_existing = False
    walk = session.source.animations[:1]
    for _ in range(3):
        report = session.export(walk, str(tmp_path))
        assert report.success and report.within_tolerance
    assert sorted(os.listdir(tmp_path)) == ["Walk_RTG.glb", "Walk_RTG_1.glb", "Walk_RTG_2.glb"]
    session.options.overwrite_existing = True
    session.export(walk, str(tmp_path))
    assert len(os.listdir(tmp_path)) == 3


def test_command_line_takes_add_more_than_once():
    from oneclickretarget.cli import build_parser

    arguments = build_parser().parse_args(["a.glb", "b.glb", "--add", "one.fbx", "--add", "two.fbx", "three.fbx"])
    assert arguments.add == ["one.fbx", "two.fbx", "three.fbx"]


def _bind_error(character) -> float:
    """How far the mesh is from its bones in the reference pose (0 when they fit)."""
    from oneclickretarget.skeleton import global_matrices

    skeleton = character.skeleton
    matrices = global_matrices(*forward_kinematics(skeleton, skeleton.ref_r))
    mesh = character.meshes[0]
    return float(np.abs(matrices[mesh.bone_indices] @ mesh.inverse_bind - np.eye(4)).max())


def test_reference_pose_lying_down_under_a_standing_mesh_is_stood_upright(tmp_path):
    """Some FBX files come out of Blender with the skeleton's rest pose on its back and the mesh upright."""
    from oneclickretarget import formats
    from oneclickretarget.mathutil import qfrom_axis_angle, qmul, qrot

    character = load_gltf(sample("alpha.glb"))
    skeleton = character.skeleton
    standing, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
    lie_down = qfrom_axis_angle([1.0, 0.0, 0.0], 90.0)
    lying = np.eye(4)
    lying[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    # the file: bones and bind matrices lie down together, the vertices stay where they were
    skeleton.ref_r[0] = qmul(lie_down, skeleton.ref_r[0])
    skeleton.ref_t[0] = qrot(lie_down, skeleton.ref_t[0])
    mesh = character.meshes[0]
    mesh.inverse_bind = mesh.inverse_bind @ np.linalg.inv(lying)
    doc, buffers = character.payload["doc"], character.payload["buffers"]
    node = doc["nodes"][character.payload["bone_nodes"][0]]
    node["rotation"] = [float(v) for v in skeleton.ref_r[0]]
    node["translation"] = [float(v) for v in skeleton.ref_t[0]]
    raw = np.ascontiguousarray(mesh.inverse_bind.transpose(0, 2, 1), dtype="<f4").tobytes()
    buffers.append(raw)
    doc["bufferViews"].append({"buffer": len(buffers) - 1, "byteOffset": 0, "byteLength": len(raw)})
    doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(mesh.inverse_bind), "type": "MAT4"})
    doc["skins"][0]["inverseBindMatrices"] = len(doc["accessors"]) - 1
    assert _bind_error(character) < 1e-4  # fits at rest, but the bones are not where the vertices are

    formats._fix_up_axis(character)
    assert any("stood upright to fit the mesh" in note for note in character.notes)
    assert np.allclose(skeleton.world_rot, [0, 0, 0, 1])
    fixed, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
    assert np.allclose(fixed, standing, atol=1e-5)
    assert _bind_error(character) < 1e-4

    # and the saved file is right as well
    path = str(tmp_path / "fixed.glb")
    export_gltf(character, character.animations[:1], path)
    again = load_character(path)
    assert not any("upright" in note for note in again.notes)
    assert _bind_error(again) < 1e-4
    assert np.allclose(forward_kinematics(again.skeleton, again.skeleton.ref_r)[0], standing, atol=1e-5)


def test_skeleton_and_mesh_both_z_up_keep_the_files_axes():
    from oneclickretarget import formats
    from oneclickretarget.mathutil import qfrom_axis_angle, qmul, qrot

    character = load_gltf(sample("alpha.glb"))
    skeleton = character.skeleton
    lie_down = qfrom_axis_angle([1.0, 0.0, 0.0], 90.0)
    lying = np.eye(4)
    lying[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    skeleton.ref_r[0] = qmul(lie_down, skeleton.ref_r[0])
    skeleton.ref_t[0] = qrot(lie_down, skeleton.ref_t[0])
    mesh = character.meshes[0]
    mesh.inverse_bind = mesh.inverse_bind @ np.linalg.inv(lying)
    mesh.positions = (mesh.positions.astype(np.float64) @ lying[:3, :3].T).astype(np.float32)
    formats._fix_up_axis(character)
    assert any("uses Z as its up axis" in note for note in character.notes)
    assert not np.allclose(skeleton.world_rot, [0, 0, 0, 1])


def test_export_reports_every_step(tmp_path):
    session = Session()
    session.source = load_character(sample("alpha.glb"))
    session.target = load_character(sample("beta.glb"))
    assert session.build()
    seen = []
    report = session.export(session.source.animations[:2], str(tmp_path), "glb", lambda done, total, text: seen.append((done, total, text)))
    assert report.success
    assert [done for done, _, _ in seen] == [0, 1, 2, 3, 4, 5, 6] and {total for _, total, _ in seen} == {6}
    assert seen[0][2] == "Retargeting 'Walk'..." and seen[1][2].startswith("Writing 'Walk") and seen[4][2].startswith("Checking ")


def test_target_transform_is_saved_on_the_root(tmp_path):
    """Moved, turned and scaled as a whole: every bone of the saved file sits where the transform puts it."""
    from oneclickretarget.session import Session
    from oneclickretarget.skeleton import forward_kinematics
    from oneclickretarget.mathutil import qfrom_euler, qrot

    def positions(folder, **options):
        session = Session()
        session.source = load_character(sample("alpha.glb"))
        session.target = load_character(sample("beta.glb"))
        for key, value in options.items():
            setattr(session.options, key, value)
        report = session.export(session.source.animations[:1], str(folder))
        assert report.success and report.max_error_degrees < 0.01, report.to_string(1.0)
        assert 0.0 <= report.body_orientation_degrees < 30.0
        saved = load_character(report.exported_files[0])
        saved.skeleton.world_rot = session.target.skeleton.world_rot
        animation = saved.animations[0]
        pos, _, _ = forward_kinematics(saved.skeleton, animation.r, animation.t, animation.s)
        rest, _, _ = forward_kinematics(session.target.skeleton, session.target.skeleton.ref_r)
        return pos, rest[session.retargeter.target_pelvis, 0]

    plain, pivot_x = positions(tmp_path / "plain")
    location, rotation, scale = (0.5, 0.1, -2.0), (0.0, 90.0, 0.0), 1.5
    moved, _ = positions(tmp_path / "moved", apply_target_transform=True, target_location=location, target_rotation=rotation, target_scale=scale)
    pivot = np.array([pivot_x, 0.0, 0.0])
    turn = qfrom_euler(np.array(rotation)[[1, 0, 2]], "YXZ")
    expected = qrot(turn, scale * (plain - pivot)) + pivot + np.array(location)
    assert np.abs(moved - expected).max() < 1e-4
    assert np.abs(moved - plain).max() > 1.0  # and it really is somewhere else

    # switched off: the numbers are ignored
    off, _ = positions(tmp_path / "off", apply_target_transform=False, target_location=location, target_rotation=rotation, target_scale=scale)
    assert np.abs(off - plain).max() < 1e-6


def test_target_transform_is_checked_on_the_saved_file(tmp_path):
    from oneclickretarget.session import Session

    for write_format in ("glb", "bvh"):
        session = Session()
        session.source = load_character(sample("alpha.glb"))
        session.target = load_character(sample("beta.glb"))
        session.options.apply_target_transform = True
        session.options.target_location = (10.0, 0.0, 5.0)
        session.options.target_rotation = (0.0, -45.0, 0.0)
        session.options.target_scale = 2.0
        report = session.export(session.source.animations[:1], str(tmp_path / write_format), write_format)
        text = report.to_string(1.0)
        assert report.success and report.transform_ok, text
        assert "every bone is where it should be" in text
        assert ("BVH has no scale" in text) == (write_format == "bvh")
        assert report.max_error_degrees < 0.01, text
