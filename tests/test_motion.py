"""The shared Actorsmith Studio motion format (*.motion.npz) as a source."""
import numpy as np

from oneclickretarget.formats import load_character
from oneclickretarget.io_motion import Z_UP_TO_Y_UP
from oneclickretarget.skeleton import forward_kinematics


def _rot_z(deg):
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def test_motion_file_reads_as_the_file_poses_it(tmp_path):
    names = ["pelvis", "spine", "head"]
    parents = [-1, 0, 1]
    rest = np.tile(np.eye(4), (3, 1, 1))
    rest[:, :3, 3] = [[0, 1, 0], [0, 1.3, 0], [0, 1.7, 0]]  # Y-up armature, as Vivo writes it
    frames = 5
    pose = np.tile(rest, (frames, 1, 1, 1))
    for f in range(frames):
        turn = _rot_z(10 * f)
        pose[f, 1] = pose[f, 0] @ np.linalg.inv(rest[0]) @ rest[1] @ np.linalg.inv(rest[1]) @ turn @ rest[1]
        pose[f, 2] = pose[f, 1] @ np.linalg.inv(rest[1]) @ rest[2]
        pose[f, :, 0, 3] += 0.1 * f  # walks along x
    obj = np.tile(np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]), (frames, 1, 1))  # Y-up -> Z-up
    path = tmp_path / "walk.motion.npz"
    np.savez(path, names=np.array(names), parents=np.array(parents), rest=rest, pose=pose, obj=obj, fps=30.0)

    character = load_character(str(path))
    assert character.format == "motion"
    assert character.name == "walk"
    animation = character.animations[0]
    assert animation.num_frames == frames and animation.fps == 30.0
    positions, _, _ = forward_kinematics(character.skeleton, animation.r, animation.t, animation.s)
    expected = (Z_UP_TO_Y_UP @ obj[:, None] @ pose)[..., :3, 3]
    assert np.abs(positions - expected).max() < 1e-9
    # the world was Y-up to begin with, so reading it back gives the file's own Y-up positions
    assert np.abs(positions - pose[..., :3, 3]).max() < 1e-9
