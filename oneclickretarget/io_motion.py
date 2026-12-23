"""Reads motion files in the skeleton-motion format shared by the Actorsmith Studio tools (*.motion.npz).

The format (written by Vivo VideoMocap, refined by Lissom Motion Refine):
    names    [J]            joint names, every parent before its children
    parents  [J]            parent index, -1 for the root
    rest     [J, 4, 4]      rest matrices in armature space
    pose     [F, J, 4, 4]   posed matrices in armature space
    obj      [F, 4, 4]      armature space -> world space; the world is Z-up, in metres
    fps      float

A motion file is one skeleton with one animation and no mesh, like a BVH file. Its world is turned from Z-up into
this program's Y-up here; the reference pose is the file's rest pose.
"""
from __future__ import annotations

import os

import numpy as np

from .mathutil import qfrom_matrix
from .skeleton import Animation, Character, Skeleton

REQUIRED = ("names", "parents", "rest", "pose", "obj", "fps")
# Z-up (Blender, the motion format's world) -> Y-up (this program): x stays, z becomes y, y becomes -z
Z_UP_TO_Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


class MotionError(Exception):
    pass


def is_motion_file(path: str) -> bool:
    return path.lower().endswith(".npz")


def _local(matrices: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Global matrices [..., J, 4, 4] -> matrices relative to the parent."""
    out = np.empty_like(matrices)
    for bone, parent in enumerate(parents):
        out[..., bone, :, :] = matrices[..., bone, :, :] if parent < 0 else np.linalg.inv(matrices[..., parent, :, :]) @ matrices[..., bone, :, :]
    return out


def _decompose(matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translations [..., 3], rotations [..., 4] (x, y, z, w) and scales [..., 3] of 4x4 matrices."""
    lead = matrices.shape[:-2]
    flat = matrices.reshape(-1, 4, 4)
    t = flat[:, :3, 3].copy()
    s = np.linalg.norm(flat[:, :3, :3], axis=1)
    flip = np.linalg.det(flat[:, :3, :3]) < 0
    s[flip, 0] *= -1
    rot = flat[:, :3, :3] / np.where(np.abs(s) > 1e-12, s, 1.0)[:, None, :]
    q = np.stack([qfrom_matrix(m) for m in rot])
    return t.reshape(lead + (3,)), q.reshape(lead + (4,)), s.reshape(lead + (3,))


def _continuous(q: np.ndarray) -> np.ndarray:
    """Flip quaternion signs so that each frame is on the same side as the one before ([F, B, 4])."""
    q = q.copy()
    for frame in range(1, len(q)):
        flip = np.sum(q[frame] * q[frame - 1], axis=-1) < 0
        q[frame][flip] *= -1
    return q


def load_motion(path: str) -> Character:
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
    except (OSError, ValueError) as error:
        raise MotionError(f"cannot read {os.path.basename(path)}: {error}") from error
    missing = [key for key in REQUIRED if key not in arrays]
    if missing:
        raise MotionError(f"{os.path.basename(path)} is not a motion file (missing {', '.join(missing)})")
    names = [str(name) for name in arrays["names"]]
    parents = np.asarray(arrays["parents"], dtype=np.int64)
    rest = np.asarray(arrays["rest"], dtype=np.float64)
    pose = np.asarray(arrays["pose"], dtype=np.float64)
    obj = np.asarray(arrays["obj"], dtype=np.float64)
    fps = float(arrays["fps"])
    frames, count = pose.shape[:2]
    if rest.shape != (count, 4, 4) or obj.shape != (frames, 4, 4) or len(names) != count or len(parents) != count:
        raise MotionError(f"{os.path.basename(path)}: names, rest, pose and obj do not agree in size")

    # Into this program's Y-up world. The object transform goes onto the root bones, so the whole path through
    # the world is in the animation; the reference pose is the rest pose where the first frame stands.
    to_world = Z_UP_TO_Y_UP @ obj  # [F, 4, 4]
    global_rest = (Z_UP_TO_Y_UP @ obj[0])[None] @ rest
    global_pose = to_world[:, None] @ pose
    ref_t, ref_r, ref_s = _decompose(_local(global_rest, parents))
    t, r, s = _decompose(_local(global_pose, parents))

    skeleton = Skeleton(names=names, parents=parents, ref_t=ref_t, ref_r=ref_r, ref_s=ref_s)
    name = os.path.basename(path)
    for suffix in (".npz", ".motion"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    character = Character(name=name, path=path, format="motion", skeleton=skeleton)
    character.animations = [Animation(name, fps, t, _continuous(r), s)]
    character.notes.append("Motion file (shared Actorsmith Studio format): Z-up world turned to Y-up.")
    return character
