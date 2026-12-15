"""Skeleton, animation and character data, plus forward kinematics.

Conventions used everywhere in this program:
- Y is up, the character faces +Z and its left side is +X (the glTF convention).
- A bone's parent always has a smaller index than the bone itself.
- "Local" transforms are relative to the parent bone, "global" ones are in the shared world space.
- Files that use another up axis or face the other way are not rewritten: the difference is kept in
  Skeleton.world_rot and applied on top of the root bones, so exported data stays in the file's own space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .mathutil import IDENTITY_QUAT, qmul, qrot, qto_matrix


@dataclass
class Constraint:
    """A helper bone that is driven by another bone of the same skeleton (VRM "node constraint")."""

    kind: str  # 'roll', 'aim' or 'rotation'
    bone: int
    source: int
    axis: np.ndarray  # the roll or aim axis in the bone's own space; unused for 'rotation'
    weight: float = 1.0


@dataclass
class Skeleton:
    names: list[str]
    parents: np.ndarray  # [B] int, -1 for a root
    ref_t: np.ndarray  # [B, 3] local translation in the reference pose
    ref_r: np.ndarray  # [B, 4] local rotation in the reference pose
    ref_s: np.ndarray  # [B, 3] local scale in the reference pose
    world_rot: np.ndarray = field(default_factory=lambda: IDENTITY_QUAT.copy())
    # bones that only mark the tip of their parent (BVH "End Site")
    end_sites: set[int] = field(default_factory=set)
    # helper bones the file says follow other bones (twist, aim); applied after retargeting
    constraints: list[Constraint] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.parents = np.asarray(self.parents, dtype=np.int64)
        self.ref_t = np.asarray(self.ref_t, dtype=np.float64).reshape(-1, 3)
        self.ref_r = np.asarray(self.ref_r, dtype=np.float64).reshape(-1, 4)
        self.ref_s = np.asarray(self.ref_s, dtype=np.float64).reshape(-1, 3)
        self._index = {name: index for index, name in enumerate(self.names)}
        self.children: list[list[int]] = [[] for _ in self.names]
        for bone, parent in enumerate(self.parents):
            if parent >= 0:
                if parent >= bone:
                    raise ValueError("bones must be ordered parents first")
                self.children[parent].append(bone)

    @property
    def num_bones(self) -> int:
        return len(self.names)

    def index(self, name: str | None) -> int:
        """Index of a bone, or -1."""
        if not name:
            return -1
        return self._index.get(name, -1)

    def path_below(self, ancestor: int, bone: int) -> list[int]:
        """Bones from just below ancestor down to bone; empty when bone is not below ancestor."""
        path: list[int] = []
        current = bone
        while current != -1 and current != ancestor:
            path.insert(0, current)
            current = int(self.parents[current])
        return path if current != -1 else []

    def chain_bones(self, start: str, end: str) -> list[int]:
        """Bones from start to end, both included; empty when end is not start or below it."""
        start_index = self.index(start)
        end_index = self.index(end)
        if start_index < 0 or end_index < 0:
            return []
        if start_index == end_index:
            return [start_index]
        below = self.path_below(start_index, end_index)
        return [start_index] + below if below else []


def forward_kinematics(
    skeleton: Skeleton,
    local_r: np.ndarray,
    local_t: np.ndarray | None = None,
    local_s: np.ndarray | None = None,
    use_world: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global positions [..., B, 3], rotations [..., B, 4] and scales [..., B, 3] of every bone.

    local_r may carry leading dimensions (frames). Missing translations and scales come from the reference pose.
    Scale is carried down as a per-axis product, which is exact for uniform scale.
    """
    local_r = np.asarray(local_r, dtype=np.float64)
    lead = local_r.shape[:-2]
    num_bones = skeleton.num_bones
    local_t = skeleton.ref_t if local_t is None else np.asarray(local_t, dtype=np.float64)
    local_s = skeleton.ref_s if local_s is None else np.asarray(local_s, dtype=np.float64)

    gpos = np.empty(lead + (num_bones, 3))
    grot = np.empty(lead + (num_bones, 4))
    gscale = np.empty(lead + (num_bones, 3))
    world_rot = skeleton.world_rot if use_world else IDENTITY_QUAT
    for bone in range(num_bones):
        parent = int(skeleton.parents[bone])
        translation = local_t[..., bone, :]
        if parent < 0:
            grot[..., bone, :] = qmul(world_rot, local_r[..., bone, :])
            gpos[..., bone, :] = qrot(world_rot, translation)
            gscale[..., bone, :] = local_s[..., bone, :]
        else:
            parent_rot = grot[..., parent, :]
            grot[..., bone, :] = qmul(parent_rot, local_r[..., bone, :])
            gpos[..., bone, :] = gpos[..., parent, :] + qrot(parent_rot, gscale[..., parent, :] * translation)
            gscale[..., bone, :] = gscale[..., parent, :] * local_s[..., bone, :]
    return gpos, grot, gscale


def global_matrices(gpos: np.ndarray, grot: np.ndarray, gscale: np.ndarray) -> np.ndarray:
    """4x4 matrices [..., B, 4, 4] from the output of forward_kinematics."""
    matrices = np.zeros(gpos.shape[:-1] + (4, 4))
    matrices[..., :3, :3] = qto_matrix(grot) * gscale[..., None, :]
    matrices[..., :3, 3] = gpos
    matrices[..., 3, 3] = 1.0
    return matrices


@dataclass
class Animation:
    name: str
    fps: float
    t: np.ndarray  # [F, B, 3] local translations
    r: np.ndarray  # [F, B, 4] local rotations
    s: np.ndarray  # [F, B, 3] local scales

    @property
    def num_frames(self) -> int:
        return int(self.r.shape[0])

    @property
    def duration(self) -> float:
        return max(self.num_frames - 1, 0) / self.fps if self.fps > 0 else 0.0


@dataclass
class Mesh:
    """Triangles for display only. Vertices are skinned to bones of the character's skeleton."""

    positions: np.ndarray  # [N, 3] float32, bind pose
    indices: np.ndarray  # [M, 3] uint32
    joints: np.ndarray  # [N, 4] index into bone_indices
    weights: np.ndarray  # [N, 4]
    bone_indices: np.ndarray  # [J] skeleton bone per joint, -1 for "does not move"
    inverse_bind: np.ndarray  # [J, 4, 4]


@dataclass
class Character:
    name: str
    path: str
    format: str  # 'gltf', 'bvh' or 'fbx'
    skeleton: Skeleton
    animations: list[Animation] = field(default_factory=list)
    meshes: list[Mesh] = field(default_factory=list)
    # whatever the exporter of this format needs to write the file back out
    payload: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def remap_animation(animation: Animation, from_skeleton: Skeleton, to_skeleton: Skeleton) -> tuple[Animation, int]:
    """Moves an animation onto another skeleton by bone name. Bones without a partner keep their reference pose.

    Returns the new animation and the number of bones that were matched.
    """
    frames = animation.num_frames
    t = np.broadcast_to(to_skeleton.ref_t, (frames,) + to_skeleton.ref_t.shape).copy()
    r = np.broadcast_to(to_skeleton.ref_r, (frames,) + to_skeleton.ref_r.shape).copy()
    s = np.broadcast_to(to_skeleton.ref_s, (frames,) + to_skeleton.ref_s.shape).copy()
    matched = 0
    for bone, name in enumerate(to_skeleton.names):
        other = from_skeleton.index(name)
        if other < 0:
            continue
        matched += 1
        r[:, bone] = animation.r[:, other]
        s[:, bone] = animation.s[:, other]
        # Translations are taken only where the animation really moves the bone: the two files may be in
        # different units, and a still bone must keep the offset of the skeleton it is played on.
        moved = np.abs(animation.t[:, other] - from_skeleton.ref_t[other]).max() > 1e-6
        if moved:
            ratio = _unit_ratio(from_skeleton, to_skeleton)
            t[:, bone] = animation.t[:, other] * ratio
    return Animation(animation.name, animation.fps, t, r, s), matched


def _unit_ratio(from_skeleton: Skeleton, to_skeleton: Skeleton) -> float:
    """How much longer the bones of to_skeleton are than the same-named bones of from_skeleton."""
    lengths_from = []
    lengths_to = []
    for bone, name in enumerate(to_skeleton.names):
        other = from_skeleton.index(name)
        if other < 0 or to_skeleton.parents[bone] < 0:
            continue
        a = float(np.linalg.norm(from_skeleton.ref_t[other]))
        b = float(np.linalg.norm(to_skeleton.ref_t[bone]))
        if a > 1e-9 and b > 1e-9:
            lengths_from.append(a)
            lengths_to.append(b)
    if not lengths_from:
        return 1.0
    return float(np.sum(lengths_to) / np.sum(lengths_from))
