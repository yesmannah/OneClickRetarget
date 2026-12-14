"""Reads and writes BVH motion capture files.

A BVH file is one skeleton with one animation. Its reference pose is the pose with every rotation at zero.
"End Site" tips become bones of their own (named after their parent with "_end"), because the tip of a hand
or a foot is needed to know which way that bone points.
"""
from __future__ import annotations

import os

import numpy as np

from .mathutil import IDENTITY_QUAT, qfrom_euler, qinv, qmul, qrot, qto_euler_zxy
from .skeleton import Animation, Character, Skeleton, forward_kinematics


class BvhError(Exception):
    pass


def load_bvh(path: str) -> Character:
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        tokens = handle.read().split()
    position = 0

    def take() -> str:
        nonlocal position
        if position >= len(tokens):
            raise BvhError("the file ends unexpectedly")
        position += 1
        return tokens[position - 1]

    if take().upper() != "HIERARCHY":
        raise BvhError("not a BVH file (it does not start with HIERARCHY)")

    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[list[str]] = []
    end_sites: set[int] = set()
    stack: list[int] = []
    used: set[str] = set()

    def add_bone(name: str, is_end: bool) -> int:
        base = name
        counter = 1
        while name in used:
            name = f"{base}_{counter}"
            counter += 1
        used.add(name)
        names.append(name)
        parents.append(stack[-1] if stack else -1)
        offsets.append([0.0, 0.0, 0.0])
        channels.append([])
        if is_end:
            end_sites.add(len(names) - 1)
        return len(names) - 1

    while True:
        token = take()
        upper = token.upper()
        if upper in ("ROOT", "JOINT"):
            # names may contain spaces: everything up to the opening brace
            parts = []
            while tokens[position] != "{":
                parts.append(take())
            bone = add_bone("_".join(parts) or f"joint_{len(names)}", False)
            take()
            stack.append(bone)
        elif upper == "END":
            take()  # "Site"
            take()  # "{"
            bone = add_bone(names[stack[-1]] + "_end", True)
            stack.append(bone)
        elif upper == "OFFSET":
            offsets[stack[-1]] = [float(take()), float(take()), float(take())]
        elif upper == "CHANNELS":
            count = int(take())
            channels[stack[-1]] = [take() for _ in range(count)]
        elif token == "}":
            stack.pop()
        elif upper == "MOTION":
            break
        else:
            raise BvhError(f"unexpected '{token}' in the hierarchy")

    frames = 0
    frame_time = 1.0 / 30.0
    while position < len(tokens):
        token = take().upper()
        if token == "FRAMES:":
            frames = int(take())
        elif token == "FRAME":
            take()  # "Time:"
            frame_time = float(take())
            break
    total_channels = sum(len(item) for item in channels)
    values = np.array(tokens[position : position + frames * total_channels], dtype=np.float64)
    if total_channels == 0 or values.size < frames * total_channels:
        frames = values.size // total_channels if total_channels else 0
    values = values[: frames * total_channels].reshape(frames, total_channels)

    count = len(names)
    skeleton = Skeleton(
        names=names,
        parents=np.array(parents),
        ref_t=np.array(offsets),
        ref_r=np.tile(IDENTITY_QUAT, (count, 1)),
        ref_s=np.ones((count, 3)),
        end_sites=end_sites,
    )

    frames = max(frames, 1)
    t = np.broadcast_to(skeleton.ref_t, (frames, count, 3)).copy()
    r = np.broadcast_to(skeleton.ref_r, (frames, count, 4)).copy()
    s = np.ones((frames, count, 3))
    column = 0
    if values.shape[0] == frames:
        for bone in range(count):
            order = ""
            angle_columns = []
            for channel in channels[bone]:
                kind = channel.lower()
                if kind.endswith("position"):
                    t[:, bone, "xyz".index(kind[0])] = values[:, column]
                elif kind.endswith("rotation"):
                    order += kind[0].upper()
                    angle_columns.append(column)
                column += 1
            if order:
                r[:, bone] = qfrom_euler(values[:, angle_columns], order)

    fps = 1.0 / frame_time if frame_time > 1e-9 else 30.0
    name = os.path.splitext(os.path.basename(path))[0]
    character = Character(name=name, path=path, format="bvh", skeleton=skeleton, payload={"frame_time": frame_time})
    character.animations = [Animation(name, fps, t, r, s)]
    return character


def export_bvh(character: Character, animation: Animation, path: str) -> None:
    """Writes one animation as BVH. Works for any skeleton: reference rotations are folded into the offsets."""
    skeleton = character.skeleton
    count = skeleton.num_bones

    # BVH has no reference rotations: its rest pose is "all rotations zero". So every bone is described by how far
    # it has turned from the reference pose, measured in the file's own space.
    rest_pos, rest_rot, _ = forward_kinematics(skeleton, skeleton.ref_r, use_world=False)
    pos, rot, _ = forward_kinematics(skeleton, animation.r, animation.t, animation.s, use_world=False)
    turned = qmul(rot, qinv(rest_rot))  # [F, B, 4]

    offsets = np.zeros((count, 3))
    local_r = np.empty_like(turned)
    local_t = np.empty_like(pos)
    for bone in range(count):
        parent = int(skeleton.parents[bone])
        if parent < 0:
            offsets[bone] = rest_pos[bone]
            local_r[:, bone] = turned[:, bone]
            local_t[:, bone] = pos[:, bone]
        else:
            offsets[bone] = rest_pos[bone] - rest_pos[parent]
            parent_inverse = qinv(turned[:, parent])
            local_r[:, bone] = qmul(parent_inverse, turned[:, bone])
            local_t[:, bone] = qrot(parent_inverse, pos[:, bone] - pos[:, parent])

    size = float(np.ptp(rest_pos, axis=0).max()) or 1.0
    moves = [skeleton.parents[bone] < 0 or float(np.abs(local_t[:, bone] - offsets[bone]).max()) > 1e-5 * size for bone in range(count)]
    angles = qto_euler_zxy(local_r)  # [F, B, 3] as z, x, y

    lines = ["HIERARCHY"]
    columns: list[np.ndarray] = []

    def write_bone(bone: int, depth: int) -> None:
        indent = "\t" * depth
        is_tip = bone in skeleton.end_sites and not skeleton.children[bone]
        if is_tip:
            lines.append(f"{indent}End Site")
            lines.append(f"{indent}{{")
            lines.append(f"{indent}\tOFFSET {offsets[bone][0]:.6f} {offsets[bone][1]:.6f} {offsets[bone][2]:.6f}")
            lines.append(f"{indent}}}")
            return
        lines.append(f"{indent}{'ROOT' if depth == 0 else 'JOINT'} {skeleton.names[bone].replace(' ', '_')}")
        lines.append(f"{indent}{{")
        lines.append(f"{indent}\tOFFSET {offsets[bone][0]:.6f} {offsets[bone][1]:.6f} {offsets[bone][2]:.6f}")
        if moves[bone]:
            lines.append(f"{indent}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
            columns.append(local_t[:, bone])
        else:
            lines.append(f"{indent}\tCHANNELS 3 Zrotation Xrotation Yrotation")
        columns.append(angles[:, bone])
        if skeleton.children[bone]:
            for child in skeleton.children[bone]:
                write_bone(child, depth + 1)
        else:
            # BVH requires every branch to end in an End Site
            lines.append(f"{indent}\tEnd Site")
            lines.append(f"{indent}\t{{")
            lines.append(f"{indent}\t\tOFFSET 0.000000 0.000000 0.000000")
            lines.append(f"{indent}\t}}")
        lines.append(f"{indent}}}")

    roots = [bone for bone in range(count) if skeleton.parents[bone] < 0]
    if len(roots) != 1:
        raise BvhError("BVH can only hold a skeleton with exactly one root bone")
    write_bone(roots[0], 0)

    table = np.concatenate(columns, axis=1)
    lines.append("MOTION")
    lines.append(f"Frames: {animation.num_frames}")
    lines.append(f"Frame Time: {1.0 / animation.fps:.8f}")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
        handle.write("\n")
        for row in table:
            handle.write(" ".join(f"{value:.6f}" for value in row))
            handle.write("\n")
