"""Generates the sample characters in samples/. Everything is made by this script, so the files are free to share.

  alpha.glb  source. A-pose, metres, Unreal style names, root bone, 5 spine bones, 2 neck bones, fingers,
             twist and IK helper bones. Animations: Walk, Wave, Squat, Stretch (Stretch also moves a bone).
  beta.glb   target. T-pose, centimetres, different names, no root bone, 3 spine bones, 1 neck bone,
             fingers with an extra tip bone, different proportions.
  gamma.bvh  skeleton only, meaningless bone names, 4 spine bones, no fingers, with one animation of its own.

Run:  python tools/make_sample_rigs.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from oneclickretarget.io_bvh import export_bvh  # noqa: E402
from oneclickretarget.io_gltf import export_gltf  # noqa: E402
from oneclickretarget.mathutil import IDENTITY_QUAT, normalize, qfrom_axis_angle, qfrom_matrix, qinv, qmul, qrot, qto_matrix  # noqa: E402
from oneclickretarget.skeleton import Animation, Character, Skeleton, forward_kinematics  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "samples")


def build_skeleton(bones: list[tuple[str, str | None, tuple[float, float, float]]], aim_axis: str | None, scale: float = 1.0) -> Skeleton:
    """bones: (name, parent name, world position). aim_axis 'x' or 'y' points that local axis at the first child."""
    names = [bone[0] for bone in bones]
    index = {name: i for i, name in enumerate(names)}
    parents = np.array([index[bone[1]] if bone[1] else -1 for bone in bones])
    positions = np.array([bone[2] for bone in bones], dtype=np.float64) * scale
    children: list[list[int]] = [[] for _ in bones]
    for bone, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(bone)

    global_rot = np.tile(IDENTITY_QUAT, (len(bones), 1))
    if aim_axis:
        for bone in range(len(bones)):
            if children[bone]:
                direction, ok = normalize(positions[children[bone][0]] - positions[bone])
            elif parents[bone] >= 0:
                direction, ok = normalize(positions[bone] - positions[parents[bone]])
            else:
                ok = False
            if not ok:
                continue
            helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            side, _ = normalize(np.cross(direction, helper))
            third = np.cross(direction, side)
            if aim_axis == "x":
                matrix = np.stack([direction, side, third], axis=1)
            else:
                matrix = np.stack([third, direction, side], axis=1)
            if np.linalg.det(matrix) < 0:
                matrix[:, 2] *= -1.0
            global_rot[bone] = qfrom_matrix(matrix)

    ref_t = np.zeros((len(bones), 3))
    ref_r = np.zeros((len(bones), 4))
    for bone, parent in enumerate(parents):
        if parent < 0:
            ref_t[bone] = positions[bone]
            ref_r[bone] = global_rot[bone]
        else:
            ref_t[bone] = qrot(qinv(global_rot[parent]), positions[bone] - positions[parent])
            ref_r[bone] = qmul(qinv(global_rot[parent]), global_rot[bone])
    return Skeleton(names, parents, ref_t, ref_r, np.ones((len(bones), 3)))


def box_mesh(skeleton: Skeleton, thickness: float, skip: tuple[str, ...] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One box per bone, from the bone to each child, rigidly attached to the bone."""
    positions, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
    vertices, normals, joints, indices = [], [], [], []
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    for bone in range(skeleton.num_bones):
        if any(word in skeleton.names[bone] for word in skip):
            continue
        for child in skeleton.children[bone]:
            if any(word in skeleton.names[child] for word in skip):
                continue
            start, end = positions[bone], positions[child]
            direction, ok = normalize(end - start)
            if not ok:
                continue
            length = float(np.linalg.norm(end - start))
            half = min(thickness, length * 0.22)
            helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            side, _ = normalize(np.cross(direction, helper))
            third = np.cross(direction, side)
            ring = [start + half * (c[0] * side + c[1] * third) for c in corners] + [end + half * 0.8 * (c[0] * side + c[1] * third) for c in corners]
            for face in faces:
                base = len(vertices)
                quad = [ring[i] for i in face]
                normal, _ = normalize(np.cross(quad[1] - quad[0], quad[2] - quad[0]))
                vertices += quad
                normals += [normal] * 4
                joints += [bone] * 4
                indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return np.array(vertices, dtype=np.float32), np.array(normals, dtype=np.float32), np.array(joints, dtype=np.uint16), np.array(indices, dtype=np.uint32)


def gltf_character(name: str, skeleton: Skeleton, thickness: float, colour: tuple[float, float, float], skip: tuple[str, ...] = ()) -> Character:
    """A Character whose payload is a complete glTF document: skeleton, skin, box mesh and material."""
    vertices, normals, joints, indices = box_mesh(skeleton, thickness, skip)
    positions, rotations, _ = forward_kinematics(skeleton, skeleton.ref_r)
    inverse_bind = np.zeros((skeleton.num_bones, 4, 4), dtype=np.float32)
    for bone in range(skeleton.num_bones):
        matrix = np.eye(4)
        matrix[:3, :3] = qto_matrix(rotations[bone])
        matrix[:3, 3] = positions[bone]
        inverse_bind[bone] = np.linalg.inv(matrix).T  # glTF stores matrices column by column

    joints4 = np.zeros((len(vertices), 4), dtype=np.uint16)
    joints4[:, 0] = joints
    weights = np.zeros((len(vertices), 4), dtype=np.float32)
    weights[:, 0] = 1.0

    data = bytearray()
    views = []
    accessors = []

    def add(array: np.ndarray, component: int, kind: str, target: int | None = None, bounds: bool = False) -> int:
        while len(data) % 4:
            data.append(0)
        view = {"buffer": 0, "byteOffset": len(data), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        views.append(view)
        data.extend(array.tobytes())
        accessor = {"bufferView": len(views) - 1, "componentType": component, "count": int(array.shape[0]), "type": kind}
        if bounds:
            accessor["min"] = [float(v) for v in array.min(axis=0)]
            accessor["max"] = [float(v) for v in array.max(axis=0)]
        accessors.append(accessor)
        return len(accessors) - 1

    position_accessor = add(vertices, 5126, "VEC3", 34962, bounds=True)
    normal_accessor = add(normals, 5126, "VEC3", 34962)
    joint_accessor = add(joints4, 5123, "VEC4", 34962)
    weight_accessor = add(weights, 5126, "VEC4", 34962)
    index_accessor = add(indices, 5125, "SCALAR", 34963)
    bind_accessor = add(inverse_bind.reshape(-1, 16), 5126, "MAT4")

    nodes = []
    for bone, bone_name in enumerate(skeleton.names):
        node: dict = {
            "name": bone_name,
            "translation": [float(v) for v in skeleton.ref_t[bone]],
            "rotation": [float(v) for v in skeleton.ref_r[bone]],
        }
        if skeleton.children[bone]:
            node["children"] = list(skeleton.children[bone])
        nodes.append(node)
    mesh_node = len(nodes)
    nodes.append({"name": name + "_mesh", "mesh": 0, "skin": 0})
    roots = [bone for bone in range(skeleton.num_bones) if skeleton.parents[bone] < 0]
    doc = {
        "asset": {"version": "2.0", "generator": "One Click Retarget Standalone sample generator"},
        "scene": 0,
        "scenes": [{"name": name, "nodes": roots + [mesh_node]}],
        "nodes": nodes,
        "skins": [{"joints": list(range(skeleton.num_bones)), "inverseBindMatrices": bind_accessor, "skeleton": roots[0]}],
        "materials": [{"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*colour, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.8}}],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": position_accessor, "NORMAL": normal_accessor, "JOINTS_0": joint_accessor, "WEIGHTS_0": weight_accessor},
                        "indices": index_accessor,
                        "material": 0,
                    }
                ],
            }
        ],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(data)}],
    }
    return Character(name, "", "gltf", skeleton, payload={"doc": doc, "buffers": [bytes(data)], "bone_nodes": list(range(skeleton.num_bones)), "base_dir": ""})


class Animator:
    """Builds an animation from rotations given in world axes: 'turn this bone by so many degrees around X'."""

    def __init__(self, skeleton: Skeleton, name: str, frames: int, fps: float = 30.0) -> None:
        self.skeleton = skeleton
        self.name = name
        self.fps = fps
        self.frames = frames
        self.phase = np.linspace(0.0, 1.0, frames)  # 0..1 over the clip
        self.t = np.broadcast_to(skeleton.ref_t, (frames,) + skeleton.ref_t.shape).copy()
        self.r = np.broadcast_to(skeleton.ref_r, (frames,) + skeleton.ref_r.shape).copy()
        self.s = np.ones((frames, skeleton.num_bones, 3))
        _, self.rest_rot, _ = forward_kinematics(skeleton, skeleton.ref_r)

    def turn(self, bone_name: str, axis: tuple[float, float, float], degrees: np.ndarray) -> None:
        """Turns a bone relative to its parent, around an axis given in the world axes of the reference pose."""
        bone = self.skeleton.index(bone_name)
        assert bone >= 0, bone_name
        axis_array = np.asarray(axis, dtype=np.float64)
        axis_array = axis_array / np.linalg.norm(axis_array)
        half = np.radians(np.broadcast_to(degrees, (self.frames,))) * 0.5
        world = np.concatenate([axis_array[None, :] * np.sin(half)[:, None], np.cos(half)[:, None]], axis=1)
        rest = self.rest_rot[bone]
        self.r[:, bone] = qmul(self.r[:, bone], qmul(qinv(rest), qmul(world, rest)))

    def move(self, bone_name: str, world_offset: np.ndarray) -> None:
        """Moves a bone, the offset given in the world axes of the reference pose."""
        bone = self.skeleton.index(bone_name)
        parent = int(self.skeleton.parents[bone])
        parent_rot = self.rest_rot[parent] if parent >= 0 else IDENTITY_QUAT
        self.t[:, bone] = self.t[:, bone] + qrot(qinv(parent_rot), world_offset)

    def build(self) -> Animation:
        return Animation(self.name, self.fps, self.t, self.r, self.s)


X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def humanoid_animations(skeleton: Skeleton, n: dict[str, str | list[str]], unit: float, with_fingers: bool) -> list[Animation]:
    """The same four clips for any sample skeleton; n maps body parts to that skeleton's bone names."""
    animations = []
    two_pi = 2.0 * np.pi

    def fingers(animator: Animator, side: str, degrees: np.ndarray) -> None:
        if not with_fingers:
            return
        sign = 1.0 if side == "l" else -1.0
        for bone_name in n[f"fingers_{side}"]:
            animator.turn(bone_name, Z, -sign * degrees)

    # Walk: two steps, the root bone (or the pelvis) travels forward
    a = Animator(skeleton, "Walk", 41)
    swing = np.sin(a.phase * two_pi * 2.0)
    for side, sign in (("l", 1.0), ("r", -1.0)):
        a.turn(n[f"thigh_{side}"], X, -28.0 * sign * swing)
        a.turn(n[f"calf_{side}"], X, 30.0 + 28.0 * sign * np.cos(a.phase * two_pi * 2.0))
        a.turn(n[f"foot_{side}"], X, -10.0 * sign * swing)
        a.turn(n[f"upperarm_{side}"], X, 22.0 * sign * swing)
        a.turn(n[f"lowerarm_{side}"], X, -15.0 - 10.0 * sign * swing)
    for bone_name in n["spine"]:
        a.turn(bone_name, Y, 4.0 * swing)
    a.turn(n["head"], Y, -8.0 * swing)
    a.move(n["pelvis"], np.stack([np.zeros(a.frames), -0.03 * unit * np.abs(swing), np.zeros(a.frames)], axis=1))
    travel = np.stack([np.zeros(a.frames), np.zeros(a.frames), 1.4 * unit * a.phase], axis=1)
    a.move(n.get("root") or n["pelvis"], travel)
    animations.append(a.build())

    # Wave: right arm up, forearm waving, body leaning, head turning
    a = Animator(skeleton, "Wave", 61)
    ease = np.sin(np.clip(a.phase * 4.0, 0.0, 1.0) * np.pi * 0.5) * np.sin(np.clip((1.0 - a.phase) * 4.0, 0.0, 1.0) * np.pi * 0.5)
    a.turn(n["clavicle_r"], Z, -15.0 * ease)
    a.turn(n["upperarm_r"], Z, -95.0 * ease)
    a.turn(n["lowerarm_r"], Z, (-40.0 + 30.0 * np.sin(a.phase * two_pi * 4.0)) * ease)
    a.turn(n["hand_r"], Z, 15.0 * np.sin(a.phase * two_pi * 4.0 + 0.6) * ease)
    for bone_name in n["spine"]:
        a.turn(bone_name, Z, 3.0 * ease)
        a.turn(bone_name, Y, 2.0 * ease)
    for bone_name in n["neck"]:
        a.turn(bone_name, Y, -12.0 * ease)
    a.turn(n["head"], Y, -15.0 * ease)
    a.turn(n["head"], X, -8.0 * ease)
    fingers(a, "r", -20.0 * ease)
    a.turn(n["upperarm_l"], X, 8.0 * np.sin(a.phase * two_pi))
    animations.append(a.build())

    # Squat: deep knee bend with the back leaning forward and the arms coming up
    a = Animator(skeleton, "Squat", 61)
    down = 0.5 - 0.5 * np.cos(a.phase * two_pi)
    for side, sign in (("l", 1.0), ("r", -1.0)):
        a.turn(n[f"thigh_{side}"], X, -75.0 * down)
        a.turn(n[f"thigh_{side}"], Z, 8.0 * sign * down)
        a.turn(n[f"calf_{side}"], X, 115.0 * down)
        a.turn(n[f"foot_{side}"], X, -40.0 * down)
        a.turn(n[f"upperarm_{side}"], X, -70.0 * down)
        a.turn(n[f"lowerarm_{side}"], X, -25.0 * down)
        fingers(a, side, 55.0 * down)
    a.turn(n["pelvis"], X, 12.0 * down)
    for bone_name in n["spine"]:
        a.turn(bone_name, X, 7.0 * down)
    for bone_name in n["neck"]:
        a.turn(bone_name, X, -8.0 * down)
    a.turn(n["head"], X, -10.0 * down)
    a.move(n["pelvis"], np.stack([np.zeros(a.frames), -0.33 * unit * down, 0.05 * unit * down], axis=1))
    animations.append(a.build())

    # Stretch: a side bend, and the left forearm bone is also moved (not only rotated).
    # Copying rotations alone cannot follow that, which is what the per-frame direction pass is for.
    a = Animator(skeleton, "Stretch", 61)
    wave = np.sin(a.phase * two_pi)
    for bone_name in n["spine"]:
        a.turn(bone_name, Z, 6.0 * wave)
    a.turn(n["upperarm_l"], Z, 50.0 * np.abs(wave))
    a.turn(n["upperarm_r"], Z, -50.0 * np.abs(wave))
    a.turn(n["lowerarm_l"], Y, 35.0 * wave)
    a.turn(n["lowerarm_r"], Y, -35.0 * wave)
    a.turn(n["head"], Z, -10.0 * wave)
    a.move(n["lowerarm_l"], np.stack([np.zeros(a.frames), 0.03 * unit * wave, 0.02 * unit * wave], axis=1))
    animations.append(a.build())
    return animations


def make_alpha() -> Character:
    b: list[tuple[str, str | None, tuple[float, float, float]]] = [
        ("root", None, (0, 0, 0)),
        ("pelvis", "root", (0, 0.95, 0)),
        ("spine_01", "pelvis", (0, 1.02, 0)),
        ("spine_02", "spine_01", (0, 1.10, 0.01)),
        ("spine_03", "spine_02", (0, 1.19, 0.015)),
        ("spine_04", "spine_03", (0, 1.28, 0.01)),
        ("spine_05", "spine_04", (0, 1.37, 0)),
        ("neck_01", "spine_05", (0, 1.47, 0)),
        ("neck_02", "neck_01", (0, 1.52, 0.01)),
        ("head", "neck_02", (0, 1.57, 0.015)),
        ("head_top", "head", (0, 1.75, 0.02)),
    ]
    fingers = {"thumb": (0.02, 0.035, 0.6), "index": (0.085, 0.03, 0.15), "middle": (0.09, 0.008, 0.0), "ring": (0.085, -0.014, -0.12), "pinky": (0.075, -0.034, -0.25)}
    for side, sx in (("l", 1.0), ("r", -1.0)):
        down = np.array([sx * np.cos(np.radians(45.0)), -np.sin(np.radians(45.0)), 0.0])  # A-pose: arms 45 degrees down
        forward = np.array([0.0, 0.0, 1.0])
        upper = np.array([sx * 0.17, 1.42, 0.0])
        lower = upper + 0.27 * down
        hand = lower + 0.25 * down
        b += [
            (f"clavicle_{side}", "spine_05", (sx * 0.03, 1.42, 0.0)),
            (f"upperarm_{side}", f"clavicle_{side}", tuple(upper)),
            (f"upperarm_twist_01_{side}", f"upperarm_{side}", tuple(upper + 0.13 * down)),
            (f"lowerarm_{side}", f"upperarm_{side}", tuple(lower)),
            (f"lowerarm_twist_01_{side}", f"lowerarm_{side}", tuple(lower + 0.12 * down)),
            (f"hand_{side}", f"lowerarm_{side}", tuple(hand)),
        ]
        for finger, (along, across, splay) in fingers.items():
            base = hand + along * down + across * forward
            direction, _ = normalize(down + splay * forward)
            parent = f"hand_{side}"
            for joint, reach in enumerate((0.0, 0.035, 0.062), start=1):
                bone_name = f"{finger}_{joint:02d}_{side}"
                b.append((bone_name, parent, tuple(base + reach * direction)))
                parent = bone_name
        b += [
            (f"thigh_{side}", "pelvis", (sx * 0.09, 0.92, 0.0)),
            (f"thigh_twist_01_{side}", f"thigh_{side}", (sx * 0.09, 0.72, 0.005)),
            (f"calf_{side}", f"thigh_{side}", (sx * 0.09, 0.50, 0.01)),
            (f"foot_{side}", f"calf_{side}", (sx * 0.09, 0.08, -0.01)),
            (f"ball_{side}", f"foot_{side}", (sx * 0.09, 0.01, 0.12)),
        ]
    b += [("ik_foot_root", "root", (0, 0, 0)), ("ik_foot_l", "ik_foot_root", (0.09, 0.08, -0.01)), ("ik_foot_r", "ik_foot_root", (-0.09, 0.08, -0.01))]
    # sort so parents come first (they already do) and build
    skeleton = build_skeleton(b, aim_axis="x")
    character = gltf_character("alpha", skeleton, 0.045, (0.85, 0.5, 0.2), skip=("ik_", "twist"))
    names: dict = {"root": "root", "pelvis": "pelvis", "spine": [f"spine_0{i}" for i in range(1, 6)], "neck": ["neck_01", "neck_02"], "head": "head"}
    for side in ("l", "r"):
        for part in ("clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot"):
            names[f"{part}_{side}"] = f"{part}_{side}"
        names[f"fingers_{side}"] = [f"{finger}_{joint:02d}_{side}" for finger in fingers if finger != "thumb" for joint in (1, 2, 3)]
    character.animations = humanoid_animations(skeleton, names, 1.0, True)
    return character


def make_beta() -> Character:
    b: list[tuple[str, str | None, tuple[float, float, float]]] = [
        ("Hips", None, (0, 104, 0)),
        ("Spine", "Hips", (0, 114, 0)),
        ("Spine1", "Spine", (0, 128, 1)),
        ("Spine2", "Spine1", (0, 143, 0)),
        ("Neck", "Spine2", (0, 158, 0)),
        ("Head", "Neck", (0, 168, 1)),
        ("HeadTop_End", "Head", (0, 188, 1)),
    ]
    fingers = {"Thumb": (2.0, 3.0, 0.7), "Index": (8.0, 2.6, 0.1), "Middle": (8.4, 0.6, 0.0), "Ring": (8.0, -1.3, -0.08), "Pinky": (7.2, -3.0, -0.16)}
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        out = np.array([sx, 0.0, 0.0])  # T-pose
        forward = np.array([0.0, 0.0, 1.0])
        upper = np.array([sx * 16.0, 151.0, 0.0])
        lower = upper + 23.0 * out
        hand = lower + 21.0 * out
        b += [
            (f"{side}Shoulder", "Spine2", (sx * 5.0, 150.0, 0.0)),
            (f"{side}Arm", f"{side}Shoulder", tuple(upper)),
            (f"{side}ForeArm", f"{side}Arm", tuple(lower)),
            (f"{side}Hand", f"{side}ForeArm", tuple(hand)),
        ]
        for finger, (along, across, splay) in fingers.items():
            base = hand + along * out + across * forward
            direction, _ = normalize(out + splay * forward)
            parent = f"{side}Hand"
            for joint, reach in enumerate((0.0, 3.4, 6.1, 7.6), start=1):
                bone_name = f"{side}Hand{finger}{joint}"
                b.append((bone_name, parent, tuple(base + reach * direction)))
                parent = bone_name
        b += [
            (f"{side}UpLeg", "Hips", (sx * 10.0, 99.0, 0.0)),
            (f"{side}Leg", f"{side}UpLeg", (sx * 10.0, 52.0, 1.0)),
            (f"{side}Foot", f"{side}Leg", (sx * 10.0, 9.0, -2.0)),
            (f"{side}ToeBase", f"{side}Foot", (sx * 10.0, 1.5, 12.0)),
            (f"{side}Toe_End", f"{side}ToeBase", (sx * 10.0, 1.5, 19.0)),
        ]
    skeleton = build_skeleton(b, aim_axis="y")
    return gltf_character("beta", skeleton, 4.0, (0.25, 0.5, 0.9))


def make_gamma() -> Character:
    # (label used only here, parent label, position); the file itself gets meaningless names
    b = [
        ("hip", None, (0, 36, 0)),
        ("s1", "hip", (0, 40, 0)),
        ("s2", "s1", (0, 44.5, 0.3)),
        ("s3", "s2", (0, 49, 0.3)),
        ("s4", "s3", (0, 53.5, 0)),
        ("neck", "s4", (0, 58, 0)),
        ("head", "neck", (0, 61, 0.4)),
        ("head_tip", "head", (0, 68, 0.4)),
    ]
    for side, sx in (("l", 1.0), ("r", -1.0)):
        b += [
            (f"clav_{side}", "s4", (sx * 1.2, 56, 0)),
            (f"upper_{side}", f"clav_{side}", (sx * 6.5, 56, 0)),
            (f"fore_{side}", f"upper_{side}", (sx * 17.5, 56, 0)),
            (f"hand_{side}", f"fore_{side}", (sx * 27.5, 56, 0)),
            (f"hand_tip_{side}", f"hand_{side}", (sx * 31.0, 56, 0)),
            (f"thigh_{side}", "hip", (sx * 3.6, 34.5, 0)),
            (f"shin_{side}", f"thigh_{side}", (sx * 3.6, 18.5, 0.4)),
            (f"foot_{side}", f"shin_{side}", (sx * 3.6, 3.0, -0.6)),
            (f"toe_{side}", f"foot_{side}", (sx * 3.6, 0.5, 4.5)),
            (f"toe_tip_{side}", f"toe_{side}", (sx * 3.6, 0.5, 7.0)),
        ]
    # parents first, in the order a BVH file is written
    labels = [bone[0] for bone in b]
    order: list[int] = []

    def visit(index: int) -> None:
        order.append(index)
        for other, bone in enumerate(b):
            if bone[1] == labels[index]:
                visit(other)

    visit(0)
    b = [b[index] for index in order]
    file_name = {bone[0]: f"node_{index:02d}" for index, bone in enumerate(b)}
    skeleton = build_skeleton([(file_name[bone[0]], file_name[bone[1]] if bone[1] else None, bone[2]) for bone in b], aim_axis=None)
    skeleton.end_sites = {index for index, bone in enumerate(b) if bone[0].endswith(("_tip", "_tip_l", "_tip_r"))}
    character = Character("gamma", "", "bvh", skeleton)
    names: dict = {"pelvis": file_name["hip"], "spine": [file_name[f"s{i}"] for i in range(1, 5)], "neck": [file_name["neck"]], "head": file_name["head"]}
    for side in ("l", "r"):
        for part, label in (("clavicle", "clav"), ("upperarm", "upper"), ("lowerarm", "fore"), ("hand", "hand"), ("thigh", "thigh"), ("calf", "shin"), ("foot", "foot")):
            names[f"{part}_{side}"] = file_name[f"{label}_{side}"]
    clips = humanoid_animations(skeleton, names, 39.0, False)
    walk = clips[0]
    walk.name = "gamma"
    character.animations = [walk]
    return character


def main() -> None:
    os.makedirs(SAMPLES, exist_ok=True)
    alpha = make_alpha()
    export_gltf(alpha, alpha.animations, os.path.join(SAMPLES, "alpha.glb"))
    beta = make_beta()
    export_gltf(beta, [], os.path.join(SAMPLES, "beta.glb"))
    gamma = make_gamma()
    export_bvh(gamma, gamma.animations[0], os.path.join(SAMPLES, "gamma.bvh"))
    for character in (alpha, beta, gamma):
        print(f"{character.name}: {character.skeleton.num_bones} bones, {len(character.animations)} animations")


if __name__ == "__main__":
    main()
