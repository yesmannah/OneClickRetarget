"""Loads and saves characters, whatever the file format."""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .io_bvh import export_bvh, load_bvh
from .io_fbx import fbx_to_glb, glb_to_fbx
from .io_gltf import _read_accessor as read_accessor
from .io_gltf import export_gltf, load_gltf
from .io_motion import is_motion_file, load_motion
from .mathutil import qfrom_axis_angle, qmul, qrot, qto_matrix
from .skeleton import Animation, Character, forward_kinematics

READ_EXTENSIONS = (".glb", ".gltf", ".vrm", ".bvh", ".fbx", ".npz")
WRITE_FORMATS = ("glb", "bvh", "fbx")
FILE_FILTER = "Characters and animations (*.glb *.gltf *.vrm *.bvh *.fbx *.motion.npz);;All files (*)"


class FormatError(Exception):
    pass


def load_character(path: str) -> Character:
    extension = os.path.splitext(path)[1].lower()
    if extension in (".glb", ".gltf", ".vrm"):  # a VRM file is a GLB file with extra data
        character = load_gltf(path)
    elif extension == ".bvh":
        character = load_bvh(path)
    elif is_motion_file(path):  # *.motion.npz, the format the Actorsmith Studio tools share
        character = load_motion(path)
    elif extension == ".fbx":
        character = load_gltf(fbx_to_glb(path))
        character.path = path
        character.name = os.path.splitext(os.path.basename(path))[0]
        character.format = "fbx"
        if len(character.animations) == 1:
            # an FBX take is usually called something like "Armature|Take 001|BaseLayer": the file name says more
            character.animations[0].name = character.name
        character.notes.append("FBX file: converted to glTF first.")
    else:
        raise FormatError(f"'{extension}' files are not supported. Use .glb, .gltf, .vrm, .bvh, .fbx or .motion.npz.")
    _fix_up_axis(character)
    return character


def _fix_up_axis(character: Character) -> None:
    """The program works with Y up. A character that is tallest along Z was saved with Z up and is stood upright."""
    skeleton = character.skeleton
    positions, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
    extent = np.ptp(positions, axis=0)
    if extent[2] <= extent[1] * 1.3:
        return
    upright = qfrom_axis_angle([1.0, 0.0, 0.0], -90.0)
    if _mesh_stands_while_skeleton_lies(character, upright):
        _stand_reference_pose_upright(character, upright)
        character.notes.append(
            "The reference pose of the skeleton lies on its back while the mesh stands upright (the bind pose stored in the file "
            "does not match its bones): the reference pose was stood upright to fit the mesh."
        )
    else:
        skeleton.world_rot = upright
        character.notes.append("The file uses Z as its up axis: the character was stood upright for retargeting (the file's own axes are kept when saving).")


def _mesh_stands_while_skeleton_lies(character: Character, upright: np.ndarray) -> bool:
    """True when the mesh fits the skeleton only after the skeleton alone has been stood upright.

    Each vertex is compared with the bind position of the bone it follows most, once as the file has it and once with
    the bones turned upright. Some FBX files carry a bind pose that disagrees with their own bones by exactly that turn.
    """
    turn = qto_matrix(upright)
    as_is = 0.0
    turned = 0.0
    for mesh in character.meshes:
        if len(mesh.bone_indices) < 2 or len(mesh.positions) == 0:
            continue
        bind = np.linalg.inv(mesh.inverse_bind)[:, :3, 3]
        step = max(1, len(mesh.positions) // 2000)
        vertices = mesh.positions[::step].astype(np.float64)
        strongest = mesh.joints[::step][np.arange(len(vertices)), np.argmax(mesh.weights[::step], axis=1)]
        strongest = np.clip(strongest, 0, len(bind) - 1)
        as_is += float(np.linalg.norm(vertices - bind[strongest], axis=1).sum())
        turned += float(np.linalg.norm(vertices - bind[strongest] @ turn.T, axis=1).sum())
    return as_is > 0.0 and turned < 0.5 * as_is


def _stand_reference_pose_upright(character: Character, upright: np.ndarray) -> None:
    """Turns the root bones of the reference pose and re-binds the mesh to it, in memory and in what gets saved."""
    skeleton = character.skeleton
    roots = [bone for bone in range(skeleton.num_bones) if skeleton.parents[bone] < 0]
    for bone in roots:
        skeleton.ref_r[bone] = qmul(upright, skeleton.ref_r[bone])
        skeleton.ref_t[bone] = qrot(upright, skeleton.ref_t[bone])
    undo = np.eye(4)
    undo[:3, :3] = qto_matrix(upright).T
    for mesh in character.meshes:
        moving = mesh.bone_indices >= 0
        mesh.inverse_bind = mesh.inverse_bind.copy()
        mesh.inverse_bind[moving] = mesh.inverse_bind[moving] @ undo

    doc = character.payload.get("doc")
    if doc is None:
        return
    bone_nodes = character.payload["bone_nodes"]
    for bone in roots:
        node = doc["nodes"][bone_nodes[bone]]
        node.pop("matrix", None)
        node["translation"] = [float(v) for v in skeleton.ref_t[bone]]
        node["rotation"] = [float(v) for v in skeleton.ref_r[bone]]
        node["scale"] = [float(v) for v in skeleton.ref_s[bone]]
    buffers = character.payload["buffers"]
    rebound: dict[int, int] = {}
    for skin in doc.get("skins", []):
        accessor_id = skin.get("inverseBindMatrices")
        if accessor_id is None:
            continue
        if accessor_id not in rebound:
            # glTF stores matrices column by column
            matrices = read_accessor(doc, buffers, accessor_id).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
            raw = np.ascontiguousarray((matrices @ undo).transpose(0, 2, 1), dtype="<f4").tobytes()
            buffers.append(raw)
            doc.setdefault("bufferViews", []).append({"buffer": len(buffers) - 1, "byteOffset": 0, "byteLength": len(raw)})
            doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(matrices), "type": "MAT4"})
            rebound[accessor_id] = len(doc["accessors"]) - 1
        skin["inverseBindMatrices"] = rebound[accessor_id]


def default_write_format(character: Character) -> str:
    return {"gltf": "glb", "bvh": "bvh", "fbx": "fbx", "motion": "bvh"}.get(character.format, "glb")


def safe_file_name(name: str) -> str:
    cleaned = "".join("_" if char in '<>:"/\\|?*' or ord(char) < 32 else char for char in name).strip(" .")
    return cleaned or "animation"


def export_animation(
    character: Character, animation: Animation, folder: str, write_format: str, key_all_bones: bool = True, overwrite: bool = True
) -> str:
    """Writes the character with one animation into folder, named after the animation. Returns the file path.

    With overwrite off, an existing file is kept and the new one gets a number: Walk_RTG_1.glb, Walk_RTG_2.glb, ...
    """
    if write_format not in WRITE_FORMATS:
        raise FormatError(f"unknown output format '{write_format}'")
    base = os.path.join(folder, safe_file_name(animation.name))
    path = base + "." + write_format
    counter = 1
    while not overwrite and os.path.exists(path):
        path = f"{base}_{counter}.{write_format}"
        counter += 1
    if write_format == "glb":
        export_gltf(character, [animation], path, key_all_bones)
    elif write_format == "bvh":
        export_bvh(character, animation, path)
    else:
        with tempfile.TemporaryDirectory() as temp:
            glb_path = os.path.join(temp, "retargeted.glb")
            export_gltf(character, [animation], glb_path, key_all_bones)
            glb_to_fbx(glb_path, path, animation.fps, character.path if character.format == "fbx" else "")
    return path
