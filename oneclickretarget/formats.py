"""Loads and saves characters, whatever the file format."""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .io_bvh import export_bvh, load_bvh
from .io_fbx import fbx_to_glb, glb_to_fbx
from .io_gltf import export_gltf, load_gltf
from .mathutil import qfrom_axis_angle
from .skeleton import Animation, Character, forward_kinematics

READ_EXTENSIONS = (".glb", ".gltf", ".bvh", ".fbx")
WRITE_FORMATS = ("glb", "bvh", "fbx")
FILE_FILTER = "Characters and animations (*.glb *.gltf *.bvh *.fbx);;All files (*)"


class FormatError(Exception):
    pass


def load_character(path: str) -> Character:
    extension = os.path.splitext(path)[1].lower()
    if extension in (".glb", ".gltf"):
        character = load_gltf(path)
    elif extension == ".bvh":
        character = load_bvh(path)
    elif extension == ".fbx":
        character = load_gltf(fbx_to_glb(path))
        character.path = path
        character.name = os.path.splitext(os.path.basename(path))[0]
        character.format = "fbx"
        if len(character.animations) == 1:
            # an FBX take is usually called something like "Armature|Take 001|BaseLayer": the file name says more
            character.animations[0].name = character.name
        character.notes.append("FBX file: read through Blender (converted to glTF first).")
    else:
        raise FormatError(f"'{extension}' files are not supported. Use .glb, .gltf, .bvh or .fbx.")
    _fix_up_axis(character)
    return character


def _fix_up_axis(character: Character) -> None:
    """The program works with Y up. A character that is tallest along Z was saved with Z up and is stood upright."""
    skeleton = character.skeleton
    positions, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
    extent = np.ptp(positions, axis=0)
    if extent[2] > extent[1] * 1.3:
        skeleton.world_rot = qfrom_axis_angle([1.0, 0.0, 0.0], -90.0)
        character.notes.append("The file uses Z as its up axis: the character was stood upright for retargeting (the file's own axes are kept when saving).")


def default_write_format(character: Character) -> str:
    return {"gltf": "glb", "bvh": "bvh", "fbx": "fbx"}.get(character.format, "glb")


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
            glb_to_fbx(glb_path, path, animation.fps)
    return path
