"""FBX support through Blender.

FBX is a closed format; reading it properly needs either the Autodesk FBX SDK or a full reimplementation.
Blender has one, so when Blender is installed this module asks it (headless, no window) to convert:
  reading:  .fbx -> .glb, which is then read by io_gltf
  writing:  .glb written by io_gltf -> .fbx
Everything FBX related lives in this file. Without Blender the rest of the program still works with glTF and BVH.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

_IMPORT_SCRIPT = r"""
import sys
import bpy

source, destination = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=source)
arguments = dict(filepath=destination, export_format="GLB", export_animations=True)
extras = dict(export_animation_mode="ACTIONS", export_force_sampling=True, export_optimize_animation_size=False,
              export_anim_slide_to_zero=True)
# Blender's glTF writer can fail on a material (a texture file that is missing, for example): the bones and the
# animation matter more than the materials, so the file is then written without them.
attempts = [dict(arguments, **extras), arguments, dict(arguments, **extras, export_materials="NONE"),
            dict(arguments, export_materials="NONE")]
for number, attempt in enumerate(attempts):
    try:
        bpy.ops.export_scene.gltf(**attempt)
        break
    except Exception:
        if number == len(attempts) - 1:
            raise
"""

_EXPORT_SCRIPT = r"""
import os
import sys
import bpy
from mathutils import Matrix

source, destination, fps, original = (sys.argv[sys.argv.index("--") + 1:] + [""])[:4]
bpy.ops.wm.read_factory_settings(use_empty=True)
fps = float(fps)
# glTF stores roughness and metallic in one picture and renames the pictures, so the materials that went through it do not
# come back the way they were. The character's own FBX file still has them: they are taken from there.
own_materials = {}
if original and os.path.isfile(original):
    try:
        bpy.ops.import_scene.fbx(filepath=original, use_anim=False)
        for material in list(bpy.data.materials):
            own_materials[material.name] = material
            material.use_fake_user = True
        for material in own_materials.values():
            material.name = "own " + material.name
        for item in list(bpy.data.objects):
            bpy.data.objects.remove(item, do_unlink=True)
        for collection in (bpy.data.meshes, bpy.data.armatures, bpy.data.actions):
            for item in list(collection):
                collection.remove(item)
    except Exception as error:
        print("The materials could not be read from the original file:", error)
        own_materials = {}
bpy.context.scene.render.fps = max(1, round(fps))
bpy.context.scene.render.fps_base = max(1, round(fps)) / fps
bpy.ops.import_scene.gltf(filepath=source)
start, end = None, None
for action in bpy.data.actions:
    low, high = action.frame_range
    start = low if start is None else min(start, low)
    end = high if end is None else max(end, high)
if start is not None:
    bpy.context.scene.frame_start = int(start)
    bpy.context.scene.frame_end = int(round(end))
# A scaled armature object (0.01 on characters made in centimetres) makes Unreal reject the bind pose and take the first
# frame of the animation as the reference pose instead. The scale is moved into the bones, the meshes and the keys.
if start is not None:
    bpy.context.scene.frame_set(int(start))
for armature in [item for item in bpy.data.objects if item.type == "ARMATURE"]:
    factor = armature.scale[0]
    if abs(factor - 1.0) < 1e-6 or max(abs(value - factor) for value in armature.scale) > 1e-6 * abs(factor):
        continue
    bpy.ops.object.select_all(action="DESELECT")
    armature.select_set(True)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for child in armature.children:  # Blender gave the children the scale the armature lost
        if child.type == "MESH" and child.data.users == 1:
            child.data.transform(Matrix.Diagonal(child.scale).to_4x4(), shape_keys=True)
            child.scale = (1.0, 1.0, 1.0)
    for action in bpy.data.actions:
        for curve in action.fcurves:
            if curve.data_path.startswith("pose.bones") and curve.data_path.endswith(".location"):
                multiply = factor
            elif curve.data_path == "scale":  # the armature object itself is keyed (a saved Target Transform)
                multiply = 1.0 / factor
            else:
                continue
            for key in curve.keyframe_points:
                key.co[1] *= multiply
                key.handle_left[1] *= multiply
                key.handle_right[1] *= multiply
if own_materials:
    replaced = set()
    for item in bpy.data.objects:
        if item.type != "MESH":
            continue
        for slot in item.material_slots:
            if slot.material and slot.material.name in own_materials:
                replaced.add(slot.material)
                slot.material = own_materials[slot.material.name]
    for material in replaced:
        bpy.data.materials.remove(material)
    for name, material in own_materials.items():
        material.name = name
# The pictures are saved inside the FBX file. Every one needs a file name of its own: pictures that came out of a glTF file
# have none, and the FBX writer embeds only one picture per name.
taken = set()
for image in bpy.data.images:
    try:
        if image.source != "FILE" or not image.users:
            continue
        if image.packed_file is None:
            if not os.path.isfile(bpy.path.abspath(image.filepath)):
                continue
            image.pack()
        stem, extension = os.path.splitext(os.path.basename(image.filepath.replace("\\", "/")))
        extension = extension or {"JPEG": ".jpg", "TARGA": ".tga"}.get(image.file_format, ".png")
        stem = "".join("_" if char in '<>:"/|?*' else char for char in (stem or image.name)) or "texture"
        name, number = stem, 2
        while (name + extension).lower() in taken:
            name, number = f"{stem}_{number}", number + 1
        taken.add((name + extension).lower())
        image.filepath_raw = os.path.join(os.path.dirname(destination), name + extension)
    except Exception as error:
        print("Texture", image.name, "could not be packed:", error)
bpy.ops.export_scene.fbx(filepath=destination, path_mode="COPY", embed_textures=True, add_leaf_bones=False, bake_anim=True, bake_anim_use_nla_strips=False,
                         bake_anim_use_all_actions=True, bake_anim_simplify_factor=0.0, bake_anim_force_startend_keying=True)
"""


class FbxError(Exception):
    pass


BUNDLED_FOLDER = "fbx_converter"


def bundled_blender() -> str | None:
    """The converter that ships in the program's own folder (see tools/bundle_converter.py), or None."""
    if os.environ.get("OCR_NO_BUNDLED_CONVERTER"):
        return None
    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("blender.exe", "blender"):
        path = os.path.join(base, BUNDLED_FOLDER, name)
        if os.path.isfile(path):
            return path
    return None


def find_blender() -> str | None:
    """Path of a Blender executable, or None. Set the environment variable OCR_BLENDER to force one.

    The copy in the program's own folder comes first: it is the version the program was tested with.
    """
    forced = os.environ.get("OCR_BLENDER")
    if forced and os.path.isfile(forced):
        return forced
    bundled = bundled_blender()
    if bundled:
        return bundled
    found = shutil.which("blender")
    if found:
        return found
    candidates: list[str] = []
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramW6432")):
        if base:
            candidates += glob.glob(os.path.join(base, "Blender Foundation", "Blender*", "blender.exe"))
    candidates += glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender")
    candidates += glob.glob("/usr/bin/blender") + glob.glob("/snap/bin/blender")

    def version(path: str) -> tuple[int, ...]:
        numbers = re.findall(r"\d+", os.path.basename(os.path.dirname(path)))
        return tuple(int(number) for number in numbers)

    # Blender 3.6 first: the version the bundled converter and the other Actorsmith Studio tools use
    candidates = sorted(set(candidates), key=lambda path: (version(path)[:2] == (3, 6), version(path)), reverse=True)
    return candidates[0] if candidates else None


def _run_blender(script: str, arguments: list[str]) -> None:
    blender = find_blender()
    if not blender:
        raise FbxError(
            "FBX files need the FBX converter, and it was not found on this computer. "
            "The README says how to set it up; glTF / GLB / BVH files work without it."
        )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as handle:
        handle.write(script)
        script_path = handle.name
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", script_path, "--", *arguments],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=900,
            creationflags=flags,
        )
    finally:
        os.unlink(script_path)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + "\n" + result.stderr).strip().splitlines()[-12:])
        raise FbxError(f"The FBX converter could not convert the file:\n{tail}")


def _cache_dir() -> str:
    path = os.path.join(tempfile.gettempdir(), "OneClickRetargetStandalone", "fbx_cache")
    os.makedirs(path, exist_ok=True)
    return path


def _cached_glb(path: str) -> str:
    stat = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:20]
    return os.path.join(_cache_dir(), key + ".glb")


def fbx_is_cached(path: str) -> bool:
    """True when this FBX file was converted before, so loading it does not need Blender."""
    try:
        return os.path.isfile(_cached_glb(path))
    except OSError:
        return False


def fbx_to_glb(path: str) -> str:
    """Converts an FBX file to GLB (cached by file path, size and modification time). Returns the GLB path."""
    destination = _cached_glb(path)
    if not os.path.isfile(destination):
        _run_blender(_IMPORT_SCRIPT, [os.path.abspath(path), destination])
        if not os.path.isfile(destination):
            raise FbxError("The FBX converter ran but did not produce a file.")
    return destination


def glb_to_fbx(glb_path: str, fbx_path: str, fps: float, original_fbx: str = "") -> None:
    """original_fbx: the FBX file the character came from, if any; its materials and textures are kept."""
    os.makedirs(os.path.dirname(os.path.abspath(fbx_path)) or ".", exist_ok=True)
    _run_blender(_EXPORT_SCRIPT, [os.path.abspath(glb_path), os.path.abspath(fbx_path), repr(float(fps)), os.path.abspath(original_fbx) if original_fbx else ""])
    if not os.path.isfile(fbx_path):
        raise FbxError("The FBX converter ran but did not produce a file.")
