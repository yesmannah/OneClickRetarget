"""Reads and writes glTF 2.0 (.gltf / .glb) without any third party library.

Reading takes the node hierarchy as the skeleton, every animation resampled to a fixed frame rate, and the
meshes for display. Writing keeps the original file as it is (meshes, materials, skins) and replaces only its
animations, so the result opens anywhere the original did.
"""
from __future__ import annotations

import base64
import copy
import json
import mimetypes
import os
import struct

import numpy as np

from .mathutil import decompose_matrix, qnormalize, qslerp
from .skeleton import Animation, Character, Constraint, Mesh, Skeleton

_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942


class GltfError(Exception):
    pass


def _read_document(path: str) -> tuple[dict, list[bytes]]:
    with open(path, "rb") as handle:
        data = handle.read()
    glb_bin: bytes | None = None
    if len(data) >= 12 and struct.unpack_from("<I", data, 0)[0] == _GLB_MAGIC:
        offset = 12
        doc = None
        while offset + 8 <= len(data):
            length, kind = struct.unpack_from("<II", data, offset)
            chunk = data[offset + 8 : offset + 8 + length]
            if kind == _CHUNK_JSON:
                doc = json.loads(chunk.decode("utf-8"))
            elif kind == _CHUNK_BIN and glb_bin is None:
                glb_bin = chunk
            offset += 8 + length
        if doc is None:
            raise GltfError("the .glb file has no JSON chunk")
    else:
        try:
            doc = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GltfError(f"not a glTF file: {error}") from error

    base_dir = os.path.dirname(os.path.abspath(path))
    buffers: list[bytes] = []
    for buffer in doc.get("buffers", []):
        uri = buffer.get("uri")
        if uri is None:
            buffers.append(glb_bin or b"")
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote

            with open(os.path.join(base_dir, unquote(uri)), "rb") as handle:
                buffers.append(handle.read())
    return doc, buffers


def _read_accessor(doc: dict, buffers: list[bytes], index: int) -> np.ndarray:
    """Accessor contents as [count, width]; normalized integers become floats."""
    accessor = doc["accessors"][index]
    dtype = np.dtype(_COMPONENT[accessor["componentType"]]).newbyteorder("<")
    width = _WIDTH[accessor["type"]]
    count = accessor["count"]
    if "bufferView" not in accessor:
        values = np.zeros((count, width), dtype=dtype)
    else:
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        item_size = dtype.itemsize * width
        stride = view.get("byteStride") or item_size
        raw = buffers[view["buffer"]]
        if stride == item_size:
            values = np.frombuffer(raw, dtype=dtype, count=count * width, offset=start).reshape(count, width)
        else:
            values = np.empty((count, width), dtype=dtype)
            for row in range(count):
                values[row] = np.frombuffer(raw, dtype=dtype, count=width, offset=start + row * stride)
    if accessor.get("normalized") and dtype.kind in "iu":
        limit = float(np.iinfo(dtype).max)
        return np.maximum(values.astype(np.float64) / limit, -1.0)
    return values


def _node_trs(node: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "matrix" in node:
        matrix = np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
        return decompose_matrix(matrix)
    return (
        np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64),
        qnormalize(np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)),
        np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64),
    )


def _trs_matrix(translation: np.ndarray, rotation: np.ndarray, scale: np.ndarray) -> np.ndarray:
    from .mathutil import qto_matrix

    matrix = np.eye(4)
    matrix[:3, :3] = qto_matrix(rotation) * scale[None, :]
    matrix[:3, 3] = translation
    return matrix


def _unique_names(doc: dict, node_ids: list[int]) -> list[str]:
    names: list[str] = []
    used: set[str] = set()
    for node_id in node_ids:
        base = doc["nodes"][node_id].get("name") or f"node_{node_id}"
        name = base
        counter = 1
        while name in used:
            name = f"{base}_{counter}"
            counter += 1
        used.add(name)
        names.append(name)
    return names


def load_gltf(path: str) -> Character:
    doc, buffers = _read_document(path)
    nodes = doc.get("nodes", [])
    if not nodes:
        raise GltfError("the file has no nodes")

    parent_of = [-1] * len(nodes)
    for node_id, node in enumerate(nodes):
        for child in node.get("children", []):
            parent_of[child] = node_id
    scenes = doc.get("scenes", [])
    if scenes:
        roots = list(scenes[doc.get("scene", 0)].get("nodes", []))
    else:
        roots = [node_id for node_id in range(len(nodes)) if parent_of[node_id] == -1]

    # depth first, so parents come before their children
    scene_order: list[int] = []
    stack = list(reversed(roots))
    while stack:
        node_id = stack.pop()
        scene_order.append(node_id)
        stack.extend(reversed(nodes[node_id].get("children", [])))

    # The skeleton is every joint, everything above a joint and everything below one. Mesh objects that merely sit
    # next to the armature are left out. Without any skin, every node is taken.
    joints: set[int] = set()
    for skin in doc.get("skins", []):
        joints.update(skin.get("joints", []))
    if joints:
        keep: set[int] = set()
        for node_id in scene_order:
            if node_id in joints or parent_of[node_id] in keep:
                keep.add(node_id)
        for joint in joints:
            current = parent_of[joint]
            while current != -1 and current not in keep:
                keep.add(current)
                current = parent_of[current]
        bone_nodes = [node_id for node_id in scene_order if node_id in keep]
    else:
        bone_nodes = scene_order
    if not bone_nodes:
        raise GltfError("the file has no skeleton")

    bone_of_node = {node_id: bone for bone, node_id in enumerate(bone_nodes)}
    names = _unique_names(doc, bone_nodes)
    parents = np.array([bone_of_node.get(parent_of[node_id], -1) for node_id in bone_nodes])
    trs = [_node_trs(nodes[node_id]) for node_id in bone_nodes]
    skeleton = Skeleton(
        names=names,
        parents=parents,
        ref_t=np.array([item[0] for item in trs]),
        ref_r=np.array([item[1] for item in trs]),
        ref_s=np.array([item[2] for item in trs]),
    )

    skeleton.constraints = _read_constraints(nodes, bone_nodes, bone_of_node)

    character = Character(
        name=os.path.splitext(os.path.basename(path))[0],
        path=path,
        format="gltf",
        skeleton=skeleton,
        payload={"doc": doc, "buffers": buffers, "bone_nodes": bone_nodes, "base_dir": os.path.dirname(os.path.abspath(path))},
    )
    character.animations = _read_animations(doc, buffers, skeleton, bone_of_node)
    try:
        character.meshes = _read_meshes(doc, buffers, scene_order, parent_of, bone_of_node)
    except Exception as error:  # a mesh that cannot be shown must not stop the retarget
        character.notes.append(f"The mesh could not be read for display ({error}). The skeleton is shown instead.")
    return character


_AXES = {
    "X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0),
    "PositiveX": (1.0, 0.0, 0.0), "PositiveY": (0.0, 1.0, 0.0), "PositiveZ": (0.0, 0.0, 1.0),
    "NegativeX": (-1.0, 0.0, 0.0), "NegativeY": (0.0, -1.0, 0.0), "NegativeZ": (0.0, 0.0, -1.0),
}  # fmt: skip


def _read_constraints(nodes: list[dict], bone_nodes: list[int], bone_of_node: dict[int, int]) -> list[Constraint]:
    """VRM characters (extension VRMC_node_constraint) say which helper bones follow which other bones."""
    constraints = []
    for bone, node_id in enumerate(bone_nodes):
        described = nodes[node_id].get("extensions", {}).get("VRMC_node_constraint", {}).get("constraint", {})
        for kind in ("roll", "aim", "rotation"):
            entry = described.get(kind)
            if not isinstance(entry, dict):
                continue
            source = bone_of_node.get(entry.get("source", -1), -1)
            axis = _AXES.get(entry.get("rollAxis") if kind == "roll" else entry.get("aimAxis"), (1.0, 0.0, 0.0))
            if source >= 0 and source != bone:
                constraints.append(Constraint(kind, bone, source, np.array(axis), float(entry.get("weight", 1.0))))
            break
    return constraints


def _read_animations(doc: dict, buffers: list[bytes], skeleton: Skeleton, bone_of_node: dict[int, int]) -> list[Animation]:
    animations: list[Animation] = []
    for anim_index, anim in enumerate(doc.get("animations", [])):
        tracks = []
        end_time = 0.0
        steps: list[float] = []
        for channel in anim.get("channels", []):
            target = channel.get("target", {})
            bone = bone_of_node.get(target.get("node", -1), -1)
            path = target.get("path")
            if bone < 0 or path not in ("translation", "rotation", "scale"):
                continue
            sampler = anim["samplers"][channel["sampler"]]
            times = _read_accessor(doc, buffers, sampler["input"]).astype(np.float64)[:, 0]
            values = np.asarray(_read_accessor(doc, buffers, sampler["output"]), dtype=np.float64)
            mode = sampler.get("interpolation", "LINEAR")
            if mode == "CUBICSPLINE":
                # in-tangent, value, out-tangent per key: the tangents are dropped
                values = values[1::3]
                mode = "LINEAR"
            if len(times) == 0 or len(values) < len(times):
                continue
            tracks.append((bone, path, times, values[: len(times)], mode))
            end_time = max(end_time, float(times[-1]))
            if len(times) > 1:
                steps.append(float(np.median(np.diff(times))))
        if not tracks:
            continue

        fps = 30.0
        if steps:
            step = float(np.median(steps))
            if step > 1e-6:
                fps = float(np.clip(round(1.0 / step), 1, 240))
        frames = int(round(end_time * fps)) + 1
        sample_times = np.arange(frames) / fps

        t = np.broadcast_to(skeleton.ref_t, (frames,) + skeleton.ref_t.shape).copy()
        r = np.broadcast_to(skeleton.ref_r, (frames,) + skeleton.ref_r.shape).copy()
        s = np.broadcast_to(skeleton.ref_s, (frames,) + skeleton.ref_s.shape).copy()
        for bone, path, times, values, mode in tracks:
            high = np.clip(np.searchsorted(times, sample_times, side="right"), 1, max(len(times) - 1, 1))
            low = high - 1
            if len(times) == 1:
                low = high = np.zeros(frames, dtype=np.int64)
                alpha = np.zeros(frames)
            else:
                span = times[high] - times[low]
                alpha = np.clip((sample_times - times[low]) / np.where(span > 1e-12, span, 1.0), 0.0, 1.0)
            if mode == "STEP":
                alpha = np.where(alpha >= 1.0, 1.0, 0.0)
            if path == "rotation":
                r[:, bone] = qslerp(qnormalize(values[low]), qnormalize(values[high]), alpha)
            else:
                mixed = values[low] * (1.0 - alpha[:, None]) + values[high] * alpha[:, None]
                if path == "translation":
                    t[:, bone] = mixed
                else:
                    s[:, bone] = mixed
        animations.append(Animation(anim.get("name") or f"Animation_{anim_index}", fps, t, r, s))
    return animations


def _read_meshes(doc: dict, buffers: list[bytes], scene_order: list[int], parent_of: list[int], bone_of_node: dict[int, int]) -> list[Mesh]:
    nodes = doc["nodes"]
    meshes: list[Mesh] = []

    def static_matrix(node_id: int) -> np.ndarray:
        matrix = np.eye(4)
        current = node_id
        while current != -1:
            matrix = _trs_matrix(*_node_trs(nodes[current])) @ matrix
            current = parent_of[current]
        return matrix

    for node_id in scene_order:
        node = nodes[node_id]
        if "mesh" not in node:
            continue
        skin = doc["skins"][node["skin"]] if "skin" in node else None
        if skin is not None:
            bone_indices = np.array([bone_of_node.get(joint, -1) for joint in skin["joints"]], dtype=np.int64)
            if "inverseBindMatrices" in skin:
                inverse_bind = _read_accessor(doc, buffers, skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
            else:
                inverse_bind = np.broadcast_to(np.eye(4), (len(bone_indices), 4, 4)).copy()
        elif node_id in bone_of_node:
            bone_indices = np.array([bone_of_node[node_id]], dtype=np.int64)
            inverse_bind = np.eye(4)[None]
        else:
            bone_indices = np.array([-1], dtype=np.int64)
            inverse_bind = static_matrix(node_id)[None]

        for primitive in doc["meshes"][node["mesh"]].get("primitives", []):
            attributes = primitive.get("attributes", {})
            if primitive.get("mode", 4) != 4 or "POSITION" not in attributes:
                continue
            positions = _read_accessor(doc, buffers, attributes["POSITION"]).astype(np.float32)
            if "indices" in primitive:
                indices = _read_accessor(doc, buffers, primitive["indices"]).astype(np.uint32).reshape(-1)
            else:
                indices = np.arange(len(positions), dtype=np.uint32)
            indices = indices[: len(indices) // 3 * 3].reshape(-1, 3)
            if skin is not None and "JOINTS_0" in attributes and "WEIGHTS_0" in attributes:
                joints = _read_accessor(doc, buffers, attributes["JOINTS_0"]).astype(np.int64)
                weights = np.asarray(_read_accessor(doc, buffers, attributes["WEIGHTS_0"]), dtype=np.float32)
                total = weights.sum(axis=1, keepdims=True)
                weights = np.where(total > 1e-8, weights / np.where(total > 1e-8, total, 1.0), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            else:
                joints = np.zeros((len(positions), 4), dtype=np.int64)
                weights = np.zeros((len(positions), 4), dtype=np.float32)
                weights[:, 0] = 1.0
            meshes.append(Mesh(positions, indices, joints, weights.astype(np.float32), bone_indices, inverse_bind))
    return meshes


# ---------------------------------------------------------------------- writing


def _minimal_document(skeleton: Skeleton) -> tuple[dict, list[bytes], list[int]]:
    """A glTF document holding just the skeleton, for characters that did not come from a glTF file."""
    nodes = []
    for bone, name in enumerate(skeleton.names):
        node: dict = {
            "name": name,
            "translation": [float(v) for v in skeleton.ref_t[bone]],
            "rotation": [float(v) for v in skeleton.ref_r[bone]],
            "scale": [float(v) for v in skeleton.ref_s[bone]],
        }
        if skeleton.children[bone]:
            node["children"] = list(skeleton.children[bone])
        nodes.append(node)
    roots = [bone for bone in range(skeleton.num_bones) if skeleton.parents[bone] < 0]
    doc = {
        "asset": {"version": "2.0", "generator": "One Click Retarget Standalone"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": nodes,
        "skins": [{"joints": list(range(skeleton.num_bones))}],
    }
    return doc, [], list(range(skeleton.num_bones))


class _BinaryWriter:
    def __init__(self, doc: dict, data: bytearray) -> None:
        self.doc = doc
        self.data = data
        doc.setdefault("bufferViews", [])
        doc.setdefault("accessors", [])

    def add_view(self, raw: bytes) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)})
        self.data.extend(raw)
        return len(self.doc["bufferViews"]) - 1

    def add_accessor(self, values: np.ndarray, kind: str, with_bounds: bool = False) -> int:
        values = np.ascontiguousarray(values, dtype="<f4")
        accessor = {"bufferView": self.add_view(values.tobytes()), "componentType": 5126, "count": int(values.shape[0]), "type": kind}
        if with_bounds:
            flat = values.reshape(values.shape[0], -1)
            accessor["min"] = [float(v) for v in flat.min(axis=0)]
            accessor["max"] = [float(v) for v in flat.max(axis=0)]
        self.doc["accessors"].append(accessor)
        return len(self.doc["accessors"]) - 1


def export_gltf(character: Character, animations: list[Animation], path: str, key_all_bones: bool = True) -> None:
    """Writes the character with the given animations (and no others) to a .glb or .gltf file."""
    skeleton = character.skeleton
    if character.payload.get("doc") is not None:
        doc = copy.deepcopy(character.payload["doc"])
        buffers = character.payload["buffers"]
        bone_nodes = character.payload["bone_nodes"]
        base_dir = character.payload.get("base_dir", "")
    else:
        doc, buffers, bone_nodes = _minimal_document(skeleton)
        base_dir = ""

    # everything goes into one buffer
    data = bytearray()
    offsets = []
    for raw in buffers:
        while len(data) % 4:
            data.append(0)
        offsets.append(len(data))
        data.extend(raw)
    for view in doc.get("bufferViews", []):
        view["byteOffset"] = view.get("byteOffset", 0) + offsets[view["buffer"]]
        view["buffer"] = 0
    writer = _BinaryWriter(doc, data)

    # images stored next to the original file would be lost when the result goes to another folder
    for image in doc.get("images", []):
        uri = image.get("uri")
        if not uri or uri.startswith("data:"):
            continue
        from urllib.parse import unquote

        image_path = os.path.join(base_dir, unquote(uri))
        if os.path.isfile(image_path):
            with open(image_path, "rb") as handle:
                image["bufferView"] = writer.add_view(handle.read())
            image["mimeType"] = image.get("mimeType") or mimetypes.guess_type(image_path)[0] or "image/png"
            del image["uri"]

    # animated nodes need separate translation / rotation / scale
    for bone, node_id in enumerate(bone_nodes):
        node = doc["nodes"][node_id]
        if "matrix" in node:
            del node["matrix"]
            node["translation"] = [float(v) for v in skeleton.ref_t[bone]]
            node["rotation"] = [float(v) for v in skeleton.ref_r[bone]]
            node["scale"] = [float(v) for v in skeleton.ref_s[bone]]

    doc["animations"] = []
    for animation in animations:
        frames = animation.num_frames
        times = (np.arange(frames, dtype=np.float64) / animation.fps).reshape(-1, 1)
        time_accessor = writer.add_accessor(times, "SCALAR", with_bounds=True)
        samplers = []
        channels = []
        for bone, node_id in enumerate(bone_nodes):
            rotation = animation.r[:, bone]
            turned = np.abs(np.sum(rotation * skeleton.ref_r[bone], axis=-1)).min() < 1.0 - 1e-9
            if key_all_bones or turned:
                samplers.append({"input": time_accessor, "output": writer.add_accessor(rotation, "VEC4"), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": node_id, "path": "rotation"}})
            translation = animation.t[:, bone]
            tolerance = 1e-6 * (1.0 + float(np.abs(skeleton.ref_t[bone]).max()))
            if np.abs(translation - skeleton.ref_t[bone]).max() > tolerance:
                samplers.append({"input": time_accessor, "output": writer.add_accessor(translation, "VEC3"), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": node_id, "path": "translation"}})
            scale = animation.s[:, bone]
            if np.abs(scale - skeleton.ref_s[bone]).max() > 1e-6 * (1.0 + float(np.abs(skeleton.ref_s[bone]).max())):
                samplers.append({"input": time_accessor, "output": writer.add_accessor(scale, "VEC3"), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": node_id, "path": "scale"}})
        doc["animations"].append({"name": animation.name, "samplers": samplers, "channels": channels})
    if not doc["animations"]:
        del doc["animations"]

    while len(data) % 4:
        data.append(0)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if path.lower().endswith(".gltf"):
        bin_name = os.path.splitext(os.path.basename(path))[0] + ".bin"
        doc["buffers"] = [{"byteLength": len(data), "uri": bin_name}]
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), bin_name), "wb") as handle:
            handle.write(data)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, separators=(",", ":"))
        return

    doc["buffers"] = [{"byteLength": len(data)}]
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(data)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<III", _GLB_MAGIC, 2, total))
        handle.write(struct.pack("<II", len(json_bytes), _CHUNK_JSON))
        handle.write(json_bytes)
        handle.write(struct.pack("<II", len(data), _CHUNK_BIN))
        handle.write(bytes(data))

