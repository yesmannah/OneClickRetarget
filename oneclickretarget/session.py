"""The whole job without any window: detect both characters, build the retargeter, export and verify.

The window (app.py) and the command line (cli.py) both go through here, so they behave the same.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import characterizer
from .characterizer import Definition, ManualBones
from .formats import default_write_format, export_animation, load_character
from .mathutil import qfrom_axis_angle, qfrom_euler, qinv, qmul, qnormalize, qrot
from .retarget import Options, RetargetError, Retargeter
from .skeleton import Animation, Character, forward_kinematics, remap_animation
from .verify import Report, verify_animations


@dataclass
class Characterization:
    """What is known about one character's body parts, and how it was found."""

    definition: Definition | None = None
    how: str = ""
    error: str = ""
    notes: list[str] = field(default_factory=list)


def characterize(character: Character, role: str, manual: ManualBones | None = None) -> Characterization:
    """Finds the body parts. With manual bones there is no guessing, and no falling back to a guess."""
    skeleton = character.skeleton
    result = Characterization()
    for attempt in range(2):
        if manual is not None:
            definition, why = characterizer.build_definition_from_manual_bones(skeleton, manual)
            if definition is None:
                result.error = f"{role} '{character.name}': the bones picked by hand cannot be used: {why}."
                return result
            result.how = "bones picked by hand"
            backwards = _manual_faces_backwards(character, definition)
        else:
            definition, why = characterizer.build_definition_from_hierarchy(skeleton)
            if definition is None:
                result.error = (
                    f"{role} '{character.name}' could not be read from its bone hierarchy: {why}. "
                    f"Open '{role} Bones', turn on 'Pick Bones By Hand' and choose the bones yourself."
                )
                result.notes.append(characterizer.describe_hierarchy(skeleton))
                return result
            result.how = "body parts were found from the shape of the bone hierarchy"
            backwards = characterizer.faces_backwards(skeleton, definition)
        result.definition = definition
        if not backwards or attempt == 1:
            break
        # the character was saved facing the other way: turn it around and look again
        skeleton.world_rot = qmul(qfrom_axis_angle([0.0, 1.0, 0.0], 180.0), skeleton.world_rot)
        result.notes.append(f"{role} '{character.name}' faces backwards in its file: it was turned around for retargeting.")
    return result


def _manual_faces_backwards(character: Character, definition: Definition) -> bool:
    """With bones picked by hand, the user said which arm is the left one. It has to be on the +X side."""
    skeleton = character.skeleton
    left = definition.chain("LeftArm")
    right = definition.chain("RightArm")
    if not left or not right:
        return False
    positions, _, _ = forward_kinematics(skeleton, skeleton.ref_r)
    return positions[skeleton.index(left.end), 0] < positions[skeleton.index(right.end), 0]


def describe(character: Character, role: str, result: Characterization) -> str:
    definition = result.definition
    if definition is None:
        return result.error
    return f"{role} '{character.name}': {result.how}, {len(definition.chains)} chains, pelvis '{definition.pelvis}'."


def read_animation_file(character: Character, path: str, taken_names: set[str], same_skeleton_only: bool = False) -> tuple[list[Animation], list[str]]:
    """The animations of another file, moved onto the character's skeleton by bone name. The character is not changed.

    same_skeleton_only is for files nobody picked by hand (the other files in the source's folder): they are taken only
    if nearly all bones of both skeletons have a partner, and only if they really move.
    Returns the animations and notes for the log.
    """
    other = load_character(path)
    notes: list[str] = []
    found: list[Animation] = []
    if not other.animations:
        return found, [f"'{os.path.basename(path)}' contains no animation."]
    existing = set(taken_names)
    for animation in other.animations:
        remapped, matched = remap_animation(animation, other.skeleton, character.skeleton)
        if same_skeleton_only:
            if animation.num_frames < 2:
                notes.append(f"'{os.path.basename(path)}' holds a single pose, not an animation.")
                continue
            # the tips of BVH branches ("End Site") are not bones other formats have
            real = max(skeleton.num_bones - len(skeleton.end_sites) for skeleton in (character.skeleton, other.skeleton))
            shared = sum(1 for bone, name in enumerate(character.skeleton.names) if bone not in character.skeleton.end_sites and other.skeleton.index(name) >= 0)
            if shared < 0.9 * real:
                notes.append(f"'{os.path.basename(path)}' has other bones ({shared} of {real} match).")
                continue
        if matched < max(3, character.skeleton.num_bones // 4):
            notes.append(
                f"'{animation.name}' from '{os.path.basename(path)}' was skipped: only {matched} of its bones have the same name as a bone of '{character.name}'."
            )
            continue
        base = animation.name if len(other.animations) > 1 else other.name
        name = base
        counter = 2
        while name in existing:
            name = f"{base}_{counter}"
            counter += 1
        existing.add(name)
        remapped.name = name
        found.append(remapped)
        notes.append(f"Added animation '{name}' ({matched} bones matched by name).")
    return found, notes


def add_animation_file(character: Character, path: str) -> list[str]:
    """Adds the animations of another file to a character, matched by bone name. Returns notes for the log."""
    found, notes = read_animation_file(character, path, {animation.name for animation in character.animations})
    character.animations += found
    return notes


def sibling_files(path: str, extensions: tuple[str, ...], skip: tuple[str, ...] = ()) -> list[str]:
    """The other readable files in the folder of path, sorted by name. Of the .npz files only the motions: a take folder
    of Vivo VideoMocap also holds its working data in that format."""
    folder = os.path.dirname(os.path.abspath(path))
    skipped = {os.path.normcase(os.path.abspath(item)) for item in (path, *skip) if item}
    try:
        names = sorted(os.listdir(folder), key=str.lower)
    except OSError:
        return []
    return [
        os.path.join(folder, name)
        for name in names
        if name.lower().endswith(extensions) and (not name.lower().endswith(".npz") or name.lower().endswith(".motion.npz")) and os.path.isfile(os.path.join(folder, name)) and os.path.normcase(os.path.join(folder, name)) not in skipped
    ]


class Session:
    """A source and a target character and everything derived from them."""

    def __init__(self) -> None:
        self.source: Character | None = None
        self.target: Character | None = None
        self.options = Options()
        self.source_manual: ManualBones | None = None
        self.target_manual: ManualBones | None = None
        self.source_info = Characterization()
        self.target_info = Characterization()
        self.retargeter: Retargeter | None = None
        self.messages: list[str] = []

    def build(self) -> bool:
        """Detects both characters and builds the retargeter. Returns False (with messages) when that is not possible."""
        self.retargeter = None
        self.messages = []
        if self.source is None or self.target is None:
            self.messages.append("ERROR: Both a source character and a target character are required.")
            return False
        self.source_info = characterize(self.source, "Source", self.source_manual)
        self.target_info = characterize(self.target, "Target", self.target_manual)
        ok = True
        for character, role, info in ((self.source, "Source", self.source_info), (self.target, "Target", self.target_info)):
            self.messages += character.notes
            self.messages += [note for note in info.notes if not note.startswith("bone hierarchy")]
            if info.definition is None:
                self.messages.append("ERROR: " + info.error)
                self.messages += [note for note in info.notes if note.startswith("bone hierarchy")]
                ok = False
            else:
                self.messages.append(describe(character, role, info))
        if not ok:
            return False
        try:
            self.retargeter = Retargeter(
                self.source.skeleton, self.target.skeleton, self.source_info.definition, self.target_info.definition, self.options
            )
        except RetargetError as error:
            self.messages.append(f"ERROR: {error}")
            return False
        self.messages += self.retargeter.messages
        return True

    def retarget_animation(self, animation: Animation, name: str | None = None) -> tuple[Animation, float]:
        """Returns the animation for the target and the largest per-frame direction correction in degrees."""
        assert self.retargeter is not None
        result = self.retargeter.retarget(animation.t, animation.r, animation.s, animation.fps)
        return Animation(name or animation.name, animation.fps, result["t"], result["r"], result["s"]), float(result["largest_correction"])

    def _check_transform_in_file(self, reloaded: Character, read_back: Animation, wanted: Animation, report: Report) -> None:
        """Bone directions do not show a wrong size or place, so the bones of the saved file are compared by position."""
        names = [name for name in self.target.skeleton.names if reloaded.skeleton.index(name) >= 0]
        frames = min(read_back.num_frames, wanted.num_frames)
        if not names or frames == 0:
            return
        in_file = _bone_positions(reloaded, read_back)[:frames, [reloaded.skeleton.index(name) for name in names]]
        expected = _bone_positions(self.target, wanted)[:frames, [self.target.skeleton.index(name) for name in names]]
        size = float(np.ptp(expected[0], axis=0).max()) or 1.0
        off = float(np.linalg.norm(in_file - expected, axis=-1).max()) / size
        if off > 0.005:
            report.messages.append(
                f"ERROR: the Target Transform did not arrive in '{read_back.name}' as asked: bones are up to {100.0 * off:.1f}% of the "
                "character's size away from where they should be."
            )
            report.transform_ok = False
        else:
            report.messages.append(f"Target Transform checked on the file read back: every bone is where it should be (within {100.0 * off:.3f}% of the character's size).")

    def export(self, animations: list[Animation], folder: str, write_format: str | None = None, progress=None) -> Report:
        """Retargets the animations, writes one file each into folder, reads the files back and measures the error.

        progress(done, total, text) is called before every step: two per animation (retarget, write) and, with
        verification on, one more per file read back. It may be called from a worker thread.
        """
        report = Report()
        if self.retargeter is None and not self.build():
            report.messages = list(self.messages)
            return report
        retargeter = self.retargeter
        options = self.options
        report.messages = list(self.messages)
        report.unmapped_target_chains = list(retargeter.unmapped_target_chains)
        report.num_mapped_chains = retargeter.num_mapped_chains
        if not animations:
            report.messages.append("ERROR: There are no animations to retarget.")
            return report
        write_format = write_format or default_write_format(self.target)
        steps = len(animations) * (3 if options.verify else 2)

        def tell(done: int, text: str) -> None:
            if progress:
                progress(done, steps, text)

        moved = options.apply_target_transform and (
            any(abs(value) > 1e-9 for value in (*options.target_location, *options.target_rotation)) or abs(options.target_scale - 1.0) > 1e-9
        )
        pivot_x = 0.0
        if moved:
            rest, _, _ = forward_kinematics(self.target.skeleton, self.target.skeleton.ref_r)
            pivot_x = float(rest[retargeter.target_pelvis, 0])
            report.messages.append(
                "Target Transform is saved into the files (on the root bone): location "
                f"{tuple(round(value, 4) for value in options.target_location)}, rotation {tuple(round(value, 2) for value in options.target_rotation)} deg, "
                f"scale {options.target_scale:g}."
            )
            if write_format == "bvh" and abs(options.target_scale - 1.0) > 1e-9:
                report.messages.append("BVH has no scale: the scale of the Target Transform is written as position keys on every joint instead.")

        def transformed(animation: Animation, undo: bool = False) -> Animation:
            return transform_roots(self.target, animation, options.target_location, options.target_rotation, options.target_scale, pivot_x, undo)

        def transformed_back(reloaded: Character, animation: Animation) -> Animation:
            # a BVH file holds the scale as joint positions, not on its root: only location and rotation are taken out
            scale = 1.0 if write_format == "bvh" else options.target_scale
            return transform_roots(reloaded, animation, options.target_location, options.target_rotation, scale, pivot_x, True)

        started = time.perf_counter()
        largest = 0.0
        written: list[tuple[Animation, Animation, str]] = []
        for index, animation in enumerate(animations):
            tell(2 * index, f"Retargeting '{animation.name}'...")
            result, correction = self.retarget_animation(animation, options.prefix + animation.name + options.suffix)
            largest = max(largest, correction)
            if moved:
                result = transformed(result)
            tell(2 * index + 1, f"Writing '{result.name}.{write_format}'...")
            try:
                path = export_animation(self.target, result, folder, write_format, options.key_all_bones, options.overwrite_existing)
            except Exception as error:
                report.messages.append(f"ERROR: '{animation.name}' could not be written: {error}")
                continue
            written.append((animation, result, path))
            report.exported_files.append(path)
        report.success = bool(written)
        if not report.success:
            report.messages.append("ERROR: No animation was exported.")
            return report
        report.messages.append(f"Exported {len(written)} animations to '{folder}' in {time.perf_counter() - started:.1f} s.")
        if largest > 0.0005:
            report.messages.append(f"Frame by frame direction pass: largest correction {largest:.3f} deg.")
            if largest > 0.1:
                report.messages.append(
                    "Copying rotations alone would have left that much error. The usual causes are a source animation that also moves "
                    "or scales its bones, and a single target bone standing for several source bones."
                )

        if options.verify:
            # measure what is really in the files, not what was meant to be written
            pairs = []
            in_memory = 0
            for number, (animation, result, path) in enumerate(written):
                tell(2 * len(animations) + number, f"Checking '{os.path.basename(path)}'...")
                try:
                    reloaded = load_character(path)
                    reloaded.skeleton.world_rot = self.target.skeleton.world_rot
                    read_back = reloaded.animations[0]
                    if moved:
                        self._check_transform_in_file(reloaded, read_back, result, report)  # result already holds the transform
                        # the source has not been moved: the comparison needs the result without the transform, and the
                        # transform that is taken out is the one that should be in the file
                        read_back = transformed_back(reloaded, read_back)
                    pairs.append((animation, reloaded.skeleton, read_back))
                except Exception as error:
                    report.messages.append(f"WARNING: '{os.path.basename(path)}' could not be read back ({error}); it was measured before writing instead.")
                    pairs.append((animation, self.target.skeleton, transformed(result, True) if moved else result))
                    in_memory += 1
            report.verified_on = "measured on the files read back from disk" if in_memory == 0 else "some measured in memory"
            verify_animations(retargeter, pairs, report, options.samples_per_animation, options.tolerance_degrees)
            if not report.transform_ok:
                report.within_tolerance = False
        tell(steps, "Done.")
        return report


def _bone_positions(character: Character, animation: Animation) -> np.ndarray:
    positions, _, _ = forward_kinematics(character.skeleton, animation.r, animation.t, animation.s)
    return positions


def transform_roots(
    character: Character, animation: Animation, location, rotation_degrees, scale: float, pivot_x: float = 0.0, undo: bool = False
) -> Animation:
    """Moves, turns and scales the whole character by changing only the keys of its root bones.

    The transform is given in the program's space (Y up, the character facing +Z) and is the one the preview shows:
    scale and turn around the point on the floor under the character, then move. undo takes it out again.
    """
    skeleton = character.skeleton
    world = skeleton.world_rot
    turn = qfrom_euler(np.asarray(rotation_degrees, dtype=np.float64)[[1, 0, 2]], "YXZ")
    location = np.asarray(location, dtype=np.float64)
    pivot = np.array([pivot_x, 0.0, 0.0])
    scale = float(scale)
    t, r, s = animation.t.copy(), animation.r.copy(), animation.s.copy()
    for bone in np.nonzero(skeleton.parents < 0)[0]:
        position = qrot(world, t[:, bone])
        rotation = qmul(world, r[:, bone])
        if undo:
            position = qrot(qinv(turn), position - pivot - location) / scale + pivot
            rotation = qmul(qinv(turn), rotation)
            s[:, bone] = s[:, bone] / scale
        else:
            position = qrot(turn, scale * (position - pivot)) + pivot + location
            rotation = qmul(turn, rotation)
            s[:, bone] = s[:, bone] * scale
        t[:, bone] = qrot(qinv(world), position)
        r[:, bone] = qnormalize(qmul(qinv(world), rotation))
    return Animation(animation.name, animation.fps, t, r, s)


def rest_height(character: Character) -> float:
    positions, _, _ = forward_kinematics(character.skeleton, character.skeleton.ref_r)
    return float(np.ptp(positions[:, 1]))
