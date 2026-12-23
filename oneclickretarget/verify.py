"""Measures how closely a retargeted animation follows its source, chain by chain. Same metric as the Unreal plugin.

- Chains with the same number of bones: the direction of every bone is compared with its source bone.
- The spine: the line from its lowest bone to the neck is compared, which is how far the character leans or bends.
- Chains with different bone counts, or a single bone ("ends"): the first and the last bone have to turn exactly
  as far as their source bones do over the animation. Bones in between have no partner to compare with.
- Legs whose standing feet are locked: thigh and shin are bent on purpose, so they are measured on their own and only
  told, not judged; the foot still has to point like the source's.
- The body as a whole: a frame built from the hips (right to left) and the spine (pelvis to chest) is compared between
  source and result. Bone directions alone can agree while the whole body faces the other way; this catches it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mathutil import angle_between, normalize, qangle, qinv, qmul, qslerp
from .retarget import Retargeter
from .skeleton import Animation, Skeleton, forward_kinematics


@dataclass
class ChainError:
    target_chain: str
    source_chain: str
    mean_degrees: float = 0.0
    max_degrees: float = 0.0
    num_samples: int = 0
    exact_comparison: bool = False
    ends_only: bool = False


@dataclass
class Report:
    success: bool = False
    within_tolerance: bool = False
    messages: list[str] = field(default_factory=list)
    unmapped_target_chains: list[str] = field(default_factory=list)
    num_mapped_chains: int = 0
    exported_files: list[str] = field(default_factory=list)
    chain_errors: list[ChainError] = field(default_factory=list)
    num_verified_animations: int = 0
    num_unmeasured_chains: int = 0
    mean_error_degrees: float = 0.0
    max_error_degrees: float = 0.0
    verified_on: str = ""
    # largest angle between the body frame (hips and spine) of the source and of the result; -1 if not measured
    body_orientation_degrees: float = -1.0
    # largest angle by which a thigh or shin was turned to keep a standing foot still; -1 if feet are not locked
    locked_leg_degrees: float = -1.0
    # False when a Target Transform was asked for and the saved file does not hold it
    transform_ok: bool = True

    def to_string(self, tolerance_degrees: float) -> str:
        lines = ["RESULT: retarget finished." if self.success else "RESULT: retarget FAILED."]
        lines += self.messages
        lines.append(f"Chains mapped: {self.num_mapped_chains}, unmapped on target: {len(self.unmapped_target_chains)}.")
        if self.unmapped_target_chains:
            lines.append("  Unmapped (these bones will NOT follow the source): " + ", ".join(self.unmapped_target_chains))
        lines.append(f"Animations exported: {len(self.exported_files)}.")

        if self.chain_errors:
            num_exact = sum(1 for error in self.chain_errors if error.exact_comparison)
            num_ends = len(self.chain_errors) - num_exact
            lines.append(f"Verified {self.num_verified_animations} animations{' (' + self.verified_on + ')' if self.verified_on else ''}.")
            lines.append(
                f"Error on the {len(self.chain_errors)} measured chains ({num_exact} bone by bone, {num_ends} at their ends): "
                f"mean {self.mean_error_degrees:.3f} deg, max {self.max_error_degrees:.3f} deg (tolerance {tolerance_degrees:.2f} deg)."
            )
            if self.body_orientation_degrees >= 0.0:
                lines.append(
                    f"Body orientation (hips and spine as a whole) differs from the source by at most {self.body_orientation_degrees:.1f} deg "
                    f"(above {BODY_ORIENTATION_LIMIT:.0f} deg the body faces another way; smaller values come from different proportions)."
                )
            if self.locked_leg_degrees >= 0.0:
                lines.append(
                    f"Lock Standing Feet turned thighs and shins by up to {self.locked_leg_degrees:.1f} deg to keep standing feet still. "
                    "That is wanted and not counted as an error."
                )
            if not self.transform_ok:
                lines.append("VERDICT: NOT as asked: the Target Transform is not in the saved files (see the error above).")
            elif self.within_tolerance:
                lines.append("VERDICT: every measured chain follows the source within the tolerance.")
            elif self.max_error_degrees <= tolerance_degrees:
                lines.append("VERDICT: measured chains are within the tolerance, but some target chains are unmapped (see above).")
            else:
                lines.append("VERDICT: NOT within tolerance. See the chains below.")
            for error in self.chain_errors:
                lines.append(
                    f"  {'FAIL' if error.max_degrees > tolerance_degrees else ' ok '} {error.target_chain:<24} <- {error.source_chain:<24} "
                    f"mean {error.mean_degrees:7.3f}  max {error.max_degrees:7.3f}{'  (ends)' if error.ends_only else ''}"
                )
            if num_ends > 0:
                lines.append(
                    "  '(ends)' chains have a different number of bones on source and target, or a single bone. Their first and last "
                    "bone are checked to turn exactly as far as on the source. Bones in between have no partner to compare with."
                )
            if self.num_unmeasured_chains > 0:
                lines.append(f"  {self.num_unmeasured_chains} mapped chains could not be measured.")
        elif self.success:
            lines.append("Accuracy was not measured.")
        return "\n".join(lines)


BODY_ORIENTATION_LIMIT = 45.0


def _body_frame(pos: np.ndarray, pelvis: int, chest: int, left: int, right: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotation matrices [F, 3, 3] of the body (columns: right hip to left hip, forward, pelvis to chest) and a valid mask."""
    across, ok_across = normalize(pos[:, left] - pos[:, right])
    up, ok_up = normalize(pos[:, chest] - pos[:, pelvis])
    forward, ok_forward = normalize(np.cross(across, up))
    up = np.cross(forward, across)
    return np.stack([across, forward, up], axis=-1), ok_across & ok_up & ok_forward


def _body_bones(retargeter: Retargeter) -> tuple[list[str], list[str]] | None:
    """Names of pelvis, chest, left thigh and right thigh on the source and on the target."""
    names = []
    for skeleton, chains, pelvis in (
        (retargeter.source, retargeter.source_chains, retargeter.source_pelvis),
        (retargeter.target, retargeter.target_chains, retargeter.target_pelvis),
    ):
        if not all(chains.get(key) for key in ("Spine", "LeftLeg", "RightLeg")):
            return None
        bones = (pelvis, chains["Spine"][-1], chains["LeftLeg"][0], chains["RightLeg"][0])
        names.append([skeleton.names[bone] for bone in bones])
    return names[0], names[1]


@dataclass
class _Probe:
    name: str
    # (source from, source to, target from, target to) as bone names
    segments: list[tuple[str, str, str, str]] = field(default_factory=list)
    # (source bone, target bone) that have to turn equally far over the animation
    turns: list[tuple[str, str]] = field(default_factory=list)
    # like segments, but bent on purpose (Lock Standing Feet)
    locked: list[tuple[str, str, str, str]] = field(default_factory=list)
    sum_degrees: float = 0.0
    max_degrees: float = 0.0
    num_samples: int = 0


def build_probes(retargeter: Retargeter) -> list[_Probe]:
    source, target = retargeter.source, retargeter.target
    probes = []
    bent = {bone for _, leg in retargeter.lock_legs for bone in leg[:2]}
    for pair in retargeter.pairs:
        probe = _Probe(pair.name)
        if pair.whole or pair.bridged or (pair.one_to_one and pair.segments and retargeter.options.exact_bone_alignment):
            for segment in pair.segments:
                (probe.locked if segment.target_from in bent else probe.segments).append(
                    (source.names[segment.source_from], source.names[segment.source_to], target.names[segment.target_from], target.names[segment.target_to])
                )
        if not probe.segments:
            if pair.target_bones[0] not in bent:
                probe.turns.append((source.names[pair.source_bones[0]], target.names[pair.target_bones[0]]))
            # a target chain of one bone can only follow one source bone: it is given the first one
            # the tip of a BVH branch ("End Site") is a point without a rotation of its own: nothing to compare there
            if len(pair.target_bones) > 1 and pair.target_bones[-1] not in target.end_sites:
                probe.turns.append((source.names[pair.source_bones[-1]], target.names[pair.target_bones[-1]]))
        probes.append(probe)
    return probes


def sample_animation(animation: Animation, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local transforms at arbitrary times (seconds), interpolated between frames."""
    position = np.clip(np.asarray(times) * animation.fps, 0.0, max(animation.num_frames - 1, 0))
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, animation.num_frames - 1)
    alpha = (position - low)[:, None, None]
    t = animation.t[low] * (1.0 - alpha) + animation.t[high] * alpha
    s = animation.s[low] * (1.0 - alpha) + animation.s[high] * alpha
    r = qslerp(animation.r[low], animation.r[high], np.broadcast_to(alpha[..., 0], animation.r[low].shape[:-1]))
    return t, r, s


def verify_animations(
    retargeter: Retargeter,
    pairs: list[tuple[Animation, Skeleton, Animation]],
    report: Report,
    samples_per_animation: int = 12,
    tolerance_degrees: float = 1.0,
) -> None:
    """pairs holds (source animation, skeleton the result was read with, result animation).

    The result skeleton is usually the target read back from the exported file, so bones are looked up by name.
    """
    source = retargeter.source
    probes = build_probes(retargeter)
    num_samples = max(1, samples_per_animation)
    body = _body_bones(retargeter)

    for source_animation, result_skeleton, result_animation in pairs:
        length = min(source_animation.duration, result_animation.duration)
        times = np.linspace(0.0, length, num_samples) if num_samples > 1 else np.zeros(1)
        st, sr, ss = sample_animation(source_animation, times)
        tt, tr, ts = sample_animation(result_animation, times)
        source_pos, source_rot, _ = forward_kinematics(source, sr, st, ss)
        target_pos, target_rot, _ = forward_kinematics(result_skeleton, tr, tt, ts)

        if body is not None:
            source_body = [source.index(name) for name in body[0]]
            target_body = [result_skeleton.index(name) for name in body[1]]
            if min(source_body + target_body) >= 0:
                source_frame, source_ok = _body_frame(source_pos, *source_body)
                target_frame, target_ok = _body_frame(target_pos, *target_body)
                valid = source_ok & target_ok
                if np.any(valid):
                    between = np.einsum("fij,fij->f", source_frame, target_frame)  # trace of A^T B
                    degrees = np.degrees(np.arccos(np.clip((between - 1.0) / 2.0, -1.0, 1.0)))[valid]
                    report.body_orientation_degrees = max(report.body_orientation_degrees, float(degrees.max()))

        sampled = False
        for probe in probes:
            for source_from, source_to, target_from, target_to in probe.segments:
                indices = (source.index(source_from), source.index(source_to), result_skeleton.index(target_from), result_skeleton.index(target_to))
                if min(indices) < 0:
                    continue
                source_dir, source_ok = normalize(source_pos[:, indices[1]] - source_pos[:, indices[0]])
                target_dir, target_ok = normalize(target_pos[:, indices[3]] - target_pos[:, indices[2]])
                valid = source_ok & target_ok
                if not np.any(valid):
                    continue
                degrees = angle_between(source_dir, target_dir)[valid]
                probe.sum_degrees += float(degrees.sum())
                probe.max_degrees = max(probe.max_degrees, float(degrees.max()))
                probe.num_samples += int(degrees.size)
                sampled = True
            for source_from, source_to, target_from, target_to in probe.locked:
                indices = (source.index(source_from), source.index(source_to), result_skeleton.index(target_from), result_skeleton.index(target_to))
                if min(indices) >= 0:
                    source_dir, source_ok = normalize(source_pos[:, indices[1]] - source_pos[:, indices[0]])
                    target_dir, target_ok = normalize(target_pos[:, indices[3]] - target_pos[:, indices[2]])
                    degrees = angle_between(source_dir, target_dir)[source_ok & target_ok]
                    report.locked_leg_degrees = max(report.locked_leg_degrees, float(degrees.max(initial=0.0)))
            for source_bone, target_bone in probe.turns:
                source_index = source.index(source_bone)
                target_index = result_skeleton.index(target_bone)
                if source_index < 0 or target_index < 0:
                    continue
                sampled = True
                if len(times) < 2:
                    continue
                # how far each bone has turned since the first sample; this does not depend on the retarget pose
                source_turn = qmul(source_rot[1:, source_index], qinv(source_rot[0, source_index]))
                target_turn = qmul(target_rot[1:, target_index], qinv(target_rot[0, target_index]))
                degrees = qangle(source_turn, target_turn)
                probe.sum_degrees += float(degrees.sum())
                probe.max_degrees = max(probe.max_degrees, float(degrees.max()))
                probe.num_samples += int(degrees.size)
        if sampled:
            report.num_verified_animations += 1
        else:
            report.messages.append(f"WARNING: '{result_animation.name}' could not be sampled for verification.")

    total = 0.0
    total_samples = 0
    for probe in probes:
        if probe.num_samples == 0:
            report.num_unmeasured_chains += 1
            continue
        report.chain_errors.append(
            ChainError(
                target_chain=probe.name,
                source_chain=probe.name,
                mean_degrees=probe.sum_degrees / probe.num_samples,
                max_degrees=probe.max_degrees,
                num_samples=probe.num_samples,
                exact_comparison=bool(probe.segments),
                ends_only=not probe.segments,
            )
        )
        total += probe.sum_degrees
        total_samples += probe.num_samples
        report.max_error_degrees = max(report.max_error_degrees, probe.max_degrees)
    report.chain_errors.sort(key=lambda error: -error.max_degrees)
    if total_samples > 0:
        report.mean_error_degrees = total / total_samples
        report.within_tolerance = report.max_error_degrees <= tolerance_degrees and not report.unmapped_target_chains
    if report.body_orientation_degrees > BODY_ORIENTATION_LIMIT:
        report.within_tolerance = False
        report.messages.append(
            f"WARNING: the body of the result faces {report.body_orientation_degrees:.0f} deg away from the source "
            "(hips and spine as a whole). Check which way the characters face in their reference poses."
        )
