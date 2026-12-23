"""Command line use, without the window.

  python -m oneclickretarget SOURCE TARGET -o OUTPUT_FOLDER
  python -m oneclickretarget SOURCE TARGET --info        (only show what was detected)
"""
from __future__ import annotations

import argparse
import sys

from .characterizer import MANUAL_BONE_LABELS, ManualBones, manual_bones_from_definition
from .formats import WRITE_FORMATS, load_character
from .session import Session, add_animation_file, characterize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oneclickretarget", description="Retarget skeletal animations from a source character to a target character.")
    parser.add_argument("source", help="source character (.glb .gltf .vrm .bvh .fbx) with its animations")
    parser.add_argument("target", help="target character (.glb .gltf .vrm .bvh .fbx)")
    parser.add_argument("-o", "--output", help="folder the retargeted animations are written to")
    parser.add_argument("--animations", nargs="*", help="names of the source animations to retarget (default: all)")
    parser.add_argument("--add", nargs="*", default=[], action="extend", help="extra animation files for the source skeleton (may be given more than once)")
    parser.add_argument("--format", choices=WRITE_FORMATS, help="output format (default: same as the target file)")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--suffix", default="_RTG")
    parser.add_argument("--t-pose", action="store_true", help="put both characters into a T-pose first")
    parser.add_argument("--no-exact-alignment", action="store_true")
    parser.add_argument("--no-match-bone-counts", action="store_true")
    parser.add_argument("--no-direction-pass", action="store_true")
    parser.add_argument("--ik", action="store_true", help="match hand and foot positions (bone directions match less exactly)")
    parser.add_argument("--no-overwrite", action="store_true", help="keep existing files and write numbered copies instead")
    parser.add_argument("--no-extra-bones", action="store_true", help="leave twist bones and other bones outside the chains in their reference pose")
    parser.add_argument("--no-floor-match", action="store_true", help="do not raise or lower the animation to bring the feet to the floor")
    parser.add_argument("--no-foot-lock", action="store_true", help="let the feet slide where the proportions make them, instead of holding a standing foot still")
    parser.add_argument("--no-key-all-bones", action="store_true", help="write keys only for bones that move")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--target-location", type=float, nargs=3, metavar=("X", "Y", "Z"), help="move the target in the saved animations (its own units, Y up, +Z forward)")
    parser.add_argument("--target-rotation", type=float, nargs=3, metavar=("X", "Y", "Z"), help="turn the target in the saved animations (degrees)")
    parser.add_argument("--target-scale", type=float, help="scale the target in the saved animations")
    parser.add_argument("--samples", type=int, default=12, help="poses compared per animation")
    parser.add_argument("--tolerance", type=float, default=1.0, help="degrees above which a chain is marked FAIL")
    parser.add_argument("--info", action="store_true", help="show the detected chains and stop")
    keys = ", ".join(MANUAL_BONE_LABELS)
    parser.add_argument("--source-bones", nargs="*", metavar="KEY=BONE", help=f"pick source bones by hand; missing keys are filled from detection. Keys: {keys}")
    parser.add_argument("--target-bones", nargs="*", metavar="KEY=BONE", help="pick target bones by hand, same keys")
    return parser


def manual_bones(character, role: str, picks: list[str]) -> ManualBones:
    """Bones picked on the command line, on top of whatever detection finds."""
    bones = manual_bones_from_definition(characterize(character, role).definition)
    for pick in picks:
        key, _, value = pick.partition("=")
        if key not in MANUAL_BONE_LABELS:
            raise ValueError(f"'{key}' is not a bone key. Use one of: {', '.join(MANUAL_BONE_LABELS)}")
        setattr(bones, key, value)
    return bones


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    session = Session()
    options = session.options
    options.prefix = args.prefix
    options.suffix = args.suffix
    options.use_t_pose = args.t_pose
    options.exact_bone_alignment = not args.no_exact_alignment
    options.match_chain_bone_counts = not args.no_match_bone_counts
    options.match_bone_directions_per_frame = not args.no_direction_pass
    options.enable_ik = args.ik
    options.overwrite_existing = not args.no_overwrite
    options.key_all_bones = not args.no_key_all_bones
    options.move_twist_and_extra_bones = not args.no_extra_bones
    options.keep_feet_on_floor = not args.no_floor_match
    options.lock_standing_feet = not args.no_foot_lock
    options.verify = not args.no_verify
    if args.target_location or args.target_rotation or args.target_scale:
        options.apply_target_transform = True
        options.target_location = tuple(args.target_location or (0.0, 0.0, 0.0))
        options.target_rotation = tuple(args.target_rotation or (0.0, 0.0, 0.0))
        options.target_scale = args.target_scale or 1.0
    options.samples_per_animation = args.samples
    options.tolerance_degrees = args.tolerance

    try:
        session.source = load_character(args.source)
        session.target = load_character(args.target)
        for path in args.add:
            for note in add_animation_file(session.source, path):
                print(note)
        if args.source_bones is not None:
            session.source_manual = manual_bones(session.source, "Source", args.source_bones)
        if args.target_bones is not None:
            session.target_manual = manual_bones(session.target, "Target", args.target_bones)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    ok = session.build()
    if args.info or not ok:
        print("\n".join(session.messages))
        if ok:
            for pair in session.retargeter.pairs:
                source_names = [session.source.skeleton.names[bone] for bone in pair.source_bones]
                target_names = [session.target.skeleton.names[bone] for bone in pair.target_bones]
                print(f"  {pair.name:<16} {' > '.join(source_names)}   ==>   {' > '.join(target_names)}")
            print("Source animations: " + ", ".join(animation.name for animation in session.source.animations))
        return 0 if ok else 1

    if not args.output:
        print("ERROR: give an output folder with -o (or use --info).", file=sys.stderr)
        return 2
    animations = session.source.animations
    if args.animations:
        wanted = set(args.animations)
        animations = [animation for animation in animations if animation.name in wanted]
    report = session.export(animations, args.output, args.format)
    print(report.to_string(options.tolerance_degrees))
    return 0 if report.success else 1


if __name__ == "__main__":
    sys.exit(main())
