"""Copies the FBX converter (Blender) into the built program folder, so FBX works on computers without it.

    python tools/bundle_converter.py [destination]

The default destination is dist/OneClickRetarget/fbx_converter. The copy leaves out what a background conversion never
uses (render kernels, debug symbols, translations, packaging tools); the licence files are kept, because Blender is
distributed under the GNU GPL: see fbx_converter/ABOUT.txt, which this script writes.
"""
from __future__ import annotations

import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oneclickretarget.io_fbx import BUNDLED_FOLDER, find_blender  # noqa: E402

# paths relative to the Blender folder, "*" stands for the version folder (3.6)
LEFT_OUT = (
    "blender.pdb",  # cycles_kernel_oneapi_aot.dll (126 MB) must stay: blender.exe does not start without it
    "blender-launcher.exe",
    "BlendThumb.dll",
    "BlendThumb.lib",
    "readme.html",
    "oculus.json",
    "*/scripts/addons/cycles/lib",
    "*/datafiles/locale",
    "*/python/lib/venv",
    "*/python/lib/ensurepip",
    "*/python/lib/site-packages/pip",
    "*/python/lib/site-packages/Cython",
    "*/python/lib/site-packages/setuptools",
    "*/python/lib/site-packages/mesonbuild",
)

ABOUT = """FBX converter
=============

This folder holds Blender {version}, unchanged except that files a background conversion never uses were left out
(render kernels, debug symbols, translations, packaging tools). One Click Retarget starts it as a separate program,
without a window, to read and to write FBX files.

Blender is free software under the GNU General Public License; the licence texts are in the folder "license" and in
copyright.txt. Its source code is available from https://www.blender.org/download/ and https://projects.blender.org.

Deleting this folder only turns FBX support off (unless Blender is installed on the computer); glTF, GLB, VRM and BVH
files do not need it.
"""


def main() -> int:
    os.environ["OCR_NO_BUNDLED_CONVERTER"] = "1"  # copy from the installed one, never from an earlier copy
    executable = find_blender()
    if not executable:
        print("Blender was not found on this computer, so there is nothing to copy.")
        return 1
    source = os.path.dirname(os.path.abspath(executable))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    destination = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(root, "dist", "OneClickRetarget", BUNDLED_FOLDER)
    versions = [name for name in os.listdir(source) if name[:1].isdigit() and os.path.isdir(os.path.join(source, name))]
    skipped = set()
    for pattern in LEFT_OUT:
        for version in versions if pattern.startswith("*/") else [""]:
            skipped.add(os.path.normcase(os.path.normpath(os.path.join(source, pattern.replace("*", version, 1)))))

    def ignore(folder: str, names: list[str]) -> list[str]:
        return [name for name in names if os.path.normcase(os.path.join(folder, name)) in skipped or name.endswith(".cmd") or name == "__pycache__"]

    if os.path.isdir(destination):
        shutil.rmtree(destination)
    shutil.copytree(source, destination, ignore=ignore)
    with open(os.path.join(destination, "ABOUT.txt"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(ABOUT.format(version=versions[0] if versions else ""))
    size = sum(os.path.getsize(os.path.join(folder, name)) for folder, _, names in os.walk(destination) for name in names)
    print(f"Copied {source}\n    to {destination}\n    {size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
