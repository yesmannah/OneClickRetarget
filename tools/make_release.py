"""Packs the built program into one zip file for a release.

    python -m PyInstaller OneClickRetarget.spec --noconfirm
    python tools/bundle_converter.py
    python tools/make_release.py

Writes dist/OneClickRetarget-<version>-win64.zip: the contents of dist/OneClickRetarget (with the FBX converter, if it
was bundled) plus README.md and LICENSE.txt, with OneClickRetarget.exe at the top of the zip, so that it is the first
thing in the folder Windows unpacks the zip into. Nothing is installed.
"""
from __future__ import annotations

import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from oneclickretarget import __version__  # noqa: E402


def main() -> int:
    folder = os.path.join(ROOT, "dist", "OneClickRetarget")
    if not os.path.isfile(os.path.join(folder, "OneClickRetarget.exe")):
        print("dist/OneClickRetarget/OneClickRetarget.exe is missing: build the program first.")
        return 1
    if not os.path.isdir(os.path.join(folder, "fbx_converter")):
        print("Note: no fbx_converter folder, so this package reads and writes FBX only where Blender is installed.")
    destination = os.path.join(ROOT, "dist", f"OneClickRetarget-{__version__}-win64.zip")
    count = 0
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for extra, name in (("README.md", "README.md"), ("LICENSE", "LICENSE.txt")):
            archive.write(os.path.join(ROOT, extra), name)
        for current, folders, names in os.walk(folder):
            folders[:] = sorted(name for name in folders if name != "__pycache__")
            for name in sorted(names):
                path = os.path.join(current, name)
                archive.write(path, os.path.relpath(path, folder).replace(os.sep, "/"))
                count += 1
    print(f"{destination}\n{count} files, {os.path.getsize(destination) / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
