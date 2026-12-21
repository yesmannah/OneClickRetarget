"""Packs the built program into one zip file for a release.

    python -m PyInstaller OneClickRetarget.spec --noconfirm
    python tools/bundle_converter.py
    python tools/make_release.py

Writes two files, the ones a release offers for download:

    dist/OneClickRetarget-<version>-win64.zip   unpack and run, nothing is installed
    dist/OneClickRetarget-<version>-Setup.exe   installs for the current user, with shortcuts and an uninstaller

The setup program is tools/installer.cs, compiled with the C# compiler that is part of Windows, with the zip appended
to it. --setup-only builds it from a zip that is already there.

The zip: the contents of dist/OneClickRetarget (with the FBX converter, if it
was bundled) plus README.md and LICENSE.txt, with OneClickRetarget.exe at the top of the zip, so that it is the first
thing in the folder Windows unpacks the zip into. Nothing is installed.
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from oneclickretarget import __version__  # noqa: E402


CSC = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Microsoft.NET", "Framework64", "v4.0.30319", "csc.exe")


def make_setup(zip_path: str) -> str:
    """Compiles tools/installer.cs and appends the zip to it. Returns the path of the setup program."""
    tools = os.path.join(ROOT, "tools")
    setup = os.path.abspath(os.path.join(ROOT, "dist", f"OneClickRetarget-{__version__}-Setup.exe"))
    code = open(os.path.join(tools, "installer.cs"), encoding="utf-8").read().replace("@VERSION@", __version__)
    source = setup + ".cs"
    with open(source, "w", encoding="utf-8-sig") as handle:
        handle.write(code)
    try:
        result = subprocess.run(
            [CSC, "/nologo", "/target:winexe", "/optimize+", "/platform:anycpu", "/out:" + setup,
             "/win32icon:" + os.path.join(ROOT, "oneclickretarget", "assets", "icon.ico"),
             "/win32manifest:" + os.path.join(tools, "app.manifest"),
             "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.IO.Compression.dll", "/r:Microsoft.CSharp.dll", source],
            capture_output=True, text=True, encoding="mbcs", errors="replace",
        )
    finally:
        os.remove(source)
    if result.returncode:
        raise SystemExit(f"installer.cs did not compile:\n{result.stdout}{result.stderr}")
    # the setup program finds the zip by the 16 bytes at its own end (see installer.cs)
    with open(setup, "ab") as out, open(zip_path, "rb") as archive:
        shutil.copyfileobj(archive, out, 1 << 20)
        out.write(struct.pack("<q", os.path.getsize(zip_path)) + b"OCRTGTPK")
    return setup


def main() -> int:
    destination = os.path.join(ROOT, "dist", f"OneClickRetarget-{__version__}-win64.zip")
    if "--setup-only" in sys.argv:
        setup = make_setup(destination)
        print(f"{setup}\n{os.path.getsize(setup) / 1e6:.0f} MB")
        return 0
    folder = os.path.join(ROOT, "dist", "OneClickRetarget")
    # --folder=PATH packs another build folder, for when the program in dist/OneClickRetarget is running
    for argument in sys.argv[1:]:
        if argument.startswith("--folder="):
            folder = os.path.abspath(argument.split("=", 1)[1])
    if not os.path.isfile(os.path.join(folder, "OneClickRetarget.exe")):
        print(f"{folder}: OneClickRetarget.exe is missing: build the program first.")
        return 1
    if not os.path.isdir(os.path.join(folder, "fbx_converter")):
        print("Note: no fbx_converter folder, so this package reads and writes FBX only where Blender is installed.")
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
    setup = make_setup(destination)
    print(f"{setup}\n{os.path.getsize(setup) / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
