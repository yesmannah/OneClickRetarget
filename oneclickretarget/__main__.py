"""Entry point.

  python -m oneclickretarget                       open the window
  python -m oneclickretarget SOURCE TARGET         open the window with both characters loaded
  python -m oneclickretarget SOURCE TARGET -o DIR  retarget on the command line, no window (see --help)
"""
import sys


def _attach_console() -> None:
    """The packaged .exe is a window program without a console. Started from a terminal with command line
    options, it borrows that terminal so the report can be read."""
    if sys.platform != "win32" or (sys.stdout is not None and sys.stderr is not None):
        return
    import ctypes

    if ctypes.windll.kernel32.AttachConsole(-1):
        sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
        sys.stderr = sys.stdout


def main() -> int:
    arguments = sys.argv[1:]
    screenshot = None
    if "--screenshot" in arguments:
        at = arguments.index("--screenshot")
        screenshot = arguments[at + 1]
        del arguments[at : at + 2]
    if any(argument.startswith("-") for argument in arguments):
        _attach_console()
        from .cli import main as cli_main

        return cli_main(arguments)
    from .app import run

    return run(arguments, screenshot)


if __name__ == "__main__":
    sys.exit(main())
