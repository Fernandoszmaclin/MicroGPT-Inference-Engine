"""Build the optional attention library next to the Python package."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .native import _library_path


def resolve_compiler(compiler: str | None = None, *, platform: str | None = None) -> str:
    selected = compiler if compiler is not None else os.environ.get("CC") or None
    if selected is not None:
        executable = shutil.which(selected)
        if executable is None:
            raise ValueError(f"compiler {selected!r} was not found on PATH")
        return executable

    target = sys.platform if platform is None else platform
    candidates = ("cl", "clang-cl", "gcc", "clang") if target == "win32" else ("cc", "clang", "gcc")
    for candidate in candidates:
        executable = shutil.which(candidate)
        if executable is not None:
            return executable
    tried = ", ".join(candidates)
    raise ValueError(f"no C compiler found on PATH (tried: {tried}); set CC or pass --cc")


def build_native(compiler: str | None = None) -> Path:
    destination = _library_path().resolve()
    source = destination.with_name("attention.c")
    executable = resolve_compiler(compiler)

    with TemporaryDirectory(prefix="microgpt-", dir=destination.parent) as temp:
        output = Path(temp) / destination.name
        if Path(executable).stem.lower() in {"cl", "clang-cl"}:
            command = [executable, "/nologo", "/O2", "/std:c11", "/LD", str(source), f"/Fe:{output}"]
        else:
            link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            command = [executable, "-O2", "-std=c11", link]
            if sys.platform != "win32":
                command.append("-fPIC")
            command.extend([str(source), "-o", str(output), "-lm"])
        subprocess.run(command, cwd=temp, check=True)
        output.replace(destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", help="compiler executable (defaults to CC or the platform compiler)")
    args = parser.parse_args()
    try:
        print(f"Built {build_native(args.cc)}")
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
