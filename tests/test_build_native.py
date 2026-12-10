import os
import unittest
from unittest.mock import patch

from microgpt.build_native import resolve_compiler


class TestResolveCompiler(unittest.TestCase):
    def test_windows_falls_back_from_cl_to_gcc_and_clang(self):
        found = {"gcc": r"C:\mingw64\bin\gcc.exe"}
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("microgpt.build_native.shutil.which", side_effect=found.get),
        ):
            self.assertEqual(resolve_compiler(platform="win32"), r"C:\mingw64\bin\gcc.exe")

        clang_only = {"clang": r"C:\LLVM\bin\clang.exe"}
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("microgpt.build_native.shutil.which", side_effect=clang_only.get),
        ):
            self.assertEqual(resolve_compiler(platform="win32"), r"C:\LLVM\bin\clang.exe")

    def test_explicit_cc_env_does_not_silently_fallback(self):
        found = {"gcc": "/usr/bin/gcc"}
        with (
            patch.dict(os.environ, {"CC": "missing-cc"}, clear=True),
            patch("microgpt.build_native.shutil.which", side_effect=found.get),
        ):
            with self.assertRaisesRegex(ValueError, "missing-cc"):
                resolve_compiler(platform="linux")

    def test_no_compiler_found_lists_attempted_candidates(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("microgpt.build_native.shutil.which", return_value=None),
        ):
            with self.assertRaisesRegex(ValueError, "cl, clang-cl, gcc, clang"):
                resolve_compiler(platform="win32")

    def test_posix_fallback_order(self):
        attempts: list[str] = []

        def fake_which(name: str) -> str | None:
            attempts.append(name)
            return "/usr/bin/gcc" if name == "gcc" else None

        with (
            patch.dict(os.environ, {}, clear=True),
            patch("microgpt.build_native.shutil.which", side_effect=fake_which),
        ):
            self.assertEqual(resolve_compiler(platform="linux"), "/usr/bin/gcc")
        self.assertEqual(attempts, ["cc", "clang", "gcc"])


if __name__ == "__main__":
    unittest.main()
