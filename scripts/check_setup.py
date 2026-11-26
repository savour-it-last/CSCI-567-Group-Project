import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class SetupChecks(unittest.TestCase):
    def run_setup(
        self, system: str, architecture: str, docker_status: int | None, mode: str
    ) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            uname = directory / "uname"
            uname.write_text(
                f'#!/bin/sh\ncase "$1" in -s) echo {system};; -m) echo {architecture};; esac\n',
                encoding="utf-8",
            )
            uname.chmod(0o755)
            if docker_status is not None:
                docker = directory / "docker"
                docker.write_text(
                    '#!/bin/sh\nprintf "DOCKER %s\\n" "$*"\n'
                    f'if [ "$1" = info ]; then exit {docker_status}; fi\n',
                    encoding="utf-8",
                )
                docker.chmod(0o755)

            environment = os.environ.copy()
            # Only our command fixtures are on PATH. Any accidental installation
            # command fails rather than reaching sudo, curl, or package managers.
            environment["PATH"] = str(directory)
            script = Path(__file__).resolve().parents[1] / "setup.sh"
            return subprocess.run(
                [
                    "/bin/bash",
                    "-c",
                    # Avoid discovering real Desktop apps during fixture tests.
                    'source "$1"; find_mac_cli() { :; }; main "$2"',
                    "setup-test",
                    str(script),
                    mode,
                ],
                env=environment,
                check=False,
                capture_output=True,
                text=True,
            )

    def test_mac_detection_without_installation(self) -> None:
        result = self.run_setup("Darwin", "arm64", None, "--check")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Darwin / arm64", result.stdout)
        self.assertIn("Docker is not installed", result.stderr)

    def test_existing_linux_docker_is_reused(self) -> None:
        result = self.run_setup("Linux", "x86_64", 0, "install")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("skipping installation", result.stderr)
        self.assertIn("DOCKER run --rm hello-world", result.stdout)
        self.assertIn("Docker is ready", result.stdout)

    def test_check_does_not_run_a_container(self) -> None:
        result = self.run_setup("Darwin", "x86_64", 0, "--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("DOCKER run", result.stdout)

    def test_unavailable_engine_is_an_error(self) -> None:
        result = self.run_setup("Linux", "x86_64", 1, "--check")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Start its engine or request access", result.stderr)

    def test_unsupported_os_does_not_install(self) -> None:
        result = self.run_setup("FreeBSD", "x86_64", None, "--check")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Use macOS or Linux", result.stderr)


if __name__ == "__main__":
    unittest.main()
