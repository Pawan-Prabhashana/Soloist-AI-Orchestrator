"""Runs model-written code in a separate process with CPU, memory and time limits.

This contains accidents such as infinite loops. It is not a security boundary: run the
benchmark in a container or throwaway VM if you do not trust the model.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass

_LIMITS = """
import resource
for kind, cap in ((resource.RLIMIT_CPU, {cpu}), (resource.RLIMIT_AS, {memory}),
                  (resource.RLIMIT_FSIZE, 1 << 20)):
    try:
        resource.setrlimit(kind, (cap, cap))
    except (ValueError, OSError):
        pass
"""


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    error: str = ""


def run_python(
    code: str,
    tests: Iterable[str],
    imports: Iterable[str] = (),
    timeout: float = 6.0,
    memory_mb: int = 512,
) -> SandboxResult:
    # the CPU limit is a backstop, so it must not fire before the wall-clock timeout
    limits = _LIMITS.format(cpu=math.ceil(timeout) + 1, memory=memory_mb << 20)
    sentinel = "soloist-all-tests-ran"
    program = "\n".join([limits, *imports, code, *tests, f"print({sentinel!r})"])
    with tempfile.TemporaryDirectory() as workdir:
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-"],
                input=program,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=workdir,
                env={},
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, "timed out")
    # exit code alone is not enough: code that calls sys.exit(0) never reaches the tests
    if done.returncode == 0 and done.stdout.rstrip().endswith(sentinel):
        return SandboxResult(True)
    lines = done.stderr.strip().splitlines()
    return SandboxResult(False, lines[-1][:300] if lines else "exited before the tests finished")
