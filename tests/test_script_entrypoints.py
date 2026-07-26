from __future__ import annotations

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SCRIPTS = (
    "merge_raw_datasets.py",
    "convert_dataset.py",
    "validate_dataset.py",
    "create_policy_manifest.py",
    "train_policy.py",
    "run_policy_server.py",
)


@pytest.mark.parametrize("script_name", PUBLIC_SCRIPTS)
def test_public_script_help_runs_directly(script_name: str) -> None:
    python_path = str(PROJECT_ROOT / "src")
    if existing := os.environ.get("PYTHONPATH"):
        python_path = f"{python_path}{os.pathsep}{existing}"
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / script_name),
            "--help",
        ],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": python_path},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_package_publishes_no_console_scripts() -> None:
    document = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "scripts" not in document["project"]


def test_src_contains_no_cli_entrypoints() -> None:
    violations = []
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        imports_argparse = any(
            (isinstance(node, ast.Import) and any(alias.name == "argparse" for alias in node.names))
            or (isinstance(node, ast.ImportFrom) and node.module == "argparse")
            for node in ast.walk(tree)
        )
        has_module_entrypoint = 'if __name__ == "__main__":' in source
        if imports_argparse or has_module_entrypoint:
            violations.append(str(path.relative_to(PROJECT_ROOT)))
    assert violations == []
