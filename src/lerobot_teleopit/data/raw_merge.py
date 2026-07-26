"""Core implementation for merging committed Teleopit raw datasets."""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from uuid import uuid4

from lerobot_teleopit.data.source_schema import IMAGE_KEY, SourceDataset

LOGGER = logging.getLogger(__name__)


def merge_raw_datasets(
    *,
    source_roots: Iterable[str | Path],
    output_root: str | Path,
    force: bool = False,
) -> dict[str, Any]:
    """Copy compatible raw datasets into a new dataset with contiguous episode indices."""
    raw_roots = [source_roots] if isinstance(source_roots, (str, Path)) else source_roots
    roots = [Path(root).expanduser().resolve() for root in raw_roots]
    if len(roots) < 2:
        raise ValueError("At least two source datasets are required")
    if len(set(roots)) != len(roots):
        raise ValueError("Source datasets must be unique")

    sources = [SourceDataset.load(root) for root in roots]
    _validate_compatible_schemas(sources)

    requested_output = Path(output_root).expanduser()
    if requested_output.is_symlink():
        raise ValueError(f"Refusing a symlink output_root: {requested_output}")
    output = requested_output.resolve()
    _validate_output_location(sources, output)
    _validate_output_state(output, force=force)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = _make_sibling_directory(output, "merge")
    try:
        source_reports = _populate_staging(staging, sources)
        merged = SourceDataset.load(staging)
        expected_episodes = sum(len(source.episodes) for source in sources)
        expected_frames = sum(source.total_frames for source in sources)
        if len(merged.episodes) != expected_episodes or merged.total_frames != expected_frames:
            raise AssertionError("Reloaded merged dataset has unexpected episode or frame counts")
        _install_staging(staging, output, force=force)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    return {
        "output_root": str(output),
        "source_datasets": len(sources),
        "episodes": expected_episodes,
        "frames": expected_frames,
        "sources": source_reports,
    }


def _validate_compatible_schemas(sources: list[SourceDataset]) -> None:
    reference = sources[0]
    for source in sources[1:]:
        if source.schema != reference.schema:
            raise ValueError(
                f"Source schema mismatch: {source.schema_path} does not match "
                f"{reference.schema_path}"
            )


def _validate_output_location(sources: list[SourceDataset], output: Path) -> None:
    if output == Path(output.anchor):
        raise ValueError(f"Refusing filesystem root as output_root: {output}")
    for source in sources:
        if (
            output == source.root
            or output.is_relative_to(source.root)
            or source.root.is_relative_to(output)
        ):
            raise ValueError(
                "output_root must be separate from, and must not contain, "
                f"source dataset {source.root}"
            )


def _validate_output_state(output: Path, *, force: bool) -> None:
    if output.is_symlink():
        raise ValueError(f"Refusing a symlink output_root: {output}")
    if not output.exists():
        return
    if output.is_dir():
        if any(output.iterdir()) and not force:
            raise ValueError(f"Output is not empty: {output}; pass --force to replace it")
        return
    if output.is_file():
        if not force:
            raise ValueError(f"Output is a file: {output}; pass --force to replace it")
        return
    raise ValueError(f"Output exists but is not a regular file or directory: {output}")


def _make_sibling_directory(target: Path, label: str) -> Path:
    for _ in range(10):
        candidate = target.parent / f".{target.name}.{label}-{uuid4().hex}"
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError(f"Could not allocate temporary directory beside {target}")


def _populate_staging(
    staging: Path,
    sources: list[SourceDataset],
) -> list[dict[str, Any]]:
    (staging / "data").mkdir()
    (staging / "videos" / "d435i_rgb").mkdir(parents=True)
    shutil.copy2(sources[0].schema_path, staging / "schema.json")

    entries: list[dict[str, object]] = []
    source_reports: list[dict[str, Any]] = []
    output_index = 0
    for source in sources:
        first_output_index = output_index
        LOGGER.info(
            "Merging %s (%d episodes, %d frames)",
            source.root,
            len(source.episodes),
            source.total_frames,
        )
        for episode in source.episodes:
            stem = f"episode_{output_index:06d}"
            data_relative = Path("data") / f"{stem}.h5"
            video_relative = Path("videos") / "d435i_rgb" / f"{stem}.mp4"
            shutil.copy2(episode.data_path, staging / data_relative)
            shutil.copy2(episode.video_path, staging / video_relative)
            entries.append(
                {
                    "episode_index": output_index,
                    "frames": episode.frames,
                    "task": episode.task,
                    "data": data_relative.as_posix(),
                    "videos": {IMAGE_KEY: video_relative.as_posix()},
                }
            )
            LOGGER.info(
                "Copied %s episode %06d as episode %06d",
                source.root,
                episode.index,
                output_index,
            )
            output_index += 1
        source_reports.append(
            {
                "source_root": str(source.root),
                "episodes": len(source.episodes),
                "frames": source.total_frames,
                "output_episode_start": first_output_index,
                "output_episode_end": output_index - 1,
            }
        )

    manifest = "".join(
        json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n" for entry in entries
    )
    (staging / "episodes.jsonl").write_text(manifest, encoding="utf-8")
    return source_reports


def _install_staging(staging: Path, output: Path, *, force: bool) -> None:
    _validate_output_state(output, force=force)
    if not output.exists():
        staging.replace(output)
        return

    backup = _make_sibling_directory(output, "previous")
    previous = backup / "output"
    output.replace(previous)
    try:
        staging.replace(output)
    except BaseException:
        previous.replace(output)
        shutil.rmtree(backup)
        raise
    shutil.rmtree(backup)
