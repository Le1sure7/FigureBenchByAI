"""Read-only input discovery and persistent photo associations."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sqlite3
from collections.abc import Callable, Iterable, Iterator

IMAGE_EXTENSIONS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
CANDIDATE_EXTENSIONS = IMAGE_EXTENSIONS | {".aae", ".dng"}
APPLE_VARIANT = re.compile(r"^img_([eo])(\d+)$", re.IGNORECASE)


def path_key(path: Path) -> str:
    return os.path.normcase(str(path.absolute()))


def _identity(path: Path) -> tuple[str, str]:
    stem = path.stem.casefold()
    variant = APPLE_VARIANT.fullmatch(stem)
    if variant and (variant[1] == "e" or path.suffix.lower() == ".aae"):
        stem = f"img_{variant[2]}"
    return path_key(path.parent), stem


def _role(path: Path) -> str:
    extension = path.suffix.lower()
    if extension == ".aae":
        return "sidecar"
    if extension == ".dng":
        return "raw"
    variant = APPLE_VARIANT.fullmatch(path.stem)
    if variant and variant[1].lower() == "e":
        return "edited"
    return "original"


@dataclass(frozen=True)
class PhotoAsset:
    key: str
    originals: tuple[Path, ...]
    edited: tuple[Path, ...]
    sidecars: tuple[Path, ...]
    raw: tuple[Path, ...]
    selected: Path | None = None

    @property
    def primary(self) -> Path | None:
        if self.selected in self.originals and self.selected is not None:
            return self.selected
        if len(self.originals) == 1:
            return self.originals[0]
        if not self.originals and len(self.edited) == 1:
            return self.edited[0]
        return None

    @property
    def title(self) -> str:
        return (self.primary or self.files[0]).stem

    @property
    def files(self) -> tuple[Path, ...]:
        return self.originals + self.edited + self.sidecars + self.raw


def _assemble(key: str, paths: Iterable[Path], selected: Path | None = None) -> PhotoAsset:
    roles: dict[str, list[Path]] = {name: [] for name in ("original", "edited", "sidecar", "raw")}
    for path in sorted(set(paths), key=lambda path: (path.name.casefold(), path.name)):
        roles[_role(path)].append(path)
    return PhotoAsset(
        key,
        tuple(roles["original"]),
        tuple(roles["edited"]),
        tuple(roles["sidecar"]),
        tuple(roles["raw"]),
        selected if selected in roles["original"] else None,
    )


def discover(
    target: Path, cancelled: Callable[[], bool] = lambda: False,
) -> list[PhotoAsset]:
    """Find supported inputs, including siblings when a single file is selected."""
    target = target.absolute()
    if target.is_dir():
        def fail(error: OSError) -> None:
            raise error

        def folders() -> Iterator[tuple[Path, list[str]]]:
            for root, subfolders, names in os.walk(target, onerror=fail):
                if cancelled():
                    return
                parent = Path(root)
                subfolders[:] = [
                    name for name in sorted(subfolders)
                    if not (parent / name).is_symlink() and not (parent / name).is_junction()
                ]
                yield parent, names
    else:
        if target.suffix.lower() not in CANDIDATE_EXTENSIONS:
            raise ValueError(f"不支持导入 {target.suffix or '无扩展名的文件'}")

        def folders() -> Iterator[tuple[Path, list[str]]]:
            yield target.parent, [entry.name for entry in target.parent.iterdir()]

    wanted = None if target.is_dir() else _identity(target)
    grouped: dict[tuple[str, str], list[Path]] = {}
    for parent, names in folders():
        for name in names:
            if cancelled():
                return []
            path = parent / name
            if path.suffix.lower() not in CANDIDATE_EXTENSIONS or path.is_symlink():
                continue
            identity = _identity(path)
            if (wanted is None or identity == wanted) and path.is_file():
                grouped.setdefault(identity, []).append(path)
    return [
        _assemble(f"{folder}|{stem}", paths)
        for (folder, stem), paths in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0]))
    ]


class Catalog:
    """SQLite stores path references; the photo files are never opened for output."""

    def __init__(self, database: Path) -> None:
        self.database = database
        database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_key TEXT PRIMARY KEY,
                    selected_path TEXT
                );
                CREATE TABLE IF NOT EXISTS files (
                    asset_key TEXT NOT NULL REFERENCES assets(asset_key) ON DELETE CASCADE,
                    path_key TEXT NOT NULL,
                    path TEXT NOT NULL,
                    PRIMARY KEY (asset_key, path_key)
                );
                """
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database)
        try:
            with connection:
                connection.execute("PRAGMA foreign_keys = ON")
                yield connection
        finally:
            connection.close()

    def add(self, assets: Iterable[PhotoAsset]) -> None:
        with self.connect() as connection:
            for asset in assets:
                connection.execute(
                    "INSERT OR IGNORE INTO assets (asset_key) VALUES (?)", (asset.key,)
                )
                connection.execute("DELETE FROM files WHERE asset_key = ?", (asset.key,))
                connection.executemany(
                    "INSERT INTO files (asset_key, path_key, path) VALUES (?, ?, ?)",
                    ((asset.key, path_key(path), str(path)) for path in asset.files),
                )

    def choose(self, asset: PhotoAsset, original: Path) -> None:
        if original not in asset.originals:
            raise ValueError("请选择此条目的原片候选文件")
        with self.connect() as connection:
            connection.execute(
                "UPDATE assets SET selected_path = ? WHERE asset_key = ?", (str(original), asset.key)
            )

    def assets(self) -> list[PhotoAsset]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT a.asset_key, a.selected_path, f.path
                FROM assets a JOIN files f ON a.asset_key = f.asset_key
                ORDER BY a.asset_key, f.path
                """
            )
            records: dict[str, tuple[Path | None, list[Path]]] = {}
            for key, selected, file in rows:
                _, paths = records.setdefault(key, (Path(selected) if selected else None, []))
                paths.append(Path(file))
        return sorted(
            (_assemble(key, paths, selected) for key, (selected, paths) in records.items()),
            key=lambda asset: (asset.title.casefold(), asset.key),
        )
