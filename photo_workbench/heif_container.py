"""Look for standardized depth type declarations when a decoder hides auxiliary items."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import struct

MAX_META_BYTES = 16 * 1024 * 1024
DEPTH_TYPES = {
    "urn:mpeg:hevc:2015:auxid:2",
    "urn:mpeg:mpegb:cicp:systems:auxiliary:depth",
}


def is_depth_type(tag: str) -> bool:
    name = tag.lower()
    if name in DEPTH_TYPES:
        return True
    return ("apple" in name and
            name.rsplit(":", 1)[-1] in {"depth", "depthmap", "disparity", "disparitymap"})


def _boxes(data: bytes, offset: int = 0) -> Iterator[tuple[bytes, bytes]]:
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("HEIF 元数据盒头不完整")
        length, name = struct.unpack_from(">I4s", data, offset)
        header = 8
        if length == 1:
            length, = struct.unpack_from(">Q", data, offset + 8)
            header = 16
        elif length == 0:
            length = len(data) - offset
        if length < header or length > len(data) - offset:
            raise ValueError("HEIF 元数据盒长度无效")
        yield name, data[offset + header: offset + length]
        offset += length


def _metadata(path: Path) -> bytes:
    with path.open("rb") as handle:
        limit = handle.seek(0, 2)
        handle.seek(0)
        while handle.tell() < limit:
            offset = handle.tell()
            length, name = struct.unpack(">I4s", handle.read(8))
            header = 8
            if length == 1:
                length, = struct.unpack(">Q", handle.read(8))
                header = 16
            elif length == 0:
                length = limit - offset
            if length < header or length > limit - offset:
                raise ValueError("HEIF 容器盒长度无效")
            if name == b"meta":
                if length > MAX_META_BYTES:
                    raise ValueError("HEIF 元数据超出检查上限")
                return handle.read(length - header)
            handle.seek(offset + length)
    raise ValueError("未找到 HEIF 图片元数据盒")


def auxiliary_types(path: Path) -> tuple[str, ...]:
    """List declared types. A declaration alone does not prove pixels or alignment."""
    found: set[str] = set()
    meta = _metadata(path)
    for kind, item in _boxes(meta, 4):
        if kind != b"iprp":
            continue
        for prop_kind, properties in _boxes(item):
            if prop_kind != b"ipco":
                continue
            for tag_kind, tag in _boxes(properties):
                if tag_kind == b"auxC" and len(tag) > 4:
                    found.add(tag[4:].split(b"\0", 1)[0].decode("ascii", errors="replace"))
    return tuple(sorted(found))
