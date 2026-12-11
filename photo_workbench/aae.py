"""Inspect Apple adjustment sidecars without replaying their edits."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from pathlib import Path
import plistlib
import zlib
from xml.parsers.expat import ExpatError

MAX_BYTES = 2 * 1024 * 1024
EDIT_FIELDS = {
    "Crop": {"xOrigin", "yOrigin", "width", "height", "straightenAngle", "constraintWidth",
             "constraintHeight", "pitch", "yaw", "auto"},
    "DepthEffect": {"aperture", "focusRect", "glassesMatteAllowed"},
    "SemanticStyle": {"version", "tone", "color", "cast", "intensity", "enabled"},
}
PLIST_FIELDS = (
    "adjustmentEditorBundleID", "adjustmentFormatIdentifier", "adjustmentFormatVersion",
    "adjustmentBaseVersion", "adjustmentTimestamp", "adjustmentRenderTypes",
)


@dataclass(frozen=True)
class Edit:
    identifier: str
    enabled: bool | None
    version: str | None
    settings: dict = field(default_factory=dict)
    uninterpreted: tuple[str, ...] = ()


@dataclass(frozen=True)
class Sidecar:
    path: Path
    status: str
    sha256: str | None = None
    outer: dict = field(default_factory=dict)
    payload_format: str | None = None
    metadata: dict = field(default_factory=dict)
    edits: tuple[Edit, ...] = ()
    uninterpreted: tuple[str, ...] = ()
    error: str | None = None


def _visible(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, datetime):
        result = value.isoformat()
        return result if value.tzinfo else result + "Z"
    if isinstance(value, bytes):
        return f"二进制字段（{len(value)} 字节）"
    if isinstance(value, list) and len(value) <= 32:
        return [_visible(item) if not isinstance(item, (dict, list)) else "结构化字段" for item in value]
    return "结构化字段"


def _parse_payload(payload: bytes) -> tuple[str, dict]:
    stripped = payload.lstrip()
    if stripped.startswith((b"<?xml", b"<plist", b"bplist00")):
        value = plistlib.loads(payload)
        kind = "plist"
    elif stripped.startswith(b"{"):
        value = json.loads(payload)
        kind = "JSON"
    else:
        for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS):
            try:
                decoder = zlib.decompressobj(wbits)
                decoded = decoder.decompress(payload, MAX_BYTES + 1)
            except zlib.error:
                continue
            if len(decoded) > MAX_BYTES or decoder.unconsumed_tail:
                raise ValueError("解压后的编辑记录超出大小限制")
            if decoder.eof and not decoder.unused_data:
                value = json.loads(decoded)
                kind = "raw DEFLATE + JSON" if wbits < 0 else "zlib + JSON"
                break
        else:
            raise ValueError("无法识别或完整解压 Apple 编辑载荷")
    if not isinstance(value, dict):
        raise ValueError("编辑载荷的根节点应为字典")
    return kind, value


def _read_edit(value: dict) -> Edit:
    identifier = str(value.get("identifier", "未知操作"))
    settings = value.get("settings", {})
    settings = settings if isinstance(settings, dict) else {}
    known = EDIT_FIELDS.get(identifier, set())
    visible = {}
    unknown = set(settings) - known
    for key in sorted(known & settings.keys()):
        if key == "focusRect" and isinstance(settings[key], dict):
            visible[key] = {axis: _visible(settings[key][axis]) for axis in "xywh" if axis in settings[key]}
            unknown.update(f"focusRect.{axis}" for axis in settings[key] if axis not in "xywh")
        else:
            visible[key] = _visible(settings[key])
    if identifier == "DepthEffect" and isinstance(settings.get("depthInfo"), dict):
        depth_info = settings["depthInfo"]
        fields = {"capturedAperture", "minimumAperture", "maximumAperture"}
        visible["depthInfo"] = {key: _visible(depth_info[key]) for key in sorted(depth_info.keys() & fields)}
        unknown.discard("depthInfo")
        unknown.update(f"depthInfo.{key}" for key in depth_info if key not in fields)
    enabled = value.get("enabled")
    return Edit(
        identifier, enabled if isinstance(enabled, bool) else None,
        str(value["formatVersion"]) if "formatVersion" in value else None,
        visible, tuple(sorted(unknown)),
    )


def read_sidecar(path: Path) -> Sidecar:
    try:
        with path.open("rb") as source:
            data = source.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("AAE 文件超出读取大小限制")
        digest = hashlib.sha256(data).hexdigest()
        outer = plistlib.loads(data)
        if not isinstance(outer, dict):
            raise ValueError("AAE 的 plist 根节点应为字典")
    except (OSError, ValueError, TypeError, RecursionError, ExpatError, plistlib.InvalidFileException) as error:
        return Sidecar(path, "读取失败", error=str(error))

    metadata = {key: _visible(outer[key]) for key in PLIST_FIELDS if key in outer}
    unknown = tuple(sorted(set(outer) - set(PLIST_FIELDS) - {"adjustmentData"}))
    payload = outer.get("adjustmentData")
    if not isinstance(payload, bytes) or not payload:
        return Sidecar(path, "仅外层可读", digest, metadata, uninterpreted=unknown,
                       error="无可读取的 adjustmentData")
    try:
        kind, structured = _parse_payload(payload)
        raw_metadata = structured.get("metadata")
        details = {}
        if isinstance(raw_metadata, dict):
            details = {
                key: _visible(raw_metadata[key]) for key in ("masterWidth", "masterHeight", "orientation")
                if key in raw_metadata
            }
        if "formatVersion" in structured:
            details["formatVersion"] = _visible(structured["formatVersion"])
        values = structured.get("adjustments", [])
        if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
            raise ValueError("无法解释编辑列表的结构")
        edits = tuple(_read_edit(value) for value in values)
        nested_unknown = set(structured) - {"adjustments", "formatVersion", "metadata"}
        if isinstance(raw_metadata, dict):
            nested_unknown.update(
                f"metadata.{key}" for key in raw_metadata if key not in details
            )
        return Sidecar(path, "参数已读取", digest, metadata, kind, details, edits,
                       tuple(sorted(set(unknown) | nested_unknown)))
    except (ValueError, TypeError, RecursionError, ExpatError, plistlib.InvalidFileException) as error:
        return Sidecar(path, "仅外层可读", digest, metadata, uninterpreted=unknown, error=str(error))
