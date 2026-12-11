"""Use Photoshop's saved, merged image, never a reconstruction of its layers."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import shutil

from PIL import Image, ImageCms
from psd_tools import PSDImage
from psd_tools.constants import ColorMode, Resource

from . import __version__
from .imaging import MAX_PIXELS, PhotoPreview
from .project import DEFAULT_OUTPUT, FORMATS, new_folder, safe_destination, save_raster, sha256


@dataclass(frozen=True)
class SavedPSD:
    path: Path
    stamp: tuple[int, int, int]
    digest: str
    source_digest: str
    linked: bool
    size: tuple[int, int]
    depth: int
    profile: str
    thumbnail: bytes


def stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        info = path.stat()
        return info.st_mtime_ns, info.st_size, info.st_ino
    except OSError:
        return None


def _matching_recipe(path: Path, digest: str) -> bool:
    recipe = path.parent / "recipe.json"
    if not recipe.is_file():
        return False
    data = json.loads(recipe.read_bytes())
    if not isinstance(data, dict) or data.get("source_sha256") != digest:
        raise ValueError("此工程的原片记录与当前照片不匹配，请切换照片或选择对应的 PSD。")
    return True


def find_project(photo: PhotoPreview, workspace: Path, output: Path = DEFAULT_OUTPUT) -> Path | None:
    """Only auto-select local handoffs that match the actual original bytes."""
    digest = sha256(photo.path)
    choices = []
    for parent in (workspace / "Photoshop", output / "Photoshop", output):
        try:
            folders = list(parent.iterdir())
        except OSError:
            continue
        for folder in folders:
            if not folder.name.casefold().startswith((photo.path.stem + "-Photoshop").casefold()):
                continue
            path = folder / "手办后期.psd"
            info = stamp(path)
            try:
                if info and _matching_recipe(path, digest):
                    choices.append((info[0], path))
            except (ValueError, OSError):
                continue
    return max(choices)[1] if choices else None


def read_composite(path: Path) -> tuple[Image.Image, int, str]:
    try:
        psd = PSDImage.open(path)
    except Exception as exc:
        raise ValueError("PSD 无法读取。请等待 Photoshop 保存完成，再刷新预览。") from exc
    if psd.width * psd.height > MAX_PIXELS or psd.color_mode != ColorMode.RGB or psd.depth not in (8, 16):
        raise ValueError("请用 Photoshop 另存 RGB 8 或 16 位 PSD，画布不超过 8000 万像素。")
    if not psd.has_preview():
        raise ValueError("PSD 缺少合成图。请在 Photoshop 另存 PSD 时勾选「最大兼容性」，然后重新选择。")
    try:
        image = psd.topil(apply_icc=False)
    except Exception as exc:
        raise ValueError("无法解码合成图。请用 Photoshop 以最大兼容性重新保存。") from exc
    if image is None or image.mode not in ("RGB", "RGBA") or image.size != psd.size:
        raise ValueError("没有完整的 RGB 合成图，请在 Photoshop 以最大兼容性另存。")
    icc = psd.image_resources.get_data(Resource.ICC_PROFILE)
    name = "无 ICC，按 sRGB 读取"
    if icc:
        try:
            profile = ImageCms.ImageCmsProfile(BytesIO(icc))
            name = ImageCms.getProfileDescription(profile).strip()
            image = ImageCms.profileToProfile(image, profile, ImageCms.createProfile("sRGB"),
                                               outputMode=image.mode)
        except (ImageCms.PyCMSError, ValueError, OSError, TypeError) as exc:
            raise ValueError("PSD 的颜色配置无法解析，请在 PS 转换为 sRGB 并另存。") from exc
    return image, psd.depth, name


def preview_saved(path: Path, photo: PhotoPreview) -> SavedPSD:
    path = path.resolve()
    version = stamp(path)
    if path.suffix.lower() != ".psd" or not version:
        raise ValueError("未找到 PSD，请先在 Photoshop 保存，或选择已有 PSD。")
    source = sha256(photo.path)
    linked = _matching_recipe(path, source)
    image, depth, profile = read_composite(path)
    size = image.size
    image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    preview = BytesIO()
    image.save(preview, format="PNG", compress_level=1)
    digest = sha256(path)
    if stamp(path) != version:
        raise ValueError("Photoshop 正在保存，请稍后刷新。")
    return SavedPSD(path, version, digest, source, linked, size, depth, profile, preview.getvalue())


def export_saved(saved: SavedPSD, photo: PhotoPreview, output: Path, fmt: str,
                 quality: int = 98, max_side: int | None = None, sidecars=()) -> Path:
    root = safe_destination(output, photo.path)
    if fmt not in FORMATS and fmt != "PSD":
        raise ValueError("请选择 JPEG、PNG、TIFF 或 PSD。")
    if saved.source_digest != sha256(photo.path):
        raise ValueError("原片已变化，请重新选择照片。")
    if stamp(saved.path) != saved.stamp or sha256(saved.path) != saved.digest:
        raise ValueError("PSD 已变化，请先刷新预览，再导出。")
    if fmt != "PSD":
        image, _, _ = read_composite(saved.path)
    if stamp(saved.path) != saved.stamp:
        raise ValueError("PSD 在读取时发生变化，请刷新预览。")
    stem = photo.path.stem + "-PS"
    directory = new_folder(root, stem + "-成品")
    result = directory / (stem + (".psd" if fmt == "PSD" else FORMATS[fmt]))
    record = directory / "photoshop-export.json"
    try:
        if fmt == "PSD":
            with saved.path.open("rb") as source, result.open("xb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            digest = sha256(result)
            if digest != saved.digest:
                raise ValueError("PSD 副本校验失败，请刷新后重试。")
            export = dict(format=fmt, sha256=digest, path=str(result), size=saved.size,
                          bit_depth=saved.depth, profile=saved.profile)
        else:
            export = save_raster(image, result, fmt, quality, max_side)
        manifest = dict(schema=1, app=__version__, source=str(photo.path), source_sha256=saved.source_digest,
                        aae=[dict(file=str(p), sha256=sha256(p)) for p in sidecars if p.is_file()],
                        psd=dict(path=str(saved.path), sha256=saved.digest, mtime_ns=saved.stamp[0],
                                 size=saved.size, bit_depth=saved.depth, profile=saved.profile,
                                 link="recipe" if saved.linked else "manual"),
                        rendering="psd-copy" if fmt == "PSD" else "photoshop-saved-composite",
                        reapplied_local_effects=False, export=export)
        with record.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
        if stamp(saved.path) != saved.stamp:
            raise ValueError("导出过程中 PSD 又被保存了，请确认新预览后重试。")
    except Exception:
        # Only our two new output files, never the PSD or the source directory.
        record.unlink(missing_ok=True)
        result.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return result
