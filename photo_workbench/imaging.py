"""Read photo metadata, color-managed previews and decodable embedded depth maps."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import struct

from PIL import Image, ImageCms, ImageOps
import pillow_heif

from .heif_container import auxiliary_types, is_depth_type

HEIF_EXTENSIONS = {".heic", ".heif"}
MAX_PIXELS = 80_000_000

pillow_heif.options.AUX_IMAGES = True
pillow_heif.options.DEPTH_IMAGES = True


@dataclass(frozen=True)
class DepthMap:
    size: tuple[int, int]
    mode: str
    bit_depth: int | None
    kind: str
    preview: bytes
    encoding: dict[str, int | float] = field(default_factory=dict)
    sample_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class DepthInfo:
    status: str
    maps: tuple[DepthMap, ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class PhotoPreview:
    path: Path
    image_format: str
    size: tuple[int, int]
    orientation: int | None
    bit_depth: int | None
    camera: dict[str, str]
    color: str
    decoded_size: tuple[int, int]
    preview: bytes
    depth: DepthInfo
    auxiliary: dict[str, str] = field(default_factory=dict)


class PhotoReadError(Exception):
    pass


def _guard_size(size: tuple[int, int]) -> None:
    if not all(size) or size[0] * size[1] > MAX_PIXELS:
        raise ValueError("图片尺寸超出安全读取范围")


def _png(image: Image.Image) -> bytes:
    # Fast, lossless transfer to Qt. Never written back to the source.
    with BytesIO() as out:
        image.save(out, format="PNG", compress_level=1)
        return out.getvalue()


def _fit(image: Image.Image, limit: int | None) -> Image.Image:
    if limit is not None:
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    return image


def _profile_preview(
    image: Image.Image, icc: bytes | None, nclx: dict | None, hdr_gain: bool,
) -> tuple[Image.Image, str]:
    alpha = image.getchannel("A") if "A" in image.getbands() else None
    layer = image.getchannel("L") if image.mode == "LA" else image
    if layer.mode in {"RGBA", "P"}:
        layer = layer.convert("RGB")
    elif layer.mode.startswith("I;16"):
        layer = layer.convert("I").point(lambda sample: sample / 257).convert("L")
    if icc:
        try:
            source = ImageCms.ImageCmsProfile(BytesIO(icc))
            name = ImageCms.getProfileDescription(source).strip() or "内嵌 ICC"
            rgb = ImageCms.profileToProfile(layer, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
            note = f"{name} → sRGB 预览"
        except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
            rgb = layer.convert("RGB")
            note = "内嵌 ICC 转换失败，使用普通 RGB 预览"
    else:
        rgb = layer.convert("RGB")
        note = "无内嵌 ICC，以 sRGB 显示"
    if nclx:
        primary = nclx.get("color_primaries")
        transfer = nclx.get("transfer_characteristics")
        matrix = nclx.get("matrix_coefficients")
        note += f"｜NCLX 色域 {primary} / 传递 {transfer} / 矩阵 {matrix}"
        if not icc and primary not in (None, 1, 2):
            note += "（未转换 NCLX 色域）"
    if hdr_gain or (nclx and nclx.get("transfer_characteristics") in (16, 18)):
        note += "｜SDR 基础预览，未重建 HDR"
    if alpha is not None:
        rgb.putalpha(alpha)
    return rgb, note


def _exif_details(image: Image.Image) -> tuple[int | None, dict[str, str]]:
    exif = image.getexif()
    sub = exif.get_ifd(34665) if 34665 in exif else {}
    fields = {
        "品牌": (271, ""), "相机": (272, ""), "镜头": (42036, ""),
        "拍摄时间": (36867, ""), "ISO": (34855, ""), "焦距": (37386, " mm"),
        "光圈": (33437, ""), "快门": (33434, " s"),
    }
    values = {}
    for label, (key, suffix) in fields.items():
        value = sub.get(key, exif.get(key))
        if value is not None:
            values[label] = f"{value}{suffix}"
    return exif.get(274), values


def _depth_thumbnail(item, kind: str, bit_depth: int | None = None) -> DepthMap:
    _guard_size(item.size)
    image = item.to_pillow()
    image.load()
    if image.mode.startswith("I;16") or image.mode in {"I", "F"}:
        integers = image.convert("I")
        low, high = integers.getextrema()
        if low < high:
            preview = integers.point(lambda x: (x - low) * (255.0 / (high - low))).convert("L")
        else:
            preview = Image.new("L", image.size, 128)
    else:
        preview = image.convert("L")
    depth = bit_depth or (16 if image.mode.startswith("I;16") else 8 if image.mode == "L" else None)
    metadata = getattr(item, "info", {}).get("metadata", {})
    keys = ("representation_type", "d_min", "d_max", "z_near", "z_far", "disparity_reference_view")
    encoding = {key: metadata[key] for key in keys if isinstance(metadata.get(key), (int, float))}
    levels = image.getextrema() if len(image.getbands()) == 1 else None
    return DepthMap(image.size, image.mode, depth, kind, _png(_fit(preview, 1200)), encoding, levels)


def _embedded_depth(primary, declared: tuple[str, ...], inspect_error: str) -> DepthInfo:
    candidates = primary.info.get("aux", {})
    errors: list[str] = []
    maps: list[DepthMap] = []
    depth_items = primary.info.get("depth_images", [])
    for index, item in enumerate(depth_items, 1):
        try:
            maps.append(_depth_thumbnail(item, "libheif 深度项", getattr(item, "info", {}).get("bit_depth")))
        except (OSError, ValueError, RuntimeError, TypeError, Image.DecompressionBombError) as error:
            errors.append(f"深度项 {index}：{error}")
    if not maps:
        for tag, identifiers in candidates.items():
            if not is_depth_type(tag):
                continue
            for identifier in identifiers:
                try:
                    image = primary.get_aux_image(identifier)
                    maps.append(_depth_thumbnail(image, tag, getattr(image, "info", {}).get("bit_depth")))
                except (OSError, ValueError, RuntimeError, TypeError, Image.DecompressionBombError) as error:
                    errors.append(f"辅助项 {identifier}：{error}")
    if maps:
        description = "已解码独立深度图像。灰度仅用于查看编码值，距离单位、方向与主图对齐待验证。"
        if errors:
            description += " 另有项目读取失败：" + "；".join(errors)
        return DepthInfo("已读取", tuple(maps), description)
    if depth_items or any(is_depth_type(tag) for tag in (*declared, *candidates)):
        return DepthInfo("检测到但无法读取", detail="；".join(errors) or "解码器未提供可读的主图深度像素。")
    if inspect_error:
        return DepthInfo("检查失败", detail=inspect_error)
    return DepthInfo("未检测到", detail="主图读取未发现标准深度项。")


def _heif(path: Path, limit: int | None, read_depth: bool) -> PhotoPreview:
    declared: tuple[str, ...] = ()
    inspect_error = ""
    if read_depth:
        try:
            declared = auxiliary_types(path)
        except (OSError, ValueError, struct.error) as error:
            inspect_error = str(error)
    try:
        with path.open("rb") as source:
            container = pillow_heif.open_heif(source, convert_hdr_to_8bit=True)
            primary = container[container.primary_index]
            _guard_size(primary.size)
            image = primary.to_pillow()
            _, camera = _exif_details(image)
            orientation = image.info.get("original_orientation")
            info = primary.info
            aux = {}
            for tag, ids in info.get("aux", {}).items():
                sizes = []
                if read_depth:
                    for item_id in ids:
                        try:
                            width, height = primary.get_aux_image(item_id).size
                            sizes.append(f"{width}×{height}")
                        except (OSError, ValueError, RuntimeError, TypeError):
                            sizes.append("尺寸不可读")
                aux[tag] = f"主图 {len(ids)} 项" + (f" · {', '.join(sizes)}" if sizes else "")
            for tag in declared:
                aux.setdefault(tag, "容器声明")
            depth = _embedded_depth(primary, declared, inspect_error) if read_depth else DepthInfo("未检查")
            raster, color = _profile_preview(
                _fit(image, limit), info.get("icc_profile"), info.get("nclx_profile"),
                any("hdrgainmap" in tag.lower() for tag in aux),
            )
            return PhotoPreview(
                path, "HEIC", primary.size, orientation, info.get("bit_depth"), camera,
                color, raster.size, _png(raster), depth, aux,
            )
    except (OSError, ValueError, RuntimeError, TypeError, Image.DecompressionBombError) as error:
        if any(is_depth_type(tag) for tag in declared):
            raise PhotoReadError(f"{path.name}：主图解码失败，已检测到深度类型标记。{error}") from error
        raise


def load_photo(path: Path, limit: int | None = 2000, *, read_depth: bool = True) -> PhotoPreview:
    try:
        if path.suffix.lower() in HEIF_EXTENSIONS:
            return _heif(path, limit, read_depth)
        with path.open("rb") as source, Image.open(source) as image:
            if image.format not in {"JPEG", "MPO", "PNG"}:
                raise ValueError(f"图片实际格式暂未支持：{image.format}")
            _guard_size(image.size)
            orientation, camera = _exif_details(image)
            icc = image.info.get("icc_profile")
            upright = ImageOps.exif_transpose(image)
            if "transparency" in upright.info and upright.mode in {"P", "RGB", "L"}:
                upright = upright.convert("LA" if upright.mode == "L" else "RGBA")
            size = upright.size
            bits = 8
            if image.format == "PNG":
                source.seek(24)
                stored_depth = source.read(1)
                bits = stored_depth[0] if stored_depth else None
            raster, color = _profile_preview(_fit(upright, limit), icc, None, False)
            extra = {}
            if image.format == "MPO":
                extra["JPEG MPF"] = f"{image.n_frames} 幅图像；显示主图，附图类型未验证"
            return PhotoPreview(
                path, "JPEG" if image.format == "MPO" else image.format, size, orientation, bits,
                camera, color, raster.size, _png(raster),
                DepthInfo("未检查", detail="嵌入视差读取适用于 HEIC/HEIF。"), extra,
            )
    except (OSError, ValueError, RuntimeError, TypeError, SyntaxError, Image.DecompressionBombError) as error:
        raise PhotoReadError(f"{path.name}：{error}") from error


def thumbnail(path: Path) -> bytes:
    return load_photo(path, 192, read_depth=False).preview
