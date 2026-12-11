"""Prepare full-resolution assets for Photoshop JSX and UXP scripts."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .depth import resize_mask
from .imaging import PhotoPreview
from .postprocess import EffectLayer, Recipe, effects
from .project import SRGB, audit, full_source, geometry_for, new_folder, safe_destination, save_recipe

SCRIPT = Path(__file__).resolve().parent.parent / "photoshop" / "导入手办后期.psjs"
JSX_TEMPLATE = SCRIPT.with_name("handoff.jsx.in")


def write_jsx(directory: Path, spec: dict) -> None:
    template = JSX_TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(spec, ensure_ascii=True, allow_nan=False)
    (directory / "Build-PSD.jsx").write_text(template.replace("__PACKAGE__", payload), encoding="utf-8")


def _layer(directory: Path, key: str, layer: EffectLayer) -> dict:
    raster = f"layer-{key}.png"
    png_mask = f"layer-{key}-mask.png"
    raw_mask = f"layer-{key}-mask.gray"
    Image.fromarray(layer.image).save(directory / raster, "PNG", icc_profile=SRGB)
    Image.fromarray(layer.mask).save(directory / png_mask, "PNG")
    (directory / raw_mask).write_bytes(layer.mask.tobytes())
    return dict(name=layer.name, raster=raster, mask=raw_mask, mask_png=png_mask, visible=layer.visible)


def build_handoff(
    photo: PhotoPreview, root: Path, recipe: Recipe, masks: dict[str, np.ndarray],
    aae: tuple[Path, ...] = (),
) -> Path:
    directory = new_folder(safe_destination(root, photo.path), photo.path.stem + "-Photoshop")
    rgb, alpha = full_source(photo)
    h, w = rgb.shape[:2]
    geometry = geometry_for(photo, masks)
    preview, layers = effects(rgb, masks, geometry, recipe, include_layers=True)
    original = Image.fromarray(rgb)
    if alpha is not None:
        original.putalpha(Image.fromarray(alpha))
    original.save(directory / "original.png", "PNG", icc_profile=SRGB)
    subject = resize_mask(masks["subject"], w, h)
    inventory = [_layer(directory, "subject", EffectLayer("Subject Mask", rgb, subject, False))]
    ids = {"Depth Effect": "depth", "Retouch": "retouch", "Detail Enhancement": "detail",
           "Background Denoise": "denoise", "AI Retouch": "ai"}
    inventory.extend(_layer(directory, ids[layer.name], layer) for layer in layers)
    # Enabled base adjustments remain editable in Adobe. This reference preserves the local preview exactly.
    Image.fromarray(preview).save(directory / "reference.png", "PNG", icc_profile=SRGB)
    color_mask = 255 - resize_mask(masks["protect"], w, h)
    (directory / "adjustment-mask.gray").write_bytes(color_mask.tobytes())
    Image.fromarray(color_mask).save(directory / "adjustment-mask.png", "PNG")
    manifest = audit(photo, recipe, masks, geometry.source, aae)
    save_recipe(directory, manifest, masks)
    ps = {"schema": 1, "width": w, "height": h, "layers": inventory,
          "adjustment_mask": "adjustment-mask.gray",
          "settings": manifest["recipe"], "output": "手办后期.psd"}
    (directory / "photoshop.json").write_text(json.dumps(ps, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(SCRIPT, directory / SCRIPT.name)
    write_jsx(directory, ps)
    return directory
