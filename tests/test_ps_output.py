import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import Resource
from PySide6.QtWidgets import QApplication

from photo_workbench.imaging import load_photo
from photo_workbench.project import sha256
from photo_workbench.ps_output import export_saved, find_project, preview_saved
from photo_workbench.ps_dialog import PhotoshopDialog


def write_psd(path, color, compatible=True):
    doc = PSDImage.frompil(Image.new("RGB", (120, 80), color))
    doc.image_resources.get_data(Resource.VERSION_INFO).has_composite = compatible
    doc.save(path)


@pytest.fixture
def sample(tmp_path):
    originals = tmp_path / "只读原片"
    originals.mkdir()
    file = originals / "图像.jpg"
    Image.new("RGB", (130, 150), "red").save(file)
    sidecar = file.with_suffix(".AAE")
    sidecar.write_bytes(b"untouched")
    photo = load_photo(file)
    folder = tmp_path / "输出" / "Photoshop" / "图像-Photoshop"
    folder.mkdir(parents=True)
    path = folder / "手办后期.psd"
    write_psd(path, (5, 61, 204))
    (folder / "recipe.json").write_text(json.dumps({"source_sha256": sha256(file)}))
    return photo, path, sidecar


def test_saved_canvas_exports_and_records_provenance(sample, tmp_path):
    photo, path, sidecar = sample
    root = tmp_path / "输出"
    initial = [sha256(p) for p in (photo.path, path, sidecar)]
    assert find_project(photo, tmp_path, root) == path
    saved = preview_saved(path, photo)
    assert saved.linked and saved.size == (120, 80)
    for fmt in ("PNG", "JPEG", "TIFF", "PSD", "PNG"):
        result = export_saved(saved, photo, root, fmt, 97, 60 if fmt == "JPEG" else None, (sidecar,))
        audit = json.loads((result.parent / "photoshop-export.json").read_bytes())
        assert audit["psd"]["sha256"] == initial[1] and audit["aae"][0]["sha256"] == initial[2]
        assert audit["export"]["sha256"] == sha256(result)
        assert audit["reapplied_local_effects"] is False
        if fmt == "PSD":
            assert result.read_bytes() == path.read_bytes()
        else:
            with Image.open(result) as image:
                assert image.info["icc_profile"]
                assert image.size == ((60, 40) if fmt == "JPEG" else (120, 80))
                assert abs(image.getpixel((0, 0))[2] - 204) <= 2
    assert len(list(root.glob("*-PS-成品*"))) == 5
    assert initial == [sha256(p) for p in (photo.path, path, sidecar)]
    with pytest.raises(ValueError, match="输入"):
        export_saved(saved, photo, photo.path.parent / "子目录", "PNG")


def test_mismatch_or_missing_composite_never_uses_original(sample, tmp_path):
    photo, path, _ = sample
    (path.parent / "recipe.json").write_text('{"source_sha256":"other"}')
    assert find_project(photo, tmp_path, tmp_path / "输出") is None
    with pytest.raises(ValueError, match="不匹配"):
        preview_saved(path, photo)
    other = tmp_path / "手动选择.psd"
    write_psd(other, "blue", False)
    with pytest.raises(ValueError, match="最大兼容性"):
        preview_saved(other, photo)
    other.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="无法读取"):
        preview_saved(other, photo)


def test_changed_psd_same_timestamp_rejected(sample, tmp_path):
    photo, path, _ = sample
    saved = preview_saved(path, photo)
    write_psd(path, (100, 120, 121))
    os.utime(path, ns=(saved.stamp[0], saved.stamp[0]))
    with pytest.raises(ValueError, match="刷新"):
        export_saved(saved, photo, tmp_path / "exports", "PNG")
    assert not (tmp_path / "exports").exists()


def settle(app, dlg):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        app.processEvents()
        if not dlg.busy:
            return
        time.sleep(.01)
    raise AssertionError("dialog job timeout")


def test_ps_window_save_refresh_export(sample, tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    photo, path, sidecar = sample
    opened = []
    monkeypatch.setattr("photo_workbench.ps_dialog.launch_photoshop", lambda file: opened.append(file) or True)
    dlg = PhotoshopDialog(photo, tmp_path / "工作区", None, (sidecar,), output=tmp_path / "输出")
    dlg.show()
    dlg.watch.stop()
    try:
        settle(app, dlg)
        assert dlg.submit.isEnabled() and dlg.saved.path == path
        dlg.edit.click()
        assert opened == [path]
        old = dlg.saved
        new = path.with_name("另存.psd")
        write_psd(new, "lime")
        new.replace(path)
        dlg._poll()
        assert not dlg.submit.isEnabled() and dlg.saved is None
        dlg._poll()
        settle(app, dlg)
        assert dlg.saved.digest != old.digest and dlg.submit.isEnabled()
        dlg.format.setCurrentIndex(1)
        assert not dlg.quality.isEnabled()
        dlg.submit.click()
        settle(app, dlg)
        with Image.open(dlg.last_export) as result:
            assert result.getpixel((1, 1)) == (0, 255, 0)
        dlg.format.setCurrentIndex(3)
        assert not dlg.limit.isEnabled()
        path.rename(new)
        dlg._poll()
        assert not dlg.submit.isEnabled()
        dlg._bind(new)
        settle(app, dlg)
        assert dlg.saved.path == new
    finally:
        dlg.close()


def test_new_package_waits_for_photoshop_save(sample, tmp_path, monkeypatch):
    from photo_workbench.depth import Masks
    from photo_workbench.postprocess import Recipe
    import numpy as np
    photo, _, _ = sample
    app = QApplication.instance() or QApplication([])
    opened = []
    monkeypatch.setattr("photo_workbench.ps_dialog.launch_photoshop", lambda file: opened.append(file) or True)
    settings = Recipe(), Masks(np.zeros((150, 130), np.uint8)).layers
    dlg = PhotoshopDialog(photo, tmp_path / "工作区", None, output=tmp_path / "新建", settings=settings)
    dlg.watch.stop()
    try:
        settle(app, dlg)
        assert not dlg.submit.isEnabled()
        dlg.create.click()
        settle(app, dlg)
        assert opened == [dlg.path.parent / "Build-PSD.jsx"] and opened[0].exists()
        assert not dlg.submit.isEnabled() and dlg.waiting
        write_psd(dlg.path, "yellow")
        dlg._poll()
        dlg._poll()
        settle(app, dlg)
        assert dlg.submit.isEnabled() and dlg.saved.linked
    finally:
        dlg.close()
