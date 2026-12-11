import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from photo_workbench.desktop import MainWindow


def wait_for(app, condition, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for a desktop action")


def test_desktop_import_switch_preview_and_reopen(tmp_path):
    samples = tmp_path / "示例"
    samples.mkdir()
    original = samples / "IMG_0001.JPG"
    Image.new("RGB", (120, 60), "red").save(original)
    Image.new("RGB", (90, 60), "blue").save(samples / "IMG_E0001.JPG")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "workspace")
    window.show()
    try:
        window.start_import(original)
        wait_for(app, lambda: window.photo is not None)
        assert window.list.count() == 1 and window.versions.count() == 2
        assert window.photo.path == original
        window.versions.setCurrentIndex(1)
        wait_for(app, lambda: window.photo is not None and window.photo.path != original)
        assert window.photo.size == (90, 60)
        assert "Apple 编辑版" in window.tab_metadata.toPlainText()
        window.zoom.click()
        wait_for(app, lambda: window.canvas.actual_size)
        window.zoom.click()
        assert not window.canvas.actual_size
    finally:
        window.close()
    reopened = MainWindow(tmp_path / "workspace")
    try:
        wait_for(app, lambda: reopened.photo is not None)
        assert reopened.list.count() == 1
    finally:
        reopened.close()


def test_editor_direct_export_and_protection_view(tmp_path):
    from photo_workbench.editor import EditorDialog
    from photo_workbench.imaging import load_photo

    source = tmp_path / "源图"
    source.mkdir()
    photo = source / "样例.jpg"
    Image.new("RGB", (160, 112), (201, 172, 150)).save(photo)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "workspace")
    editor = EditorDialog(load_photo(photo), tmp_path / "workspace", window, auto=False)
    editor.show()
    try:
        assert not editor.recipe().depth_on
        assert editor.controls.tabText(editor.controls.currentIndex()) == "导出"
        editor.output.setText(str(tmp_path / "成品"))
        editor._export()
        wait_for(app, lambda: not editor.busy)
        assert len(list((tmp_path / "成品").glob("*/*.jpg"))) == 1
        editor.controls.setCurrentIndex(1)
        editor.brush.setCurrentIndex(3)
        assert editor.view.currentText() == "保护区"
    finally:
        editor.close()
        window.close()
