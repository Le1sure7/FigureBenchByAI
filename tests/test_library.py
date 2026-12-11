import json
from pathlib import Path
import plistlib
import struct
import zlib

from PIL import Image, ImageCms
import pytest

from photo_workbench.aae import read_sidecar, MAX_BYTES
from photo_workbench.catalog import Catalog, discover
from photo_workbench.heif_container import auxiliary_types, is_depth_type
from photo_workbench.imaging import load_photo, PhotoReadError


def test_iphone_versions_and_ambiguity_persist(tmp_path):
    source = tmp_path / "手办"
    source.mkdir()
    for name in ("IMG_1234.HEIC", "IMG_1234.JpG", "IMG_E1234.HEIC",
                 "IMG_1234.AAE", "IMG_O1234.aae", "IMG_6543.aae", "IMG_6544.DNG"):
        (source / name).touch()
    other = source / "另一张"
    other.mkdir()
    (other / "IMG_1234.HEIC").touch()
    [asset] = discover(source / "IMG_E1234.HEIC")
    assert asset.primary is None
    assert len(asset.originals) == 2 and len(asset.edited) == 1 and len(asset.sidecars) == 2
    database = tmp_path / "catalog.sqlite3"
    catalog = Catalog(database)
    catalog.add(discover(source))
    assert len(catalog.assets()) == 4
    jpg = source / "IMG_1234.JpG"
    catalog.choose(asset, jpg)
    catalog.add(discover(source / "IMG_O1234.aae"))
    actual = next(item for item in Catalog(database).assets() if item.key == asset.key)
    assert actual.primary == jpg and len(actual.files) == 5
    assert discover(source, lambda: True) == []


def test_aae_readable_and_unknown_fields(tmp_path):
    path = tmp_path / "IMG_O0023.AAE"
    compress = zlib.compressobj(wbits=-15)
    data = {"adjustments": [{"identifier": "DepthEffect", "enabled": True,
                             "settings": {"aperture": 5, "focusRect": {"x": 0.4, "w": 0.1},
                                          "depthInfo": {"d": 2, "capturedAperture": 5},
                                          "unknownField": {"v": 24}}}]}
    payload = compress.compress(json.dumps(data).encode()) + compress.flush()
    path.write_bytes(plistlib.dumps({"adjustmentData": payload, "adjustmentFormatVersion": "1.11"}))
    before = path.read_bytes()
    result = read_sidecar(path)
    assert result.status == "参数已读取"
    assert result.edits[0].settings["aperture"] == 5
    assert result.edits[0].settings["focusRect"] == {"x": 0.4, "w": 0.1}
    assert set(result.edits[0].uninterpreted) == {"depthInfo.d", "unknownField"}
    assert path.read_bytes() == before


@pytest.mark.parametrize("unreadable", [b"opaque", zlib.compress(b"a" * (MAX_BYTES + 1))])
def test_aae_valid_outer_bad_payload(tmp_path, unreadable):
    path = tmp_path / "bad.AAE"
    path.write_bytes(plistlib.dumps({"adjustmentData": unreadable}))
    result = read_sidecar(path)
    assert result.status == "仅外层可读"
    assert not result.edits and result.error


def test_malformed_xml(tmp_path):
    path = tmp_path / "bad.AAE"
    path.write_bytes(b'<?xml version="1.0"?><plist><dict>')
    assert read_sidecar(path).status == "读取失败"


def test_read_png_jpeg_and_bad_file(tmp_path):
    png = tmp_path / "透明.png"
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("RGBA", (240, 180), (120, 30, 160, 127)).save(png, icc_profile=icc)
    data = load_photo(png, 120)
    assert data.size == (240, 180) and data.decoded_size == (120, 90)
    assert data.bit_depth == 8 and "→ sRGB" in data.color
    jpeg = tmp_path / "旋转.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (30, 20)).save(jpeg, exif=exif)
    result = load_photo(jpeg)
    assert result.size == (20, 30) and result.orientation == 6
    broken = tmp_path / "坏.HEIC"
    broken.write_bytes(b"broken")
    with pytest.raises(PhotoReadError, match="坏"):
        load_photo(broken)


def test_aux_type_distinguishes_matte_gain_and_depth(tmp_path):
    def box(name, content):
        return struct.pack(">I4s", 8 + len(content), name) + content

    def tag(value):
        return box(b"auxC", b"\0" * 4 + value + b"\0")

    tags = [b"urn:mpeg:hevc:2015:auxid:2", b"urn:com:apple:photo:2018:aux:portraiteffectsmatte",
            b"urn:com:apple:photo:2020:aux:hdrgainmap"]
    path = tmp_path / "aux.heic"
    path.write_bytes(box(b"meta", b"\0" * 4 + box(b"iprp", box(b"ipco", b"".join(map(tag, tags))))))
    assert len(auxiliary_types(path)) == 3
    assert [name for name in auxiliary_types(path) if is_depth_type(name)] == [tags[0].decode()]
