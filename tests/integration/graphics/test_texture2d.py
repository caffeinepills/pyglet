import unittest
from ctypes import c_ubyte
from unittest.mock import patch

import pyglet
import pytest

from pyglet.enums import AddressMode, ComponentFormat, TextureFilter, TextureType
from pyglet.graphics import Texture, PixelData, Texture3D, TextureArray, TextureAtlas
from pyglet.image import ImageData
from pyglet.window import Window
from tests.annotations import GraphicsAPIGroups, skip_graphics_api


def colorbyte(color):
    return bytes((color,))


class TestTextureUploadFetch(unittest.TestCase):
    def setUp(self):
        self.w = Window(visible=False)

    def tearDown(self) -> None:
        self.w.close()

    def create_image(self, width, height, color):
        pixel = colorbyte(color) * 3 + colorbyte(255)
        data = pixel * (width * height)
        return ImageData(width, height, 'RGBA', data)

    def test_upload_fetch_2d(self):
        width, height = 4, 4
        data = colorbyte(25) + colorbyte(50) + colorbyte(75) + colorbyte(100)
        data = data * (width * height)
        image = ImageData(width, height, 'RGBA', data)

        texture = Texture.create(width, height, blank_data=True)
        texture.upload(image, 0, 0, 0)

        fetched = texture.get_image_data()
        fetched_bytes = bytes(fetched.get_bytes('RGBA', fetched.width * 4))
        self.assertEqual(fetched_bytes, data)


    def test_region_upload_fetch(self):
        width, height = 4, 4
        base = self.create_image(width, height, 0)
        texture = Texture.create(width, height, blank_data=True)
        texture.upload(base, 0, 0, 0)

        region = self.create_image(2, 2, 7)
        texture.upload(region, 1, 1, 0)

        fetched = texture.get_image_data()
        data = fetched.get_bytes('RGBA', fetched.width * 4)
        self.assertEqual(data[5 * 4], 7)
        self.assertEqual(data[6 * 4], 7)
        self.assertEqual(data[9 * 4], 7)
        self.assertEqual(data[10 * 4], 7)

    def test_upload_invalid_level(self):
        texture = Texture.create(4, 4, blank_data=True)
        with self.assertRaisesRegex(Exception, "Mipmap level must be non-negative"):
            texture.upload(self.create_image(2, 2, 1), 0, 0, 0, level=-1)



def test_pixel_data_pitch_bytes_and_image_view():
    data = bytearray(3 * 2 * 4 * 4)
    pixels = PixelData(3, 2, ComponentFormat.RGBA, "f", data)

    assert pixels.pitch == 3 * 4 * 4
    assert bytes(pixels) == bytes(data)

    image_data = pixels.to_image_data()
    assert image_data._current_data is data  # noqa: SLF001
    assert image_data.data_type == "f"
    assert image_data.pitch == pixels.pitch


def test_texture_fetch_can_be_saved(test_window, tmp_path):
    width, height = 4, 3
    data = bytes(
        component
        for y in range(height)
        for x in range(width)
        for component in (x, y, x + y, 255)
    )
    texture = Texture.create(width, height, blank_data=True, context=test_window.context)
    texture.upload(ImageData(width, height, 'RGBA', data), 0, 0, 0)

    filename = tmp_path / 'texture.png'
    texture.fetch().save(str(filename))

    loaded = pyglet.image.load(str(filename))
    assert (loaded.width, loaded.height) == (width, height)
    assert loaded.get_bytes('RGBA', width * 4) == data


def test_texture_region_fetch_can_be_saved(test_window, tmp_path):
    width, height = 4, 3
    data = bytes(
        component
        for y in range(height)
        for x in range(width)
        for component in (x, y, x + y, 255)
    )
    texture = Texture.create(width, height, blank_data=True, context=test_window.context)
    texture.upload(ImageData(width, height, 'RGBA', data), 0, 0, 0)

    filename = tmp_path / 'region.png'
    texture.get_region(1, 1, 2, 2).fetch().save(str(filename))

    loaded = pyglet.image.load(str(filename))
    expected = b''.join(
        data[(y * width + 1) * 4:(y * width + 3) * 4]
        for y in range(1, 3)
    )
    assert (loaded.width, loaded.height) == (2, 2)
    assert loaded.get_bytes('RGBA', 2 * 4) == expected


def test_texture_regions_have_their_root_texture_as_owner(test_window):
    texture = Texture.create(4, 4, blank_data=True, context=test_window.context)
    region = texture.get_region(1, 1, 2, 2)
    nested_region = region.get_region(0, 0, 1, 1)

    atlas = TextureAtlas(width=4, height=4)
    atlas_region = atlas.add(ImageData(1, 1, 'RGBA', bytes((1, 2, 3, 255))))

    assert texture.owner is texture
    assert region.owner is texture
    assert nested_region.owner is texture
    assert atlas.texture.owner is atlas.texture
    assert atlas_region.owner is atlas.texture


@pytest.mark.parametrize("buffer_kind", ["bytes", "bytearray", "readonly", "writable", "strided", "ctypes"])
@pytest.mark.parametrize("layout", [
    "padded", "region",
    pytest.param("3d", marks=skip_graphics_api(GraphicsAPIGroups.GL2)),
    pytest.param("array", marks=skip_graphics_api(GraphicsAPIGroups.GL2)),
])
def test_texture_buffer_upload(test_window: Window, buffer_kind: str, layout: str) -> None:
    """Direct transfers must support the backing buffer as well as the row layout."""
    test_window.switch_to()
    context = test_window.context
    raw = bytes(range(80))
    if buffer_kind == "bytearray":
        data = bytearray(raw)
    elif buffer_kind == "readonly":
        data = memoryview(raw)
    elif buffer_kind == "writable":
        data = memoryview(bytearray(b"prefix" + raw))[6:]
    elif buffer_kind == "strided":
        data = memoryview(bytearray(2 * len(raw)))[::2]
        data[:] = raw
    elif buffer_kind == "ctypes":
        data = (c_ubyte * len(raw)).from_buffer_copy(raw)
    else:
        data = raw

    if layout == "padded":
        image = ImageData(3, 2, "RGBA", data, pitch=20)
        expected = raw[:12] + raw[20:32]
    else:
        image = ImageData(5, 4, "RGBA", data).get_region(1, 1, 3, 2)
        expected = raw[24:36] + raw[44:56]
    if layout == "3d":
        texture = Texture3D.create(3, 2, tex_type=TextureType.TYPE_3D, context=context)
    elif layout == "array":
        texture = TextureArray.create(3, 2, max_depth=1, context=context)
    else:
        texture = Texture.create_from_image(image, context=context)
    try:
        if layout in ("3d", "array"):
            texture.bind()
            texture.upload(image, 0, 0, 0)
        assert bytes(texture.fetch().get_bytes("RGBA", 12)) == expected
    finally:
        texture.delete()


@pytest.mark.parametrize(("fmt", "pitch", "region"), [
    ("RGBA", 20, False),  # Whole-pixel padding.
    ("RGB", 10, False),   # One byte of alignment padding.
    ("RGBA", 24, True),   # Both row and pixel offsets in a padded parent.
])
def test_create_from_image_direct_upload(test_window: Window, fmt: str, pitch: int, region: bool) -> None:
    """Creation should use the original rows when the backend can describe their layout."""
    test_window.switch_to()
    context = test_window.context
    data = bytes(range(pitch * (4 if region else 2)))
    if region:
        image = ImageData(5, 4, fmt, data, pitch=pitch).get_region(1, 1, 3, 2)
        start = pitch + len(fmt)
    else:
        image = ImageData(3, 2, fmt, data, pitch=pitch)
        start = 0
    row_bytes = 3 * len(fmt)
    expected = data[start:start + row_bytes] + data[start + pitch:start + pitch + row_bytes]

    with patch.object(image, "get_bytes", wraps=image.get_bytes) as get_bytes, \
            patch.object(image, "convert", wraps=image.convert) as convert:
        texture = Texture.create_from_image(image, context=context)
    try:
        assert bytes(texture.fetch().get_bytes(fmt, row_bytes)) == expected
        if context.info.pixel_transfer.unpack_row_length:
            get_bytes.assert_not_called()
            convert.assert_not_called()
    finally:
        texture.delete()


@pytest.mark.parametrize("pitch", [11, -10])
def test_create_from_image_repacked_rows(test_window: Window, pitch: int) -> None:
    """Preserve row order and exclude padding when the source cannot be uploaded directly."""
    test_window.switch_to()
    rows = [bytes(range(9)), bytes(range(9, 18))]
    padding = bytes([255]) * (abs(pitch) - 9)
    data = b"".join(row + padding for row in (rows if pitch > 0 else reversed(rows)))
    texture = Texture.create_from_image(ImageData(3, 2, "RGB", data, pitch=pitch), context=test_window.context)
    try:
        assert bytes(texture.fetch().get_bytes("RGB", 9)) == b"".join(rows)
    finally:
        texture.delete()


@pytest.mark.parametrize('use_region', [False, True])
def test_texture2d_create_from_image_forwards_positional_options(test_window, use_region):
    test_window.switch_to()
    if use_region:
        source = ImageData(4, 4, 'RGBA', bytes(range(64))).get_region(1, 1, 2, 3)
        expected = b''.join((bytes(range(start, start + 8)) for start in (20, 36, 52)))
    else:
        expected = bytes((17, 53, 89, 255)) * 6
        source = ImageData(2, 3, 'RGBA', expected)
    filters = (TextureFilter.NEAREST, TextureFilter.LINEAR)
    cls = Texture
    texture = cls.create_from_image(
        source, TextureType.TYPE_2D, 8, filters, AddressMode.CLAMP_TO_EDGE, 0, test_window.context,
    )
    try:
        assert isinstance(texture, cls)
        assert texture.tex_type == TextureType.TYPE_2D
        assert texture.filters == filters
        assert texture.address_mode == AddressMode.CLAMP_TO_EDGE
        assert texture._context is test_window.context
        assert (texture.width, texture.height) == (2, 3)
        assert bytes(texture.fetch().get_bytes('RGBA', 8)) == expected
    finally:
        texture.delete()
