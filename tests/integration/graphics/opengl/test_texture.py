from __future__ import annotations

import struct
from contextlib import ExitStack
from ctypes import Array, byref, c_float, c_int, c_uint, c_ushort, sizeof
from typing import TYPE_CHECKING
from unittest.mock import patch

import pyglet
import pytest

from pyglet.enums import ComponentFormat, TextureFilter, TextureType
from pyglet.graphics import Texture
from pyglet.graphics.api.gl import gl
from pyglet.graphics.api.gl.framebuffer import GLFramebuffer
from pyglet.graphics import TextureError, TextureFormatError
from pyglet.graphics.api.gl.texture import _get_internal_format
from pyglet.image import ImageData
from pyglet.window import Window
from tests.annotations import GraphicsAPIGroups, require_graphics_api

if TYPE_CHECKING:
    from typing import Any

    from pyglet.customtypes import DataTypes


pytestmark = require_graphics_api(GraphicsAPIGroups.GL3)


@pytest.mark.parametrize("source_format", ["RGB", "BGR"])
def test_rgb_upload_to_rgba_texture_is_opaque(test_window, source_format):
    test_window.switch_to()
    pixels = [(0, 20, 30), (40, 50, 60)]
    data = bytes(value for pixel in pixels for value in (pixel if source_format == "RGB" else pixel[::-1]))
    texture = Texture.create(2, 1, context=test_window.context)
    try:
        texture.bind()
        texture.upload(ImageData(2, 1, source_format, data), 0, 0, 0)
        assert bytes(texture.fetch().get_bytes("RGBA", 8)) == bytes((0, 20, 30, 255, 40, 50, 60, 255))
    finally:
        texture.delete()


@pytest.mark.parametrize(("source", "target"), [("LA", ComponentFormat.RG), ("RG", ComponentFormat.LA)])
@pytest.mark.parametrize("kind", ["2d", "3d", "array"])
def test_two_channel_upload(test_window: Window, source: str, target: ComponentFormat, kind: str) -> None:
    """LA and RG both transfer two components through GL_RG."""
    test_window.switch_to()
    options: dict[str, Any] = {"internal_format": target, "context": test_window.context}
    if kind == "array":
        texture = pyglet.graphics.TextureArray.create(2, 2, max_depth=2, **options)
    elif kind == "3d":
        texture = pyglet.graphics.Texture3D.create(2, 2, tex_type=TextureType.TYPE_3D, **options)
    else:
        texture = Texture.create(2, 2, **options)
    try:
        texture.bind()
        image = ImageData(2, 2, source, bytes((75, 122, 11, 32, 14, 43, 66, 88)))
        texture.upload(image, 0, 0, 0)
        assert bytes(texture.read_pixels().data) == bytes((75, 122, 0, 255, 11, 32, 0, 255,
                                                          14, 43, 0, 255, 66, 88, 0, 255))
    finally:
        texture.delete()


def test_texture_array_creation_sets_distinct_sampler_filters(test_window):
    test_window.switch_to()
    context = test_window.context
    texture = pyglet.graphics.TextureArray.create(
        2, 2, filters=(TextureFilter.NEAREST, TextureFilter.LINEAR), max_depth=1, context=context,
    )
    try:
        texture.bind()
        value = gl.GLint()
        context.glGetTexParameteriv(texture.target, gl.GL_TEXTURE_MIN_FILTER, value)
        assert value.value == gl.GL_NEAREST
        context.glGetTexParameteriv(texture.target, gl.GL_TEXTURE_MAG_FILTER, value)
        assert value.value == gl.GL_LINEAR
    finally:
        texture.delete()


def _unpack_state(window: Window) -> dict[int, int]:
    state = {}
    for parameter in (gl.GL_UNPACK_ALIGNMENT, gl.GL_UNPACK_ROW_LENGTH, gl.GL_UNPACK_SKIP_PIXELS,
                      gl.GL_UNPACK_SKIP_ROWS, gl.GL_UNPACK_IMAGE_HEIGHT, gl.GL_UNPACK_SKIP_IMAGES):
        value = gl.GLint()
        window.context.glGetIntegerv(parameter, byref(value))
        state[parameter] = value.value
    return state


@pytest.mark.parametrize("kind", ["2d", "3d", "array"])
@pytest.mark.parametrize("allocation", ["blank", "mipmap"])
def test_unpack_allocation_after_upload(test_window: Window, monkeypatch: pytest.MonkeyPatch,
                                        kind: str, allocation: str) -> None:
    """An aligned 6x4 upload must not cause a subsequent 3x2 allocation to overread."""
    test_window.switch_to()
    context = test_window.context
    previous = _unpack_state(test_window)
    if kind == "array":
        texture = pyglet.graphics.TextureArray.create(6, 4, max_depth=1, context=context)
    elif kind == "3d":
        texture = pyglet.graphics.Texture3D.create(6, 4, tex_type=TextureType.TYPE_3D, context=context)
    else:
        texture = Texture.create(6, 4, context=context)
    try:
        texture.bind()
        texture.upload(ImageData(6, 4, "RGBA", bytes(96)), 0, 0, 0)
        layered = allocation == "mipmap" and kind != "2d"
        entry_point = "glTexImage3D" if layered else "glTexImage2D"
        calls: list[tuple[tuple[Any, ...], dict[int, int]]] = []

        def capture_allocation(*args: Any) -> None:
            # Never pass a potentially undersized allocation to the native driver.
            if args[-1] is not None:
                calls.append((args, _unpack_state(test_window)))

        monkeypatch.setattr(context, entry_point, capture_allocation)
        if allocation == "mipmap":
            texture.init_mipmaps(2)
        else:
            Texture.create(3, 2, blank_data=True, context=context).delete()

        (args, state), = calls
        assert args[3:5] == (3, 2)
        if layered:
            assert args[5] == 1
        assert args[-3:-1] == (gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        assert state[gl.GL_UNPACK_SKIP_PIXELS] == state[gl.GL_UNPACK_SKIP_ROWS] == 0
        assert state[gl.GL_UNPACK_ROW_LENGTH] in (0, 3)
        if layered:
            assert state[gl.GL_UNPACK_SKIP_IMAGES] == 0
        # The second row starts at the next aligned address. The last row needs no padding.
        alignment = state[gl.GL_UNPACK_ALIGNMENT]
        stride = (12 + alignment - 1) // alignment * alignment
        assert stride + 12 <= sizeof(args[-1])
    finally:
        texture.delete()
        for parameter, value in previous.items():
            context.glPixelStorei(parameter, value)


@pytest.mark.parametrize("top_down", [False, True])
@pytest.mark.parametrize("width", [2, 3])
def test_texture_array_add_image_region(test_window: Window, top_down: bool, width: int) -> None:
    test_window.switch_to()
    rows = [bytes(range(start, start + 12)) for start in range(0, 48, 12)]
    data = b"".join(reversed(rows) if top_down else rows)
    image = ImageData(4, 4, "RGB", data, pitch=-12 if top_down else 12)
    region = image.get_region(1, 1, width, 2)
    pitch = width * 3
    expected = rows[1][3:3 + pitch] + rows[2][3:3 + pitch]

    texture = pyglet.graphics.TextureArray.create(
        width, 2, internal_format=ComponentFormat.RGB, max_depth=1, context=test_window.context,
    )
    try:
        layer = texture.add(region)
        assert bytes(layer.get_image_data().get_bytes("RGB", pitch)) == expected
    finally:
        texture.delete()


@pytest.mark.parametrize(("width", "height"), [(2, 8), (8, 2), (4, 4)])
def test_array_mipmap_readback(test_window: Window, width: int, height: int) -> None:
    """Adding mip levels must keep each array layer readable, including one-pixel-wide levels."""
    test_window.switch_to()
    texture = pyglet.graphics.TextureArray.create(width, height, max_depth=2, context=test_window.context)
    pixels = (bytes((7, 11, 23, 255)), bytes((101, 113, 127, 255)))
    try:
        texture.bind()
        for layer, pixel in enumerate(pixels):
            texture.upload(ImageData(width, height, "RGBA", pixel * (width * height)), 0, 0, layer)

        texture.init_mipmaps(2)
        for layer, pixel in enumerate(pixels):
            assert bytes(texture.read_pixels(z=layer).data) == pixel * (width * height)
            assert bytes(texture.read_pixels(z=layer, level=1).data) == bytes((width // 2) * (height // 2) * 4)

        texture.generate_mipmaps()
        for layer, pixel in enumerate(pixels):
            assert bytes(texture.read_pixels(z=layer, level=texture.mipmap_count - 1).data) == pixel
    finally:
        texture.delete()


def test_read_pixels_returns_zero_copy_typed_buffer(test_window):
    test_window.switch_to()
    texture = pyglet.graphics.Texture.create(2, 2, blank_data=True, context=test_window.context)

    pixels = texture.read_pixels()

    assert pixels.format == ComponentFormat.RGBA
    assert pixels.data_type == "B"
    assert isinstance(pixels.data, Array)
    assert pixels.pitch == 8

    image_data = pixels.to_image_data()
    assert image_data._current_data is pixels.data  # noqa: SLF001


@require_graphics_api(GraphicsAPIGroups.GLES)
def test_gles_fetch_restores_framebuffer_and_pack_state(test_window):
    test_window.switch_to()
    context = test_window.context
    texture = pyglet.graphics.Texture.create(2, 2, blank_data=True, context=context)
    framebuffer = GLFramebuffer(context=context)
    framebuffer.bind()
    expected = gl.GLint()
    context.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING, expected)
    context.glPixelStorei(gl.GL_PACK_ALIGNMENT, 8)

    try:
        texture.fetch()
        scratch_framebuffer = context.pixel_readback.get_framebuffer()
        texture.fetch()
        assert context.pixel_readback.get_framebuffer() is scratch_framebuffer

        actual = gl.GLint()
        context.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING, actual)
        assert actual.value == expected.value
        pack_alignment = gl.GLint()
        context.glGetIntegerv(gl.GL_PACK_ALIGNMENT, pack_alignment)
        assert pack_alignment.value == 8
    finally:
        context.glPixelStorei(gl.GL_PACK_ALIGNMENT, 4)
        framebuffer.unbind()
        framebuffer.delete()


@require_graphics_api(GraphicsAPIGroups.MODERN_DESKTOP_GL)
@pytest.mark.parametrize("kind", ["3d", "array"])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("region", [False, True], ids=["whole", "region"])
def test_integer_alias_upload(test_window: Window, kind: str, sign: int, region: bool) -> None:
    """The I in RGBAI describes the transfer and occupies no space in a pixel."""
    test_window.switch_to()
    rows = [bytes((7, 11, 21, 255)), bytes((12, 13, 14, 15))]
    if region:
        parent = [bytes(12), *(bytes(4) + row + bytes(4) for row in rows), bytes(12)]
        image = ImageData(3, 4, "RGBAI", b"".join(parent[::sign]), pitch=sign * 12).get_region(1, 1, 1, 2)
    else:
        image = ImageData(1, 2, "RGBAI", b"".join(rows[::sign]), pitch=sign * 4)
    if kind == "3d":
        texture = pyglet.graphics.Texture3D.create(
            1, 2, tex_type=TextureType.TYPE_3D, internal_format_type="I", internal_format_size=32,
            context=test_window.context,
        )
    else:
        texture = pyglet.graphics.TextureArray.create(
            1, 2, max_depth=1, internal_format_type="I", internal_format_size=32, context=test_window.context,
        )
    try:
        texture.bind()
        texture.upload(image, 0, 0, 0)
        assert tuple(texture.read_pixels().data) == tuple(b"".join(rows))
    finally:
        texture.delete()


@pytest.mark.parametrize("kind", ["2d", "3d", "array", "sequence"])
@pytest.mark.parametrize(("storage", "source", "pixel"), [
    ("i", "b", (-128, -1, 0, 127)),
    ("I", "B", (0, 1, 128, 255)),
    ("i", "h", (-32768, -1, 0, 32767)),
    ("I", "H", (0, 1, 32768, 65535)),
    ("i", "i", (-2147483648, -1, 0, 2147483647)),
    ("I", "I", (0, 1, 2147483648, 4294967295)),
    ("f", "f", (-1.5, 0.25, 1.0, 65537.5)),
])
def test_typed_texture_allocation(test_window: Window, kind: str, storage: str, source: DataTypes,
                                  pixel: tuple[int | float, ...]) -> None:
    """Check storage allocation, a typed upload and a blank mip level at full precision."""
    test_window.switch_to()
    context = test_window.context
    if (source == "f" and not context.info.pixel_transfer.direct_texture_readback
            and not context.info.have_extension("GL_EXT_color_buffer_float")):
        pytest.skip("Reading floating-point textures through a framebuffer requires GL_EXT_color_buffer_float.")
    options: dict[str, Any] = {
        "internal_format_type": storage, "internal_format_size": struct.calcsize(source) * 8,
        "filters": TextureFilter.NEAREST, "context": context,
    }
    image = ImageData(3, 2, "RGBA", struct.pack(f"4{source}", *pixel) * 6, data_type=source)
    layer = 1 if kind in ("array", "sequence") else 0
    if kind == "sequence":
        texture = pyglet.graphics.Texture3D.create_for_images([image, image], **options)
    elif kind == "array":
        texture = pyglet.graphics.TextureArray.create(3, 2, max_depth=2, **options)
    elif kind == "3d":
        texture = pyglet.graphics.Texture3D.create(3, 2, tex_type=TextureType.TYPE_3D, **options)
    else:
        texture = Texture.create(3, 2, **options)
    try:
        if kind != "sequence":
            texture.bind()
            texture.upload(image, 0, 0, layer)
        texture.init_mipmaps(2)
        assert tuple(texture.read_pixels(z=layer).data) == pixel * 6
        assert tuple(texture.read_pixels(level=1).data) == (0, 0, 0, 0)
    finally:
        texture.delete()


@pytest.mark.parametrize(("data_type", "values"), [
    ("i", tuple(range(-70000, -69976))),
    ("I", tuple(range(2**32 - 24, 2**32))),
    ("f", tuple(i / 16 for i in range(-12, 12))),
])
def test_mixed_component_uploads(test_window: Window, data_type: DataTypes, values: tuple[int | float, ...]) -> None:
    """Switch from typed data to odd-width RGB and back before uploading a BGRA array layer."""
    test_window.switch_to()
    context = test_window.context
    if (data_type == "f" and not context.info.pixel_transfer.direct_texture_readback
            and not context.info.have_extension("GL_EXT_color_buffer_float")):
        pytest.skip("Reading floating-point textures through a framebuffer requires GL_EXT_color_buffer_float.")
    rgb = bytes(range(18))
    bgra = bytes(range(32, 56))
    with ExitStack() as stack:
        typed = Texture.create(3, 2, internal_format_type=data_type, internal_format_size=32,
                               filters=TextureFilter.NEAREST, context=context)
        stack.callback(typed.delete)
        typed.bind()
        typed.upload(ImageData(3, 2, "RGBA", struct.pack(f"24{data_type}", *values), data_type=data_type), 0, 0, 0)

        volume = pyglet.graphics.Texture3D.create(3, 2, tex_type=TextureType.TYPE_3D, context=context)
        stack.callback(volume.delete)
        volume.bind()
        volume.upload(ImageData(3, 2, "RGB", rgb), 0, 0, 0)

        shorts = tuple(range(65512, 65536))
        short_array = pyglet.graphics.TextureArray.create(
            3, 2, max_depth=2, internal_format_type="I", internal_format_size=16,
            filters=TextureFilter.NEAREST, context=context,
        )
        stack.callback(short_array.delete)
        short_array.bind()
        short_array.upload(ImageData(3, 2, "RGBA", struct.pack("24H", *shorts), data_type="H"), 0, 0, 1)

        typed.bind()
        last = struct.pack(f"4{data_type}", *values[:4])
        typed.upload(ImageData(1, 1, "RGBA", last, data_type=data_type), 2, 1, 0)

        array = pyglet.graphics.TextureArray.create(3, 2, max_depth=2, context=context)
        stack.callback(array.delete)
        array.bind()
        array.upload(ImageData(3, 2, "BGRA", bgra[12:] + bgra[:12], pitch=-12), 0, 0, 1)

        assert tuple(typed.read_pixels().data) == values[:-4] + values[:4]
        assert tuple(short_array.read_pixels(z=1).data) == shorts
        assert bytes(volume.read_pixels().data) == b"".join(rgb[i:i + 3] + b"\xff" for i in range(0, 18, 3))
        assert bytes(array.read_pixels(z=1).data) == b"".join(bgra[i:i + 3][::-1] + bgra[i + 3:i + 4]
                                                             for i in range(0, 24, 4))


@pytest.mark.parametrize("fmt", ["BGR", "BGRA"])
@pytest.mark.parametrize("data_type", ["f", "i", "I", "H"])
def test_typed_bgr_creation(test_window: Window, monkeypatch: pytest.MonkeyPatch, fmt: str,
                            data_type: DataTypes) -> None:
    """Check the actual transfer even for RGB formats that cannot be framebuffer attachments."""
    test_window.switch_to()
    context = test_window.context
    if (data_type == "H" and not context.info.pixel_transfer.direct_texture_readback
            and not context.info.have_extension("GL_EXT_texture_norm16")):
        pytest.skip("Normalized 16-bit GLES textures require GL_EXT_texture_norm16.")
    values = (3, 2, 1, 4)[:len(fmt)]
    scale = 257 if data_type == "H" else 1
    pixel = struct.pack(f"{len(fmt)}{data_type}", *(v * scale for v in values))
    image = ImageData(2, 2, fmt, pixel * 4, pitch=2 * len(pixel), data_type=data_type)
    allocate = context.glTexImage2D
    transfers: list[tuple[int, bytes]] = []

    def capture(*args: Any) -> None:
        transfer_format, _, data = args[-3:]
        # Never forward a truncated multi-byte buffer to the driver.
        assert memoryview(data).nbytes == 4 * len(pixel)
        transfers.append((transfer_format, bytes(data)))
        allocate(*args)

    monkeypatch.setattr(context, "glTexImage2D", capture)
    texture = Texture.create_from_image(image, internal_format_size=8 * struct.calcsize(data_type),
                                        filters=TextureFilter.NEAREST, context=context)
    try:
        (transfer_format, raw), = transfers
        if transfer_format in (gl.GL_BGR, gl.GL_BGRA, gl.GL_BGR_INTEGER, gl.GL_BGRA_INTEGER):
            assert raw == pixel * 4
        else:
            assert transfer_format in (gl.GL_RGB, gl.GL_RGBA, gl.GL_RGB_INTEGER, gl.GL_RGBA_INTEGER)
            assert raw == struct.pack(f"{len(fmt)}{data_type}", *(v * scale for v in range(1, len(fmt) + 1))) * 4
        if fmt == "BGRA" and (data_type != "f" or context.info.pixel_transfer.direct_texture_readback
                              or context.info.have_extension("GL_EXT_color_buffer_float")):
            assert tuple(texture.read_pixels().data) == (1, 2, 3, 4) * 4
    finally:
        texture.delete()


@pytest.mark.parametrize("storage", ["i", "I", "f"])
def test_typed_bgra_upload(test_window: Window, storage: DataTypes) -> None:
    test_window.switch_to()
    context = test_window.context
    if (storage == "f" and not context.info.pixel_transfer.direct_texture_readback
            and not context.info.have_extension("GL_EXT_color_buffer_float")):
        pytest.skip("Floating-point framebuffer readback requires GL_EXT_color_buffer_float.")
    texture = Texture.create(2, 1, internal_format=ComponentFormat.BGRA, internal_format_size=32,
                             internal_format_type=storage, filters=TextureFilter.NEAREST, context=context)
    try:
        texture.bind()
        image = ImageData(2, 1, "BGRA", struct.pack(f"4{storage}", 3, 2, 1, 4) * 2, pitch=32, data_type=storage)
        texture.upload(image, 0, 0, 0)
        assert tuple(texture.read_pixels().data) == (1, 2, 3, 4) * 2
    finally:
        texture.delete()


@pytest.mark.parametrize(("storage", "source", "pixel"), [
    ("i", "b", (-128, -1, 0, 127)),
    ("I", "B", (0, 1, 128, 255)),
    ("i", "h", (-32768, -1, 0, 32767)),
    ("I", "H", (0, 1, 32768, 65535)),
])
@pytest.mark.parametrize("kind", ["2d", "array"])
def test_narrow_integer_reupload(test_window: Window, storage: str, source: DataTypes,
                                 pixel: tuple[int, ...], kind: str) -> None:
    """Integer readback uses 32-bit components even for an 8- or 16-bit texture."""
    test_window.switch_to()
    options: dict[str, Any] = {"internal_format_size": 8 * struct.calcsize(source), "internal_format_type": storage,
                               "filters": TextureFilter.NEAREST, "context": test_window.context}
    if kind == "array":
        texture = pyglet.graphics.TextureArray.create(2, 1, max_depth=2, **options)
    else:
        texture = Texture.create(2, 1, **options)
    try:
        texture.bind()
        row = bytes(4 * struct.calcsize(source)) + struct.pack(f"4{source}", *pixel)
        texture.upload(ImageData(2, 1, "RGBA", row, pitch=len(row), data_type=source), 0, 0, 0)
        readback = texture.read_pixels().to_image_data()
        assert readback.data_type == storage
        texture.bind()
        texture.upload(readback.get_region(1, 0, 1, 1), 0, 0, 0)
        assert tuple(texture.read_pixels().data) == pixel * 2
    finally:
        texture.delete()


@require_graphics_api(["gles3"])
@pytest.mark.parametrize("create", [True, False])
def test_gles_integer_conversion_packs_once(test_window: Window, create: bool) -> None:
    """Only the source region needs layout processing when narrowing 32-bit components."""
    test_window.switch_to()
    values = tuple(range(24))
    image = ImageData(3, 2, "RGBA", struct.pack("24I", *values), data_type="I").get_region(1, 0, 2, 2)
    with ExitStack() as stack:
        if not create:
            texture = Texture.create(2, 2, internal_format_type="I", internal_format_size=8,
                                     filters=TextureFilter.NEAREST, context=test_window.context)
            stack.callback(texture.delete)
            texture.bind()
        with patch.object(Texture, "_get_upload_data", wraps=Texture._get_upload_data) as prepare:
            if create:
                texture = Texture.create_from_image(image, internal_format_size=8,
                                                    filters=TextureFilter.NEAREST, context=test_window.context)
                stack.callback(texture.delete)
            else:
                texture.upload(image, 0, 0, 0)
        assert tuple(texture.read_pixels().data) == values[4:12] + values[16:]
        prepare.assert_called_once()


def test_invalid_integer_storage_width(test_window: Window) -> None:
    test_window.switch_to()
    image = ImageData(1, 1, "RGBA", bytes(16), data_type="I")
    with pytest.raises(TextureFormatError):
        Texture.create_from_image(image, internal_format_size=24, context=test_window.context)


@require_graphics_api(["gles3"])
@pytest.mark.parametrize(("storage", "source", "value"), [("I", "I", 256), ("i", "i", -129), ("I", "i", -1)])
def test_invalid_integer_transfer(test_window: Window, storage: str, source: DataTypes, value: int) -> None:
    test_window.switch_to()
    texture = Texture.create(1, 1, internal_format_type=storage, internal_format_size=8,
                             filters=TextureFilter.NEAREST, context=test_window.context)
    try:
        texture.bind()
        image = ImageData(1, 1, "RGBA", struct.pack(f"4{source}", value, 0, 0, 0), pitch=16, data_type=source)
        with pytest.raises(TextureFormatError):
            texture.upload(image, 0, 0, 0)
        assert tuple(texture.read_pixels().data) == (0, 0, 0, 0)
    finally:
        texture.delete()


@require_graphics_api(GraphicsAPIGroups.MODERN_DESKTOP_GL)
@pytest.mark.parametrize("data_type", ["H", "f"])
@pytest.mark.parametrize("create_from_image", [True, False])
def test_typed_texture_transfer(test_window: Window, data_type: DataTypes, create_from_image: bool) -> None:
    """Both texture creation and sub-image upload must transfer every row at full precision."""
    test_window.switch_to()
    context = test_window.context
    values = tuple(i * 4097 if data_type == "H" else i / 16 for i in range(16))
    image = ImageData(2, 2, "RGBA", struct.pack(f"16{data_type}", *values), data_type=data_type)
    bits = 16 if data_type == "H" else 32
    if create_from_image:
        texture = Texture.create_from_image(image, internal_format_size=bits, context=context)
    else:
        texture = Texture.create(2, 2, internal_format_size=bits, internal_format_type=data_type, context=context)
    try:
        texture.bind()
        if not create_from_image:
            texture.upload(image, 0, 0, 0)
        if data_type == "H":
            # read_pixels returns normalized colors as bytes. Check all 16 bits here.
            pixels = (c_ushort * 16)()
            context.glGetTexImage(texture.target, 0, gl.GL_RGBA, gl.GL_UNSIGNED_SHORT, pixels)
            assert tuple(pixels) == values
        else:
            assert tuple(texture.read_pixels().data) == values
    finally:
        texture.delete()


@require_graphics_api(GraphicsAPIGroups.MODERN_DESKTOP_GL)
@pytest.mark.parametrize("data_type", ["f", "i", "I"])
def test_typed_readback_reupload(test_window: Window, data_type: DataTypes) -> None:
    test_window.switch_to()
    values = tuple(range(16))
    image = ImageData(2, 2, "RGBA", struct.pack(f"16{data_type}", *values), data_type=data_type)
    texture = Texture.create_from_image(image, internal_format_size=32, context=test_window.context)
    try:
        source = texture.read_pixels().to_image_data()
        texture.bind()
        texture.upload(source.get_region(1, 0, 1, 2), 0, 0, 0)
        assert tuple(texture.read_pixels().data) == values[4:8] * 2 + values[12:] * 2
    finally:
        texture.delete()


@require_graphics_api(GraphicsAPIGroups.MODERN_DESKTOP_GL)
@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize(("sign", "padding"), [(1, 0), (1, 4), (-1, 4)])
def test_float_texture_region_upload(test_window: Window, layered: bool, sign: int, padding: int) -> None:
    test_window.switch_to()
    rows = [struct.pack("12f", *range(i, i + 12)) + bytes(padding) for i in range(0, 36, 12)]
    image = ImageData(3, 3, "RGBA", b"".join(rows[::sign]), pitch=sign * len(rows[0]), data_type="f")
    region = image.get_region(1, 1, 2, 2)
    if layered:
        texture = pyglet.graphics.TextureArray.create(
            2, 2, max_depth=1, internal_format_size=32, internal_format_type="f", context=test_window.context,
        )
    else:
        texture = Texture.create(2, 2, internal_format_size=32, internal_format_type="f", context=test_window.context)
    try:
        texture.bind()
        texture.upload(region, 0, 0, 0)
        assert tuple(texture.read_pixels().data) == (*range(16, 24), *range(28, 36))
    finally:
        texture.delete()


@require_graphics_api(GraphicsAPIGroups.MODERN_DESKTOP_GL)
def test_float_texture_read_pixels(test_window):
    test_window.switch_to()
    values = tuple(i / 16 for i in range(16))
    source = (c_float * len(values))(*values)
    texture = pyglet.graphics.Texture.create(
        2,
        2,
        internal_format=ComponentFormat.RGBA,
        internal_format_size=32,
        internal_format_type="f",
        blank_data=False,
        context=test_window.context,
    )
    context = test_window.context
    context.glBindTexture(texture.target, texture.id)
    context.glTexSubImage2D(texture.target, 0, 0, 0, 2, 2, gl.GL_RGBA, gl.GL_FLOAT, source)

    pixels = texture.read_pixels()

    assert pixels.data_type == "f"
    assert pixels.pitch == 2 * 4 * 4
    assert tuple(pixels.data) == values
    with pytest.raises(NotImplementedError, match="read_pixels"):
        texture.fetch()


def test_create_immutable_texture(test_window):
    context = test_window.context
    if not context.info.features.texture_storage:
        pytest.skip("Immutable texture storage is not supported by this context.")

    texture = Texture.create(4, 2, immutable=True, mipmap_levels=2, context=context)
    try:
        immutable = gl.GLint()
        max_level = gl.GLint()
        context.glGetTexParameteriv(texture.target, gl.GL_TEXTURE_IMMUTABLE_FORMAT, byref(immutable))
        context.glGetTexParameteriv(texture.target, gl.GL_TEXTURE_MAX_LEVEL, byref(max_level))

        assert texture.immutable
        assert texture.mipmap_count == 2
        assert texture.valid_mipmaps == (0, 1)
        assert immutable.value == gl.GL_TRUE
        assert max_level.value == 1

        data = bytes((9, 9, 9, 255)) * 2
        texture.upload(ImageData(2, 1, "RGBA", data), 0, 0, 0, level=1)
        texture.generate_mipmaps()
        assert texture.mipmap_count == 2
        with pytest.raises(TextureError, match="fixed at creation"):
            texture.init_mipmaps()
    finally:
        texture.delete()


@pytest.mark.parametrize("data_type, component_type, values", [
    ("i", c_int, (-2147483648, -1, 0, 2147483647)),
    ("I", c_uint, (0, 1, 2147483648, 4294967295)),
])
def test_integer_texture_read_pixels(test_window, data_type, component_type, values):
    """Preserve signedness and full 32-bit values during typed integer readback."""
    test_window.switch_to()
    context = test_window.context
    texture = Texture.create(
        1, 1, internal_format_size=32, internal_format_type=data_type,
        blank_data=False, context=context,
    )
    try:
        source = (component_type * len(values))(*values)
        gl_type = gl.GL_INT if data_type == "i" else gl.GL_UNSIGNED_INT
        context.glTexSubImage2D(texture.target, 0, 0, 0, 1, 1, gl.GL_RGBA_INTEGER, gl_type, source)
        pixels = texture.read_pixels()
        assert pixels.data_type == data_type
        assert pixels.pitch == 16
        assert tuple(pixels.data) == values
    finally:
        texture.delete()


@pytest.mark.parametrize("data_type", ["i", "I"])
@pytest.mark.parametrize("blank_data", [False, True])
@pytest.mark.parametrize("immutable", [False, True])
@pytest.mark.parametrize("mipmap_levels", [1, 2])
def test_integer_texture_allocation(test_window, data_type, blank_data, immutable, mipmap_levels):
    """Use valid integer transfer types even when allocating without initial data."""
    test_window.switch_to()
    context = test_window.context
    if immutable and not context.info.features.texture_storage:
        pytest.skip("Immutable texture storage is not supported by this context.")
    texture = Texture.create(
        2, 2, internal_format_size=32, internal_format_type=data_type,
        blank_data=blank_data, immutable=immutable, mipmap_levels=mipmap_levels, context=context,
    )
    try:
        assert texture.mipmap_count == mipmap_levels
        if blank_data:
            for level in range(mipmap_levels):
                pixels = texture.read_pixels(level=level)
                assert pixels.width == pixels.height == max(1, 2 >> level)
                assert pixels.data_type == data_type
                assert tuple(pixels.data) == (0,) * (pixels.width * pixels.height * 4)
    finally:
        texture.delete()


def test_deleted_texture_cannot_be_read_or_used_as_region_owner(test_window):
    """Allow repeated deletion while rejecting readback and regions of deleted storage."""
    test_window.switch_to()
    texture = Texture.create(1, 1, context=test_window.context)
    texture.delete()
    texture.delete()
    assert texture.handle is None
    with pytest.raises(TextureError, match="Cannot read a deleted texture"):
        texture.read_pixels()
    with pytest.raises(TextureError, match="Cannot create a region of a deleted texture"):
        texture.get_region(0, 0, 1, 1)


@pytest.mark.parametrize("fmt, data_type", [("ABCDE", "B"), ("RGBA", "q")])
def test_upload_rejects_unsupported_pixel_format_or_data_type(test_window, fmt, data_type):
    """Reject unsupported component layouts and types before submitting invalid GL enums."""
    test_window.switch_to()
    texture = Texture.create(1, 1, context=test_window.context)
    try:
        image = ImageData(1, 1, fmt, bytes(16), data_type=data_type)
        with pytest.raises(TextureFormatError, match="Unsupported pixel format"):
            texture.upload(image, 0, 0, 0)
    finally:
        texture.delete()


@pytest.mark.parametrize("component_format, bit_size", [("XYZ", 8), (ComponentFormat.RGBA, 7)])
def test_invalid_internal_format_raises_texture_format_error(component_format, bit_size):
    """Distinguish unknown component layouts and missing sized GL formats from other texture errors."""
    with pytest.raises(TextureFormatError):
        _get_internal_format(component_format, bit_size)
