from __future__ import annotations

import struct
from contextlib import ExitStack
from ctypes import c_float, c_uint32
from pathlib import Path
from typing import TYPE_CHECKING

import pyglet
import pytest

from pyglet.enums import ComponentFormat
from pyglet.window import Window

if TYPE_CHECKING:
    from typing import Any

    from pyglet.customtypes import DataTypes


@pytest.mark.parametrize("texture_class", ["Texture3D", "TextureArray"])
def test_image_sequence_defaults_to_unsigned_bytes(webgl_window, texture_class):
    """Keep unsigned image values when no storage type is explicitly supplied."""
    values = bytes((128, 192, 254, 255)) * 4
    image = pyglet.image.ImageData(2, 2, "RGBA", values)
    texture = getattr(pyglet.graphics, texture_class).create_for_images(
        [image], context=webgl_window.context,
    )
    try:
        assert texture.internal_format_type == "B"
        assert bytes(texture.fetch(z=0).get_bytes("RGBA", 8)) == values
    finally:
        texture.delete()


@pytest.mark.parametrize("data_type, values", [
    ("i", (-2147483648, -1, 0, 2147483647)),
    ("I", (0, 1, 2147483648, 4294967295)),
])
@pytest.mark.parametrize("blank_data", [False, True])
@pytest.mark.parametrize("kind", ["2d", "3d", "array"])
def test_integer_texture_allocation(webgl_window, data_type, values, blank_data, kind):
    """Allocate integer storage and mip levels with matching WebGL transfer types."""
    import js
    from pyglet.enums import TextureFilter, TextureType

    context = webgl_window.context
    gl = context.gl
    texture_class = {"2d": pyglet.graphics.Texture, "3d": pyglet.graphics.Texture3D,
                     "array": pyglet.graphics.TextureArray}[kind]
    kwargs = {"max_depth": 2} if kind == "array" else {}
    if kind == "3d":
        kwargs["tex_type"] = TextureType.TYPE_3D
    texture = texture_class.create(
        2, 2, internal_format_size=32, internal_format_type=data_type,
        filters=TextureFilter.NEAREST, blank_data=blank_data, context=context, **kwargs,
    )
    framebuffer = gl.createFramebuffer()
    previous_framebuffer = gl.getParameter(gl.FRAMEBUFFER_BINDING)
    component_type = js.Int32Array if data_type == "i" else js.Uint32Array
    gl_type = gl.INT if data_type == "i" else gl.UNSIGNED_INT
    try:
        assert gl.getError() == gl.NO_ERROR
        texture.init_mipmaps(2, blank_data=blank_data)
        assert gl.getError() == gl.NO_ERROR
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer)
        for level in range(2):
            width = 2 >> level
            if kind == "2d":
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture.target, texture.handle, level)
            else:
                gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture.handle, level, 0)
            assert gl.checkFramebufferStatus(gl.FRAMEBUFFER) == gl.FRAMEBUFFER_COMPLETE
            pixels = component_type.new(width * width * 4)
            if blank_data:
                gl.readPixels(0, 0, width, width, gl.RGBA_INTEGER, gl_type, pixels)
                assert tuple(pixels.to_py()) == (0,) * (width * width * 4)
            source = component_type.new(values * (width * width))
            if kind == "2d":
                gl.texSubImage2D(texture.target, level, 0, 0, width, width, gl.RGBA_INTEGER, gl_type, source)
            else:
                gl.texSubImage3D(texture.target, level, 0, 0, 0, width, width, 1,
                                 gl.RGBA_INTEGER, gl_type, source)
            gl.readPixels(0, 0, width, width, gl.RGBA_INTEGER, gl_type, pixels)
            assert tuple(pixels.to_py()) == values * (width * width)
            assert gl.getError() == gl.NO_ERROR
    finally:
        gl.bindFramebuffer(gl.FRAMEBUFFER, previous_framebuffer)
        gl.deleteFramebuffer(framebuffer)
        texture.delete()


@pytest.mark.parametrize("data_type", ["f", "I"])
@pytest.mark.parametrize("buffer_kind", ["bytes", "unaligned", "ctypes"])
def test_typed_texture_creation_and_region_upload(webgl_window: Window, data_type: DataTypes, buffer_kind: str) -> None:
    import js  # noqa: PLC0415

    context = webgl_window.context
    gl = context.gl
    if data_type == "f" and not gl.getExtension("EXT_color_buffer_float"):
        pytest.skip("Reading a floating-point texture requires EXT_color_buffer_float.")
    values = tuple(range(16))
    data = struct.pack(f"16{data_type}", *values)
    if buffer_kind == "unaligned":
        data = memoryview(b"x" + data)[1:]
    elif buffer_kind == "ctypes":
        component = c_float if data_type == "f" else c_uint32
        data = (component * 16)(*values)
    image = pyglet.image.ImageData(2, 2, "RGBA", data, data_type=data_type)
    texture = pyglet.graphics.Texture.create_from_image(
        image, internal_format_size=32, filters=pyglet.enums.TextureFilter.NEAREST, context=context,
    )
    framebuffer = gl.createFramebuffer()
    previous = gl.getParameter(gl.FRAMEBUFFER_BINDING)
    try:
        texture.bind()
        texture.upload(image.get_region(1, 0, 1, 2), 0, 0, 0)
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer)
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture.target, texture.handle, 0)
        assert gl.checkFramebufferStatus(gl.FRAMEBUFFER) == gl.FRAMEBUFFER_COMPLETE
        if data_type == "f":
            pixels = js.Float32Array.new(16)
            gl.readPixels(0, 0, 2, 2, gl.RGBA, gl.FLOAT, pixels)
        else:
            pixels = js.Uint32Array.new(16)
            gl.readPixels(0, 0, 2, 2, gl.RGBA_INTEGER, gl.UNSIGNED_INT, pixels)
        assert gl.getError() == gl.NO_ERROR
        assert tuple(pixels.to_py()) == values[4:8] * 2 + values[12:] * 2
    finally:
        gl.bindFramebuffer(gl.FRAMEBUFFER, previous)
        gl.deleteFramebuffer(framebuffer)
        texture.delete()


@pytest.mark.parametrize(("storage", "source", "values"), [
    ("i", "b", (-128, -1, 0, 127)),
    ("I", "B", (0, 1, 128, 255)),
    ("i", "h", (-32768, -1, 0, 32767)),
    ("I", "H", (0, 1, 32768, 65535)),
])
@pytest.mark.parametrize("kind", ["2d", "3d", "array"])
def test_integer_texture_upload_width(webgl_window: Window, storage: str, source: DataTypes,
                                      values: tuple[int, ...], kind: str) -> None:
    """The storage width determines both the allocation and the permitted image component type."""
    import js  # noqa: PLC0415

    context = webgl_window.context
    gl = context.gl
    texture_class = {"2d": pyglet.graphics.Texture, "3d": pyglet.graphics.Texture3D,
                     "array": pyglet.graphics.TextureArray}[kind]
    options: dict[str, Any] = {"max_depth": 2} if kind == "array" else {}
    if kind == "3d":
        options["tex_type"] = pyglet.enums.TextureType.TYPE_3D
    texture = texture_class.create(
        2, 2, internal_format_size=8 * struct.calcsize(source), internal_format_type=storage,
        filters=pyglet.enums.TextureFilter.NEAREST, blank_data=True, context=context, **options,
    )
    framebuffer = gl.createFramebuffer()
    previous = gl.getParameter(gl.FRAMEBUFFER_BINDING)
    layer = 1 if kind == "array" else 0
    try:
        texture.init_mipmaps(2)
        assert gl.getError() == gl.NO_ERROR
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer)
        for level, width in enumerate((2, 1)):
            if kind == "2d":
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture.target, texture.handle, level)
            else:
                gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture.handle, level, layer)
            assert gl.checkFramebufferStatus(gl.FRAMEBUFFER) == gl.FRAMEBUFFER_COMPLETE
            expected = values * (width * width)
            pixels = (js.Int32Array if storage == "i" else js.Uint32Array).new(len(expected))
            read_type = gl.INT if storage == "i" else gl.UNSIGNED_INT
            gl.readPixels(0, 0, width, width, gl.RGBA_INTEGER, read_type, pixels)
            assert tuple(pixels.to_py()) == (0,) * len(expected)

            pixel = struct.pack(f"4{source}", *values)
            row = bytes(len(pixel)) + pixel * width
            image = pyglet.image.ImageData(width + 1, width, "RGBA", row * width, data_type=source)
            texture.upload(image.get_region(1, 0, width, width), 0, 0, layer, level=level)
            gl.readPixels(0, 0, width, width, gl.RGBA_INTEGER, read_type, pixels)
            assert gl.getError() == gl.NO_ERROR
            assert tuple(pixels.to_py()) == expected
    finally:
        gl.bindFramebuffer(gl.FRAMEBUFFER, previous)
        gl.deleteFramebuffer(framebuffer)
        texture.delete()


def test_signed_rgb_upload(webgl_window: Window) -> None:
    """Expanding signed RGB to RGBA must produce a positive, opaque alpha."""
    import js  # noqa: PLC0415

    context = webgl_window.context
    gl = context.gl
    image = pyglet.image.ImageData(1, 1, "RGB", struct.pack("3b", -128, 0, 100), data_type="b")
    texture = pyglet.graphics.Texture.create(
        1, 1, internal_format_type="i", internal_format_size=8,
        filters=pyglet.enums.TextureFilter.NEAREST, context=context,
    )
    framebuffer = gl.createFramebuffer()
    previous = gl.getParameter(gl.FRAMEBUFFER_BINDING)
    try:
        assert gl.getError() == gl.NO_ERROR
        texture.bind()
        texture.upload(image, 0, 0, 0)
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer)
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture.target, texture.handle, 0)
        assert gl.checkFramebufferStatus(gl.FRAMEBUFFER) == gl.FRAMEBUFFER_COMPLETE
        pixels = js.Int32Array.new(4)
        gl.readPixels(0, 0, 1, 1, gl.RGBA_INTEGER, gl.INT, pixels)
        assert gl.getError() == gl.NO_ERROR
        assert tuple(pixels.to_py()) == (-128, 0, 100, 127)
    finally:
        gl.bindFramebuffer(gl.FRAMEBUFFER, previous)
        gl.deleteFramebuffer(framebuffer)
        texture.delete()


def test_mixed_component_uploads(webgl_window: Window) -> None:
    """Read each target at full precision after switching component widths and signedness."""
    import js  # noqa: PLC0415

    context = webgl_window.context
    gl = context.gl
    signed = tuple(range(-70000, -69976))
    unsigned = tuple(range(65512, 65536))
    rgb = bytes(range(18))
    with ExitStack() as stack:
        volume = pyglet.graphics.Texture3D.create(
            3, 2, tex_type=pyglet.enums.TextureType.TYPE_3D, internal_format_type="i", internal_format_size=32,
            filters=pyglet.enums.TextureFilter.NEAREST, context=context,
        )
        stack.callback(volume.delete)
        volume.bind()
        volume.upload(pyglet.image.ImageData(3, 2, "RGBA", struct.pack("24i", *signed), data_type="i"), 0, 0, 0)

        array = pyglet.graphics.TextureArray.create(
            3, 2, max_depth=2, internal_format_type="I", internal_format_size=16,
            filters=pyglet.enums.TextureFilter.NEAREST, context=context,
        )
        stack.callback(array.delete)
        array.bind()
        array.upload(pyglet.image.ImageData(3, 2, "RGBA", struct.pack("24H", *unsigned), data_type="H"), 0, 0, 1)

        texture = pyglet.graphics.Texture.create(3, 2, context=context)
        stack.callback(texture.delete)
        texture.bind()
        texture.upload(pyglet.image.ImageData(3, 2, "RGB", rgb), 0, 0, 0)
        assert gl.getError() == gl.NO_ERROR
        assert bytes(texture.fetch().get_bytes()) == b"".join(rgb[i:i + 3] + b"\xff" for i in range(0, 18, 3))

        framebuffer = gl.createFramebuffer()
        stack.callback(gl.deleteFramebuffer, framebuffer)
        stack.callback(gl.bindFramebuffer, gl.FRAMEBUFFER, gl.getParameter(gl.FRAMEBUFFER_BINDING))
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer)
        for target, layer, buffer, dtype, expected in (
            (volume, 0, js.Int32Array, gl.INT, signed),
            (array, 1, js.Uint32Array, gl.UNSIGNED_INT, unsigned),
        ):
            gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, target.handle, 0, layer)
            assert gl.checkFramebufferStatus(gl.FRAMEBUFFER) == gl.FRAMEBUFFER_COMPLETE
            pixels = buffer.new(24)
            gl.readPixels(0, 0, 3, 2, gl.RGBA_INTEGER, dtype, pixels)
            assert gl.getError() == gl.NO_ERROR
            assert tuple(pixels.to_py()) == expected


@pytest.mark.parametrize("data_type", ["h", "H"])
def test_normalized_short_texture_requires_extension(webgl_window: Window, data_type: DataTypes) -> None:
    context = webgl_window.context
    gl = context.gl
    values = (-32767, -1, 0, 32767) if data_type == "h" else (0, 1, 32768, 65535)
    image = pyglet.image.ImageData(1, 1, "RGBA", struct.pack(f"4{data_type}", *values), data_type=data_type)
    if not context.info.have_extension("EXT_texture_norm16"):
        with pytest.raises(pyglet.graphics.TextureFormatError, match="EXT_texture_norm16"):
            pyglet.graphics.Texture.create_from_image(image, internal_format_size=16, context=context)
        return

    texture = pyglet.graphics.Texture.create_from_image(image, internal_format_size=16, context=context)
    try:
        extension = gl.getExtension("EXT_texture_norm16")
        expected = extension.RGBA16_SNORM_EXT if data_type == "h" else extension.RGBA16_EXT
        assert texture._gl_internal_format == expected  # noqa: SLF001
        texture.upload(image, 0, 0, 0)
        assert gl.getError() == gl.NO_ERROR
    finally:
        texture.delete()


@pytest.mark.parametrize(("storage", "bits", "source"), [
    ("B", 8, "H"), ("i", 16, "H"), ("I", 16, "i"), ("I", 16, "I"), ("i", 32, "h"),
])
def test_mismatched_texture_transfer_raises(webgl_window: Window, storage: str, bits: int, source: DataTypes) -> None:
    image = pyglet.image.ImageData(1, 1, "RGBA", bytes(4 * struct.calcsize(source)), data_type=source)
    texture = pyglet.graphics.Texture.create(
        1, 1, internal_format_type=storage, internal_format_size=bits, context=webgl_window.context,
    )
    try:
        with pytest.raises(pyglet.graphics.TextureFormatError):
            texture.upload(image, 0, 0, 0)
    finally:
        texture.delete()


@pytest.mark.parametrize(("data_type", "bits"), [("H", 8), ("h", 8), ("I", 16), ("i", 16), ("q", 16)])
def test_invalid_typed_texture_creation(webgl_window: Window, data_type: DataTypes, bits: int) -> None:
    image = pyglet.image.ImageData(1, 1, "RGBA", bytes(4 * struct.calcsize(data_type)), data_type=data_type)
    with pytest.raises(pyglet.graphics.TextureFormatError):
        pyglet.graphics.Texture.create_from_image(image, internal_format_size=bits, context=webgl_window.context)


@pytest.mark.parametrize("array", [False, True])
def test_odd_width_short_allocation(webgl_window: Window, array: bool) -> None:
    """Blank R16UI rows and mipmaps are tightly packed, even after an aligned upload."""
    context = webgl_window.context
    gl = context.gl
    previous = gl.getParameter(gl.UNPACK_ALIGNMENT)
    texture_class = pyglet.graphics.TextureArray if array else pyglet.graphics.Texture
    source = pyglet.graphics.Texture.create(2, 2, context=context)
    image = pyglet.image.ImageData(2, 2, "RGBA", bytes(16))
    try:
        source.bind()
        source.upload(image, 0, 0, 0)
        assert gl.getError() == gl.NO_ERROR
        texture = texture_class.create(
            3, 4, internal_format=ComponentFormat.R, internal_format_type="I", internal_format_size=16,
            context=context, blank_data=True, **({"max_depth": 2} if array else {}),
        )
        try:
            assert gl.getError() == gl.NO_ERROR
            source.bind()
            source.upload(image, 0, 0, 0)
            assert gl.getError() == gl.NO_ERROR
            texture.init_mipmaps(2)
            assert gl.getError() == gl.NO_ERROR
        finally:
            texture.delete()
    finally:
        source.delete()
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, previous)


def test_signed_texture_format_preserves_renderbuffer_storage(webgl_window: Window) -> None:
    """Creating a signed byte texture must not require EXT_render_snorm for RGBA8 renderbuffers."""
    context = webgl_window.context
    gl = context.gl
    image = pyglet.image.ImageData(1, 1, "RGBA", bytes((0, 127, 128, 255)), data_type="b")
    texture = pyglet.graphics.Texture.create_from_image(image, context=context)
    try:
        assert gl.getError() == gl.NO_ERROR
        buffer = pyglet.graphics.Renderbuffer(1, 1, ComponentFormat.RGBA, 8, data_type="b", context=context)
        try:
            buffer.bind()
            assert gl.getRenderbufferParameter(gl.RENDERBUFFER, gl.RENDERBUFFER_INTERNAL_FORMAT) == gl.RGBA8
        finally:
            buffer.delete()
    finally:
        texture.delete()


def test_texture_resource_cleanup_deletes_javascript_handle(webgl_window):
    """Release the real WebGL texture through the cleanup hook used by garbage collection."""
    gl = webgl_window.context.gl
    texture = pyglet.graphics.Texture.create(1, 1, context=webgl_window.context)
    handle = texture.handle
    try:
        texture.bind()
        assert gl.isTexture(handle)
        texture._delete_resource()
        assert texture.handle is None
        assert not gl.isTexture(handle)
        texture.delete()
        assert gl.getError() == gl.NO_ERROR
    finally:
        texture.delete()


@pytest.mark.parametrize("fmt, expected_name", [("RGBA", "RGBA"), ("BGRA", "RGBA"), ("BGR", "RGB")])
def test_pixel_format_normalizes_component_order(webgl_window, fmt, expected_name):
    """Resolve supported WebGL enums for native and convertible image component orders."""
    from pyglet.graphics.api.webgl.texture import _get_pixel_format

    image = pyglet.image.ImageData(1, 1, fmt, bytes(len(fmt)))
    pixel_format, data_type = _get_pixel_format(image)
    assert pixel_format == getattr(webgl_window.context.gl, expected_name)
    assert data_type == webgl_window.context.gl.UNSIGNED_BYTE


def test_upload_rejects_unsupported_pixel_format(webgl_window):
    """Reject an unsupported component layout without submitting invalid WebGL enums."""
    from pyglet.graphics import TextureFormatError

    texture = pyglet.graphics.Texture.create(1, 1, context=webgl_window.context)
    try:
        image = pyglet.image.ImageData(1, 1, "ABCDE", bytes(5))
        with pytest.raises(TextureFormatError, match="Unsupported WebGL pixel format"):
            texture.upload(image, 0, 0, 0)
        assert webgl_window.context.gl.getError() == webgl_window.context.gl.NO_ERROR
    finally:
        texture.delete()


def test_texture_array_creation_sets_distinct_sampler_filters(webgl_window):
    from pyglet.enums import TextureFilter

    gl = webgl_window.context.gl
    texture = pyglet.graphics.TextureArray.create(
        2, 2, filters=(TextureFilter.NEAREST, TextureFilter.LINEAR), max_depth=1, context=webgl_window.context,
    )
    try:
        texture.bind()
        assert gl.getTexParameter(texture.target, gl.TEXTURE_MIN_FILTER) == gl.NEAREST
        assert gl.getTexParameter(texture.target, gl.TEXTURE_MAG_FILTER) == gl.LINEAR
    finally:
        texture.delete()


@pytest.mark.parametrize("kind", ["2d", "3d", "array"])
@pytest.mark.parametrize("allocation", ["blank", "mipmap"])
def test_unpack_allocation_after_upload(webgl_window: Window, kind: str, allocation: str) -> None:
    """A 3x2 allocation must accept packed rows immediately after a 6x4 upload."""
    context = webgl_window.context
    gl = context.gl
    previous = gl.getParameter(gl.UNPACK_ALIGNMENT)
    if kind == "array":
        texture = pyglet.graphics.TextureArray.create(6, 4, max_depth=1, context=context)
    elif kind == "3d":
        texture = pyglet.graphics.Texture3D.create(6, 4, tex_type=pyglet.enums.TextureType.TYPE_3D, context=context)
    else:
        texture = pyglet.graphics.Texture.create(6, 4, context=context)
    try:
        texture.bind()
        texture.upload(pyglet.image.ImageData(6, 4, "RGBA", bytes(96)), 0, 0, 0)
        assert gl.getError() == gl.NO_ERROR
        if allocation == "mipmap":
            texture.init_mipmaps(2)
        else:
            pyglet.graphics.Texture.create(3, 2, blank_data=True, context=context).delete()
        assert gl.getError() == gl.NO_ERROR
    finally:
        texture.delete()
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, previous)


@pytest.mark.parametrize("top_down", [False, True])
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("internal_format", [ComponentFormat.RGB, ComponentFormat.RGBA])
def test_texture_array_add_image_region(
    webgl_window: Window, top_down: bool, width: int, internal_format: ComponentFormat,
) -> None:
    rows = [bytes(range(start, start + 12)) for start in range(0, 48, 12)]
    data = b"".join(reversed(rows) if top_down else rows)
    image = pyglet.image.ImageData(4, 4, "RGB", data, pitch=-12 if top_down else 12)
    region = image.get_region(1, 1, width, 2)
    expected = b"".join(rows[y][x * 3:x * 3 + 3] + b"\xff" for y in (1, 2) for x in range(1, width + 1))

    texture = pyglet.graphics.TextureArray.create(
        width, 2, internal_format=internal_format, max_depth=1, context=webgl_window.context,
    )
    try:
        layer = texture.add(region)
        assert bytes(layer.get_image_data().get_bytes("RGBA", width * 4)) == expected
    finally:
        texture.delete()


def test_create_from_image_uses_supplied_context(webgl_window):
    import copy
    import js

    # A second canvas has independent GL object ownership.
    canvas = js.document.createElement("canvas")
    context = copy.copy(webgl_window.context)
    context.gl = canvas.getContext("webgl2")
    expected = bytes((19, 73, 127, 255)) * 4
    texture = pyglet.graphics.Texture.create_from_image(
        pyglet.image.ImageData(2, 2, "RGBA", expected), context=context,
    )
    try:
        assert context.gl.isTexture(texture.handle)
        assert texture._context is context
        assert bytes(texture.fetch().get_bytes("RGBA", 8)) == expected
        assert context.gl.getError() == context.gl.NO_ERROR
    finally:
        texture.delete()


def test_upload_byte_views_manage_copying(webgl_window):
    from pyglet.libs.emscripten import copy_to_js_uint8_array, zero_copy
    import js

    python_data = bytearray((1, 2, 3, 4))
    copied_view = copy_to_js_uint8_array(python_data)
    python_data[0] = 8
    assert copied_view[0] == 1

    with zero_copy(python_data) as js_view:
        python_data[0] = 9
        assert js_view[0] == 9

    javascript_data = js.Uint8Array.new((1, 2, 3, 4))
    with zero_copy(javascript_data) as js_view:
        assert js_view is javascript_data


def test_backed_buffer_reuses_persistent_byte_view(webgl_window):
    from pyglet.graphics.api.webgl.buffer import WebGLBufferObject, WebGLIndexedBufferObject

    buffer = WebGLIndexedBufferObject(webgl_window.context, size=4, data_type="B", stride=1, count=1)
    try:
        persistent_view = buffer.store.view

        buffer.set_bytes(bytes((1, 2, 3, 4)))
        buffer.commit()
        assert buffer.store.view is persistent_view
        assert WebGLBufferObject.get_bytes(buffer) == bytes((1, 2, 3, 4))

        buffer.resize(8)
        assert buffer.store.view is not persistent_view
        buffer.commit()
        assert WebGLBufferObject.get_bytes(buffer) == bytes((1, 2, 3, 4, 0, 0, 0, 0))
    finally:
        buffer.delete()


def test_rgba_texture_upload_and_readback(webgl_window):
    pixel = bytes((17, 83, 149, 211))
    source = pyglet.image.ImageData(4, 4, "RGBA", pixel * 16)
    texture = pyglet.graphics.Texture.create(4, 4, blank_data=True)

    try:
        texture.upload(source, 0, 0, 0)
        result = texture.get_image_data().get_bytes("RGBA", 16)
        assert bytes(result) == pixel * 16
    finally:
        texture.delete()


def test_compressed_texture_upload(webgl_window):
    gl = webgl_window.context.gl
    if gl.getExtension("WEBGL_compressed_texture_s3tc") is None:
        pytest.skip("S3TC texture compression is not supported.")

    image_path = Path(__file__).parents[3] / "data" / "images" / "rgba_dxt1.dds"
    image = pyglet.image.load(image_path)
    texture = image.get_texture()

    try:
        assert texture.width == image.width
        assert texture.height == image.height
        assert gl.getError() == gl.NO_ERROR
    finally:
        texture.delete()


def test_framebuffer_attachment_clear_and_readback(webgl_window):
    texture = pyglet.graphics.Texture.create(2, 2, blank_data=True)
    framebuffer = pyglet.graphics.Framebuffer()
    framebuffer.attach_texture(texture)
    gl = webgl_window.context.gl

    try:
        framebuffer.bind()
        assert framebuffer.is_complete
        gl.viewport(0, 0, 2, 2)
        gl.clearColor(1.0, 0.0, 0.0, 1.0)
        gl.clear(gl.COLOR_BUFFER_BIT)
        framebuffer.unbind()

        result = texture.get_image_data().get_bytes("RGBA", 8)
        assert bytes(result) == bytes((255, 0, 0, 255)) * 4
    finally:
        framebuffer.unbind()
        framebuffer.delete()
        texture.delete()
