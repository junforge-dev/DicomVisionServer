from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.core import ZOOM_MAX, ZOOM_MIN
from app.models.viewer import ViewRecord


MIN_PIXEL_ASPECT = 1e-6


def _get_affine_transform():
    from scipy.ndimage import affine_transform

    return affine_transform


def _grid_axis(row):
    """Ignore only the negligible sine/cosine residual of a quarter turn."""
    axis = int(abs(row[1]) > abs(row[0]))
    return axis if abs(row[1 - axis]) <= abs(row[axis]) * 1e-12 else None


def _cell_edge(origin, delta, length):
    # Resolve half-cell ties consistently after inverting a fractional zoom.
    # The bound covers only double-precision roundoff, not display intensity.
    return origin + delta + 0.5 + 8 * np.spacing(max(abs(origin), length))


def covers_bitmap_pixel(matrix, offset, pixel, shape):
    """Test the bitmap pixel center, not the intensity (zero is a valid value)."""
    for row, origin, length in zip(matrix, offset, shape, strict=True):
        axis = _grid_axis(row)
        delta = row @ pixel if axis is None else row[axis] * pixel[axis]
        if not 0.0 <= _cell_edge(origin, delta, length) < length:
            return False
    return True


def _cell_window(matrix, offset, source_shape, canvas_shape):
    """Find the grid-aligned part of the bitmap covered by source pixel cells."""
    window = [None, None]
    cells = []
    for i, length in enumerate(source_shape):
        axis = _grid_axis(matrix[i])
        if axis is None:
            return None  # oblique edges require a two-dimensional support mask
        values = _cell_edge(offset[i], matrix[i, axis] * np.arange(canvas_shape[axis]), length)
        visible = np.flatnonzero((values >= 0) & (values < length))
        window[axis] = slice(visible[0], visible[-1] + 1) if visible.size else slice(0, 0)
        cells.append(values[window[axis]])
    return tuple(window), cells


def _linear_pair(values, weights, first, second, fraction):
    # Work in differences. Summing four separately weighted samples can
    # perturb a flat region by one ULP and flip a width-one VOI threshold.
    coverage = None
    if weights is not None:
        # Use the surviving horizontal weights for the vertical blend too.
        # A zero-weight pair contributes nothing in either pass.
        right = fraction * weights[second]
        coverage = (1 - fraction) * weights[first] + right
        fraction = np.divide(right, coverage, out=right, where=coverage > 0)
    low, high = values[first], values[second]
    try:
        with np.errstate(over="raise"):
            value = np.subtract(high, low, dtype=np.float64)
    except FloatingPointError:
        # Opposite finite extremes can have an unrepresentable difference.
        return np.where(low == high, low, (1 - fraction) * low + fraction * high), coverage
    value *= fraction
    value += low
    return value, coverage


def _bracket(coordinates, size):
    clipped = np.clip(coordinates, 0., size - 1)
    lower = clipped.astype(np.intp)
    return lower, np.minimum(lower + 1, size - 1), clipped - lower


def _grid_coordinates(transform, inverse, window):
    # Solve once per axis using the original scale and translation. Do not
    # add the half-cell support bias to the intensity sampling coordinates.
    axes = []
    for source_axis, row in enumerate(inverse):
        axis = _grid_axis(row)
        pixels = np.arange(window[axis].start, window[axis].stop)
        scale, shift = transform[1 - axis, 1 - source_axis], transform[1 - axis, 2]
        position = (pixels - shift) / scale
        # Restore a center or midpoint only if it reproduces the original
        # translation exactly. Keep real sub-pixel shifts.
        half = np.rint(2 * position) / 2
        axes.append(np.where(pixels - half * scale == shift, half, position))
    return axes


def _linear_scalar(data, matrix, offset, output, axes, valid, require_nearest):
    """Bilinear samples in bounded strips, before narrowing to the output dtype."""
    if not output.size:
        return
    aligned = axes is not None
    if aligned and _grid_axis(matrix[0]) == 1:
        output, matrix = output.T, matrix[:, ::-1]
    height, width = output.shape
    rows_in, cols_in = data.shape
    if data.flags.c_contiguous:
        data = data.reshape(-1)
        if valid is not None:
            valid = valid.reshape(-1)
    if aligned:
        columns = _bracket(axes[1], cols_in)
    else:
        x = np.arange(width)

    # Interpolate each source row only once when magnifying the grid.
    # When downsampling, avoid constructing any skipped input rows.
    share_rows = aligned and abs(matrix[0, 0]) < 2
    step = max(1, 16384 // width)
    for start in range(0, height, step):
        stop = min(height, start + step)
        if aligned:
            left, right, dx = columns
            top, bottom, dy = _bracket(axes[0][start:stop, None], rows_in)
        else:
            y = np.arange(start, stop)[:, None]
            left, right, dx = _bracket(offset[1] + matrix[1, 0] * y + matrix[1, 1] * x, cols_in)
            top, bottom, dy = _bracket(offset[0] + matrix[0, 0] * y + matrix[0, 1] * x, rows_in)

        if share_rows:
            first = top.min()
            rows = np.arange(first, bottom.max() + 1)[:, None]
        else:
            rows = np.stack((top, bottom))
        if data.ndim == 1:
            base = rows * cols_in
            left, right = base + left, base + right
        else:  # do not copy a strided source just to flatten it
            left, right = (rows, left), (rows, right)
        values, weights = _linear_pair(data, valid, left, right, dx)
        if share_rows:
            top, bottom = top[:, 0] - first, bottom[:, 0] - first
        else:
            top, bottom = 0, 1
        result, coverage = _linear_pair(values, weights, top, bottom, dy)
        if coverage is not None:
            result[coverage <= 0 if require_nearest else coverage < .99999] = np.nan
        output[start:stop] = result


def mask_missing_pet_color(rgb, scalar, transform, source_shape):
    """Keep the active LUT's low color in the letterbox, black inside missing PT cells."""
    matrix, offset = transform.inverse_components()
    grid = _cell_window(matrix[::-1, ::-1], offset[::-1], source_shape, scalar.shape)
    if grid is not None:
        window, _ = grid
        rgb[window][~np.isfinite(scalar[window])] = 0
    else:
        height, width = scalar.shape
        inside = viewport_transformer.apply_affine_array(
            np.broadcast_to(True, source_shape), width, height, transform, order=0, cval=False,
        )
        rgb[inside & ~np.isfinite(scalar)] = 0


@dataclass(frozen=True)
class AffineTransform:
    matrix: np.ndarray

    def inverse_components(self) -> tuple[np.ndarray, np.ndarray]:
        inverse = np.linalg.inv(self.matrix)
        return inverse[:2, :2], inverse[:2, 2]

    def to_pil_coefficients(self) -> tuple[float, float, float, float, float, float]:
        inverse = np.linalg.inv(self.matrix)
        return (
            float(inverse[0, 0]),
            float(inverse[0, 1]),
            float(inverse[0, 2]),
            float(inverse[1, 0]),
            float(inverse[1, 1]),
            float(inverse[1, 2]),
        )


class ViewportTransformer:
    @staticmethod
    def normalize_rotation_degrees(rotation_degrees: int | float | None) -> int:
        if rotation_degrees is None:
            return 0
        normalized = int(round(float(rotation_degrees) / 90.0) * 90) % 360
        return normalized if normalized >= 0 else normalized + 360

    def build_image_to_canvas_transform(
        self,
        image_width: int,
        image_height: int,
        canvas_width: int,
        canvas_height: int,
        view: ViewRecord,
        *,
        pixel_aspect_x: float = 1.0,
        pixel_aspect_y: float = 1.0,
    ) -> AffineTransform:
        zoom = self.clamp_zoom(view.zoom)
        resolved_aspect_x = max(abs(float(pixel_aspect_x)), MIN_PIXEL_ASPECT)
        resolved_aspect_y = max(abs(float(pixel_aspect_y)), MIN_PIXEL_ASPECT)
        scale_x = (-zoom if view.hor_flip else zoom) * resolved_aspect_x
        scale_y = (-zoom if view.ver_flip else zoom) * resolved_aspect_y
        rotation_degrees = self.normalize_rotation_degrees(view.rotation_degrees)
        radians = np.deg2rad(rotation_degrees)
        cos_theta = float(np.cos(radians))
        sin_theta = float(np.sin(radians))

        # Both arrays use zero-based sample centers (SciPy). The center of an
        # N-pixel axis is (N-1)/2, even after a flip or an anisotropic scale.
        # Canvas edges and pointer coordinates are converted at the API boundary.
        translate_to_origin = np.array(
            [
                [1.0, 0.0, -(image_width - 1) / 2.0],
                [0.0, 1.0, -(image_height - 1) / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        scale = np.array(
            [
                [scale_x, 0.0, 0.0],
                [0.0, scale_y, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        rotate = np.array(
            [
                [cos_theta, -sin_theta, 0.0],
                [sin_theta, cos_theta, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        translate_to_canvas = np.array(
            [
                [1.0, 0.0, (canvas_width - 1) / 2.0 + view.offset_x],
                [0.0, 1.0, (canvas_height - 1) / 2.0 + view.offset_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Matrix order is right-to-left: image center -> scale/flip -> rotate ->
        # canvas center plus user pan.
        matrix = translate_to_canvas @ rotate @ scale @ translate_to_origin
        return AffineTransform(matrix=matrix)

    @staticmethod
    def clamp_zoom(zoom: float) -> float:
        return min(max(float(zoom), ZOOM_MIN), ZOOM_MAX)

    def calculate_contain_zoom(
        self,
        image_width: int,
        image_height: int,
        canvas_width: int,
        canvas_height: int,
        *,
        pixel_aspect_x: float = 1.0,
        pixel_aspect_y: float = 1.0,
        clamp_to_interaction_range: bool = True,
    ) -> float:
        if image_width <= 0 or image_height <= 0 or canvas_width <= 0 or canvas_height <= 0:
            return 1.0
        resolved_aspect_x = max(abs(float(pixel_aspect_x)), MIN_PIXEL_ASPECT)
        resolved_aspect_y = max(abs(float(pixel_aspect_y)), MIN_PIXEL_ASPECT)
        contain_zoom = min(
            canvas_width / (image_width * resolved_aspect_x),
            canvas_height / (image_height * resolved_aspect_y),
        )
        return self.clamp_zoom(contain_zoom) if clamp_to_interaction_range else contain_zoom

    def apply_affine_array(
        self,
        image_array: np.ndarray,
        canvas_width: int,
        canvas_height: int,
        transform: AffineTransform,
        *,
        order: int = 1,
        cval: float | tuple[int, ...] = 0.0,
        scalar_dtype=None,
        require_nearest: bool = False,
    ) -> np.ndarray:
        affine_matrix, offset = transform.inverse_components()
        affine_transform = _get_affine_transform()
        # scipy.ndimage.affine_transform indexes 2D arrays in row/col (y/x) order,
        # so convert the inverse transform from x/y into array coordinates.
        array_matrix = affine_matrix[[1, 0]][:, [1, 0]]
        array_offset = offset[[1, 0]]
        shape = (canvas_height, canvas_width)
        # Integer source coordinates are sample centers. Match the numeric
        # renderer by extending the nearest sample to the outer half-cell,
        # never beyond it. Skip interpolation entirely in the letterbox.
        grid = _cell_window(array_matrix, array_offset, image_array.shape[:2], shape) if order in (0, 1) else None
        if grid is not None:
            window, cells = grid
            start = [part.start for part in window]
            array_offset = array_offset + array_matrix @ start

        def sample(data, fill, dtype=None, *, order_override=None):
            sample_order = order if order_override is None else order_override
            if grid is not None:
                result = np.full(shape, fill, dtype=data.dtype if dtype is None else dtype)
                target = result[window]
                if sample_order == 0 and target.size:
                    rows, cols = (axis.astype(np.intp) for axis in cells)
                    selected = data[np.ix_(rows, cols)]
                    target[:] = selected if _grid_axis(array_matrix[0]) == 0 else selected.T
                elif target.size:
                    affine_transform(data, array_matrix, offset=array_offset, output=target,
                                     order=sample_order, mode="nearest")
                return result
            mode = {0: "grid-constant", 1: "nearest"}.get(sample_order, "constant")
            return affine_transform(data, array_matrix, offset=array_offset, output_shape=shape,
                                    output=dtype, order=sample_order, mode=mode, cval=fill)

        if image_array.ndim == 3:
            channel_cvals = (
                (float(cval),) * image_array.shape[-1]
                if np.isscalar(cval)
                else tuple(float(value) for value in cval)
            )
            if len(channel_cvals) == 3 and image_array.shape[-1] == 4:
                # PET registration overlays are RGBA. Keep padding transparent
                # while preserving the active LUT colour in RGB channels.
                channel_cvals = (*channel_cvals, 0.0)
            if len(channel_cvals) != image_array.shape[-1]:
                raise ValueError("Colour affine padding must provide one value per channel")
            transformed = np.stack(
                [sample(image_array[..., i], fill) for i, fill in enumerate(channel_cvals)], axis=-1
            )
        else:
            scalar_linear = scalar_dtype is not None and order == 1
            if (scalar_linear and np.array_equal(array_matrix, np.rint(array_matrix))
                    and np.array_equal(array_offset, np.rint(array_offset))):
                # Exact source centers require no interpolation.
                order = 0
            if scalar_linear and order == 1:
                valid = np.isfinite(image_array)
                if valid.all():
                    valid = None
                else:
                    image_array = np.where(valid, image_array, 0.)
                transformed = np.full(shape, cval, dtype=scalar_dtype)
                target = transformed[window] if grid is not None else transformed
                axes = _grid_coordinates(transform.matrix, array_matrix, window) if grid is not None else None
                _linear_scalar(image_array, array_matrix, array_offset, target, axes, valid, require_nearest)
                if require_nearest and valid is not None:
                    # PET needs a finite nearest cell as well as a positive weight.
                    transformed[~sample(valid, 0, bool, order_override=0)] = np.nan
            else:
                transformed = sample(image_array, cval, scalar_dtype)
        if grid is None and order == 1:
            # A rotated or sheared rectangle has sloping boundaries. Use a
            # zero-stride source so the mask needs only one byte per output pixel.
            outside = affine_transform(
                np.broadcast_to(np.uint8(0), image_array.shape[:2]), array_matrix, offset=array_offset,
                output_shape=shape, output=bool, order=0, mode="grid-constant", cval=1,
            )
            transformed[outside] = channel_cvals if image_array.ndim == 3 else cval
        # Keep floating-point quantitative arrays intact. Windowing and LUT
        # application happen after geometry resampling.
        return transformed

    def apply_affine(
        self,
        image: Image.Image,
        canvas_width: int,
        canvas_height: int,
        transform: AffineTransform,
        *,
        resample: Image.Resampling,
        fillcolor: object | None = None,
    ) -> Image.Image:
        if fillcolor is None:
            fillcolor = (0, 0, 0, 0) if image.mode == "RGBA" else 0
        return image.transform(
            (canvas_width, canvas_height),
            Image.Transform.AFFINE,
            transform.to_pil_coefficients(),
            resample=resample,
            fillcolor=fillcolor,
        )


viewport_transformer = ViewportTransformer()
