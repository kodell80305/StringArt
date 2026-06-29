"""Image processing helpers."""

import numpy as np
from PIL import Image


def stretch_histogram(image):
    image = np.clip(image, 0.0, 1.0)
    mi = image.min()
    value_range = image.max() - mi
    if value_range == 0:
        return np.zeros_like(image)
    return (image - mi) / value_range


def mask_image(input_image, radius):
    rows, cols = input_image.shape[:2]

    image_range_y = np.arange(1, cols + 1) - 0.5 * cols - 0.5
    image_range_x = np.arange(1, rows + 1) - 0.5 * rows - 0.5

    x, y = np.meshgrid(image_range_x, image_range_y)
    mask = x ** 2 + y ** 2 > radius ** 2

    output = input_image.copy()
    output[mask] = 0
    return output, mask


def adapt_thread_thickness(thread_thickness, frame_diameter):
    theoretical_res = frame_diameter / thread_thickness
    resolution = 2 ** int(np.ceil(np.log2(theoretical_res)))
    return frame_diameter / resolution


def core_domain_factor(min_angle=np.pi * 7 / 8):
    return max(0.0, min(1.0, np.sin(0.5 * (np.pi - min_angle))))


def resize_image(image, size):
    if image.ndim == 3:
        pil_image = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
        resized = pil_image.resize((size, size), Image.BILINEAR)
        return np.asarray(resized, dtype=np.float64) / 255.0

    pil_image = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
    resized = pil_image.resize((size, size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float64) / 255.0


def resize_box(image, size):
    """Box-filter downsample equivalent to MATLAB imresize(..., 'box')."""
    if image.ndim == 3:
        channels = []
        for channel in range(image.shape[2]):
            channel_image = Image.fromarray(
                (np.clip(image[:, :, channel], 0, 1) * 255).astype(np.uint8)
            )
            channels.append(
                np.asarray(channel_image.resize((size, size), Image.BOX), dtype=np.float64) / 255.0
            )
        return np.stack(channels, axis=2)

    channel_image = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
    return np.asarray(channel_image.resize((size, size), Image.BOX), dtype=np.float64) / 255.0


def load_image(path):
    image = Image.open(path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.float64) / 255.0


def save_image(path, image):
    if image.ndim == 3:
        array = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    else:
        array = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def mse(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    return np.sum((x - y) ** 2) / x.size


def rmse(x, y):
    return np.sqrt(mse(x, y))
