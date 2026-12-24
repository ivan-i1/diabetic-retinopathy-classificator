import os

import matplotlib.pyplot as plt
import numpy as np


def manifest_to_filename(name):
    # Drop only the extension: these names contain dots ("x_png.rf.<hash>.jpg").
    return os.path.splitext(str(name))[0] + '.jpg'


def normalize(image):
    """Map 0..255 pixels to [-1, 1], the range of the generator's tanh output."""
    return (image - 127.5) / 127.5


def denormalize(image):
    """Map [-1, 1] back to [0, 1], the range matplotlib expects for floats."""
    return (image + 1) / 2.0


def save_image_grid(images, path):
    """Save a batch of generator outputs (tanh range [-1, 1]) as one image grid."""
    images = denormalize(np.asarray(images))
    num_cols = int(np.sqrt(len(images)))
    num_rows = int(np.ceil(len(images) / num_cols))

    fig = plt.figure(figsize=(8, 8))
    for i, image in enumerate(images):
        plt.subplot(num_rows, num_cols, i + 1)
        if image.shape[-1] == 1:
            plt.imshow(image[:, :, 0], cmap='gray', vmin=0, vmax=1)
        else:
            plt.imshow(image)
        plt.axis('off')

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    plt.savefig(path)
    plt.close(fig)
