"""Generate a grid of sample images from the saved generator, without retraining."""
import argparse

import tensorflow as tf

from gan_utils import save_image_grid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', default='generator_model.keras')
parser.add_argument('--output', default='gan_samples.png')
parser.add_argument('--count', type=int, default=16)
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()

generator = tf.keras.models.load_model(args.model, compile=False)
tf.random.set_seed(args.seed)
noise = tf.random.normal([args.count, generator.input_shape[-1]])
save_image_grid(generator(noise, training=False), args.output)
print(f'Saved {args.count} images to {args.output}')
