"""
Configure Keras to use JAX backend
Run this before other imports
"""

import os

# Set Keras backend to JAX
os.environ['KERAS_BACKEND'] = 'jax'

# Now we can import keras
import keras
print(f"Keras backend: {keras.backend.backend()}")
print(f"Keras version: {keras.__version__}")
