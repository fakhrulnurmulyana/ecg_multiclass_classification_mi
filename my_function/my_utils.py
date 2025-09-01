import numpy as np
import random
import tensorflow as tf

def generate_random_state():
    """Generate random state baru dan kembalikan angkanya"""
    random_state = random.randint(0, 9999)
    print(f"Random state yang digunakan: {random_state}")
    return random_state

def set_global_seed(seed):
    """Set seed untuk numpy, random, tensorflow"""
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    print(f"Global seed sudah diset: {seed}")

def initialize_seed(seed= None):
    """Generate random state baru, set global seed, dan kembalikan angkanya"""
    if seed is None:
        seed = generate_random_state()
    set_global_seed(seed)
    return seed