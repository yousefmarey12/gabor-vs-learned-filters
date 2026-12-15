import numpy as np
import pandas as pd
import imageio
import cv2

def initialize_filters():
    orientations = [
        0,
        np.pi / 4,
        np.pi / 2,
        (3 * np.pi) / 4
    ]
    widths = [4, 8, 16, 32]
    kernels = [cv2.getGaborKernel((15, 15), sigma=4, gamma=1, theta=i, lambd=j) for _, i in enumerate(orientations) for __, j in enumerate(widths)]
    return kernels

