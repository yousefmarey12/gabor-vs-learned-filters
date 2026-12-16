import numpy as np
import pandas as pd
import imageio
import cv2
import torchvision.transforms as transforms
import torch
if torch.cuda.is_available():
    torch.set_default_device("cuda")

def gabor_pair(wavelength, theta, gamma=1.0):
    sigma = 0.56 * wavelength
    print(sigma)
    ksize = 15
    args = dict(ksize=(ksize, ksize), sigma=sigma, theta=theta,
                lambd=wavelength, gamma=gamma, ktype=cv2.CV_32F)
    k_real = cv2.getGaborKernel(psi=0, **args)
    k_imag = cv2.getGaborKernel(psi=np.pi / 2, **args)
    k_real -= k_real.mean()
    return k_real, k_imag

def initialize_filters():
    orientations = [
        0,
        np.pi / 4,
        np.pi / 2,
        (3 * np.pi) / 4
    ]
    widths = [4, 8, 16, 32]
    kernels = np.array(
        [
            gabor_pair(i,j) for _, i in enumerate(widths) for __, j in enumerate(orientations)
        ]
    )
    return kernels
def resize_image(img_path, size = 256):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]
    scale = size / min(h, w)
    new_h, new_w = round(h * scale), round(w * scale)
    img = cv2.resize(img, (new_w, new_h))
    top = (new_h - size) // 2
    left = (new_w - size) // 2
    img = img[top:top + size, left:left + size]
    return img

def preprocess(img_path):
    cv2_img = resize_image(img_path)
    img_rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    transform = transforms.ToTensor()
    tensor = transform(img_rgb)
    return tensor

