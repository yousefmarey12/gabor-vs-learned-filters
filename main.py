import numpy as np
import pandas as pd
import imageio
import cv2
import torchvision.transforms as transforms
import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.set_default_device("cuda")
ksize = 15
def gabor_pair(wavelength, theta, gamma=1.0):
    sigma = 0.56 * wavelength
    sizeS = int(np.ceil(6 * sigma)) | 1
    args = dict(ksize=(sizeS, sizeS), sigma=sigma, theta=theta,
                lambd=wavelength, gamma=gamma, ktype=cv2.CV_32F)
    k_real = cv2.getGaborKernel(psi=0, **args)
    k_imag = cv2.getGaborKernel(psi=np.pi / 2, **args)
    k_real -= k_real.mean()
    norm = np.sqrt((k_real**2 + k_imag**2).sum())
    return k_real / norm, k_imag / norm

def initialize_filters():
    orientations = [
        0,
        np.pi / 4,
        np.pi / 2,
        (3 * np.pi) / 4
    ]
    widths = [4, 8, 16, 32]
    kernels =  [
            gabor_pair(i,j) for _, i in enumerate(widths) for __, j in enumerate(orientations)
        ]
    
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
    img_rgb = img_rgb.astype(np.float32) / 255.0
    transform = transforms.ToTensor()
    tensor = transform(img_rgb)
    return tensor

def convolve(filter_bank, img_tensor):
    i = 0
    for real, imag in filter_bank:
        kernelReal = torch.as_tensor(real, dtype=torch.float32)
        kernelReal = kernelReal.view(1, 1, *kernelReal.shape[-2:])
        kernelReal = kernelReal.repeat(1, 3, 1, 1)
        convReal = F.conv2d(
            img_tensor,
            kernelReal,
            padding=kernelReal.shape[-1] // 2,
        )
        kernelImag = torch.as_tensor(imag, dtype=torch.float32)
        kernelImag = kernelImag.view(1, 1, *kernelImag.shape[-2:])
        kernelImag = kernelImag.repeat(1, 3, 1, 1)
        convImag = F.conv2d(
                    img_tensor,
                    kernelImag,
                    padding=kernelImag.shape[-1] // 2,
        )
        mag = torch.sqrt(torch.square(convReal) + torch.square(convImag))
        print(mag)
        conv_np = mag.detach().cpu().numpy()
        conv_np = np.transpose(conv_np, (1, 2, 0))
        conv_np = cv2.normalize(
            conv_np, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        cv2.imwrite(
            f"filter_{i}.jpg",
            cv2.cvtColor(conv_np, cv2.COLOR_RGB2BGR)
        )
        i += 1

