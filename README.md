# Gabor Filters vs. First-Layer CNN Filters

> **Status: work in progress.** The Gabor filter bank and image filtering are written. The CNN and FFT comparison is not implemented yet, so there are no results to report.

## Question

The first convolutional layer of a trained CNN often learns filters that look like oriented edge detectors, similar to Gabor filters. This project aims to measure that similarity in the frequency domain: **how closely do learned first-layer filters match hand-crafted Gabor filters, and where does the match break down?**

## Progress

- [x] Build a bank of Gabor filters by hand
- [x] Apply the bank to an image and save the magnitude responses
- [ ] Extract first-layer filters from a pretrained CNN
- [ ] Compute 2D FFT magnitude spectra for both sets of filters
- [ ] Choose a similarity measure and compare the two sets
- [ ] Write up results, including filters that do not match

## The filter bank

A Gabor filter is a sinusoid multiplied by a Gaussian envelope:

```
g(x, y) = exp(-(x'^2 + gamma^2 * y'^2) / (2 * sigma^2)) * cos(2 * pi * x' / lambda + psi)

x' =  x * cos(theta) + y * sin(theta)
y' = -x * sin(theta) + y * cos(theta)
```

The bank has 16 filter pairs: 4 wavelengths x 4 orientations.

| Wavelength (px) | Kernel size (px) |
|---|---|
| 4 | 15 x 15 |
| 8 | 27 x 27 |
| 16 | 55 x 55 |
| 32 | 109 x 109 |

- **Orientations:** 0, 45, 90 and 135 degrees
- **Envelope:** `sigma = 0.56 * wavelength`, `gamma = 1.0` (circular)
- **Kernel size:** about 6 sigma, rounded to an odd number
- **Pairs:** each filter has an even part (`psi = 0`) and an odd part (`psi = pi / 2`)
- **Normalization:** the mean is subtracted from the even part, then each pair is scaled to unit energy

## How filtering works

1. Resize the image so its shorter side is 256 px, then center-crop to 256 x 256.
2. Convert it to an RGB tensor with values in [0, 1].
3. Convolve it with both parts of each pair, summing over the color channels.
4. Combine the two responses as `sqrt(even^2 + odd^2)`.
5. Scale each result to 0-255 and save it as `filter_0.jpg` to `filter_15.jpg`.

Files are numbered by wavelength, then orientation: `filter_0` to `filter_3` use wavelength 4, and so on. Each image is scaled separately, so brightness cannot be compared between files.

## Usage

```bash
pip install numpy pandas imageio opencv-python torch torchvision
```

With the code saved as `gabor.py`:

```python
from gabor import initialize_filters, preprocess, convolve

filters = initialize_filters()
image = preprocess("path/to/image.jpg")
convolve(filters, image)
```

The output images are written to the current folder.
