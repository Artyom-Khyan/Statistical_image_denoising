# MRF denoising results

## Dataset and evaluation

Noise parameters and prior/regularization settings were determined using the 270 calibration image pairs. The selected setting for each noise type is the matched-likelihood quadratic or absolute prior and λ with the highest mean PSNR on calibration data. We then evaluated each fixed setting on the 30 held-out pairs from the seed-42 split. Images use grayscale, normalized 96×96 center crops.

| Noise | Selected prior, λ | Calibration PSNR | Test noisy MSE / PSNR / SSIM | Test MRF MSE / PSNR / SSIM |
| --- | --- | ---: | --- | --- |
| Gaussian | absolute, 1.0 | 29.77 dB | 0.00412 / 23.87 / 0.507 | 0.00124 / 30.28 / 0.865 |
| Salt-and-pepper | quadratic, 10.0 | 24.23 dB | 0.01586 / 18.05 / 0.412 | 0.00802 / 25.18 / 0.728 |
| Speckle | absolute, 1.0 | 33.50 dB | 0.00122 / 30.27 / 0.757 | 0.00052 / 33.84 / 0.935 |
| Quantization | quadratic, 0.1 | 27.43 dB | 0.00451 / 23.71 / 0.862 | 0.00225 / 27.11 / 0.862 |
| Multiplicative | quadratic, 1.0 | 23.94 dB | 0.02268 / 17.51 / 0.342 | 0.00657 / 23.75 / 0.674 |
| Poisson | absolute, 1.0 | 34.33 dB | 0.00082 / 31.25 / 0.785 | 0.00037 / 34.71 / 0.921 |
| JPEG | absolute, 1.0 | 33.02 dB | 0.00080 / 33.47 / 0.921 | 0.00070 / 34.12 / 0.930 |

Calibration PSNR is used only to select the settings; the test set is reserved for this final evaluation. These scores estimate performance for the selected settings on the held-out split. Noise likelihoods are approximations documented in the project [README](../../README.md); JPEG errors are block-correlated while the experiment uses an iid Gaussian approximation.
