# Color Palette Extractor & K-Means Quantizer

Extracts dominant color palettes and quantizes images using OpenCV K-Means (`cv2.kmeans` with `KMEANS_PP_CENTERS`), directly comparing standard BGR clustering against perceptual float32 CIELAB clustering (`[0, 1]` BGR input). Generates a diagnostic panel showing original vs. BGR vs. CIELAB (`K=8`), a multi-K CIELAB sweep (`K=4 / 8 / 16`), and a proportional hex-coded palette bar sorted by pixel coverage. Built as a single-file classical computer vision pipeline for CSE381 at MSA University.

![Sunset sky CIELAB vs BGR quantization panel](demo.jpg)

## Results

### 1. BGR vs. CIELAB at `K=8`

| Test Image | Unique Colors (Original → `K=8`) | Reduction | BGR `K=8` PSNR | BGR `K=8` Mean ΔE\*₇₆ | CIELAB `K=8` PSNR | CIELAB `K=8` Mean ΔE\*₇₆ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `palette_1.jpg` (fruit bowl) | `80,788` → `8` | `99.990%` | `24.56 dB` | `6.89` | `22.60 dB` | `6.16` |
| `palette_2.jpg` (sunset sky) | `18,107` → `8` | `99.956%` | `29.64 dB` | `5.42` | `28.57 dB` | `5.10` |

* **`palette_1.jpg` (fruit bowl):** BGR scored **+1.96 dB** higher PSNR, while CIELAB reduced mean ΔE\*₇₆ by **0.73** (**10.6%** lower).
* **`palette_2.jpg` (sunset sky):** BGR scored **+1.07 dB** higher PSNR, while CIELAB reduced mean ΔE\*₇₆ by **0.32** (**5.9%** lower).

### 2. Multi-`K` CIELAB Quality Curve

| Test Image | `K=4` (PSNR / ΔE\*₇₆) | `K=8` (PSNR / ΔE\*₇₆) | `K=16` (PSNR / ΔE\*₇₆) | Gain (`K=4` → `K=16`) |
| :--- | :---: | :---: | :---: | :---: |
| `palette_1.jpg` (fruit bowl) | `18.68 dB` / `9.84` | `22.60 dB` / `6.16` | `25.97 dB` / `4.32` | `+7.29 dB` / `-5.52` |
| `palette_2.jpg` (sunset sky) | `25.41 dB` / `7.65` | `28.57 dB` / `5.10` | `31.31 dB` / `3.67` | `+5.90 dB` / `-3.98` |

![Fruit bowl CIELAB vs BGR quantization panel](demo_fruit.jpg)

### 3. Extracted Dominant Palettes (`CIELAB K=8`, sorted by coverage)

**`palette_2.jpg` (sunset sky)**

| Rank | Hex | RGB | Coverage |
| :---: | :---: | :---: | :---: |
| 1 | `#D8D8D9` | `(216, 216, 217)` | `19.1%` |
| 2 | `#C0D2E0` | `(192, 210, 224)` | `17.2%` |
| 3 | `#FCBB94` | `(252, 187, 148)` | `13.5%` |
| 4 | `#E3D0C2` | `(227, 208, 194)` | `11.8%` |
| 5 | `#FCA187` | `(252, 161, 135)` | `11.2%` |
| 6 | `#9EC4E3` | `(158, 196, 227)` | `10.2%` |
| 7 | `#F4C3B1` | `(244, 195, 177)` | `9.2%` |
| 8 | `#D88D8B` | `(216, 141, 139)` | `7.8%` |

**`palette_1.jpg` (fruit bowl)**

| Rank | Hex | RGB | Coverage |
| :---: | :---: | :---: | :---: |
| 1 | `#FDFDFD` | `(253, 253, 253)` | `62.4%` |
| 2 | `#ABA9AA` | `(171, 169, 170)` | `11.0%` |
| 3 | `#B23A30` | `(178, 58, 48)` | `7.4%` |
| 4 | `#A7A328` | `(167, 163, 40)` | `4.7%` |
| 5 | `#616535` | `(97, 101, 53)` | `4.5%` |
| 6 | `#DCC289` | `(220, 194, 137)` | `3.9%` |
| 7 | `#423231` | `(66, 50, 49)` | `3.1%` |
| 8 | `#DB9122` | `(219, 145, 34)` | `3.0%` |

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/color-palette-quantizer.git](https://github.com/MohamedAshraf760/color-palette-quantizer.git)
cd color-palette-quantizer
pip install -r requirements.txt
python color_quantizer.py --image your_image.jpg
```
Optional tuning flags:
```bash
python color_quantizer.py --image your_image.jpg --k 12 --k-compare 3 6 12 --seed 42
```
Outputs written to `outputs/`: `*_panel.jpg`, `*_lab_k<K>.jpg`, and `*_palette.png`.

## What I learned
Clustering in different color spaces optimizes different objectives: BGR K-Means minimizes squared RGB error and therefore achieved higher PSNR on both test images (`+1.96 dB` on the fruit bowl and `+1.07 dB` on the sunset), whereas float32 CIELAB K-Means minimizes squared Euclidean distance in `L*a*b*` space and achieved lower mean ΔE\*₇₆ on both (`-0.73` and `-0.32`). Pixel-frequency K-Means also weights raw area over visual salience: in `palette_1.jpg`, the white background (`#FDFDFD`, `62.4%`) and shaded bowl (`#ABA9AA`, `11.0%`) accounted for `73.4%` of all pixels, leaving fewer cluster slots for the fruit—and at `K=4`, the dark berries and shadows collapsed directly into gray.

## Built with
Python · OpenCV · NumPy

## License
MIT
