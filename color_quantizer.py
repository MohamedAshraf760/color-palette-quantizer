import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale image so its longest side <= max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy()
    scale = max_dim / float(largest)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def count_unique_colors(bgr_u8: np.ndarray) -> int:
    """Count exact unique 24-bit BGR triples in an image."""
    b = bgr_u8[:, :, 0].astype(np.uint32)
    g = bgr_u8[:, :, 1].astype(np.uint32)
    r = bgr_u8[:, :, 2].astype(np.uint32)
    packed = (r << 16) | (g << 8) | b
    return int(np.unique(packed).size)


def bgr_to_hex(bgr_u8: np.ndarray) -> str:
    return f"#{int(bgr_u8[2]):02X}{int(bgr_u8[1]):02X}{int(bgr_u8[0]):02X}"


def bgr_to_lab_f32(bgr_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR image to float32 CIE L*a*b* (scaled [0, 1] BGR input)."""
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def assign_nearest(
    pixels_f32: np.ndarray, centers_f32: np.ndarray, chunk_size: int = 50000
) -> np.ndarray:
    """Assign each pixel to its nearest cluster center using Euclidean distance in chunks."""
    n = pixels_f32.shape[0]
    labels = np.empty(n, dtype=np.int32)
    for start in range(0, n, chunk_size):
        chunk = pixels_f32[start : start + chunk_size]
        diffs = chunk[:, None, :] - centers_f32[None, :, :]
        d2 = np.sum(diffs * diffs, axis=2)
        labels[start : start + chunk_size] = np.argmin(d2, axis=1)
    return labels


def quantize_bgr(
    disp_bgr: np.ndarray,
    fit_bgr: np.ndarray,
    k: int,
    max_iter: int = 30,
    eps: float = 0.2,
    attempts: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run K-Means in BGR space and map all display pixels to the learned centroids."""
    k_eff = max(1, min(k, count_unique_colors(fit_bgr)))
    samples = fit_bgr.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, eps)

    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(
        samples, k_eff, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    centers_f = centers.astype(np.float32)
    labels = assign_nearest(disp_bgr.reshape(-1, 3).astype(np.float32), centers_f)
    centers_u8 = np.round(np.clip(centers_f, 0.0, 255.0)).astype(np.uint8)
    quantized = centers_u8[labels].reshape(disp_bgr.shape)
    counts = np.bincount(labels, minlength=k_eff)
    return quantized, centers_u8, counts


def quantize_lab(
    disp_bgr: np.ndarray,
    fit_bgr: np.ndarray,
    k: int,
    max_iter: int = 30,
    eps: float = 0.2,
    attempts: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run K-Means in float32 CIELAB space so Euclidean distance matches Delta E*76."""
    k_eff = max(1, min(k, count_unique_colors(fit_bgr)))
    fit_lab = bgr_to_lab_f32(fit_bgr).reshape(-1, 3)
    disp_lab = bgr_to_lab_f32(disp_bgr).reshape(-1, 3)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, eps)

    cv2.setRNGSeed(seed)
    _, _, centers_lab = cv2.kmeans(
        fit_lab, k_eff, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    centers_lab = centers_lab.astype(np.float32)
    labels = assign_nearest(disp_lab, centers_lab)

    centers_bgr_f = cv2.cvtColor(centers_lab.reshape(1, -1, 3), cv2.COLOR_LAB2BGR)
    centers_u8 = np.round(np.clip(centers_bgr_f, 0.0, 1.0) * 255.0).reshape(-1, 3).astype(np.uint8)
    quantized = centers_u8[labels].reshape(disp_bgr.shape)
    counts = np.bincount(labels, minlength=k_eff)
    return quantized, centers_u8, counts


def compute_metrics(orig_bgr: np.ndarray, quant_bgr: np.ndarray) -> dict:
    """Compute RGB MSE, PSNR (dB), and mean perceptual CIE76 Delta E*."""
    diff = orig_bgr.astype(np.float64) - quant_bgr.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))

    lab_orig = bgr_to_lab_f32(orig_bgr)
    lab_quant = bgr_to_lab_f32(quant_bgr)
    mean_de = float(np.mean(np.linalg.norm(lab_orig - lab_quant, axis=2)))
    return {"mse": mse, "psnr_db": psnr, "mean_delta_e": mean_de}


def make_tile(img: np.ndarray, title: str, tile_w: int = 480, tile_h: int = 340) -> np.ndarray:
    """Letterbox image into a uniform tile with a labeled header bar."""
    bar_h = 36
    canvas = np.full((tile_h + bar_h, tile_w, 3), 26, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (tile_w, bar_h), (42, 42, 42), -1)
    cv2.putText(
        canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA
    )

    ih, iw = img.shape[:2]
    scale = min(tile_w / float(iw), tile_h / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    x0 = (tile_w - nw) // 2
    y0 = bar_h + (tile_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def build_palette_section(
    centers_bgr: np.ndarray,
    counts: np.ndarray,
    total_w: int = 1440,
    title: str = "Dominant Palette",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (titled_panel_section, bare_proportional_bar) sorted from most to least common."""
    order = np.argsort(counts)[::-1]
    sorted_colors = centers_bgr[order]
    sorted_counts = counts[order].astype(np.float64)
    total_px = max(float(np.sum(sorted_counts)), 1.0)
    fracs = sorted_counts / total_px

    bar_h = 36
    prop_h = 92
    card_h = 96

    prop_bar = np.zeros((prop_h, total_w, 3), dtype=np.uint8)
    cum = np.cumsum(fracs)
    x0 = 0
    for idx, (bgr, cum_f) in enumerate(zip(sorted_colors, cum)):
        x1 = total_w if idx == len(sorted_colors) - 1 else int(round(cum_f * total_w))
        if x1 > x0:
            prop_bar[:, x0:x1] = bgr
        x0 = x1

    cards = np.full((card_h, total_w, 3), 26, dtype=np.uint8)
    n_cards = len(sorted_colors)
    font_scale = 0.54 if (total_w / max(n_cards, 1)) >= 135 else 0.42

    for idx, (bgr, frac) in enumerate(zip(sorted_colors, fracs)):
        cx0 = int(round(idx * total_w / float(n_cards)))
        cx1 = total_w if idx == n_cards - 1 else int(round((idx + 1) * total_w / float(n_cards)))
        color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
        cards[:, cx0:cx1] = color
        cv2.rectangle(cards, (cx0, 0), (cx1 - 1, card_h - 1), (26, 26, 26), 2)

        lum = 0.299 * int(bgr[2]) + 0.587 * int(bgr[1]) + 0.114 * int(bgr[0])
        txt_color = (18, 18, 18) if lum > 150.0 else (245, 245, 245)

        hex_label = bgr_to_hex(bgr)
        pct_label = f"{frac * 100.0:.1f}%"

        (hw, _), _ = cv2.getTextSize(hex_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        (pw, ph), _ = cv2.getTextSize(pct_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        mid_x = (cx0 + cx1) // 2
        cv2.putText(
            cards, hex_label, (mid_x - hw // 2, card_h // 2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, 1, cv2.LINE_AA
        )
        cv2.putText(
            cards, pct_label, (mid_x - pw // 2, card_h // 2 + ph + 10),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, 1, cv2.LINE_AA
        )

    header = np.full((bar_h, total_w, 3), 42, dtype=np.uint8)
    cv2.putText(
        header, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA
    )
    divider = np.full((6, total_w, 3), 26, dtype=np.uint8)
    section = np.vstack([header, prop_bar, divider, cards])
    return section, prop_bar


def process_image(
    img_path: Path,
    out_dir: Path,
    k_main: int = 8,
    k_compare: List[int] = [4, 8, 16],
    display_max_dim: int = 900,
    fit_max_dim: int = 400,
    max_iter: int = 30,
    eps: float = 0.2,
    attempts: int = 5,
    seed: int = 42,
) -> None:
    raw = cv2.imread(str(img_path))
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    disp = resize_max_dim(raw, display_max_dim)
    fit = resize_max_dim(raw, fit_max_dim)
    unique_orig = count_unique_colors(disp)

    q_bgr_main, _, _ = quantize_bgr(disp, fit, k_main, max_iter, eps, attempts, seed)
    q_lab_main, centers_lab, counts_lab = quantize_lab(
        disp, fit, k_main, max_iter, eps, attempts, seed
    )

    m_bgr_main = compute_metrics(disp, q_bgr_main)
    m_lab_main = compute_metrics(disp, q_lab_main)

    k_results = []
    for k in k_compare:
        if k == k_main:
            qk, mk = q_lab_main, m_lab_main
        else:
            qk, _, _ = quantize_lab(disp, fit, k, max_iter, eps, attempts, seed)
            mk = compute_metrics(disp, qk)
        k_results.append((k, qk, mk))

    total_w = 1440
    row1 = np.hstack([
        make_tile(disp, f"Original ({unique_orig:,} unique colors)", tile_w=total_w // 3),
        make_tile(
            q_bgr_main,
            f"BGR K={k_main} | PSNR {m_bgr_main['psnr_db']:.2f} dB | dE {m_bgr_main['mean_delta_e']:.2f}",
            tile_w=total_w // 3,
        ),
        make_tile(
            q_lab_main,
            f"CIELAB K={k_main} | PSNR {m_lab_main['psnr_db']:.2f} dB | dE {m_lab_main['mean_delta_e']:.2f}",
            tile_w=total_w // 3,
        ),
    ])

    n_cmp = len(k_results)
    base_w = total_w // n_cmp
    cmp_tiles = []
    for idx, (k, qk, mk) in enumerate(k_results):
        tw = base_w if idx < n_cmp - 1 else total_w - base_w * (n_cmp - 1)
        cmp_tiles.append(
            make_tile(
                qk,
                f"CIELAB K={k} | PSNR {mk['psnr_db']:.2f} dB | dE {mk['mean_delta_e']:.2f}",
                tile_w=tw,
            )
        )
    row2 = np.hstack(cmp_tiles)

    row3, prop_bar = build_palette_section(
        centers_lab,
        counts_lab,
        total_w=total_w,
        title=f"Dominant Palette — CIELAB K={len(centers_lab)} (sorted by coverage)",
    )
    panel = np.vstack([row1, row2, row3])

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem
    panel_path = out_dir / f"{stem}_panel.jpg"
    quant_path = out_dir / f"{stem}_lab_k{len(centers_lab)}.jpg"
    bar_path = out_dir / f"{stem}_palette.png"

    cv2.imwrite(str(panel_path), panel)
    cv2.imwrite(str(quant_path), q_lab_main)
    cv2.imwrite(str(bar_path), prop_bar)

    reduction_pct = 100.0 * (1.0 - len(centers_lab) / max(unique_orig, 1))
    print(f"\n=== {img_path.name} ===")
    print(
        f"Input: {raw.shape[1]}x{raw.shape[0]} px | Evaluated: {disp.shape[1]}x{disp.shape[0]} px "
        f"| Unique colors: {unique_orig:,} -> {len(centers_lab)} ({reduction_pct:.3f}% fewer)"
    )
    print(
        f"BGR    K={k_main}: MSE={m_bgr_main['mse']:.2f} | "
        f"PSNR={m_bgr_main['psnr_db']:.2f} dB | Mean dE76={m_bgr_main['mean_delta_e']:.2f}"
    )
    print(
        f"CIELAB K={k_main}: MSE={m_lab_main['mse']:.2f} | "
        f"PSNR={m_lab_main['psnr_db']:.2f} dB | Mean dE76={m_lab_main['mean_delta_e']:.2f}"
    )
    print("Multi-K CIELAB curve:")
    for k, _, mk in k_results:
        print(
            f"  K={k:2d}: MSE={mk['mse']:.2f} | PSNR={mk['psnr_db']:.2f} dB | Mean dE76={mk['mean_delta_e']:.2f}"
        )

    order = np.argsort(counts_lab)[::-1]
    total_px = float(np.sum(counts_lab))
    print(f"Dominant palette (CIELAB K={len(centers_lab)}):")
    for rank, idx in enumerate(order, start=1):
        bgr = centers_lab[idx]
        pct = 100.0 * float(counts_lab[idx]) / total_px
        print(
            f"  {rank}. {bgr_to_hex(bgr)}  RGB({int(bgr[2]):3d},{int(bgr[1]):3d},{int(bgr[0]):3d})  {pct:5.2f}%"
        )
    print(f"Saved: {panel_path} | {quant_path} | {bar_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract dominant color palettes and quantize images using K-Means (BGR vs. CIELAB)."
    )
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved outputs.")
    parser.add_argument("--k", type=int, default=8, help="Main dominant palette size (default: 8).")
    parser.add_argument(
        "--k-compare",
        type=int,
        nargs="+",
        default=[4, 8, 16],
        help="Cluster counts shown in the multi-K comparison row (default: 4 8 16).",
    )
    parser.add_argument(
        "--display-max-dim",
        type=int,
        default=900,
        help="Max image dimension used for pixel assignment, metrics, and output panel.",
    )
    parser.add_argument(
        "--fit-max-dim",
        type=int,
        default=400,
        help="Max image dimension used to fit K-Means centroids.",
    )
    parser.add_argument("--max-iter", type=int, default=30, help="K-Means iteration cap.")
    parser.add_argument("--eps", type=float, default=0.2, help="K-Means stopping tolerance.")
    parser.add_argument("--attempts", type=int, default=5, help="K-Means++ restarts.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.k < 1 or any(k < 1 for k in args.k_compare):
        raise ValueError("All K values must be >= 1.")
    process_image(
        img_path=Path(args.image),
        out_dir=Path(args.out_dir),
        k_main=args.k,
        k_compare=args.k_compare,
        display_max_dim=args.display_max_dim,
        fit_max_dim=args.fit_max_dim,
        max_iter=args.max_iter,
        eps=args.eps,
        attempts=args.attempts,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
