#!/usr/bin/env python3

"""
RBE/CS549 Spring 2022: Computer Vision
Homework 0: Alohomora: Phase 1 Starter Code

Colab file can be found at:
	https://colab.research.google.com/drive/1FUByhYCYAfpl8J9VxMQ1DcfITpY8qgsF

Author(s): 
Prof. Nitin J. Sanket (nsanket@wpi.edu), Lening Li (lli4@wpi.edu), Gejji, Vaishnavi Vivek (vgejji@wpi.edu)
Robotics Engineering Department,
Worcester Polytechnic Institute

Code adapted from CMSC733 at the University of Maryland, College Park.
"""

# Code starts here:

import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import math
import os
import glob


def GenerateDoG(scales=(1, 2), orientations=16, save_path="DoG.png"):
    dog_filters = []
    filter_visualization = []

    for sigma in scales:
        
        k_size = int(2 * np.ceil(3 * sigma) + 1)

        
        g1d = cv2.getGaussianKernel(k_size, sigma)
        g2d = g1d @ g1d.T

        
        sobel_x = np.array([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], dtype=np.float32)

        
        dog_base = cv2.filter2D(g2d.astype(np.float32), ddepth=-1, kernel=sobel_x)

        for i in range(orientations):
            angle = i * (360.0 / orientations)

            center = (k_size // 2, k_size // 2)
            rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

            dog_rotated = cv2.warpAffine(
                dog_base,
                rot_matrix,
                (k_size, k_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT101
            )

            
            dog_rotated = dog_rotated - np.mean(dog_rotated)

            
            norm = np.linalg.norm(dog_rotated)
            if norm > 1e-8:
                dog_rotated = dog_rotated / norm

            dog_filters.append(dog_rotated)
            filter_visualization.append(dog_rotated)

    
    rows = len(scales)
    cols = orientations
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))

    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c] if rows > 1 else axes[c]
            ax.imshow(filter_visualization[idx], cmap="gray")
            ax.axis("off")
            idx += 1

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()

    return dog_filters



def LeungMalikFilterBank(orientations=6, elongation=3.0, normalize=True, support_sigma=3.0):
    """
    Returns:
      lms_filters (list of 48), lml_filters (list of 48)
    """

    # Correct scales
    lms_basic_scales = [1.0, math.sqrt(2.0), 2.0, 2.0 * math.sqrt(2.0)]
    lml_basic_scales = [math.sqrt(2.0), 2.0, 2.0 * math.sqrt(2.0), 4.0]

    def make_grid(max_sigma):
        radius = int(np.ceil(support_sigma * max_sigma))
        axis = np.arange(-radius, radius + 1, dtype=np.float32)
        X, Y = np.meshgrid(axis, axis)
        return X, Y

    def normalize_filter(F):
        if not normalize:
            return F
        F = F - np.mean(F)
        n = np.linalg.norm(F)
        if n > 1e-8:
            F = F / n
        return F

    def gaussian_2d_isotropic(X, Y, sigma):
        s2 = sigma * sigma
        return np.exp(-(X * X + Y * Y) / (2.0 * s2))

    def log_2d_isotropic(X, Y, sigma):
        s2 = sigma * sigma
        r2 = X * X + Y * Y
        G = np.exp(-r2 / (2.0 * s2))
        LoG = ((r2 - 2.0 * s2) / (s2 * s2)) * G
        return LoG

    def oriented_anisotropic_gaussian_derivative(X, Y, sigma_x, sigma_y, theta_deg, derivative_order):
        theta = np.deg2rad(theta_deg).astype(np.float32)
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        x_prime = X * cos_t + Y * sin_t
        y_prime = -X * sin_t + Y * cos_t

        sx2 = sigma_x * sigma_x
        sy2 = sigma_y * sigma_y

        G = np.exp(-(x_prime * x_prime) / (2.0 * sx2) - (y_prime * y_prime) / (2.0 * sy2))

        if derivative_order == 1:
            F = -(x_prime / sx2) * G
        elif derivative_order == 2:
            F = ((x_prime * x_prime - sx2) / (sx2 * sx2)) * G
        else:
            raise ValueError("derivative_order must be 1 or 2")

        return F

    def build_lm_bank(basic_scales):
        bank = []

        # Oriented anisotropic Gaussian derivatives: 36 filters (2 per orientation per scale)
        derivative_scales = basic_scales[:3]
        for sigma in derivative_scales:
            sigma_x = float(sigma)
            sigma_y = float(elongation * sigma_x)

            X, Y = make_grid(max(sigma_x, sigma_y))

            for ori_idx in range(orientations):
                theta = ori_idx * (180.0 / orientations) 

                d1 = oriented_anisotropic_gaussian_derivative(X, Y, sigma_x, sigma_y, theta, 1)
                d2 = oriented_anisotropic_gaussian_derivative(X, Y, sigma_x, sigma_y, theta, 2)

                bank.append(normalize_filter(d1).astype(np.float32))
                bank.append(normalize_filter(d2).astype(np.float32))

        # Isotropic Gaussians: 4 filters (1 per scale)
        for sigma in basic_scales:
            X, Y = make_grid(float(sigma))
            G = gaussian_2d_isotropic(X, Y, float(sigma))
            bank.append(normalize_filter(G).astype(np.float32))

        #LoG filters: 8 filters (2 per scale)
        for sigma in basic_scales:
            for s in (float(sigma), float(3.0 * sigma)):
                X, Y = make_grid(s)
                LoG = log_2d_isotropic(X, Y, s)
                bank.append(normalize_filter(LoG).astype(np.float32))

        if len(bank) != 48:
            raise RuntimeError(f"LM bank must have 48 filters, got {len(bank)}")

        return bank

    lms_filters = build_lm_bank(lms_basic_scales)
    lml_filters = build_lm_bank(lml_basic_scales)

    return lms_filters, lml_filters


# ### Visualization function for filter banks
import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

def save_filterbank_matplotlib_4x12(filters, save_path, title=None, pad_value=0.0, dpi=300):
    """
    Save 48 filters as a beautiful 4x12 grid using matplotlib.
    - Pads all filters to same (max) size
    - Symmetric visualization around 0 (0=gray)
    """
    assert len(filters) == 48, f"Expected 48 filters, got {len(filters)}"

    # 1) pad all filters to same size
    max_h = max(f.shape[0] for f in filters)
    max_w = max(f.shape[1] for f in filters)

    padded = []
    for f in filters:
        f = f.astype(np.float32)
        h, w = f.shape
        top = (max_h - h) // 2
        bottom = max_h - h - top
        left = (max_w - w) // 2
        right = max_w - w - left
        f_pad = np.pad(f, ((top, bottom), (left, right)), mode="constant", constant_values=pad_value)
        padded.append(f_pad)

    # 2) symmetric display scaling (matches LM look)
    # Use a single global max for consistent contrast across the grid
    global_max_abs = max(np.max(np.abs(f)) for f in padded)
    if global_max_abs < 1e-8:
        global_max_abs = 1.0

    # 3) plot as 4x12 with separators
    fig, axes = plt.subplots(4, 12, figsize=(24, 8), constrained_layout=False)

    for idx, ax in enumerate(axes.flat):
        img = padded[idx]
        ax.imshow(img, cmap="gray", vmin=-global_max_abs, vmax=global_max_abs, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor("#DDDDDD")

    if title is not None:
        fig.suptitle(title, fontsize=16, y=0.98)

    # spacing between cells
    plt.subplots_adjust(wspace=0.15, hspace=0.15, left=0.01, right=0.99, top=0.93, bottom=0.02)

    fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)




def GenerateGaborFilterBank(
    wavelengths=(4, 6, 8, 12, 16),   
    orientations=8,                  
    gamma=0.5,                      
    sigma_ratio=0.56,                
    psi=0.0,                        
    support_sigma=3.0,               
    normalize=True
):
    """
    Returns a list of 40 Gabor filters (5x8).
    """

    filters = []

    for lam in wavelengths:
        lam = float(lam)
        sigma = sigma_ratio * lam

        radius = int(np.ceil(support_sigma * sigma))
        coords = np.arange(-radius, radius + 1, dtype=np.float32)
        X, Y = np.meshgrid(coords, coords)

        for k in range(orientations):
            theta = k * math.pi / orientations
            cos_t, sin_t = math.cos(theta), math.sin(theta)

            # rotate coordinates
            Xp = X * cos_t + Y * sin_t
            Yp = -X * sin_t + Y * cos_t

            # Gabor equation
            envelope = np.exp(-(Xp**2 + (gamma**2) * Yp**2) / (2 * sigma**2))
            carrier = np.cos((2 * math.pi * Xp / lam) + psi)
            gabor = envelope * carrier

            if normalize:
                gabor -= np.mean(gabor)
                n = np.linalg.norm(gabor)
                if n > 1e-8:
                    gabor /= n

            filters.append(gabor.astype(np.float32))


    return filters

import matplotlib
matplotlib.use("Agg")   # avoid GUI / Qt
import matplotlib.pyplot as plt

def save_gabor_png_5x8(filters, save_path, dpi=300):
    """
    Save 40 Gabor filters as a 5x8 grid using matplotlib.
    """
    assert len(filters) == 40, "Expected exactly 40 Gabor filters"

    # pad to same size
    max_h = max(f.shape[0] for f in filters)
    max_w = max(f.shape[1] for f in filters)

    padded = []
    for f in filters:
        h, w = f.shape
        top = (max_h - h) // 2
        bottom = max_h - h - top
        left = (max_w - w) // 2
        right = max_w - w - left
        f_pad = np.pad(f, ((top, bottom), (left, right)),
                       mode="constant", constant_values=0.0)
        padded.append(f_pad)

    # symmetric scaling (0 → gray)
    vmax = max(np.max(np.abs(f)) for f in padded)

    fig, axes = plt.subplots(5, 8, figsize=(20, 12))

    idx = 0
    for r in range(5):
        for c in range(8):
            ax = axes[r, c]
            ax.imshow(padded[idx], cmap="gray",
                      vmin=-vmax, vmax=vmax,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

            # clean borders
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#DDDDDD")
                spine.set_linewidth(1.2)

            idx += 1

    plt.subplots_adjust(wspace=0.15, hspace=0.15)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()


def GenerateHalfDiskMasks(radii=(5, 10, 15), orientations=8):
    """
    Generate half-disk binary masks (pairs) for multiple radii and orientations.

    For each radius r and each orientation theta:
      - left_mask  : one half-disk
      - right_mask : the complementary/opposite half-disk (rotated by 180 deg)

    Returns:
      masks: list of tuples (left_mask, right_mask)
             length = len(radii) * orientations
      Each mask is uint8 array with values {0,1}.

    Notes:
      - These masks are centered; size = (2r+1) x (2r+1).
      - Orientation convention:
          theta = 0 deg -> split along vertical line, halves are left/right
          theta = 90 deg -> halves are top/bottom
    """

    masks = []

    for r in radii:
        r = int(r)
        size = 2 * r + 1
        center = (r, r)

        # ---- base full disk mask ----
        Y, X = np.ogrid[:size, :size]
        dist2 = (X - center[0])**2 + (Y - center[1])**2
        disk = (dist2 <= r*r).astype(np.uint8)

        # ---- base half: "left" half in unrotated frame ----
        # left half means x <= center_x
        half_left = disk.copy()
        half_left[:, center[0]+1:] = 0  # zero out right side

        for k in range(orientations):
            theta = k * (180.0 / orientations)  # use 0..180 (pairs cover opposite)

            # rotate half_left to get oriented half-disk
            rot_mat = cv2.getRotationMatrix2D(center, theta, 1.0)
            left_rot = cv2.warpAffine(
                half_left,
                rot_mat,
                (size, size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            ).astype(np.uint8)

            # opposite half is 180 degrees rotated version of the same half
            rot_mat_opp = cv2.getRotationMatrix2D(center, theta + 180.0, 1.0)
            right_rot = cv2.warpAffine(
                half_left,
                rot_mat_opp,
                (size, size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            ).astype(np.uint8)

            # ensure strictly binary {0,1}
            left_rot = (left_rot > 0).astype(np.uint8)
            right_rot = (right_rot > 0).astype(np.uint8)

            masks.append((left_rot, right_rot))

    return masks

def save_halfdisk_png_6x8(half_disk_pairs, save_path="halfdisk.png", dpi=300):
    """
    Save half-disk masks as a 6x8 grid using matplotlib.

    half_disk_pairs: list of (left_mask, right_mask)
                     length = 24 (for 3 radii × 8 orientations)

    Output layout:
      rows = 6 (L/R per radius)
      cols = 8 (orientations)
    """

    assert len(half_disk_pairs) * 2 == 48, "Expected 24 half-disk pairs"

    # ---- flatten into L, R order ----
    masks = []
    for left, right in half_disk_pairs:
        masks.append(left)
        masks.append(right)

    # ---- pad all masks to same size ----
    max_h = max(m.shape[0] for m in masks)
    max_w = max(m.shape[1] for m in masks)

    padded = []
    for m in masks:
        h, w = m.shape
        top = (max_h - h) // 2
        bottom = max_h - h - top
        left = (max_w - w) // 2
        right = max_w - w - left
        m_pad = np.pad(
            m,
            ((top, bottom), (left, right)),
            mode="constant",
            constant_values=0
        )
        padded.append(m_pad)

    # ---- plot grid ----
    fig, axes = plt.subplots(6, 8, figsize=(16, 12))

    idx = 0
    for r in range(6):
        for c in range(8):
            ax = axes[r, c]
            ax.imshow(padded[idx], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

            # subtle borders for clarity
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.2)
                spine.set_edgecolor("#DDDDDD")

            idx += 1

    plt.subplots_adjust(wspace=0.15, hspace=0.15)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def label_to_rgb(label_map, num_labels, colormap=cv2.COLORMAP_JET):
    """
    Convert a label map (H,W) into an RGB image (H,W,3).
    """
    label_norm = (label_map * (255.0 / max(1, num_labels - 1))).astype(np.uint8)
    rgb = cv2.applyColorMap(label_norm, colormap)
    return rgb


from sklearn.cluster import KMeans

def GenerateMapsForFolder(
    image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
    out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs",
    num_images=10,
    # KMeans settings
    K_texton=64,
    K_brightness=16,
    K_color=16,
    sample_pixels=30000,          # use subset for fitting KMeans (speed)
    random_state=0,
    # Provide your filter banks
    dog_filters=None,             # list of 2D filters
    lms_filters=None,             # list of 2D filters (48)
    lml_filters=None,             # optional; can be None
    gabor_filters=None            # list of 2D filters
):
    """
    Generates:
      - Texton Map: KMeans on filter responses from DoG+LM+Gabor
      - Brightness Map: KMeans on grayscale intensity
      - Color Map: KMeans on Lab color pixels

    Saves 3 PNGs per image: TextonMap_*, BrightnessMap_*, ColorMap_*
    """

    assert dog_filters is not None and gabor_filters is not None, "Provide DoG and Gabor filters"
    assert lms_filters is not None, "Provide LMS filters (LM Small). LML optional."

    os.makedirs(out_dir, exist_ok=True)

    # ---- Build one combined filter bank for textons ----
    combined_filters = []
    combined_filters += dog_filters
    combined_filters += lms_filters
    if lml_filters is not None:
        combined_filters += lml_filters
    combined_filters += gabor_filters

    # ---- Read images ----
    exts = ["*.jpg", "*.png", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    img_paths = []
    for e in exts:
        img_paths += glob.glob(os.path.join(image_dir, e))
    img_paths = sorted(img_paths)[:num_images]

    if len(img_paths) == 0:
        raise FileNotFoundError(f"No images found in {image_dir}")

    for p in img_paths:
        name = os.path.splitext(os.path.basename(p))[0]

        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] Could not read {p}, skipping")
            continue

        H, W = bgr.shape[:2]

        # grayscale float in [0,1]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # =========================
        # (1) TEXTON MAP
        # =========================
        # Filter responses: stack as (H, W, N)
        responses = []
        for f in combined_filters:
            # cv2.filter2D expects float32 kernel
            kernel = f.astype(np.float32)
            resp = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=kernel, borderType=cv2.BORDER_REFLECT101)
            responses.append(resp)

        resp_stack = np.stack(responses, axis=-1)  # (H, W, N)
        feat = resp_stack.reshape(-1, resp_stack.shape[-1])  # (H*W, N)

        # sample pixels for faster KMeans fit
        n_pix = feat.shape[0]
        if sample_pixels is not None and sample_pixels < n_pix:
            idx = np.random.RandomState(random_state).choice(n_pix, size=sample_pixels, replace=False)
            feat_fit = feat[idx]
        else:
            feat_fit = feat

        kmeans_texton = KMeans(n_clusters=K_texton, random_state=random_state, n_init="auto")
        kmeans_texton.fit(feat_fit)
        texton_labels = kmeans_texton.predict(feat).reshape(H, W).astype(np.int32)

        # save as viewable image
        texton_rgb = label_to_rgb(texton_labels, K_texton)
        cv2.imwrite(os.path.join(out_dir, f"TextonMap_{name}.png"), texton_rgb)

        # =========================
        # (2) BRIGHTNESS MAP
        # =========================
        bright_feat = gray.reshape(-1, 1)  # (H*W, 1)

        if sample_pixels is not None and sample_pixels < bright_feat.shape[0]:
            idx = np.random.RandomState(random_state).choice(bright_feat.shape[0], size=min(sample_pixels, bright_feat.shape[0]), replace=False)
            bright_fit = bright_feat[idx]
        else:
            bright_fit = bright_feat

        kmeans_b = KMeans(n_clusters=K_brightness, random_state=random_state, n_init="auto")
        kmeans_b.fit(bright_fit)
        bright_labels = kmeans_b.predict(bright_feat).reshape(H, W).astype(np.int32)

        bright_rgb = label_to_rgb(bright_labels, K_brightness)
        cv2.imwrite(os.path.join(out_dir, f"BrightnessMap_{name}.png"), bright_rgb)

        # =========================
        # (3) COLOR MAP
        # =========================
        # Use Lab for better perceptual clustering
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        color_feat = lab.reshape(-1, 3)

        if sample_pixels is not None and sample_pixels < color_feat.shape[0]:
            idx = np.random.RandomState(random_state).choice(color_feat.shape[0], size=min(sample_pixels, color_feat.shape[0]), replace=False)
            color_fit = color_feat[idx]
        else:
            color_fit = color_feat

        kmeans_c = KMeans(n_clusters=K_color, random_state=random_state, n_init="auto")
        kmeans_c.fit(color_fit)
        color_labels = kmeans_c.predict(color_feat).reshape(H, W).astype(np.int32)

        color_rgb = label_to_rgb(color_labels, K_color)
        cv2.imwrite(os.path.join(out_dir, f"ColorMap_{name}.png"), color_rgb)

        print(f"[OK] Saved maps for {name} -> {out_dir}")


def ChiSquareGradient(label_map, num_bins, half_disk_pairs, eps=1e-10):
    """
    label_map: (H,W) int labels in [0, num_bins-1]
    num_bins : K
    half_disk_pairs: list[(L,R)] each mask is {0,1} uint8
    Returns:
      grad_maps: (H,W,Npairs) float32  (one gradient per (radius,orientation) pair)
    """
    H, W = label_map.shape
    N = len(half_disk_pairs)
    grad_maps = np.zeros((H, W, N), dtype=np.float32)

    # Precompute one-hot maps per bin (binary images)
    # (You can do this per-bin in loop to save memory; this is memory-light anyway for K<=64)
    for p, (L, R) in enumerate(half_disk_pairs):
        Lk = L.astype(np.float32)
        Rk = R.astype(np.float32)

        chi = np.zeros((H, W), dtype=np.float32)

        for b in range(num_bins):
            tmp = (label_map == b).astype(np.float32)

            # Convolve with left and right masks -> histogram counts for bin b
            g = cv2.filter2D(tmp, ddepth=cv2.CV_32F, kernel=Lk, borderType=cv2.BORDER_REFLECT101)
            h = cv2.filter2D(tmp, ddepth=cv2.CV_32F, kernel=Rk, borderType=cv2.BORDER_REFLECT101)

            # χ² bin contribution: (g-h)^2 / (g+h+eps)
            chi += (g - h) ** 2 / (g + h + eps)

        chi *= 0.5
        grad_maps[:, :, p] = chi

    return grad_maps


def label_to_rgb(label_map, num_labels):
    """RGB visualization for label maps."""
    label_norm = (label_map * (255.0 / max(1, num_labels - 1))).astype(np.uint8)
    return cv2.applyColorMap(label_norm, cv2.COLORMAP_JET)

def float_map_to_rgb(x):
    """RGB visualization for gradient maps."""
    x = x.astype(np.float32)
    x_norm = cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(x_norm, cv2.COLORMAP_JET)

def GenerateGradientsForFolder(
    image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
    out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    num_images=10,
    # KMeans settings (must match your map stage)
    K_texton=64,
    K_brightness=16,
    K_color=16,
    sample_pixels=30000,
    random_state=0,
    # Filter banks for textons
    combined_filters=None,        # list of 2D filters = DoG + LM + Gabor
    # Half-disk mask pairs
    half_disk_pairs=None          # list of (L,R), typically 24 pairs for (3 radii x 8 orientations)
):
    """
    For each image:
      1) build Texton labels via KMeans on filter responses
      2) build Brightness labels via KMeans on grayscale
      3) build Color labels via KMeans on Lab
      4) compute Tg,Bg,Cg via ChiSquareGradient with half-disk pairs
      5) collapse across pairs using max and save as RGB pngs

    Saves:
      Tg_<name>.png, Bg_<name>.png, Cg_<name>.png  (10x3 total)
    """

    assert combined_filters is not None, "Provide combined_filters (DoG+LM+Gabor)"
    assert half_disk_pairs is not None, "Provide half_disk_pairs from GenerateHalfDiskMasks(...)"

    os.makedirs(out_dir, exist_ok=True)

    # list images
    exts = ["*.jpg", "*.png", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    paths = []
    for e in exts:
        paths += glob.glob(os.path.join(image_dir, e))
    paths = sorted(paths)[:num_images]
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    rng = np.random.RandomState(random_state)

    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] skipping unreadable {p}")
            continue

        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # -------------------------
        # 1) TEXTON LABEL MAP
        # -------------------------
        responses = []
        for f in combined_filters:
            resp = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=f.astype(np.float32),
                                borderType=cv2.BORDER_REFLECT101)
            responses.append(resp)

        resp_stack = np.stack(responses, axis=-1)                 # (H,W,N)
        feat = resp_stack.reshape(-1, resp_stack.shape[-1])       # (H*W,N)

        if sample_pixels < feat.shape[0]:
            idx = rng.choice(feat.shape[0], size=sample_pixels, replace=False)
            feat_fit = feat[idx]
        else:
            feat_fit = feat

        km_t = KMeans(n_clusters=K_texton, random_state=random_state, n_init="auto")
        km_t.fit(feat_fit)
        texton_labels = km_t.predict(feat).reshape(H, W).astype(np.int32)

        # -------------------------
        # 2) BRIGHTNESS LABEL MAP
        # -------------------------
        bright_feat = gray.reshape(-1, 1)
        if sample_pixels < bright_feat.shape[0]:
            idx = rng.choice(bright_feat.shape[0], size=sample_pixels, replace=False)
            bright_fit = bright_feat[idx]
        else:
            bright_fit = bright_feat

        km_b = KMeans(n_clusters=K_brightness, random_state=random_state, n_init="auto")
        km_b.fit(bright_fit)
        brightness_labels = km_b.predict(bright_feat).reshape(H, W).astype(np.int32)

        # -------------------------
        # 3) COLOR LABEL MAP
        # -------------------------
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        color_feat = lab.reshape(-1, 3)
        if sample_pixels < color_feat.shape[0]:
            idx = rng.choice(color_feat.shape[0], size=sample_pixels, replace=False)
            color_fit = color_feat[idx]
        else:
            color_fit = color_feat

        km_c = KMeans(n_clusters=K_color, random_state=random_state, n_init="auto")
        km_c.fit(color_fit)
        color_labels = km_c.predict(color_feat).reshape(H, W).astype(np.int32)

        # -------------------------
        # 4) χ² GRADIENTS: Tg, Bg, Cg
        # -------------------------
        Tg_all = ChiSquareGradient(texton_labels, K_texton, half_disk_pairs)      # (H,W,Npairs)
        Bg_all = ChiSquareGradient(brightness_labels, K_brightness, half_disk_pairs)
        Cg_all = ChiSquareGradient(color_labels, K_color, half_disk_pairs)

        # collapse across scales/orientations (standard: max)
        Tg = np.max(Tg_all, axis=2)
        Bg = np.max(Bg_all, axis=2)
        Cg = np.max(Cg_all, axis=2)

        # -------------------------
        # 5) Save as RGB maps
        # -------------------------
        Tg_rgb = float_map_to_rgb(Tg)
        Bg_rgb = float_map_to_rgb(Bg)
        Cg_rgb = float_map_to_rgb(Cg)

        cv2.imwrite(os.path.join(out_dir, f"Tg_{name}.png"), Tg_rgb)
        cv2.imwrite(os.path.join(out_dir, f"Bg_{name}.png"), Bg_rgb)
        cv2.imwrite(os.path.join(out_dir, f"Cg_{name}.png"), Cg_rgb)

        print(f"[OK] {name}: saved Tg/Bg/Cg -> {out_dir}")

def GeneratePbLiteForFolder(
    image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
    out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_PbLite",
    num_images=10,
    # Inputs: you already computed these gradient maps (float, HxW)
    Tg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    Bg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    Cg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    # baseline weights
    w1=0.5,  # canny weight
    w2=0.5,  # sobel weight
    # Canny thresholds (tune if needed)
    canny_low=50,
    canny_high=150
):
    """
    Saves PbLite_<name>.png for 10 images.

    PbEdges = ((Tg + Bg + Cg)/3) ⊙ (w1*CannyPb + w2*SobelPb)
    """

    assert abs((w1 + w2) - 1.0) < 1e-6, "w1 and w2 must sum to 1"

    os.makedirs(out_dir, exist_ok=True)

    # list images
    exts = ["*.jpg", "*.png", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    img_paths = []
    for e in exts:
        img_paths += glob.glob(os.path.join(image_dir, e))
    img_paths = sorted(img_paths)[:num_images]

    if not img_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    for img_path in img_paths:
        name = os.path.splitext(os.path.basename(img_path))[0]

        # read original image
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] Could not read {img_path}, skipping")
            continue

        gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)  # uint8 for Canny
        gray_f = gray_u8.astype(np.float32) / 255.0

        # ---- Load Tg, Bg, Cg (we saved as RGB earlier; convert back to float) ----
        # IMPORTANT: If you saved Tg/Bg/Cg as RGB colormaps, that is for visualization only.
        # PbLite needs the real float Tg/Bg/Cg values.
        #
        # Best practice: save Tg/Bg/Cg as .npy too. If you didn't, we approximate from the saved PNG.
        #
        # If you HAVE the float Tg/Bg/Cg in memory already, use the "in-memory" version instead.
        Tg_png = cv2.imread(os.path.join(Tg_dir, f"Tg_{name}.png"), cv2.IMREAD_COLOR)
        Bg_png = cv2.imread(os.path.join(Bg_dir, f"Bg_{name}.png"), cv2.IMREAD_COLOR)
        Cg_png = cv2.imread(os.path.join(Cg_dir, f"Cg_{name}.png"), cv2.IMREAD_COLOR)

        if Tg_png is None or Bg_png is None or Cg_png is None:
            print(f"[WARN] Missing Tg/Bg/Cg PNGs for {name}. Skipping PbLite.")
            continue

        # Convert visualization PNGs to a single-channel strength proxy
        # (If you saved real float arrays, replace this with loading .npy)
        Tg = cv2.cvtColor(Tg_png, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        Bg = cv2.cvtColor(Bg_png, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        Cg = cv2.cvtColor(Cg_png, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        mean_feature = (Tg + Bg + Cg) / 3.0  # (H,W) float in [0,1] approx

        # ---- Baselines ----
        # Canny baseline (binary edges 0/255)
        canny = cv2.Canny(gray_u8, threshold1=canny_low, threshold2=canny_high).astype(np.float32) / 255.0

        # Sobel baseline (gradient magnitude)
        sx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        sobel_mag = np.sqrt(sx * sx + sy * sy)
        sobel_mag = cv2.normalize(sobel_mag, None, 0.0, 1.0, cv2.NORM_MINMAX)

        baseline = (w1 * canny) + (w2 * sobel_mag)

        # ---- PbLite combine (Hadamard product) ----
        pb = mean_feature * baseline
        pb = cv2.normalize(pb, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Save as RGB (3-channel) to match your requirement
        cv2.imwrite(os.path.join(out_dir, f"PbLite_{name}.png"), pb)

        print(f"[OK] Saved PbLite_{name}.png")


def main():

	"""
	Generate Difference of Gaussian Filter Bank: (DoG)
	Display all the filters in this filter bank and save image as DoG.png,
	use command "cv2.imwrite(...)"
     
	"""

	dog_filters = GenerateDoG(scales=(1, 2), orientations=16, save_path="DoG.png")
     
        


	"""
	Generate Leung-Malik Filter Bank: (LM)
	Display all the filters in this filter bank and save imafofoge as LM.png,
	use command "cv2.imwrite(...)"
	"""
	lms_filters, lml_filters = LeungMalikFilterBank(orientations=6, elongation=3.0, normalize=True, support_sigma=3.0)
    # # Save LMS
	save_filterbank_matplotlib_4x12(lms_filters, "LMS.png", title="LM Small (LMS)")
	save_filterbank_matplotlib_4x12(lml_filters, "LML.png", title="LM Large (LML)")

	"""
	Generate Gabor Filter Bank: (Gabor)
	Display all the filters in this filter bank and save image as Gabor.png,
	use command "cv2.imwrite(...)"
	"""
	gabor_filters = GenerateGaborFilterBank()
	save_gabor_png_5x8(gabor_filters, "Gabor.png")


	combined_filters = dog_filters + lms_filters + gabor_filters
	"""
	Generate Half-disk masks
	Display all the Half-disk masks and save image as HDMasks.png,
	use command "cv2.imwrite(...)"
	"""
	half_disk_pairs = GenerateHalfDiskMasks(
    radii=(5, 10, 15),
    orientations=8
	)

	save_halfdisk_png_6x8(
		half_disk_pairs,
		save_path="halfdisk.png"
	)



	"""
	Generate Texton Map
	Filter image using oriented gaussian filter bank
	"""
	GenerateMapsForFolder(
        image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
        out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs",
        num_images=10,
        K_texton=64,
        K_brightness=16,
        K_color=16,
        sample_pixels=30000,
        dog_filters=dog_filters,
        lms_filters=lms_filters,
        lml_filters=None,          # set to lml_filters if your HW wants both
        gabor_filters=gabor_filters
    )

	"""
	Generate texture ID's using K-means clustering
	Display texton map and save image as TextonMap_ImageName.png,
	use command "cv2.imwrite('...)"
	"""


	"""
	Generate Texton Gradient (Tg)
	Perform Chi-square calculation on Texton Map
	Display Tg and save image as Tg_ImageName.png,
	use command "cv2.imwrite(...)"
	"""
    
	GenerateGradientsForFolder(
        image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
        out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
        num_images=10,
        K_texton=64,
        K_brightness=16,
        K_color=16,
        sample_pixels=30000,
        combined_filters=combined_filters,
        half_disk_pairs=half_disk_pairs
    )

	"""
	Generate Brightness Map
	Perform brightness binning 
	"""


	"""
	Generate Brightness Gradient (Bg)
	Perform Chi-square calculation on Brightness Map
	Display Bg and save image as Bg_ImageName.png,
	use command "cv2.imwrite(...)"
	"""


	"""
	Generate Color Map
	Perform color binning or clustering
	"""


	"""
	Generate Color Gradient (Cg)
	Perform Chi-square calculation on Color Map
	Display Cg and save image as Cg_ImageName.png,
	use command "cv2.imwrite(...)"
	"""
	GeneratePbLiteForFolder(
    image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
    out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_PbLite",
    num_images=10,
    Tg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    Bg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    Cg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    w1=0.5,
    w2=0.5
	)

	"""
	Read Sobel Baseline
	use command "cv2.imread(...)"
	"""


	"""
	Read Canny Baseline
	use command "cv2.imread(...)"
	"""


	"""
	Combine responses to get pb-lite output
	Display PbLite and save image as PbLite_ImageName.png
	use command "cv2.imwrite(...)"
	"""
    
if __name__ == '__main__':
    main()
 


