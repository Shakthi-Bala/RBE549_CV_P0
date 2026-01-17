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

        # Isotropic Gaussians: 4 filters 
        for sigma in basic_scales:
            X, Y = make_grid(float(sigma))
            G = gaussian_2d_isotropic(X, Y, float(sigma))
            bank.append(normalize_filter(G).astype(np.float32))

        #LoG filters: 8 filters 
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

#Used ChatGPT to help with this function
import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

def save_filterbank_matplotlib_4x12(filters, save_path, title=None, pad_value=0.0, dpi=300):

    assert len(filters) == 48, f"Expected 48 filters, got {len(filters)}"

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

    global_max_abs = max(np.max(np.abs(f)) for f in padded)
    if global_max_abs < 1e-8:
        global_max_abs = 1.0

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


#Used ChatGPT to help with this function
import matplotlib
matplotlib.use("Agg")   # avoid GUI / Qt
import matplotlib.pyplot as plt

def save_gabor_png_5x8(filters, save_path, dpi=300):

    assert len(filters) == 40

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

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#DDDDDD")
                spine.set_linewidth(1.2)

            idx += 1

    plt.subplots_adjust(wspace=0.15, hspace=0.15)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()


def GenerateHalfDiskMasks(radii=(5, 10, 15), orientations=8):
    masks = []

    for r in radii:
        r = int(r)
        size = 2 * r + 1
        center = (r, r)

        Y, X = np.ogrid[:size, :size]
        dist2 = (X - center[0])**2 + (Y - center[1])**2
        disk = (dist2 <= r*r).astype(np.uint8)

        half_left = disk.copy()
        half_left[:, center[0]+1:] = 0 

        for k in range(orientations):
            theta = k * (180.0 / orientations)  

            rot_mat = cv2.getRotationMatrix2D(center, theta, 1.0)
            left_rot = cv2.warpAffine(
                half_left,
                rot_mat,
                (size, size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            ).astype(np.uint8)

            rot_mat_opp = cv2.getRotationMatrix2D(center, theta + 180.0, 1.0)
            right_rot = cv2.warpAffine(
                half_left,
                rot_mat_opp,
                (size, size),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            ).astype(np.uint8)

            left_rot = (left_rot > 0).astype(np.uint8)
            right_rot = (right_rot > 0).astype(np.uint8)

            masks.append((left_rot, right_rot))

    return masks

#Used ChatGPT to help with this function
def save_halfdisk_png_6x8(half_disk_pairs, save_path="halfdisk.png", dpi=300):

    assert len(half_disk_pairs) * 2 == 48, "Expected 24 half-disk pairs"
    masks = []
    for left, right in half_disk_pairs:
        masks.append(left)
        masks.append(right)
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

    fig, axes = plt.subplots(6, 8, figsize=(16, 12))

    idx = 0
    for r in range(6):
        for c in range(8):
            ax = axes[r, c]
            ax.imshow(padded[idx], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.2)
                spine.set_edgecolor("#DDDDDD")

            idx += 1

    plt.subplots_adjust(wspace=0.15, hspace=0.15)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def label_to_rgb(label_map, num_labels, colormap=cv2.COLORMAP_JET):

    label_norm = (label_map * (255.0 / max(1, num_labels - 1))).astype(np.uint8)
    rgb = cv2.applyColorMap(label_norm, colormap)
    return rgb


from sklearn.cluster import KMeans

def GenerateMapsForFolder(
    image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
    out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs",
    num_images=10,
    K_texton=64,
    K_brightness=16,
    K_color=16,
    sample_pixels=30000,          
    random_state=0,
    dog_filters=None,           
    lms_filters=None,            
    lml_filters=None,             
    gabor_filters=None            
):

    assert dog_filters is not None and gabor_filters is not None, "Provide DoG and Gabor filters"
    assert lms_filters is not None, "Provide LMS filters (LM Small). LML optional."

    os.makedirs(out_dir, exist_ok=True)

    combined_filters = []
    combined_filters += dog_filters
    combined_filters += lms_filters
    if lml_filters is not None:
        combined_filters += lml_filters
    combined_filters += gabor_filters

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

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        responses = []
        for f in combined_filters:
            kernel = f.astype(np.float32)
            resp = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=kernel, borderType=cv2.BORDER_REFLECT101)
            responses.append(resp)
        
        resp_stack = np.stack(responses, axis=-1) 
        feat = resp_stack.reshape(-1, resp_stack.shape[-1])  
        n_pix = feat.shape[0]
        if sample_pixels is not None and sample_pixels < n_pix:
            idx = np.random.RandomState(random_state).choice(n_pix, size=sample_pixels, replace=False)
            feat_fit = feat[idx]
        else:
            feat_fit = feat

        kmeans_texton = KMeans(n_clusters=K_texton, random_state=random_state, n_init="auto")
        kmeans_texton.fit(feat_fit)
        texton_labels = kmeans_texton.predict(feat).reshape(H, W).astype(np.int32)
        texton_rgb = label_to_rgb(texton_labels, K_texton)
        cv2.imwrite(os.path.join(out_dir, f"TextonMap_{name}.png"), texton_rgb)

        #Brightness Map
        bright_feat = gray.reshape(-1, 1) 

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

        #Color Map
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
    H, W = label_map.shape
    N = len(half_disk_pairs)
    grad_maps = np.zeros((H, W, N), dtype=np.float32)
    for p, (L, R) in enumerate(half_disk_pairs):
        Lk = L.astype(np.float32)
        Rk = R.astype(np.float32)

        chi = np.zeros((H, W), dtype=np.float32)

        for b in range(num_bins):
            tmp = (label_map == b).astype(np.float32)
            g = cv2.filter2D(tmp, ddepth=cv2.CV_32F, kernel=Lk, borderType=cv2.BORDER_REFLECT101)
            h = cv2.filter2D(tmp, ddepth=cv2.CV_32F, kernel=Rk, borderType=cv2.BORDER_REFLECT101)
            chi += (g - h) ** 2 / (g + h + eps)

        chi *= 0.5
        grad_maps[:, :, p] = chi

    return grad_maps


def label_to_rgb(label_map, num_labels):
    label_norm = (label_map * (255.0 / max(1, num_labels - 1))).astype(np.uint8)
    return cv2.applyColorMap(label_norm, cv2.COLORMAP_JET)

def float_map_to_rgb(x):
    x = x.astype(np.float32)
    x_norm = cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(x_norm, cv2.COLORMAP_JET)

def GenerateGradientsForFolder(
    image_dir="/home/alien/YourDirectoryID_hw0/Phase1/BSDS500/Images",
    out_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    num_images=10,
    K_texton=64,
    K_brightness=16,
    K_color=16,
    sample_pixels=30000,
    random_state=0,
    combined_filters=None,       
    half_disk_pairs=None         
):


    assert combined_filters is not None, "Provide combined_filters (DoG+LM+Gabor)"
    assert half_disk_pairs is not None, "Provide half_disk_pairs from GenerateHalfDiskMasks(...)"

    os.makedirs(out_dir, exist_ok=True)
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

        #Texton, Brightness, Color label maps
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


        bright_feat = gray.reshape(-1, 1)
        if sample_pixels < bright_feat.shape[0]:
            idx = rng.choice(bright_feat.shape[0], size=sample_pixels, replace=False)
            bright_fit = bright_feat[idx]
        else:
            bright_fit = bright_feat

        km_b = KMeans(n_clusters=K_brightness, random_state=random_state, n_init="auto")
        km_b.fit(bright_fit)
        brightness_labels = km_b.predict(bright_feat).reshape(H, W).astype(np.int32)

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


        Tg_all = ChiSquareGradient(texton_labels, K_texton, half_disk_pairs)      
        Bg_all = ChiSquareGradient(brightness_labels, K_brightness, half_disk_pairs)
        Cg_all = ChiSquareGradient(color_labels, K_color, half_disk_pairs)

        Tg = np.max(Tg_all, axis=2)
        Bg = np.max(Bg_all, axis=2)
        Cg = np.max(Cg_all, axis=2)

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
    Tg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    Bg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    Cg_dir="/home/alien/YourDirectoryID_hw0/Phase1/Code/Outputs_Gradients",
    w1=0.5,  
    w2=0.5, 
    canny_low=50,
    canny_high=150
):

    assert abs((w1 + w2) - 1.0) < 1e-6, "w1 and w2 must sum to 1"

    os.makedirs(out_dir, exist_ok=True)

    exts = ["*.jpg", "*.png", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    img_paths = []
    for e in exts:
        img_paths += glob.glob(os.path.join(image_dir, e))
    img_paths = sorted(img_paths)[:num_images]

    if not img_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    for img_path in img_paths:
        name = os.path.splitext(os.path.basename(img_path))[0]

        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] Could not read {img_path}, skipping")
            continue

        gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)  # uint8 for Canny
        gray_f = gray_u8.astype(np.float32) / 255.0

        Tg_png = cv2.imread(os.path.join(Tg_dir, f"Tg_{name}.png"), cv2.IMREAD_COLOR)
        Bg_png = cv2.imread(os.path.join(Bg_dir, f"Bg_{name}.png"), cv2.IMREAD_COLOR)
        Cg_png = cv2.imread(os.path.join(Cg_dir, f"Cg_{name}.png"), cv2.IMREAD_COLOR)

        if Tg_png is None or Bg_png is None or Cg_png is None:
            print(f"[WARN] Missing Tg/Bg/Cg PNGs for {name}. Skipping PbLite.")
            continue
        Tg = cv2.cvtColor(Tg_png, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        Bg = cv2.cvtColor(Bg_png, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        Cg = cv2.cvtColor(Cg_png, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        mean_feature = (Tg + Bg + Cg) / 3.0  

        canny = cv2.Canny(gray_u8, threshold1=canny_low, threshold2=canny_high).astype(np.float32) / 255.0
        sx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        sobel_mag = np.sqrt(sx * sx + sy * sy)
        sobel_mag = cv2.normalize(sobel_mag, None, 0.0, 1.0, cv2.NORM_MINMAX)

        baseline = (w1 * canny) + (w2 * sobel_mag)
        pb = mean_feature * baseline
        pb = cv2.normalize(pb, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"PbLite_{name}.png"), pb)

        print(f"[OK] Saved PbLite_{name}.png")


def main():


	dog_filters = GenerateDoG(scales=(1, 2), orientations=16, save_path="DoG.png")
     
    
	lms_filters, lml_filters = LeungMalikFilterBank(orientations=6, elongation=3.0, normalize=True, support_sigma=3.0)
    # Save LMS
	save_filterbank_matplotlib_4x12(lms_filters, "LMS.png", title="LM Small (LMS)")
	save_filterbank_matplotlib_4x12(lml_filters, "LML.png", title="LM Large (LML)")

	gabor_filters = GenerateGaborFilterBank()
	save_gabor_png_5x8(gabor_filters, "Gabor.png")


	combined_filters = dog_filters + lms_filters + gabor_filters

	half_disk_pairs = GenerateHalfDiskMasks(
    radii=(5, 10, 15),
    orientations=8
	)

	save_halfdisk_png_6x8(
		half_disk_pairs,
		save_path="halfdisk.png"
	)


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
        lml_filters=None,          
        gabor_filters=gabor_filters
    )

    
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

if __name__ == '__main__':
    main()
 


