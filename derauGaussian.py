import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ============================================================================
# PREPARATIONS
# ============================================================================

def load_and_prepare(path, width=400):
    img = np.array(Image.open(path))
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]  # RGBA → RGB
    
    # Resize
    h, w = img.shape[:2]
    new_h = int(h * width / w)
    img = np.array(Image.fromarray(img).resize((width, new_h), Image.BILINEAR))
    
    # Grayscale: 0.299*R + 0.587*G + 0.114*B
    if img.ndim == 3:
        gray = (0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]).astype(np.uint8)
    else:
        gray = img
    
    return img, gray

def add_gaussian_noise(img, variance):
    sigma = np.sqrt(variance) * 255
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

# ============================================================================
# MANUAL FILTER IMPLEMENTATIONS
# ============================================================================

def manual_mean(vals):
    s = 0.0
    for v in vals:
        s += v
    return s / len(vals)

def manual_median(vals):
    sorted_v = sorted(vals)
    n = len(sorted_v)
    return (sorted_v[n//2-1] + sorted_v[n//2]) / 2 if n % 2 == 0 else sorted_v[n//2]

def manual_min(vals):
    m = vals[0]
    for v in vals:
        if v < m:
            m = v
    return m

def manual_max(vals):
    m = vals[0]
    for v in vals:
        if v > m:
            m = v
    return m

def apply_filter(img, filter_type, win_size=3):
    # Pilih fungsi
    func = {'mean': manual_mean, 'median': manual_median, 
            'min': manual_min, 'max': manual_max}[filter_type]
    
    pad = win_size // 2
    H, W = img.shape[:2]
    is_rgb = img.ndim == 3
    
    # Padding
    if is_rgb:
        padded = np.pad(img, ((pad,pad), (pad,pad), (0,0)), mode='edge')
        out = np.zeros((H, W, 3), dtype=np.float32)
    else:
        padded = np.pad(img, ((pad,pad), (pad,pad)), mode='edge')
        out = np.zeros((H, W), dtype=np.float32)
    
    # Apply filter
    for i in range(H):
        for j in range(W):
            window = padded[i:i+win_size, j:j+win_size]
            
            if is_rgb:
                for c in range(3):
                    vals = [float(window[wi, wj, c]) 
                           for wi in range(win_size) 
                           for wj in range(win_size)]
                    out[i, j, c] = func(vals)
            else:
                vals = [float(window[wi, wj]) 
                       for wi in range(win_size) 
                       for wj in range(win_size)]
                out[i, j] = func(vals)
    
    return np.clip(out, 0, 255).astype(np.uint8)

def calculate_mse(img1, img2):
    img1, img2 = img1.astype(np.float32), img2.astype(np.float32)
    H, W = img1.shape[:2]
    C = img1.shape[2] if img1.ndim == 3 else 1
    
    err = 0.0
    for i in range(H):
        for j in range(W):
            if C == 1:
                diff = img1[i,j] - img2[i,j]
                err += diff * diff
            else:
                for c in range(C):
                    diff = img1[i,j,c] - img2[i,j,c]
                    err += diff * diff
    
    return err / (H * W * C)

# ============================================================================
# MAIN PROGRAM
# ============================================================================

def main():
    # ========== CONFIG ==========
    PATH = r"D:/Nanda/skripsi pengcit/portrait.png"
    NOISE_VARS = [0.005, 0.05]  # 2 tingkat noise
    WIN_SIZE = 3  # Window 3x3
    
    print("="*60)
    print("PROGRAM FILTER DERAU GAUSSIAN")
    print("="*60)
    
    # Load image
    print(f"\n[1] Loading: {PATH}")
    img_rgb, img_gray = load_and_prepare(PATH, width=400)
    print(f"    RGB: {img_rgb.shape}, Grayscale: {img_gray.shape}")
    
    # Process RGB dan Grayscale
    for img, name in [(img_rgb, 'RGB'), (img_gray, 'Grayscale')]:
        print(f"\n{'='*60}\n[2] PROCESSING: {name}\n{'='*60}")
        
        all_imgs, all_titles, mse_table = [], [], []
        
        for var in NOISE_VARS:
            print(f"\n--- Noise Variance = {var} ---")
            
            # Add noise
            noisy = add_gaussian_noise(img, var)
            mse_noise = calculate_mse(img, noisy)
            print(f"  Noisy    : MSE = {mse_noise:.4f}")
            
            # Apply filters
            results = {'original': img, 'noisy': noisy}
            mse_vals = {'noisy': mse_noise}
            
            for ftype in ['mean', 'median', 'min', 'max']:
                print(f"  {ftype.capitalize():<8} : ", end='')
                filtered = apply_filter(noisy, ftype, WIN_SIZE)
                mse = calculate_mse(img, filtered)
                print(f"MSE = {mse:.4f}")
                
                results[ftype] = filtered
                mse_vals[ftype] = mse
            
            # Simpan untuk plot
            all_imgs.extend([img, noisy, results['mean'], 
                            results['median'], results['min'], results['max']])
            all_titles.extend([
                f'Original\nvar={var}',
                f'Noisy\nMSE={mse_noise:.2f}',
                f'Mean\nMSE={mse_vals["mean"]:.2f}',
                f'Median\nMSE={mse_vals["median"]:.2f}',
                f'Min\nMSE={mse_vals["min"]:.2f}',
                f'Max\nMSE={mse_vals["max"]:.2f}'
            ])
            mse_table.append((var, mse_vals))
        
        # ========== VISUALIZATION ==========
        print(f"\n[3] Creating plot for {name}...")
        fig = plt.figure(figsize=(18, 6))
        for i, (img_data, title) in enumerate(zip(all_imgs, all_titles)):
            plt.subplot(2, 6, i+1)
            plt.imshow(img_data, cmap='gray' if img_data.ndim == 2 else None)
            plt.title(title, fontsize=9)
            plt.axis('off')
        plt.suptitle(f'Perbandingan Filter - {name} (Window {WIN_SIZE}x{WIN_SIZE})', 
                     fontsize=12, y=0.98)
        plt.tight_layout()
        plt.show()
        
        # ========== MSE SUMMARY ==========
        print(f"\n{'='*60}")
        print(f"RINGKASAN MSE - {name}")
        print(f"{'='*60}")
        for var, mse_dict in mse_table:
            print(f"\nVariance {var}:")
            print(f"  {'Filter':<10} {'MSE':>10}")
            print(f"  {'-'*22}")
            for key in ['noisy', 'mean', 'median', 'min', 'max']:
                print(f"  {key.capitalize():<10} {mse_dict[key]:>10.4f}")
    
    print(f"\n{'='*60}\nPROGRAM SELESAI\n{'='*60}\n")

if __name__ == "__main__":
    main()