import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ===============================
# LOAD & RESIZE IMAGE
# ===============================
def load_image(path):
    print(f"[LOAD] Membuka gambar: {path}")
    img = np.array(Image.open(path))
    if img.ndim == 3 and img.shape[2] == 4:
        print("[INFO] RGBA terdeteksi → mengubah menjadi RGB")
        img = img[:, :, :3]
    # Konversi ke grayscale
    if img.ndim == 3:
        gray = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])
        return gray.astype(np.uint8)
    return img.astype(np.uint8)

def resize_image(img, new_width=400):
    h, w = img.shape[:2]
    scale = new_width / w
    new_height = int(h * scale)
    print(f"[RESIZE] {w}x{h} → {new_width}x{new_height}")
    pil_img = Image.fromarray(img)
    pil_img = pil_img.resize((new_width, new_height), Image.BILINEAR)
    return np.array(pil_img)

# ===============================
# NOISE ADDITION
# ===============================
def add_salt_pepper_noise(img, amount=0.02):
    """Menambahkan noise Salt & Pepper"""
    noisy = img.copy()
    # Salt (white pixels)
    num_salt = int(amount * img.size)
    coords = [np.random.randint(0, i, num_salt) for i in img.shape]
    noisy[coords[0], coords[1]] = 255
    
    # Pepper (black pixels)
    num_pepper = int(amount * img.size)
    coords = [np.random.randint(0, i, num_pepper) for i in img.shape]
    noisy[coords[0], coords[1]] = 0
    return noisy

# ===============================
# RESTORATION FILTER
# ===============================
def median_filter(img, kernel_size=3):
    """Filter Median untuk menghilangkan Salt & Pepper noise"""
    pad = kernel_size // 2
    padded = np.pad(img, pad, mode='edge')
    H, W = img.shape
    out = np.zeros_like(img)
    
    print(f"   [FILTER] Applying median filter {kernel_size}x{kernel_size}...")
    for i in range(H):
        if i % 50 == 0:
            print(f"   Filtering baris {i+1}/{H}", end="\r")
        for j in range(W):
            patch = padded[i:i+kernel_size, j:j+kernel_size]
            out[i, j] = np.median(patch)
    print()
    return out

# ===============================
# PADDING & CONVOLUTION 2D
# ===============================
def pad2d(img, pad_h, pad_w):
    return np.pad(img, ((pad_h,pad_h),(pad_w,pad_w)), mode='edge')

def convolve2d(img, kernel):
    kh, kw = kernel.shape
    pad_h, pad_w = kh//2, kw//2
    padded = pad2d(img, pad_h, pad_w)
    H, W = img.shape
    out = np.zeros_like(img, dtype=np.float32)

    for i in range(H):
        if i % 50 == 0:
            print(f"   Konvolusi baris {i+1}/{H}", end="\r")
        for j in range(W):
            patch = padded[i:i+kh, j:j+kw]
            out[i,j] = np.sum(patch * kernel)
    print()
    return out

# ===============================
# OPERATOR GRADIENT
# ===============================
def roberts_operator(img_gray):
    kx = np.array([[1, 0],
                   [0,-1]], dtype=np.float32)
    ky = np.array([[0, 1],
                   [-1,0]], dtype=np.float32)
    gx = convolve2d(img_gray, kx)
    gy = convolve2d(img_gray, ky)
    return np.sqrt(gx*gx + gy*gy)

def prewitt_operator(img_gray):
    kx = np.array([[-1,0,1],
                   [-1,0,1],
                   [-1,0,1]], dtype=np.float32)
    ky = kx.T
    gx = convolve2d(img_gray, kx)
    gy = convolve2d(img_gray, ky)
    return np.sqrt(gx*gx + gy*gy)

def sobel_operator(img_gray):
    kx = np.array([[-1,0,1],
                   [-2,0,2],
                   [-1,0,1]], dtype=np.float32)
    ky = kx.T
    gx = convolve2d(img_gray, kx)
    gy = convolve2d(img_gray, ky)
    return np.sqrt(gx*gx + gy*gy)

def frei_chen_operator(img_gray):
    s = np.sqrt(2)
    kx = np.array([[1, s, 1],
                   [0, 0, 0],
                   [-1,-s,-1]], dtype=np.float32)
    ky = kx.T
    gx = convolve2d(img_gray, kx)
    gy = convolve2d(img_gray, ky)
    return np.sqrt(gx*gx + gy*gy)

# ===============================
# NORMALISASI & OTSU
# ===============================
def normalize_to_uint8(img):
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return np.zeros_like(img, dtype=np.uint8)
    norm = (img - mn) / (mx - mn) * 255.0
    return norm.astype(np.uint8)

def otsu_threshold(img_uint8):
    hist, _ = np.histogram(img_uint8.flatten(), bins=256, range=(0,256))
    total = img_uint8.size
    sum_total = np.dot(np.arange(256), hist)

    sumB = 0.0
    wB = 0
    max_var = 0.0
    threshold = 0

    for t in range(256):
        wB += hist[t]
        if wB == 0:
            continue
        wF = total - wB
        if wF == 0:
            break
        sumB += t * hist[t]
        mB = sumB / wB
        mF = (sum_total - sumB) / wF
        var_between = wB * wF * (mB - mF)**2
        if var_between > max_var:
            max_var = var_between
            threshold = t
    return threshold

# ===============================
# EDGE DETECTION + SEGMENTATION
# ===============================
def edge_and_segment(img_gray, operator_func, name):
    print(f"[EDGE] Memproses operator: {name}")
    mag = operator_func(img_gray)
    mag_uint8 = normalize_to_uint8(mag)
    thresh = otsu_threshold(mag_uint8)
    print(f"   Threshold Otsu ({name}) = {thresh}")
    binary = (mag_uint8 >= thresh).astype(np.uint8) * 255
    return binary

# ===============================
# MSE CALCULATION
# ===============================
def calculate_mse(img1, img2):
    """Menghitung Mean Squared Error antara dua gambar"""
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    return mse

# ===============================
# MAIN PROGRAM
# ===============================
def main():
    # Ganti dengan path gambar Anda
    path = r"D:/Nanda/skripsi pengcit/landscape.png"
    
    print("="*70)
    print("PROGRAM SEGMENTASI - SALT & PEPPER NOISE DAN RESTORASI")
    print("="*70)
    
    # Load dan resize
    img_original = load_image(path)
    img_original = resize_image(img_original, new_width=400)
    
    # Definisi operator
    operators = [
        ("Roberts", roberts_operator),
        ("Prewitt", prewitt_operator),
        ("Sobel", sobel_operator),
        ("Frei-Chen", frei_chen_operator)
    ]
    
    # ========================================
    # 1. CITRA ORIGINAL
    # ========================================
    print("\n" + "="*70)
    print("1. SEGMENTASI CITRA ORIGINAL")
    print("="*70)
    results_original = {}
    for name, func in operators:
        binary = edge_and_segment(img_original.astype(np.float32), func, name)
        results_original[name] = binary
    
    # ========================================
    # 2. SALT & PEPPER NOISE (2 LEVEL)
    # ========================================
    print("\n" + "="*70)
    print("2. SALT & PEPPER NOISE (2 LEVEL)")
    print("="*70)
    
    sp_levels = [0.02, 0.05]  # 2% dan 5%
    results_sp = {}
    mse_sp = {}
    img_sp_noisy = {}
    
    for level in sp_levels:
        print(f"\n--- Salt & Pepper Level: {level*100}% ---")
        img_sp = add_salt_pepper_noise(img_original, amount=level)
        img_sp_noisy[level] = img_sp
        results_sp[level] = {}
        mse_sp[level] = {}
        
        for name, func in operators:
            binary = edge_and_segment(img_sp.astype(np.float32), func, name)
            results_sp[level][name] = binary
            mse = calculate_mse(results_original[name], binary)
            mse_sp[level][name] = mse
            print(f"   MSE {name}: {mse:.4f}")
    
    # ========================================
    # 3. SALT & PEPPER + MEDIAN FILTER
    # ========================================
    print("\n" + "="*70)
    print("3. SALT & PEPPER + MEDIAN FILTER RESTORATION")
    print("="*70)
    
    results_sp_restored = {}
    mse_sp_restored = {}
    img_sp_restored = {}
    
    for level in sp_levels:
        print(f"\n--- Salt & Pepper Level: {level*100}% + Median Filter ---")
        img_sp = add_salt_pepper_noise(img_original, amount=level)
        img_restored = median_filter(img_sp, kernel_size=3)
        img_sp_restored[level] = img_restored
        results_sp_restored[level] = {}
        mse_sp_restored[level] = {}
        
        for name, func in operators:
            binary = edge_and_segment(img_restored.astype(np.float32), func, name)
            results_sp_restored[level][name] = binary
            mse = calculate_mse(results_original[name], binary)
            mse_sp_restored[level][name] = mse
            print(f"   MSE {name}: {mse:.4f}")
    
    # ========================================
    # VISUALIZATION
    # ========================================
    print("\n" + "="*70)
    print("MEMBUAT VISUALISASI...")
    print("="*70)
    
    # Plot 1: Original Results
    fig1 = plt.figure(figsize=(20, 4))
    fig1.suptitle('Segmentasi Citra Original', fontsize=16, fontweight='bold')
    
    plt.subplot(1, 5, 1)
    plt.imshow(img_original, cmap='gray')
    plt.title("Original")
    plt.axis("off")
    
    for i, (name, _) in enumerate(operators):
        plt.subplot(1, 5, i + 2)
        plt.imshow(results_original[name], cmap='gray')
        plt.title(name)
        plt.axis("off")
    
    plt.tight_layout()
    
    # Plot 2: Salt & Pepper Noise
    fig2 = plt.figure(figsize=(20, 8))
    fig2.suptitle('Perbandingan Salt & Pepper Noise', fontsize=16, fontweight='bold')
    
    for idx, level in enumerate(sp_levels):
        plt.subplot(2, 5, idx*5 + 1)
        plt.imshow(img_sp_noisy[level], cmap='gray')
        plt.title(f"Noisy\nLevel: {level*100}%")
        plt.axis("off")
        
        for i, (name, _) in enumerate(operators):
            plt.subplot(2, 5, idx*5 + i + 2)
            plt.imshow(results_sp[level][name], cmap='gray')
            mse_val = mse_sp[level][name]
            plt.title(f"{name}\nMSE: {mse_val:.2f}")
            plt.axis("off")
    
    plt.tight_layout()
    
    # Plot 3: Restored S&P
    fig3 = plt.figure(figsize=(20, 8))
    fig3.suptitle('S&P Noise + Median Filter Restoration', fontsize=16, fontweight='bold')
    
    for idx, level in enumerate(sp_levels):
        plt.subplot(2, 6, idx*6 + 1)
        plt.imshow(img_sp_noisy[level], cmap='gray')
        plt.title(f"Noisy\nLevel: {level*100}%")
        plt.axis("off")
        
        plt.subplot(2, 6, idx*6 + 2)
        plt.imshow(img_sp_restored[level], cmap='gray')
        plt.title(f"Restored\n(Median Filter)")
        plt.axis("off")
        
        for i, (name, _) in enumerate(operators):
            plt.subplot(2, 6, idx*6 + i + 3)
            plt.imshow(results_sp_restored[level][name], cmap='gray')
            mse_val = mse_sp_restored[level][name]
            plt.title(f"{name}\nMSE: {mse_val:.2f}")
            plt.axis("off")
    
    plt.tight_layout()
    
    # Summary Table
    print("\n" + "="*70)
    print("RINGKASAN MSE - SALT & PEPPER NOISE")
    print("="*70)
    
    print("\n1. Salt & Pepper Noise (Tanpa Restorasi):")
    for level in sp_levels:
        print(f"\n   Level {level*100}%:")
        for name, _ in operators:
            print(f"      {name:12s}: MSE = {mse_sp[level][name]:.4f}")
    
    print("\n2. Salt & Pepper + Median Filter (Dengan Restorasi):")
    for level in sp_levels:
        print(f"\n   Level {level*100}%:")
        for name, _ in operators:
            print(f"      {name:12s}: MSE = {mse_sp_restored[level][name]:.4f}")
    
    print("\n3. Perbandingan Perbaikan MSE:")
    for level in sp_levels:
        print(f"\n   Level {level*100}%:")
        for name, _ in operators:
            mse_before = mse_sp[level][name]
            mse_after = mse_sp_restored[level][name]
            improvement = mse_before - mse_after
            pct = (improvement / mse_before * 100) if mse_before > 0 else 0
            print(f"      {name:12s}: {mse_before:.4f} → {mse_after:.4f} (Perbaikan: {improvement:.4f} atau {pct:.1f}%)")
    
    plt.show()

if __name__ == "__main__":
    main()