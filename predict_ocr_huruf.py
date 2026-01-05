import tensorflow as tf
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


INDEX_TO_CHAR = {i: chr(ord('A') + i) for i in range(26)}

# ==========================================================
#   AUTO PATH DETECTOR (cukup ketik "a", "w", "n", dll.)
# ==========================================================
def resolve_image_path(name):
    base = "dataset_contoh_huruf"

    # Jika user sudah memasukkan path lengkap → langsung pakai
    if os.path.exists(name):
        return name

    # Coba otomatis cek beberapa ekstensi umum
    possible = [
        f"{base}/{name}.jpeg",
        f"{base}/{name}.jpg",
        f"{base}/{name}.png"
    ]

    for p in possible:
        if os.path.exists(p):
            return p

    print("❌ File tidak ditemukan di folder dataset_contoh_huruf/")
    return None

# ==========================================================
#   PREPROCESSING GAMBAR
# ==========================================================
def preprocess_image(img_path):
    img_show = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img_show is None:
        print("Gambar tidak dapat dibaca.")
        return None, None, None

    img_model = cv2.resize(img_show, (28, 28))
    img_norm = img_model.astype('float32') / 255.0

    img_fixed = np.rot90(np.fliplr(img_norm))
    img_input = img_fixed.reshape(1, 28, 28, 1)

    return img_input, img_fixed, img_show

# ==========================================================
#                     MAIN PROGRAM
# ==========================================================
def main():
    print("=== OCR Huruf A-Z (Auto-load dataset_contoh_huruf) ===")

    name = input("Masukkan nama Huruf : ").strip()

    img_path = resolve_image_path(name)
    if img_path is None:
        return

    img_input, img_fixed, img_show = preprocess_image(img_path)
    if img_input is None:
        return

    print("Memuat model...")
    model = tf.keras.models.load_model("model_ocr_huruf.h5")

    pred = model.predict(img_input)[0]
    idx = np.argmax(pred)
    pred_char = INDEX_TO_CHAR[idx]
    pred_score = pred[idx] * 100

    all_chars = [INDEX_TO_CHAR[i] for i in range(26)]
    all_values = [pred[i] * 100 for i in range(26)]

    # ======================================================
    #                       FIGURE PREMIUM
    # ======================================================
    fig = plt.figure(figsize=(12, 15))
    gs = GridSpec(3, 1, height_ratios=[1.2, 2.4, 0.35], hspace=0.42)

    ax_img = fig.add_subplot(gs[0])
    ax_img.imshow(img_show, cmap='gray')
    ax_img.axis("off")
    ax_img.set_title(
        f"OCR Result: {pred_char} ({pred_score:.2f}%)",
        fontsize=26, fontweight='bold', color="#222", pad=25
    )

    # Grafik probabilitas
    ax_bar = fig.add_subplot(gs[1])
    colors = ["#2ECC71" if i == idx else "#95A5A6" for i in range(26)]
    bars = ax_bar.bar(all_chars, all_values, color=colors)

    ax_bar.set_title("Probability Distribution (A–Z)", fontsize=20, fontweight="bold")
    ax_bar.set_ylabel("Probability (%)", fontsize=15)
    ax_bar.set_ylim(0, max(all_values) + 15)
    ax_bar.grid(axis='y', linestyle='--', alpha=0.3)

    # Label angka kecil di atas batang
    for bar, value in zip(bars, all_values):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.1f}%",
            ha='center', va='bottom',
            fontsize=8, color="#333"
        )

    # Footer identitas
    ax_footer = fig.add_subplot(gs[2])
    ax_footer.axis("off")
    ax_footer.text(
        0.5, 0.5,
        "WILY AFRIADI (231011401435)",
        ha="center", va="center",
        fontsize=16, fontweight="bold", color="#333"
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.98])
    plt.show()

if __name__ == "__main__":
    main()