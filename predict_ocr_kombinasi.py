import tensorflow as tf
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ================================
# Mapping angka 0–9 + huruf A–Z (36 kelas)
# ================================
INDEX_TO_CHAR = {}

# 0–9
for i in range(10):
    INDEX_TO_CHAR[i] = str(i)

# 10–35 → A–Z
for i in range(26):
    INDEX_TO_CHAR[i + 10] = chr(ord('A') + i)


# ==========================================================
#   AUTO PATH DETECTOR (folder: dataset_contoh_kombinasi)
# ==========================================================
def resolve_image_path(name):
    base = "dataset_contoh_kombinasi"

    if os.path.exists(name):
        return name

    possible = [
        f"{base}/{name}.jpeg",
        f"{base}/{name}.jpg",
        f"{base}/{name}.png"
    ]

    for p in possible:
        if os.path.exists(p):
            return p

    print("❌ File tidak ditemukan di folder dataset_contoh_kombinasi/")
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
    print("=== OCR Angka + Huruf (0–9, A–Z) ===")

    name = input("Masukkan nama Huruf / Angka : ").strip()

    img_path = resolve_image_path(name)
    if img_path is None:
        return

    img_input, img_fixed, img_show = preprocess_image(img_path)
    if img_input is None:
        return

    print("Memuat model...")
    model = tf.keras.models.load_model("model_ocr_kombinasi.h5")

    pred = model.predict(img_input)[0]
    idx = np.argmax(pred)
    pred_char = INDEX_TO_CHAR[idx]
    pred_score = pred[idx] * 100

    # ================================
    # Ambil TOP-10 probabilitas
    # ================================
    top_idx = np.argsort(pred)[-10:][::-1]  # indeks top 10
    top_chars = [INDEX_TO_CHAR[i] for i in top_idx]
    top_values = [pred[i] * 100 for i in top_idx]

    # Highlight warna hijau untuk prediksi tertinggi
    top_colors = ["#2ECC71" if i == idx else "#95A5A6" for i in top_idx]

    # ======================================================
    #                       FIGURE
    # ======================================================
    fig = plt.figure(figsize=(10, 16))
    gs = GridSpec(3, 1, height_ratios=[1.0, 2.5, 0.3], hspace=0.4)

    # Gambar asli
    ax_img = fig.add_subplot(gs[0])
    ax_img.imshow(img_show, cmap='gray')
    ax_img.axis("off")
    ax_img.set_title(
        f"OCR Result: {pred_char} ({pred_score:.2f}%)",
        fontsize=24, fontweight='bold', color="#222", pad=20
    )

    # Grafik TOP-10 Prob
    ax_bar = fig.add_subplot(gs[1])
    bars = ax_bar.bar(top_chars, top_values, color=top_colors)

    ax_bar.set_title("TOP-10 Probability Distribution", fontsize=18, fontweight="bold")
    ax_bar.set_ylabel("Probability (%)", fontsize=14)
    ax_bar.set_ylim(0, max(top_values) + 10)
    ax_bar.grid(axis='y', linestyle='--', alpha=0.3)

    for bar, value in zip(bars, top_values):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{value:.1f}%",
            ha='center', va='bottom',
            fontsize=11, fontweight='bold', color="#333"
        )

    # Footer identitas
    ax_footer = fig.add_subplot(gs[2])
    ax_footer.axis("off")
    ax_footer.text(
        0.5, 0.5,
        "WILY AFRIADI (231011401435)",
        ha="center", va="center",
        fontsize=14, fontweight="bold", color="#333"
    )

    plt.tight_layout(rect=[0, 0.02, 1, 0.98])
    plt.show()


if __name__ == "__main__":
    main()
