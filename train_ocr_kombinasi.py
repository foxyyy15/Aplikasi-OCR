import tensorflow as tf
from keras import layers, models
from emnist import extract_training_samples, extract_test_samples
import numpy as np
import matplotlib.pyplot as plt

# ================ MODEL CNN ================
def create_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.Flatten(),

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),

        # 36 KELAS = 10 angka + 26 huruf
        layers.Dense(36, activation='softmax')
    ])
    return model


# ================ LOADING LITE MODE ================
def load_and_fix(dataset_name, max_data=15000):
    """Load sebagian kecil EMNIST agar RAM tidak penuh."""

    # Ambil training dan testing
    images, labels = extract_training_samples(dataset_name)
    test_imgs, test_lbls = extract_test_samples(dataset_name)

    # Batasi jumlah data agar ringan
    images = images[:max_data]
    labels = labels[:max_data]

    test_imgs = test_imgs[:5000]
    test_lbls = test_lbls[:5000]

    # Rotasi agar tegak
    images = np.array([np.rot90(np.fliplr(img)) for img in images])
    test_imgs = np.array([np.rot90(np.fliplr(img)) for img in test_imgs])

    # Normalisasi
    images = images.astype("float32") / 255.0
    test_imgs = test_imgs.astype("float32") / 255.0

    # Reshape ke format CNN
    images = images.reshape((-1, 28, 28, 1))
    test_imgs = test_imgs.reshape((-1, 28, 28, 1))

    return images, labels, test_imgs, test_lbls


# ================ MAIN TRAINING ================
def main():
    print("Loading EMNIST Digits (0–9) versi ringan...")
    digits_train, digits_label, digits_test, digits_label_test = load_and_fix('digits', max_data=15000)

    print("Loading EMNIST Letters (A–Z) versi ringan...")
    letters_train, letters_label, letters_test, letters_label_test = load_and_fix('letters', max_data=15000)

    # Perbaikan label huruf: 1–26 → 10–35
    letters_label = letters_label - 1 + 10
    letters_label_test = letters_label_test - 1 + 10

    # Gabungkan dataset kecil
    train_images = np.concatenate([digits_train, letters_train], axis=0)
    train_labels = np.concatenate([digits_label, letters_label], axis=0)

    test_images = np.concatenate([digits_test, letters_test], axis=0)
    test_labels = np.concatenate([digits_label_test, letters_label_test], axis=0)

    print(f"\nTotal data training: {len(train_images)}")
    print(f"Total data testing : {len(test_images)}")

    # Cek contoh gambar
    plt.imshow(train_images[0].reshape(28, 28), cmap='gray')
    plt.title(f"Label: {train_labels[0]}")
    plt.show(block=False)
    plt.pause(1)
    plt.close()

    # Buat model
    model = create_model()
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\nTraining model gabungan (ringan)...")
    model.fit(
        train_images, train_labels,
        epochs=10,
        batch_size=128,
        validation_data=(test_images, test_labels)
    )

    # Simpan model
    model.save("model_ocr_kombinasi.h5")
    print("\nModel berhasil disimpan sebagai 'model_ocr_kombinasi.h5'")


if __name__ == "__main__":
    main()
