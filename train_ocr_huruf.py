import tensorflow as tf
from keras import layers, models
from emnist import extract_training_samples, extract_test_samples
import numpy as np
import matplotlib.pyplot as plt


def create_model():
    model = models.Sequential([
        # Kita pakai filter lebih banyak karena huruf lebih kompleks dari angka
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'), # Tambahan layer
        layers.Flatten(),
        
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5), # Mencegah overfitting
        
        # Output 26 untuk huruf A-Z
        layers.Dense(26, activation='softmax')
    ])
    return model

def main():
    print("Mendownload dan memproses data EMNIST (Huruf)...")
    
    # Load dataset 'letters' (A-Z)
    # Label aslinya 1-26 (A=1, Z=26). Kita butuh 0-25.
    train_images, train_labels = extract_training_samples('letters')
    test_images, test_labels = extract_test_samples('letters')
    
    # KOREKSI DATA: EMNIST gambarnya miring dan terbalik, kita harus putar
    # agar model belajar huruf tegak lurus.
    train_images = np.array([np.rot90(np.fliplr(img)) for img in train_images])
    test_images = np.array([np.rot90(np.fliplr(img)) for img in test_images])

    # Normalisasi (0-1)
    train_images = train_images.astype('float32') / 255.0
    test_images = test_images.astype('float32') / 255.0
    
    # Reshape ke format (Batch, Height, Width, Channel)
    train_images = train_images.reshape((-1, 28, 28, 1))
    test_images = test_images.reshape((-1, 28, 28, 1))

    # Geser label dari 1-26 menjadi 0-25 agar sesuai index array Python
    train_labels = train_labels - 1
    test_labels = test_labels - 1

    # Cek visualisasi data training (Pastikan huruf tegak)
    plt.imshow(train_images[0].reshape(28,28), cmap='gray')
    plt.title(f"Label index: {train_labels[0]} (Harus tegak)")
    plt.show(block=False)
    plt.pause(2)
    plt.close()

    print(f"Jumlah Data Training: {len(train_images)}")
    
    model = create_model()
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("Mulai Training...")
    # Training lebih lama sedikit (10 epoch) karena data lebih variatif
    model.fit(train_images, train_labels, epochs=10, batch_size=128, validation_data=(test_images, test_labels))
    
    model.save('model_ocr_huruf.h5')
    print("Model disimpan sebagai 'model_ocr_huruf.h5'")

if __name__== "__main__":
    main()