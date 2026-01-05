import tensorflow as tf
from keras import layers, models
from emnist import extract_training_samples, extract_test_samples
import numpy as np
import matplotlib.pyplot as plt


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

        # OUTPUT UNTUK ANGKA (0-9)
        layers.Dense(10, activation='softmax')
    ])
    return model


def main():
    print("Mendownload dan memproses data EMNIST (Angka)...")
    
    # Load data DIGITS (0-9)
    train_images, train_labels = extract_training_samples('digits')
    test_images, test_labels = extract_test_samples('digits')
    
    # Rotasi EMNIST
    train_images = np.array([np.rot90(np.fliplr(img)) for img in train_images])
    test_images = np.array([np.rot90(np.fliplr(img)) for img in test_images])

    # Normalisasi
    train_images = train_images.astype('float32') / 255.0
    test_images = test_images.astype('float32') / 255.0
    
    train_images = train_images.reshape((-1, 28, 28, 1))
    test_images = test_images.reshape((-1, 28, 28, 1))

    # TIDAK PERLU train_labels - 1 (digits sudah 0-9)

    plt.imshow(train_images[0].reshape(28,28), cmap='gray')
    plt.title(f"Label index: {train_labels[0]}")
    plt.show(block=False)
    plt.pause(2)
    plt.close()

    print(f"Jumlah Data Training: {len(train_images)}")
    
    model = create_model()
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("Mulai Training...")
    model.fit(train_images, train_labels, epochs=10, batch_size=128,
              validation_data=(test_images, test_labels))
    
    model.save('model_ocr_angka.h5')
    print("Model disimpan sebagai 'model_ocr_angka.h5'")


if __name__ == "__main__":
    main()