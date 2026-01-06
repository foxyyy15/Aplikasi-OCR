Izin Bapak Dosen

Saya Wily Afriadi (231011401435) izin menjelaskan

Pada proyek ini, saya mengembangkan sebuah sistem Optical Character Recognition (OCR) yang mampu mengenali angka (0–9) serta huruf kapital (A–Z)
menggunakan pendekatan Deep Learning berbasis Convolutional Neural Network (CNN). Sistem ini saya bangun secara bertahap, 
dimulai dari proses pelatihan model, implementasi prediksi, hingga pengintegrasian menjadi aplikasi OCR yang dapat digunakan secara langsung.

Terdapat 9 File yang saya upload pada repository ini. saya mengupload 3 jenis dataset, yakni dataset angka, dataset huruf, dan dataset kombinasi
(angka + huruf).  berikut penjelasan setiap jenis file yang saya upload :

1. Training (Pelatihan Model CNN)
Pada tahap ini saya melatih model Convolutional Neural Network (CNN) menggunakan dataset EMNIST (Digits dan Letters). Seluruh citra dinormalisasi,
diseragamkan ukurannya menjadi 28×28 piksel, dan disesuaikan orientasinya. Proses training dilakukan selama beberapa epoch
hingga model mampu mengenali pola angka dan huruf. Hasil dari tahap ini adalah model terlatih yang disimpan dalam file model_ocr_kombinasi.h5.

2. Model OCR (Hasil Training yang Siap Digunakan)
Model OCR yang digunakan pada aplikasi merupakan model CNN hasil training tersebut. Model ini telah “belajar” dari dataset
sehingga dapat melakukan klasifikasi karakter 0–9 dan A–Z berdasarkan probabilitas tiap kelas.

3. Predict (Inferensi/Pengenalan Karakter)
Pada tahap ini, citra input diproses (grayscale, resize, normalisasi), kemudian dimasukkan ke model OCR. Model menghasilkan probabilitas tiap kelas, 
dan sistem memilih karakter dengan nilai probabilitas tertinggi sebagai hasil prediksi. Hasilnya ditampilkan bersama grafik distribusi probabilitas.

