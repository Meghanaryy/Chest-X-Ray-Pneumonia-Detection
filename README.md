## Chest X-Ray Pneumonia Classification using ResNet50

# Project Description
Projek ini mengembangkan sistem klasifikasi citra X-ray dada untuk mendeteksi pneumonia menggunakan arsitektur deep learning ResNet50. Dataset yang digunakan berasal dari platform Mendeley Data, kemudian melalui tahap preprocessing, serta pembagian menjadi train-validation-test set. Model dilatih dengan teknik class-weight untuk menangani ketidakseimbangan kelas dan dievaluasi menggunakan metrik seperti akurasi, presisi, recall, dan F1-score. Sistem ini diimplementasikan dalam bentuk aplikasi web menggunakan Streamlit untuk memudahkan pengguna oleh masyarakat maupun tenaga medis dalam proses deteksi awal pneumonia berbasis citra. 

# About Application
Aplikasi ini merupakan sistem klasifikasi citra berbasis web yang dikembangkan menggunakan framework Streamlit untuk mendukung proses deteksi dini pneumonia melalui citra X-ray dada. Pengguna dapat mengunggah gambar X-ray, kemudian model deep learning ResNet50 yang telah dilatih akan memproses citra tersebut dan menghasilkan prediksi kelas Normal atau Pneumonia. Selain memberikan hasil klasifikasi, aplikasi ini juga menampilkan confidence score sebagai indikator tingkat keyakinan model terhadap prediksi yang dihasilkan.

# Features 
- Preprocessing dataset (duplicate removal, normalization)
- Split Dataset Train/Validation/Test
- Model ResNet50 Training with class weighting
- Evaluation Metrics: accuracy, precision, recall, F1-score
- Confusion Matrix and Classification Report
- Streamlit Web Apllication for Image Classification with Confidence Score Output. 

# Dataset 
Source: https://data.mendeley.com/datasets/rscbjbr9sj/2
Classes: NORMAL & PNEUMONIA
Total Images: 5863

# Installation
- open command --> pip install -r requiremetns.txt
- open & run file resnet50_model.ipynb
- open command --> streamlit run app.py

# Model Performance
Test Accuracy: 79.32%
Precision: 0.8389
Recall: 0.8282
F1-score: 0.8335
Confusion Matrix: [[172 62
                    67  323]]

# Deployment
Akses Aplikasi Streamlit 
https://chest-x-ray-pneumonia-detection.streamlit.app/  