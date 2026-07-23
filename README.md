# PulmoVision - Lung Cancer Classification

PulmoVision adalah aplikasi berbasis web yang memanfaatkan teknologi *Deep Learning* dengan arsitektur **EfficientNetB0** (Transfer Learning) untuk mengklasifikasikan citra histopatologi kanker paru-paru secara otomatis. Aplikasi ini membedakan antara 3 kelas utama:
1. Benign (Jaringan Jinak)
2. Adenocarcinoma
3. Squamous Cell Carcinoma

## 🚀 Fitur Utama
- **Deteksi Otomatis:** Identifikasi jenis jaringan kanker paru-paru secara *real-time*.
- **Desain UI/UX Modern:** Antarmuka responsif dan estetis bergaya *split-card notebook* dengan tema hijau emerald.
- **Top-3 Prediksi:** Menyediakan probabilitas prediksi kelas lain untuk memberikan pandangan yang komprehensif.

## 🛠️ Stack Teknologi
- **Backend:** Flask (Python)
- **Model Deep Learning:** TensorFlow / Keras (EfficientNetB0)
- **Frontend:** HTML5, CSS3, JavaScript (Vanilla)
- **Aset & Animasi:** FontAwesome, LottieFiles

## 💻 Panduan Menjalankan Secara Lokal (Local Development)

### Prasyarat:
Pastikan Anda sudah menginstal **Python 3.10+** di sistem Anda.

### 1. Clone Repository (jika menggunakan Git)
```bash
git clone <repository_url>
cd Lung-Cancer-Classification
```

### 2. Buat Virtual Environment
Dianjurkan untuk menggunakan *virtual environment* agar pustaka yang digunakan tidak bentrok.
**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```
**Linux / MacOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instal Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi
```bash
python app.py
```
Aplikasi akan berjalan secara lokal di `http://127.0.0.1:5000`.


---
**© 2026 PulmoVision Research**
