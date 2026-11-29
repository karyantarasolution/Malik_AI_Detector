# Malik AI Detector — Cara Pasang di Laptop Baru (Laragon / Windows)

Panduan ini untuk memindahkan project dari GitHub ke laptop lain sampai web bisa dijalankan dengan `python app.py`.

---

## 0. Penting: pastikan GitHub sudah berisi versi terbaru

Di laptop/PC tempat project ini sekarang berada, jalankan dulu ini agar perubahan terakhir ikut ter-push:

```powershell
cd D:\laragon\www\ai_image_detector
git status
git add -A
git commit -m "Add fast MobileNet training and setup guide"
git push origin main
```

Kalau `git status` bersih, langkah `git add`/`git commit` bisa dilewati.

---

## 1. Clone project ke Laragon

Buka PowerShell / Laragon Terminal, lalu:

```powershell
cd D:\laragon\www
git clone https://github.com/karyantarasolution/Malik_AI_Detector.git
cd Malik_AI_Detector
```

Kalau folder `Malik_AI_Detector` sudah ada, jangan clone ulang. Cukup:

```powershell
cd D:\laragon\www\Malik_AI_Detector
git pull origin main
```

---

## 2. Nyalakan MySQL Laragon

1. Buka Laragon.
2. Klik **Start All** (atau minimal nyalakan **MySQL**).
3. Cek koneksi di Laragon Terminal:

```powershell
mysql -u root -e "SELECT VERSION();"
```

Kalau diminta password, berarti MySQL root punya password. Catat password itu untuk `.env`.

---

## 3. Buat virtual environment Python

Pastikan Python 3.11+ terpasang. Di PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
```

Setelah aktif, prompt akan ada `( .venv )` di depan. Kalau tidak aktif, panggil lagi:

```powershell
.\.venv\Scripts\activate
```

---

## 4. Install dependency

Karena laptop ini CPU-only, install torch/torchvision versi CPU dulu supaya tidak mengunduh paket CUDA yang besar:

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0" "torchvision>=0.21.0"
python -m pip install -r requirements.txt
```

Kalau perintah CPU index gagal, fallback:

```powershell
python -m pip install -r requirements.txt
```

---

## 5. Buat file `.env`

File `.env` sengaja tidak ikut di GitHub, jadi dibuat manual:

```powershell
Copy-Item .env.example .env
notepad .env
```

Isi sebagai berikut:

```env
SECRET_KEY=ganti-dengan-string-acak
DB_HOST=localhost
DB_USER=root
DB_PASS=
DB_NAME=ai_image_detector_db
```

Buat `SECRET_KEY` acak dengan:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

Salin hasilnya ke `SECRET_KEY=...`.

Catatan:
- `DB_PASS=` kosong jika MySQL Laragon root tanpa password.
- Jika MySQL punya password, isi misalnya `DB_PASS=password saya`.
- Jangan commit `.env`.

---

## 6. Database (biasanya otomatis)

Aplikasi otomatis membuat database `ai_image_detector_db` dan tabel dari `database/schema.sql` saat pertama kali dijalankan, selama MySQL Laragon sudah aktif.

Kalau ingin membuat manual juga boleh:

```powershell
mysql -u root -e "CREATE DATABASE IF NOT EXISTS ai_image_detector_db;"
Get-Content database\schema.sql -Raw | mysql -u root ai_image_detector_db
```

Kalau root punya password, tambahkan `-p`:

```powershell
mysql -u root -p -e "CREATE DATABASE IF NOT EXISTS ai_image_detector_db;"
Get-Content database\schema.sql -Raw | mysql -u root -p ai_image_detector_db
```

---

## 7. Cek model sudah ada

Model terakhir sudah di-commit di repo, jadi tidak perlu latih dulu:

```powershell
Test-Path models\cnn_model.pth
```

Harus muncul `True`.

Model ini adalah MobileNetV3-Small frozen @128×128 dengan test accuracy sekitar **78%**. Untuk pemakaian biasa, cukup pakai model ini.

---

## 8. Buat / verifikasi akun admin

```powershell
python scripts/create_admin.py
```

Default:

```text
username: admin
password: admin123
```

Kalau mau akun lain:

```powershell
python scripts/create_admin.py --username malik --password "password-kuat-anda"
```

Script ini akan membuat admin baru atau memperbarui password admin yang sudah ada.

---

## 9. Jalankan aplikasi

```powershell
python app.py
```

Di terminal harus muncul kurang lebih:

```text
MySQL Database 'ai_image_detector_db' initialized successfully.
INFO in app: Successfully loaded CNN model.
Running on http://127.0.0.1:5000
```

Buka browser:

```text
http://127.0.0.1:5000
http://127.0.0.1:5000/login
```

Login pakai `admin` / `admin123`. Setelah login, admin diarahkan ke:

```text
http://127.0.0.1:5000/dashboard
```

Untuk menghentikan server, tekan `Ctrl + C`.

---

## 10. Cara test seperti web sekarang

1. Login di `http://127.0.0.1:5000/login`.
2. Klik menu **Detector** di navbar (karena admin mendarat di dashboard).
3. Drag & drop atau pilih gambar `.jpg` / `.png`.
4. Form langsung terkirim otomatis.
5. Akan muncul:
   - gambar yang diupload,
   - label **AI Generated Image** atau **Real Image**,
   - `Confidence Score` dalam persen.
6. Cek laporan admin di `/dashboard` → report 1 sampai 8:
   - `/reports/1_users`
   - `/reports/2_datasets`
   - `/reports/3_uploads`
   - `/reports/4_results`
   - `/reports/5_history`
   - `/reports/6_stats`
   - `/reports/7_accuracy`
   - `/reports/8_recap`

User biasa bisa dibuat lewat halaman `/register`; setelah register langsung login dan tidak bisa masuk dashboard.

---

## 11. Update project kemudian hari

```powershell
cd D:\laragon\www\Malik_AI_Detector
git pull origin main
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

File `.env` tidak akan tertimpa oleh `git pull`.

---

## 12. Optional: latih ulang model

Tidak wajib untuk menjalankan web. Kalau mau melatih ulang dan dataset KaggleHub sudah ada di laptop:

```powershell
python models/train_model.py --epochs 3 --image-size 128 128 --max-train-samples 4000 --max-val-samples 800 --max-test-samples 800
```

Ini akan menimpa `models/cnn_model.pth`. Dataset diharapkan ada di:

```text
C:\Users\<NAMA_USER>\.cache\kagglehub\datasets\doctorstrange420\real-and-fake-ai-generated-art-images-dataset\versions\1\Data
```

Training dari awal dengan CNN lama sangat lama di CPU:

```powershell
python models/train_model.py --arch cnn
```

---

## 13. Test otomatis

```powershell
python -m pytest -q
```

Harus muncul `13 passed`.

---

## 14. Masalah umum

| Masalah | Solusi |
|---|---|
| `RuntimeError: SECRET_KEY must be set...` | Buat/isi `.env`, lalu jalankan ulang `python app.py`. |
| `2003: Can't connect to MySQL` | Nyalakan MySQL di Laragon, cek `DB_HOST`/`DB_USER`/`DB_PASS`. |
| `Access denied for user 'root'` | Isi `DB_PASS` di `.env` sesuai password MySQL Laragon. |
| `ModuleNotFoundError` | Aktifkan venv lalu `pip install -r requirements.txt`. |
| Log: `Failed to load CNN model` | Pastikan `models\cnn_model.pth` ada dan venv sudah punya torch/torchvision. |
| `CSRF token missing or expired` | Refresh halaman, lalu kirim lagi formulirnya. |
| Port 5000 dipakai | Tutup aplikasi lain di port 5000, atau ubah baris terakhir `app.py` menjadi `app.run(debug=False, use_reloader=False, port=5001)`. |

---

## Ringkasan cepat

```powershell
cd D:\laragon\www
git clone https://github.com/karyantarasolution/Malik_AI_Detector.git
cd Malik_AI_Detector
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0" "torchvision>=0.21.0"
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
python scripts/create_admin.py
python app.py
```

Lalu buka `http://127.0.0.1:5000/login` dengan `admin` / `admin123`.
