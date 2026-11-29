# 🧠 AI Image Detector — 3D Animation AI vs Real

A Flask-based web application that detects whether a **3D animation image** is **Real (Studio-made, e.g. Pixar)** or **AI-Generated** using a **Convolutional Neural Network (CNN)** with a custom **Noise Variance Heuristic** for enhanced accuracy on 3D content.

## ✨ Features

- **CNN-Powered Detection**: CNN trained on 21,642 art images (accuracy depends on the training run)
- **3D Animation Tweak Logic**: Noise variance & Laplacian heuristic for smooth AI-generated renders
- **GPU Optional**: CUDA-enabled PyTorch can be used; CPU fallback is available
- **Dark-Mode UI**: Responsive dark theme with drag-and-drop image upload
- **User Authentication**: Login/Register system with role-based access (Admin/User)
- **Admin Dashboard**: 8 detailed analytical reports with Chart.js visualizations
- **MySQL Database**: Production-ready database backend

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Flask 3.x (Python) |
| ML Framework | PyTorch 2.6+ (CUDA optional) |
| Database | MySQL |
| Frontend | HTML5, CSS3, JavaScript |
| Charts | Chart.js |

## 📋 Prerequisites

- Python 3.10+
- MySQL Server
- NVIDIA GPU with CUDA (optional, CPU fallback available; CPU training is very slow)

## 🚀 Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone https://github.com/raishdyn/ai_image_detector.git
   cd ai_image_detector
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # Linux/Mac
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   > **Note**: For CUDA/GPU support, install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/)

4. **Configure Environment**
   ```bash
   cp .env.example .env
   # Edit .env with your database credentials
   ```
   > `.env` is loaded automatically by `config.py` — no manual environment variables needed.

5. **Setup MySQL Database**
   ```sql
   CREATE DATABASE ai_image_detector_db;
   ```
   Then import the schema:
   ```bash
   mysql -u root -p ai_image_detector_db < database/schema.sql
   ```

6. **Train the CNN Model** (or use pre-trained weights)

   The expected dataset is the KaggleHub cache at
   `~/.cache/kagglehub/datasets/doctorstrange420/real-and-fake-ai-generated-art-images-dataset/versions/1/Data`.
   `setup_art_dataset.py` copies it into `datasets/art_dataset/` (80/20 train/test split).

   Quick smoke test (small subset, a few minutes on CPU):
   ```bash
   python models/train_model.py --epochs 1 --max-train-samples 256 --max-val-samples 64 --max-test-samples 64
   ```

   Full training (all images; several hours on CPU, much faster on CUDA GPU):
   ```bash
   python models/train_model.py
   ```

7. **Create Admin Account**
   ```bash
   python scripts/create_admin.py
   ```
   Default credentials: `admin` / `admin123`. Override with `--username` and `--password`; use a strong password outside local demo.

## ▶️ Running the Application

```bash
python app.py
```

Open your browser and navigate to: **http://127.0.0.1:5000**

Log in at **http://127.0.0.1:5000/login**, then open the admin dashboard at **http://127.0.0.1:5000/dashboard**.

## ✅ Tests

```bash
python -m pytest -q
```

## 📂 Project Structure

```
ai_image_detector/
├── app.py                  # Flask application entry point
├── config.py               # Centralized configuration
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variables template
├── database/
│   ├── db_init.py          # Database initialization
│   ├── db_manager.py       # Database connection manager
│   └── schema.sql          # MySQL schema
├── models/
│   ├── cnn_classifier.py   # CNN model architecture & inference
│   ├── image_preprocessor.py # Image preprocessing pipeline
│   ├── setup_art_dataset.py # Dataset preparation from KaggleHub cache
│   └── train_model.py      # Model training script
├── routes/
│   ├── auth_routes.py      # Authentication routes
│   ├── main_routes.py      # Main application routes
│   └── dashboard_routes.py # Admin dashboard routes
├── services/
│   ├── auth_service.py     # Authentication business logic
│   ├── prediction_service.py # CNN prediction + heuristic tweak
│   ├── upload_service.py   # File upload handling
│   └── report_service.py   # Report generation
├── scripts/
│   ├── create_admin.py     # Admin account seeder
│   └── migrate_data.py     # Legacy SQLite → MySQL migration
├── static/
│   ├── css/                # Stylesheets
│   ├── js/                 # JavaScript (drag & drop upload)
│   └── uploads/            # User uploaded images (gitignored)
├── templates/              # Jinja2 HTML templates
└── tests/                  # Pytest suite
```

## 🔒 Security Notes

- Database credentials are loaded from `.env` automatically via `python-dotenv`
- User passwords are hashed using Werkzeug's `generate_password_hash`
- `SECRET_KEY` is required; a random local value is generated in `.env` (do not commit it)
- CSRF tokens protect all POST forms; logout uses POST
- Admin role is re-checked against the database on every protected request
- Uploaded images and trained model weights are excluded from version control

## 📊 Admin Reports

Log in at `/login` with the admin account, then access the dashboard at `/dashboard` (admin only):
1. User Management
2. Dataset Overview
3. Upload History
4. Analysis Results
5. Detection History (grouped per user and class)
6. Statistics (AI vs Real)
7. Model Accuracy Metrics
8. Recap Summary

## 📜 License

This project is for educational purposes.
