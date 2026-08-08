# 🧠 AI Image Detector — 3D Animation AI vs Real

A Flask-based web application that detects whether a **3D animation image** is **Real (Studio-made, e.g. Pixar)** or **AI-Generated** using a **Convolutional Neural Network (CNN)** with a custom **Noise Variance Heuristic** for enhanced accuracy on 3D content.

## ✨ Features

- **CNN-Powered Detection**: Trained on 21,000+ art images with 98.53% validation accuracy
- **3D Animation Tweak Logic**: Custom heuristic filter using Noise Variance & Laplacian analysis to detect smooth AI-generated 3D renders
- **CUDA/GPU Accelerated**: Full NVIDIA CUDA support for fast inference
- **Premium Dark-Mode UI**: Glassmorphism design with drag-and-drop image upload
- **User Authentication**: Login/Register system with role-based access (Admin/User)
- **Admin Dashboard**: 8 detailed analytical reports with Chart.js visualizations
- **MySQL Database**: Production-ready database backend

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Flask 3.x (Python) |
| ML Framework | PyTorch 2.6+ (CUDA 12.4) |
| Database | MySQL |
| Frontend | HTML5, CSS3, JavaScript |
| Charts | Chart.js |

## 📋 Prerequisites

- Python 3.10+
- MySQL Server
- NVIDIA GPU with CUDA 12.4 (optional, CPU fallback available)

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

5. **Setup MySQL Database**
   ```sql
   CREATE DATABASE ai_image_detector_db;
   ```
   Then import the schema:
   ```bash
   mysql -u root -p ai_image_detector_db < database/schema.sql
   ```

6. **Train the CNN Model** (or use pre-trained weights)
   ```bash
   python models/train_model.py
   ```

## ▶️ Running the Application

```bash
python app.py
```

Open your browser and navigate to: **http://127.0.0.1:5000**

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
├── static/
│   ├── css/                # Stylesheets
│   ├── js/                 # JavaScript
│   └── uploads/            # User uploaded images (gitignored)
└── templates/              # Jinja2 HTML templates
```

## 🔒 Security Notes

- Database credentials are loaded from environment variables (`.env`)
- User passwords are hashed using Werkzeug's `generate_password_hash`
- Flask SECRET_KEY should be set via environment variable in production
- Uploaded images and trained model weights are excluded from version control

## 📊 Admin Reports

Access the dashboard at `/dashboard` (admin login required):
1. User Management
2. Dataset Overview
3. Upload History
4. Analysis Results
5. Detection History
6. Statistics (AI vs Real)
7. Model Accuracy Metrics
8. Recap Summary

## 📜 License

This project is for educational purposes.
