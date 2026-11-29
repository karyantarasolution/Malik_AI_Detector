"""
services/prediction_service.py
==============================
Service for orchestrating the CNN model inference and saving results.
"""

import logging
from pathlib import Path
from database.db_manager import DatabaseManager
from models.cnn_classifier import CNNClassifier
from config import BaseConfig
import numpy as np
from PIL import Image, ImageFilter
from scipy.signal import convolve2d

class PredictionService:
    def __init__(self, db_manager: DatabaseManager, classifier: CNNClassifier):
        self.db = db_manager
        self.classifier = classifier
        
    def analyze_image(self, upload_id: int, relative_filepath: str) -> tuple[bool, str, float]:
        """Run CNN prediction on the uploaded file and save to DB."""
        
        # Resolve full path
        full_path = Path(BaseConfig.BASE_DIR) / relative_filepath
        
        if not full_path.exists():
            return False, "File not found on disk.", 0.0
            
        try:
            # Predict using CNN
            pred_class, confidence = self.classifier.predict(str(full_path))
            
            # --- 3D ANIMATION TWEAK LOGIC ---
            # AI-generated 3D animations often lack the natural noise/film grain and texture of Studio 3D (Pixar)
            # If the CNN thinks it's REAL, we double-check its noise variance.
            if pred_class == "Real Image":
                try:
                    img = Image.open(full_path).convert('L')
                    img_arr = np.array(img)
                    
                    # Calculate Noise Variance
                    blur = img.filter(ImageFilter.GaussianBlur(2))
                    noise = img_arr.astype(float) - np.array(blur).astype(float)
                    noise_var = noise.var()
                    
                    # Calculate Laplacian Variance (Sharpness)
                    lap_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
                    lap = convolve2d(img_arr, lap_kernel, mode='valid')
                    lap_var = lap.var()
                    
                    print(f"[HEURISTIC] {full_path.name} | Noise Var: {noise_var:.2f} | Lap Var: {lap_var:.2f}")
                    
                    # If noise variance is suspiciously low (< 100), it's highly likely a smooth AI render
                    # Real Pixar/Studio renders usually have noise > 150 due to textures and post-processing
                    if noise_var < 100.0:
                        print(f"-> OVERRIDE: Image lacks natural noise. Overriding REAL to FAKE.")
                        pred_class = "AI Generated Image"
                        # We adjust confidence to reflect the heuristic certainty
                        confidence = 95.0 + (100.0 - noise_var) / 100.0 * 4.9 
                        confidence = round(confidence, 2)
                except Exception as eval_err:
                    print(f"Warning: Heuristic evaluation failed: {eval_err}")
            # --------------------------------
            
            
            # Save history
            query = """
                INSERT INTO analysis_history (upload_id, prediction_class, confidence_score) 
                VALUES (%s, %s, %s)
            """
            self.db.execute(query, (upload_id, pred_class, confidence))
            
            return True, pred_class, confidence
            
        except Exception:
            logging.exception("Image analysis failed")
            return False, "Analisis gambar gagal. Silakan coba lagi.", 0.0
