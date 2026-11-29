"""
services/report_service.py
==========================
Service for generating report data.
"""

from database.db_manager import DatabaseManager
from config import BaseConfig

class ReportService:
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    def get_users(self):
        query = "SELECT id, username, role, created_at FROM users ORDER BY created_at DESC"
        return self.db.fetch_all(query)
        
    def get_datasets(self):
        return self.db.fetch_all("SELECT * FROM datasets ORDER BY created_at DESC")

    def save_dataset(self, name, description, total_images):
        query = """
            INSERT INTO datasets (name, description, total_images)
            VALUES (%s, %s, %s)
        """
        return self.db.execute(query, (name, description, total_images))
        
    def get_uploads(self):
        query = """
            SELECT u.*, us.username 
            FROM uploads u 
            LEFT JOIN users us ON u.user_id = us.id 
            ORDER BY u.upload_timestamp DESC
        """
        return self.db.fetch_all(query)
        
    def get_results(self):
        query = """
            SELECT a.*, u.filename, us.username 
            FROM analysis_history a
            JOIN uploads u ON a.upload_id = u.id
            LEFT JOIN users us ON u.user_id = us.id
            ORDER BY a.analysis_timestamp DESC
        """
        return self.db.fetch_all(query)
        
    def get_history(self):
        query = """
            SELECT us.username, a.prediction_class, COUNT(*) AS total,
                   ROUND(AVG(a.confidence_score), 2) AS avg_confidence,
                   MAX(a.analysis_timestamp) AS last_analysis
            FROM analysis_history a
            JOIN uploads u ON a.upload_id = u.id
            LEFT JOIN users us ON u.user_id = us.id
            GROUP BY us.id, a.prediction_class
            ORDER BY last_analysis DESC
        """
        return self.db.fetch_all(query)
        
    def get_stats(self):
        ai_count = self.db.fetch_one("SELECT COUNT(*) AS count FROM analysis_history WHERE prediction_class = 'AI Generated Image'")['count']
        real_count = self.db.fetch_one("SELECT COUNT(*) AS count FROM analysis_history WHERE prediction_class = 'Real Image'")['count']
        return ai_count, real_count
        
    def get_accuracy(self):
        return self.db.fetch_all("SELECT * FROM model_metrics ORDER BY test_date DESC")

    def save_model_metrics(self, model_version, accuracy, precision_score, recall, f1_score):
        query = """
            INSERT INTO model_metrics (model_version, accuracy, precision_score, recall, f1_score)
            VALUES (%s, %s, %s, %s, %s)
        """
        return self.db.execute(
            query, (model_version, accuracy, precision_score, recall, f1_score)
        )
        
    def get_recap(self):
        total_analyzed = self.db.fetch_one("SELECT COUNT(*) AS count FROM analysis_history")['count']
        total_users = self.db.fetch_one("SELECT COUNT(*) AS count FROM users")['count']
        metrics = self.db.fetch_one("SELECT * FROM model_metrics ORDER BY test_date DESC LIMIT 1")
        return total_analyzed, total_users, metrics
