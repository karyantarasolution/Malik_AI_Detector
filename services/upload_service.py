"""
services/upload_service.py
==========================
Service for handling file uploads, validation, and storage.
"""

import logging
from pathlib import Path
from PIL import Image
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage
from database.db_manager import DatabaseManager
from config import BaseConfig

class UploadService:
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
        self.upload_dir = Path(BaseConfig.UPLOAD_DIR)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def validate_file(self, file: FileStorage) -> tuple[bool, str]:
        """Validate file extension and content type."""
        if not file or not file.filename:
            return False, "No file selected."
            
        ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''
        if ext not in BaseConfig.ALLOWED_EXTENSIONS:
            return False, f"Invalid extension. Allowed: {', '.join(BaseConfig.ALLOWED_EXTENSIONS)}"
            
        if not file.mimetype.startswith('image/'):
            return False, "Invalid file type. Must be an image."

        file.stream.seek(0)
        try:
            with Image.open(file.stream) as image:
                image.verify()
        except Exception:
            return False, "File bukan gambar yang valid."
        finally:
            file.stream.seek(0)

        return True, ""

    def save_file(self, file: FileStorage, user_id: int) -> tuple[bool, str, int]:
        """Save file to disk and insert record into database.
        
        Returns:
            Tuple of (success_bool, message_or_filepath, upload_id)
        """
        is_valid, msg = self.validate_file(file)
        if not is_valid:
            return False, msg, 0

        filename = secure_filename(file.filename)
        import uuid
        safe_filename = f"{uuid.uuid4().hex}_{filename}"
        
        filepath = self.upload_dir / safe_filename
        file.save(filepath)
        
        # Calculate relative path for web serving
        relative_filepath = f"static/uploads/{safe_filename}"
        
        try:
            query = "INSERT INTO uploads (user_id, filename, filepath) VALUES (%s, %s, %s)"
            upload_id = self.db.insert_and_get_id(query, (user_id, filename, relative_filepath))
            return True, relative_filepath, upload_id
        except Exception:
            logging.exception("Failed to insert upload record")
            if filepath.exists():
                filepath.unlink()
            return False, "Gagal menyimpan data unggahan. Silakan coba lagi.", 0

    def delete_upload(self, upload_id: int, relative_filepath: str) -> None:
        self.db.execute("DELETE FROM uploads WHERE id = %s", (upload_id,))
        filepath = Path(BaseConfig.BASE_DIR) / relative_filepath
        if filepath.exists():
            filepath.unlink()
