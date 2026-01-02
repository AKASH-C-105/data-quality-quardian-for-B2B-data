"""
Configuration settings for Data Quality Guardian application.
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Application configuration."""
    
    # Flask settings
    SECRET_KEY = os.getenv('FLASK_SECRET_KEY', 'dev-secret-key-change-in-production')
    DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    
    # File upload settings
    UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
    OUTPUT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))  # 16MB
    ALLOWED_EXTENSIONS = {'csv'}
    
    # LLM settings
    GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY', '')
    
    # Duplicate detection settings
    DUPLICATE_SIMILARITY_THRESHOLD = int(os.getenv('DUPLICATE_SIMILARITY_THRESHOLD', 85))
    
    # Required fields for data quality checks
    COMPANY_REQUIRED_FIELDS = ['name', 'domain']
    PEOPLE_REQUIRED_FIELDS = ['name', 'email']
    
    # Job function mapping categories
    JOB_FUNCTIONS = [
        'Sales',
        'Marketing',
        'IT/Engineering',
        'Human Resources',
        'Finance',
        'Operations',
        'Legal',
        'Customer Success',
        'Product',
        'Executive',
        'Other'
    ]
    
    @classmethod
    def init_app(cls):
        """Initialize application directories."""
        os.makedirs(cls.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(cls.OUTPUT_FOLDER, exist_ok=True)
        os.makedirs(os.path.join(cls.OUTPUT_FOLDER, 'cleaned'), exist_ok=True)
        os.makedirs(os.path.join(cls.OUTPUT_FOLDER, 'nulls'), exist_ok=True)
        os.makedirs(os.path.join(cls.OUTPUT_FOLDER, 'duplicates'), exist_ok=True)
        os.makedirs(os.path.join(cls.OUTPUT_FOLDER, 'reports'), exist_ok=True)
