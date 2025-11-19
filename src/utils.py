"""
Utility functions for Stock Prediction Project
"""

import os
from dotenv import load_dotenv
import logging

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_env():
    """Load API keys from .env file"""
    load_dotenv()
    
    newsapi_key = os.getenv('NEWSAPI_KEY')
    alpha_vantage_key = os.getenv('ALPHA_VANTAGE_KEY')
    
    if not newsapi_key or newsapi_key == 'your_newsapi_key_here':
        logger.warning("⚠️  NewsAPI key not configured")
    
    if not alpha_vantage_key or alpha_vantage_key == 'your_alpha_vantage_key_here':
        logger.warning("⚠️  Alpha Vantage key not configured")
    
    return {
        'newsapi_key': newsapi_key,
        'alpha_vantage_key': alpha_vantage_key
    }

def create_project_dirs(base_path):
    """Create necessary project directories"""
    dirs = [
        'data/raw',
        'data/processed',
        'data/features',
        'notebooks',
        'models',
        'results',
        'logs'
    ]
    
    for dir_name in dirs:
        dir_path = os.path.join(base_path, dir_name)
        os.makedirs(dir_path, exist_ok=True)
    
    logger.info(f"✅ Project directories created at {base_path}")

def print_project_info():
    """Print project setup information"""
    print("="*60)
    print("📊 STOCK PREDICTION PROJECT - SETUP COMPLETE!")
    print("="*60)
    print("✅ Klasör yapısı oluşturuldu")
    print("✅ Kütüphaneler yüklendi")
    print("✅ GPU kontrol edildi")
    print("✅ API anahtarları hazırlandı")
    print("="*60)
