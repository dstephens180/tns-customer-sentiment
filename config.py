"""
Configuration file for LLM-based sentiment analysis
"""

import os
from pathlib import Path

# OpenAI API Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL = "gpt-4.1-nano"
OPENAI_MAX_TOKENS = 1000
OPENAI_TEMPERATURE = 0.1

# LLM Analysis Settings
LLM_BATCH_SIZE = 5  # Number of reviews to process in parallel
LLM_RETRY_ATTEMPTS = 3  # Number of retry attempts for failed API calls
LLM_TIMEOUT = 30  # API timeout in seconds

# Incremental Processing Settings
WIPE_DATA = False  # Set to True to start fresh and remove all progress
SAVE_BATCH_SIZE = 50  # Save progress every N reviews
PROGRESS_FILE = Path("analysis_results/processing_progress.json")
INCREMENTAL_OUTPUT_FILE = Path("analysis_results/reviews_with_analysis_incremental.csv")

# Aspects to analyze
ANALYSIS_ASPECTS = [
    'cleanliness',
    'location', 
    'communication',
    'amenities',
    'value',
    'comfort',
    'check_in',
    'accuracy'
]

# Sentiment thresholds
SENTIMENT_THRESHOLDS = {
    'positive': 0.2,
    'negative': -0.2
}

# Cache settings
ENABLE_CACHE = True
CACHE_DIR = Path("models_cache")
RESULTS_DIR = Path("analysis_results")

# Dashboard settings
DASHBOARD_PORT = 8501
DASHBOARD_HOST = "localhost"

def setup_directories():
    """Create necessary directories"""
    CACHE_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "visualizations").mkdir(exist_ok=True)

def validate_openai_key():
    """Validate OpenAI API key"""
    if not OPENAI_API_KEY:
        print("Warning: OPENAI_API_KEY environment variable not set")
        print("Set it with: export OPENAI_API_KEY='your-api-key-here'")
        print("Or add it to your .env file")
        return False
    return True

if __name__ == "__main__":
    setup_directories()
    print("Configuration validated")
    if validate_openai_key():
        print("OpenAI API key found")
    else:
        print("OpenAI API key missing")
