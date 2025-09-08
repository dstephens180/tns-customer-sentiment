"""
Advanced Sentiment Analysis System for Customer Reviews
GPU-Optimized for RTX 5080

Features:
- GPU-accelerated sentiment and emotion analysis
- Dynamic batch sizing based on GPU memory
- Memory monitoring and optimization
- Aspect-based analysis with LLM integration
- Clustering and anomaly detection

Requirements:
- CUDA-compatible PyTorch installation
- Sufficient GPU memory (recommended: 8GB+)
- For RTX 5080: Optimal performance with 16GB VRAM
"""

import pandas as pd
import numpy as np
import os
import json
import time
import hashlib
from datetime import datetime
import warnings
import joblib
import torch
warnings.filterwarnings('ignore')

# GPU Configuration for RTX 5080
def setup_gpu():
    """Setup GPU configuration for RTX 5080"""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✓ GPU detected: {gpu_name}")
        print(f"✓ CUDA version: {torch.version.cuda}")
        print(f"✓ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        # Set memory fraction to prevent OOM issues
        torch.cuda.set_per_process_memory_fraction(0.8)
        return device
    else:
        print("⚠ CUDA not available, using CPU")
        return torch.device("cpu")

# Initialize GPU
DEVICE = setup_gpu()

# Configuration
from config import *

# NLP and Sentiment Analysis
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import nltk

# Clustering and Topic Modeling
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.preprocessing import StandardScaler
from bertopic import BERTopic

# Note: Replaced gensim with sklearn alternatives due to scipy compatibility issues
try:
    from gensim import corpora, models
    from gensim.models import CoherenceModel
    GENSIM_AVAILABLE = True
except ImportError:
    print("Warning: Gensim not available, using sklearn alternatives for topic modeling")
    GENSIM_AVAILABLE = False

# Anomaly Detection
from pyod.models.iforest import IForest
from sklearn.ensemble import IsolationForest

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud

# Time Series
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose

# Utilities
from tqdm import tqdm
import joblib
from pathlib import Path
from dotenv import load_dotenv
from utils.personal import glimpse

load_dotenv(".env", override=True)

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')


def validate_openai_key():
    """Validate that OpenAI API key is available and properly formatted"""
    if not OPENAI_API_KEY:
        return False
    if not OPENAI_API_KEY.startswith('sk-'):
        return False
    if len(OPENAI_API_KEY) < 20:
        return False
    return True


def setup_directories():
    """Create necessary directories for the analysis"""
    directories = [
        CACHE_DIR,
        RESULTS_DIR,
        PROGRESS_FILE.parent,
        INCREMENTAL_OUTPUT_FILE.parent
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


class AdvancedSentimentAnalyzer:
    """
    Comprehensive sentiment analysis system with multiple approaches
    GPU-optimized for RTX 5080
    """
    
    def __init__(self, model_cache_dir=None):
        """Initialize all models and analyzers"""
        self.model_cache_dir = Path(model_cache_dir or CACHE_DIR)
        self.model_cache_dir.mkdir(exist_ok=True)
        
        # Store device for use throughout the class
        self.device = DEVICE
        
        # Setup incremental processing
        self.progress_file = PROGRESS_FILE
        self.incremental_output_file = INCREMENTAL_OUTPUT_FILE
        self.save_batch_size = SAVE_BATCH_SIZE
        
        print("Initializing Advanced Sentiment Analyzer...")
        
        # Setup directories
        setup_directories()
        
        # Download required NLTK data
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('wordnet', quiet=True)
        except:
            pass
        
        # Initialize analyzers
        self._init_sentiment_models()
        self._init_emotion_models()
        self._init_aspect_models()
        self._init_clustering_models()
        
        # Initialize topic words to ensure it always exists
        self.topic_words = {}
        
        print(" All models initialized successfully")
    
    def _init_sentiment_models(self):
        """Initialize LLM-based sentiment analysis models"""
        try:
            # Initialize OpenAI client for LLM-based analysis
            try:
                from openai import OpenAI
                if validate_openai_key():
                    self.openai_client = OpenAI(api_key=OPENAI_API_KEY, )
                    self.use_llm = True
                    print(" OpenAI client initialized")
                else:
                    self.use_llm = False
            except ImportError:
                print("Warning: OpenAI package not installed. Install with: pip install openai")
                self.use_llm = False
            except Exception as e:
                print(f"Warning: OpenAI client setup failed: {e}")
                self.use_llm = False
            
            print(" LLM-based sentiment models loaded")
        except Exception as e:
            print(f"Warning: Sentiment models failed to load: {e}")
    
    def _init_emotion_models(self):
        """Initialize emotion detection models with GPU support and fallback handling"""
        try:
            # Emotion detection model with GPU acceleration
            device = 0 if torch.cuda.is_available() else -1
            
            # Try to load with optimized GPU settings
            try:
                self.emotion_analyzer = pipeline(
                    "text-classification",
                    model="j-hartmann/emotion-english-distilroberta-base",
                    return_all_scores=True,
                    device=device,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    trust_remote_code=True,
                    use_safetensors=True
                )
                device_info = "GPU" if torch.cuda.is_available() else "CPU"
                print(f"✓ Emotion models loaded on {device_info}")
                
            except Exception as gpu_error:
                print(f"GPU emotion model failed: {gpu_error}")
                print("Falling back to CPU-only emotion analysis...")
                
                # Fallback to CPU with basic settings
                self.emotion_analyzer = pipeline(
                    "text-classification",
                    model="j-hartmann/emotion-english-distilroberta-base",
                    return_all_scores=True,
                    device=-1,  # Force CPU
                    trust_remote_code=True
                )
                print("✓ Emotion models loaded on CPU (fallback)")
                
        except Exception as e:
            print(f"Warning: Emotion models failed to load: {e}")
            print("Emotion analysis will be disabled.")
            self.emotion_analyzer = None
    
    def _init_aspect_models(self):
        """Initialize LLM-based aspect sentiment analysis"""
        try:
            # Define aspects we want to analyze
            self.aspects = ANALYSIS_ASPECTS
            
            # LLM prompt template for aspect-based sentiment analysis
            self.aspect_prompt_template = """
You are analyzing a customer review for a vacation rental property. Please analyze the sentiment for each aspect mentioned in the review.

Review: "{review_text}"

For each of the following aspects, provide:
1. Whether the aspect is mentioned (yes/no)
2. The sentiment (positive/negative/neutral) if mentioned
3. A confidence score (0-1)
4. Key phrases that relate to this aspect

Aspects to analyze:
- cleanliness: How clean and tidy the property was
- location: The location and accessibility of the property
- communication: Host communication and responsiveness
- amenities: Facilities like WiFi, kitchen, parking, etc.
- value: Price and value for money
- comfort: Comfort, space, noise levels, etc.
- check_in: Check-in process and instructions
- accuracy: How well the property matched the description

Respond in JSON format:
{{
    "cleanliness": {{"mentioned": true/false, "sentiment": "positive/negative/neutral", "confidence": 0.0-1.0, "phrases": ["phrase1", "phrase2"]}},
    "location": {{"mentioned": true/false, "sentiment": "positive/negative/neutral", "confidence": 0.0-1.0, "phrases": ["phrase1", "phrase2"]}},
    ...
}}
"""
            
            print(" LLM-based aspect models configured")
        except Exception as e:
            print(f"Warning: Aspect models setup failed: {e}")
    
    def _init_clustering_models(self):
        """Initialize clustering and topic modeling with BERTopic and GPU optimization"""
        try:
            # Text vectorizers
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
            
            # BERTopic for better topic modeling with GPU support
            try:
                # Try GPU-accelerated sentence transformer
                from sentence_transformers import SentenceTransformer
                
                embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                if torch.cuda.is_available():
                    try:
                        embedding_model = embedding_model.to(DEVICE)
                        print(f"✓ Sentence transformer moved to GPU")
                        
                        self.topic_model = BERTopic(
                            embedding_model=embedding_model,
                            min_topic_size=3,
                            nr_topics="auto",
                            calculate_probabilities=True,
                            verbose=True
                        )
                        
                    except Exception as gpu_error:
                        print(f"GPU sentence transformer failed: {gpu_error}")
                        print("Using CPU-based sentence transformer...")
                        
                        # Fallback to CPU
                        self.topic_model = BERTopic(
                            min_topic_size=3,
                            nr_topics="auto",
                            calculate_probabilities=True,
                            verbose=True
                        )
                else:
                    # CPU-only BERTopic
                    self.topic_model = BERTopic(
                        embedding_model=embedding_model,
                        min_topic_size=3,
                        nr_topics="auto",
                        calculate_probabilities=True,
                        verbose=True
                    )
                
            except ImportError:
                print("Sentence transformers not available, using basic BERTopic...")
                self.topic_model = BERTopic(
                    min_topic_size=3,
                    nr_topics="auto",
                    calculate_probabilities=True,
                    verbose=True
                )
            
            # Clustering models (optimized for larger datasets that benefit from GPU)
            self.kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
            self.dbscan = DBSCAN(eps=0.5, min_samples=5)
            
            # Topic modeling (keep LDA as backup) - optimized parameters
            self.lda_model = LatentDirichletAllocation(
                n_components=10,
                random_state=42,
                max_iter=100,
                learning_method='online',  # More memory efficient
                batch_size=128
            )
            
            print("✓ Clustering models initialized with BERTopic")
            
        except Exception as e:
            print(f"Warning: Clustering models setup failed: {e}")
            # Fallback to basic BERTopic without custom embedding model
            try:
                self.topic_model = BERTopic(
                    min_topic_size=3,
                    nr_topics="auto",
                    calculate_probabilities=True,
                    verbose=True
                )
                print("✓ Fallback clustering models initialized")
            except Exception as e2:
                print(f"Warning: Fallback clustering setup also failed: {e2}")

    def monitor_gpu_memory(self):
        """Monitor GPU memory usage"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            cached = torch.cuda.memory_reserved(0) / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"GPU Memory: {allocated:.1f}GB allocated, {cached:.1f}GB cached, {total:.1f}GB total")
            
            # Clear cache if memory usage is high
            if cached / total > 0.8:
                torch.cuda.empty_cache()
                print("✓ GPU cache cleared")

    def optimize_batch_size(self, total_items):
        """Dynamically optimize batch size based on available GPU memory"""
        if not torch.cuda.is_available():
            return min(32, total_items)  # Conservative batch size for CPU
            
        # Get available GPU memory
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        available = total_memory - allocated
        
        # Estimate batch size based on available memory
        # Rough estimate: each review needs ~1MB of GPU memory for processing
        estimated_batch_size = int(available * 1000)  # Convert GB to rough item count
        
        # Clamp to reasonable bounds
        batch_size = max(8, min(estimated_batch_size, 128, total_items))
        print(f"Optimized batch size: {batch_size} (based on {available:.1f}GB available GPU memory)")
        
        return batch_size

    def load_processing_progress(self):
        """Load processing progress from file"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r') as f:
                    progress = json.load(f)
                print(f"Loaded progress: {progress.get('processed_count', 0)} reviews processed")
                return progress
            except Exception as e:
                print(f"Error loading progress file: {e}")
                return {}
        return {}
    
    def save_processing_progress(self, progress):
        """Save processing progress to file"""
        try:
            self.progress_file.parent.mkdir(exist_ok=True)
            with open(self.progress_file, 'w') as f:
                json.dump(progress, f, indent=2, default=str)
        except Exception as e:
            print(f"Error saving progress: {e}")
    
    def wipe_incremental_data(self):
        """Remove all incremental processing data to start fresh"""
        print("Wiping incremental data...")
        
        # Remove progress file
        if self.progress_file.exists():
            self.progress_file.unlink()
            print("  ✓ Removed progress file")
        
        # Remove incremental output file
        if self.incremental_output_file.exists():
            self.incremental_output_file.unlink()
            print("  ✓ Removed incremental output file")
        
        print("Incremental data wiped successfully")
    
    def cleanup_after_consolidation(self):
        """Clean up incremental files after successful consolidation"""
        print("Cleaning up incremental files after consolidation...")
        
        # Keep the progress file but mark as consolidated
        progress = {
            'consolidated': True,
            'consolidated_at': datetime.now().isoformat(),
            'incremental_file_cleaned': True
        }
        self.save_processing_progress(progress)
        
        # Optionally remove the incremental output file since it's now in the main file
        # Uncomment the next lines if you want to remove incremental file after consolidation
        # if self.incremental_output_file.exists():
        #     self.incremental_output_file.unlink()
        #     print("  ✓ Removed incremental output file (consolidated)")
        
        print("Cleanup completed")
    
    def load_existing_results(self):
        """Load existing incremental results"""
        if self.incremental_output_file.exists():
            try:
                df = pd.read_csv(self.incremental_output_file)
                print(f"Loaded {len(df)} existing processed reviews")
                return df
            except Exception as e:
                print(f"Error loading existing results: {e}")
                return pd.DataFrame()
        return pd.DataFrame()
    
    def load_complete_analysis_results(self):
        """Load existing complete analysis results from the main output file"""
        main_output_file = Path(RESULTS_DIR) / "reviews_with_analysis.csv"
        if main_output_file.exists():
            try:
                df = pd.read_csv(main_output_file)
                print(f"Loaded {len(df)} existing complete analysis results")
                return df
            except Exception as e:
                print(f"Error loading complete analysis results: {e}")
                return pd.DataFrame()
        return pd.DataFrame()
    
    def get_all_analyzed_hashes(self):
        """Get set of all hashes that have been fully analyzed"""
        analyzed_hashes = set()
        
        # Check incremental results
        df_incremental = self.load_existing_results()
        if not df_incremental.empty and 'unique_review_hash' in df_incremental.columns:
            analyzed_hashes.update(df_incremental['unique_review_hash'].dropna())
        
        # Check complete analysis results
        df_complete = self.load_complete_analysis_results()
        if not df_complete.empty and 'unique_review_hash' in df_complete.columns:
            analyzed_hashes.update(df_complete['unique_review_hash'].dropna())
        
        print(f"Found {len(analyzed_hashes)} unique hashes with existing analysis")
        return analyzed_hashes
    
    def save_incremental_batch(self, df_batch, is_first_batch=False):
        """Save a batch of processed reviews incrementally"""
        try:
            self.incremental_output_file.parent.mkdir(exist_ok=True)
            
            if is_first_batch or not self.incremental_output_file.exists():
                # First batch or new file
                df_batch.to_csv(self.incremental_output_file, index=False)
                print(f"  ✓ Saved first batch of {len(df_batch)} reviews")
            else:
                # Append to existing file
                df_batch.to_csv(self.incremental_output_file, mode='a', header=False, index=False)
                print(f"  ✓ Appended batch of {len(df_batch)} reviews")
                
        except Exception as e:
            print(f"Error saving incremental batch: {e}")
    
    def create_review_hash(self, df):
        """Create unique hash for reviews based on domain, review_id, channel_reservation_review_id, and reservation_id"""
        
        def hash_row(row):
            # Create a consistent string representation of the key fields
            key_fields = [
                str(row.get('domain', '')),
                str(row.get('review_id', '')),
                str(row.get('channel_reservation_review_id', '')),
                str(row.get('reservation_id', ''))
            ]
            key_string = ','.join(key_fields)
            # Create MD5 hash for uniqueness
            return hashlib.md5(key_string.encode()).hexdigest()
        
        df['unique_review_hash'] = df.apply(hash_row, axis=1)
        return df
    
    def validate_hash_uniqueness(self, df):
        """Validate that the hash system produces unique identifiers"""
        if 'unique_review_hash' not in df.columns:
            df = self.create_review_hash(df)
        
        total_reviews = len(df)
        unique_hashes = df['unique_review_hash'].nunique()
        
        print(f"Hash validation: {total_reviews} reviews, {unique_hashes} unique hashes")
        
        if total_reviews != unique_hashes:
            print("⚠️  WARNING: Hash collision detected!")
            # Find duplicates
            duplicates = df[df.duplicated(subset=['unique_review_hash'], keep=False)]
            print(f"Found {len(duplicates)} duplicate hashes:")
            for hash_val, group in duplicates.groupby('unique_review_hash'):
                print(f"  Hash {hash_val[:8]}... has {len(group)} reviews:")
                for _, row in group.iterrows():
                    key_info = f"{row['domain']},{row['review_id']},{row['channel_reservation_review_id']},{row['reservation_id']}"
                    print(f"    - {key_info}")
            return False
        else:
            print("✅ Hash uniqueness validated - no collisions detected")
            return True
    
    def get_reviews_to_process(self, df_all, force_reprocess=False):
        """Determine which reviews need processing based on unique hash to prevent duplicates"""
        if force_reprocess:
            print("Force reprocessing all reviews")
            df_all = self.create_review_hash(df_all)
            return df_all
        
        # Create unique hashes for all reviews
        df_all = self.create_review_hash(df_all)
        
        # Get all previously analyzed hashes from both incremental and complete results
        analyzed_hashes = self.get_all_analyzed_hashes()
        
        if not analyzed_hashes:
            print("No existing analysis found, processing all reviews")
            print(f"Total reviews to process: {len(df_all)}")
            return df_all
        
        # Filter out already processed reviews
        df_new = df_all[~df_all['unique_review_hash'].isin(analyzed_hashes)].copy()
        
        if len(df_new) == 0:
            print("No new reviews to process - all reviews already analyzed")
            return pd.DataFrame()
        else:
            print(f"Found {len(df_new)} new reviews to process (out of {len(df_all)} total)")
            
            # Show some examples of what's being processed
            print("Sample new reviews:")
            for i, row in df_new.head(3).iterrows():
                key_info = f"{row['domain']},{row['review_id']},{row['channel_reservation_review_id']},{row['reservation_id']}"
                print(f"  Hash: {row['unique_review_hash'][:8]}... Key: {key_info}")
            
            return df_new

    def analyze_sentiment_comprehensive(self, df, save_incremental=True):
        """
        Comprehensive sentiment analysis using LLM-based approaches with incremental saving
        GPU-optimized for RTX 5080
        """
        print("Starting comprehensive sentiment analysis...")
        print(f"Processing {len(df)} reviews...")
        
        # Monitor initial GPU state
        self.monitor_gpu_memory()
        
        # Optimize batch sizes based on available memory
        optimal_batch_size = self.optimize_batch_size(len(df))
        
        results = df.copy()
        
        # Extract star_rating from ratings_map
        print("- Extracting star ratings from ratings_map...")
        results = self._extract_star_rating(results)
        
        # LLM-based analysis (primary approach) with incremental saving
        if self.use_llm:
            print("- Running LLM-based sentiment and aspect analysis...")
            results = self._analyze_llm_sentiment_incremental(results, save_incremental)
        else:
            print("- LLM analysis disabled, using fallback sentiment analysis...")
            results = self._analyze_fallback_sentiment(results)
        
        # Monitor GPU after LLM analysis
        self.monitor_gpu_memory()
        
        # Emotion analysis with GPU acceleration
        if self.emotion_analyzer:
            print("- Running GPU-accelerated emotion analysis...")
            results = self._analyze_emotions(results)
            self.monitor_gpu_memory()
        
        # Create ensemble sentiment score (now based on LLM + emotions)
        print("- Creating ensemble sentiment scores...")
        results = self._create_ensemble_sentiment(results)
        
        print(f"✓ Analysis complete for {len(results)} reviews")
        return results
    
    def _extract_star_rating(self, df):
        """Extract star rating from ratings_map JSON column"""
        def extract_overall(val):
            try:
                if pd.isna(val):
                    return None
                data = json.loads(val)
                # make keys lowercase so we handle 'overall' / 'value' case-insensitively
                data_lower = {k.lower(): v for k, v in data.items()}
                return float(data_lower.get("overall") or data_lower.get("value", 0))
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
        
        df['star_rating'] = df['ratings_map'].apply(extract_overall)
        return df
    
    def _analyze_fallback_sentiment(self, df):
        """Simple fallback sentiment analysis based on star ratings"""
        print("Using fallback sentiment analysis...")
        
        # Initialize LLM columns with defaults
        for aspect in self.aspects:
            df[f'{aspect}_mentioned'] = False
            df[f'{aspect}_sentiment'] = 'neutral'
            df[f'{aspect}_confidence'] = 0.5
            df[f'{aspect}_phrases'] = ''
        
        # Use star ratings as a proxy for sentiment
        df['llm_sentiment_score'] = (df['star_rating'] - 3) / 2  # Normalize to -1 to 1
        df['llm_overall_sentiment'] = df['llm_sentiment_score'].apply(
            lambda x: 'positive' if x > 0.2 else ('negative' if x < -0.2 else 'neutral')
        )
        
        return df
    
    def _analyze_llm_sentiment_incremental(self, df, save_incremental=True):
        """LLM-based sentiment analysis with incremental saving"""
        print("Starting incremental LLM-based analysis...")
        
        # Initialize result columns
        for aspect in self.aspects:
            df[f'{aspect}_mentioned'] = False
            df[f'{aspect}_sentiment'] = 'neutral'
            df[f'{aspect}_confidence'] = 0.0
            df[f'{aspect}_phrases'] = ''
        
        df['llm_overall_sentiment'] = 'neutral'
        df['llm_sentiment_score'] = 0.0
        
        # Test OpenAI connection first
        print("Testing OpenAI connection...")
        try:
            test_response = self.openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": "Say 'test'"}],
                max_tokens=10,
                timeout=15.0
            )
            test_content = test_response.choices[0].message.content
            if test_content and len(test_content.strip()) > 0:
                print(" OpenAI connection test successful")
            else:
                print("OpenAI test returned empty response")
                print("Skipping LLM analysis - using fallback values")
                return df
        except Exception as connection_error:
            print(f"OpenAI connection failed: {connection_error}")
            print("Skipping LLM analysis - using fallback values")
            return df
        
        # Load progress
        progress = self.load_processing_progress()
        processed_count = progress.get('processed_count', 0)
        failed_count = progress.get('failed_count', 0)
        
        # Process reviews in batches
        batch_results = []
        df_reset = df.reset_index(drop=True)
        
        for idx in tqdm(range(len(df_reset)), desc="LLM Analysis", initial=processed_count):
            if idx < processed_count:
                # Skip already processed reviews
                continue
                
            row = df_reset.iloc[idx]
            
            try:
                review_text = str(row['public_review'])
                
                # Skip if review is empty or invalid
                if (pd.isna(row['public_review']) or 
                    len(review_text.strip()) == 0 or 
                    review_text.lower() in ['nan', 'none', 'null']):
                    print(f"Skipping empty/invalid review at index {idx}")
                    processed_count += 1
                    continue
                
                # Limit review length to avoid token limits
                if len(review_text) > 1000:
                    review_text = review_text[:1000] + "..."
                
                # Get review hash for logging
                review_hash = row.get('unique_review_hash', 'unknown')[:8]
                key_info = f"{row.get('domain', '')},{row.get('review_id', '')},{row.get('channel_reservation_review_id', '')},{row.get('reservation_id', '')}"
                
                print(f"Processing review {idx} (hash: {review_hash}, key: {key_info}): {review_text[:50]}...")
                
                # Create improved prompt
                prompt = f'''Analyze this vacation rental review. For each aspect, determine if it's mentioned, the sentiment, and extract relevant phrases.

Review: "{review_text}"

Instructions:
- For each aspect, set "mentioned" to true/false
- Set "sentiment" to "positive", "negative", or "neutral" if mentioned
- Extract all key phrases that relate to the aspect (actual words from the review)
- Only include phrases if the aspect is actually mentioned

Return JSON format:
{{
  "cleanliness": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "location": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "communication": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "amenities": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "value": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "comfort": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "check_in": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "accuracy": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "overall_sentiment": "neutral",
  "overall_score": 0.0
}}'''
                
                # Call OpenAI API with robust error handling
                response_content = None
                max_retries = 3
                
                for attempt in range(max_retries):
                    try:
                        print(f"  Attempt {attempt + 1} for review {idx}...")
                        
                        response = self.openai_client.chat.completions.create(
                            model=OPENAI_MODEL,
                            messages=[
                                {"role": "system", "content": "You are a sentiment analysis expert. Always respond with valid JSON only. No explanations or additional text."},
                                {"role": "user", "content": prompt}
                            ],
                            temperature=0,
                            max_tokens=500,
                            timeout=45.0,
                            seed=42
                        )
                        
                        response_content = response.choices[0].message.content
                        
                        if response_content and len(response_content.strip()) > 0:
                            print(f"   Got response: {response_content[:50]}...")
                            break
                        else:
                            print(f"  Empty response on attempt {attempt + 1}")
                            if attempt < max_retries - 1:
                                time.sleep(2)
                            
                    except Exception as api_error:
                        print(f"  API error on attempt {attempt + 1}: {api_error}")
                        if attempt < max_retries - 1:
                            time.sleep(3)
                        else:
                            failed_count += 1
                            print(f"  All API attempts failed for review {idx}")
                            break
                
                if not response_content or len(response_content.strip()) == 0:
                    print(f"No valid response after {max_retries} attempts for review {idx}")
                    failed_count += 1
                    processed_count += 1
                    continue
                
                # Clean and parse response
                response_content = response_content.strip()
                
                # Remove markdown formatting if present
                if response_content.startswith('```'):
                    lines = response_content.split('\n')
                    clean_lines = [line for line in lines if not line.strip().startswith('```')]
                    response_content = '\n'.join(clean_lines).strip()
                
                # Parse JSON
                result = None
                try:
                    result = json.loads(response_content)
                    print(f"   Successfully parsed JSON")
                    
                except json.JSONDecodeError as json_error:
                    print(f"  JSON parse error: {json_error}")
                    
                    # Try to extract valid JSON from the response
                    start_idx = response_content.find('{')
                    end_idx = response_content.rfind('}')
                    
                    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                        json_part = response_content[start_idx:end_idx+1]
                        try:
                            result = json.loads(json_part)
                            print(f"   Successfully extracted and parsed JSON")
                        except json.JSONDecodeError:
                            failed_count += 1
                            processed_count += 1
                            continue
                    else:
                        failed_count += 1
                        processed_count += 1
                        continue
                
                # Validate and extract results
                if isinstance(result, dict):
                    # Extract aspect information
                    for aspect in self.aspects:
                        if aspect in result and isinstance(result[aspect], dict):
                            try:
                                aspect_data = result[aspect]
                                df_reset.at[idx, f'{aspect}_mentioned'] = bool(aspect_data.get('mentioned', False))
                                df_reset.at[idx, f'{aspect}_sentiment'] = str(aspect_data.get('sentiment', 'neutral'))
                                df_reset.at[idx, f'{aspect}_confidence'] = float(aspect_data.get('confidence', 0.5))
                                
                                # Handle phrases
                                phrases = aspect_data.get('phrases', [])
                                if isinstance(phrases, list) and phrases:
                                    clean_phrases = [str(p).strip() for p in phrases if str(p).strip()]
                                    df_reset.at[idx, f'{aspect}_phrases'] = '; '.join(clean_phrases)
                                else:
                                    df_reset.at[idx, f'{aspect}_phrases'] = ''
                                    
                            except Exception as aspect_error:
                                print(f"    Error processing aspect {aspect}: {aspect_error}")
                    
                    # Calculate overall sentiment from aspects
                    mentioned_sentiments = []
                    for aspect in self.aspects:
                        if df_reset.at[idx, f'{aspect}_mentioned']:
                            sentiment = df_reset.at[idx, f'{aspect}_sentiment']
                            confidence = df_reset.at[idx, f'{aspect}_confidence']
                            if sentiment == 'positive':
                                mentioned_sentiments.append(confidence)
                            elif sentiment == 'negative':
                                mentioned_sentiments.append(-confidence)
                    
                    if mentioned_sentiments:
                        avg_sentiment = np.mean(mentioned_sentiments)
                        df_reset.at[idx, 'llm_sentiment_score'] = avg_sentiment
                        if avg_sentiment > 0.3:
                            df_reset.at[idx, 'llm_overall_sentiment'] = 'positive'
                        elif avg_sentiment < -0.3:
                            df_reset.at[idx, 'llm_overall_sentiment'] = 'negative'
                        else:
                            df_reset.at[idx, 'llm_overall_sentiment'] = 'neutral'
                
                processed_count += 1
                print(f"  ✅ Successfully processed review {idx} (hash: {review_hash})")
                
                # Save batch incrementally
                if save_incremental and processed_count % self.save_batch_size == 0:
                    batch_end = min(processed_count, len(df_reset))
                    batch_start = max(0, batch_end - self.save_batch_size)
                    batch_df = df_reset.iloc[batch_start:batch_end].copy()
                    
                    is_first_batch = (processed_count == self.save_batch_size)
                    self.save_incremental_batch(batch_df, is_first_batch)
                    
                    # Update progress
                    progress = {
                        'processed_count': processed_count,
                        'failed_count': failed_count,
                        'total_count': len(df_reset),
                        'last_updated': datetime.now().isoformat()
                    }
                    self.save_processing_progress(progress)
                    print(f"  📁 Saved progress: {processed_count}/{len(df_reset)} reviews")
                
            except Exception as e:
                failed_count += 1
                processed_count += 1
                print(f"LLM analysis failed for review {idx}: {e}")
                continue
        
        # Save any remaining reviews
        if save_incremental and processed_count % self.save_batch_size != 0:
            remaining_start = (processed_count // self.save_batch_size) * self.save_batch_size
            if remaining_start < len(df_reset):
                batch_df = df_reset.iloc[remaining_start:].copy()
                is_first_batch = (remaining_start == 0)
                self.save_incremental_batch(batch_df, is_first_batch)
        
        # Final progress save
        final_progress = {
            'processed_count': processed_count,
            'failed_count': failed_count,
            'total_count': len(df_reset),
            'completed': True,
            'last_updated': datetime.now().isoformat()
        }
        self.save_processing_progress(final_progress)
        
        print(f"\nIncremental LLM Analysis Summary:")
        print(f"  - Processed: {processed_count}")
        print(f"  - Failed: {failed_count}")
        print(f"  - Total reviews: {len(df_reset)}")
        if processed_count + failed_count > 0:
            print(f"  - Success rate: {(processed_count/(processed_count+failed_count)*100):.1f}%")
        
        return df_reset
    
    def _analyze_llm_sentiment(self, df):
        """LLM-based sentiment and aspect analysis using OpenAI GPT"""
        print("Starting LLM-based analysis...")
        
        # Initialize result columns
        for aspect in self.aspects:
            df[f'{aspect}_mentioned'] = False
            df[f'{aspect}_sentiment'] = 'neutral'
            df[f'{aspect}_confidence'] = 0.0
            df[f'{aspect}_phrases'] = ''
        
        df['llm_overall_sentiment'] = 'neutral'
        df['llm_sentiment_score'] = 0.0
        
        # Test OpenAI connection first
        print("Testing OpenAI connection...")
        try:
            test_response = self.openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": "Say 'test'"}],
                max_tokens=10,
                timeout=15.0
            )
            test_content = test_response.choices[0].message.content
            if test_content and len(test_content.strip()) > 0:
                print(" OpenAI connection test successful")
            else:
                print("OpenAI test returned empty response")
                print("Skipping LLM analysis - using fallback values")
                return df
        except Exception as connection_error:
            print(f"OpenAI connection failed: {connection_error}")
            print("Skipping LLM analysis - using fallback values")
            return df
        
        # Process reviews with enhanced error handling
        processed_count = 0
        failed_count = 0
        
        for idx, row in tqdm(df.iterrows(), desc="LLM Analysis", total=len(df)):
            try:
                review_text = str(row['public_review'])
                
                # Skip if review is empty or invalid
                if (pd.isna(row['public_review']) or 
                    len(review_text.strip()) == 0 or 
                    review_text.lower() in ['nan', 'none', 'null']):
                    print(f"Skipping empty/invalid review at index {idx}")
                    continue
                
                # Limit review length to avoid token limits
                if len(review_text) > 1000:
                    review_text = review_text[:1000] + "..."
                
                print(f"Processing review {idx}: {review_text[:50]}...")
                
                # Create improved prompt with phrase extraction
                prompt = f'''Analyze this vacation rental review. For each aspect, determine if it's mentioned, the sentiment, and extract relevant phrases.

Review: "{review_text}"

Instructions:
- For each aspect, set "mentioned" to true/false
- Set "sentiment" to "positive", "negative", or "neutral" if mentioned
- Extract 1-3 key phrases that relate to the aspect (actual words from the review)
- Only include phrases if the aspect is actually mentioned

Return JSON format:
{{
  "cleanliness": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "location": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "communication": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "amenities": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "value": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "comfort": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "check_in": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "accuracy": {{"mentioned": false, "sentiment": "neutral", "phrases": []}},
  "overall_sentiment": "neutral",
  "overall_score": 0.0
}}'''
                
                # Call OpenAI API with robust error handling
                response_content = None
                max_retries = 3
                
                for attempt in range(max_retries):
                    try:
                        print(f"  Attempt {attempt + 1} for review {idx}...")
                        
                        response = self.openai_client.chat.completions.create(
                            model=OPENAI_MODEL,
                            messages=[
                                {"role": "system", "content": "You are a sentiment analysis expert. Always respond with valid JSON only. No explanations or additional text."},
                                {"role": "user", "content": prompt}
                            ],
                            temperature=0,  # Make responses more deterministic
                            max_tokens=500,  # Reduced to ensure complete responses
                            timeout=45.0,  # Longer timeout
                            seed=42  # Consistent responses
                        )
                        
                        response_content = response.choices[0].message.content
                        
                        if response_content and len(response_content.strip()) > 0:
                            print(f"   Got response: {response_content[:50]}...")
                            break
                        else:
                            print(f"  Empty response on attempt {attempt + 1}")
                            if attempt < max_retries - 1:
                                time.sleep(2)  # Wait before retry
                            
                    except Exception as api_error:
                        print(f"  API error on attempt {attempt + 1}: {api_error}")
                        if attempt < max_retries - 1:
                            time.sleep(3)  # Wait longer before retry
                        else:
                            failed_count += 1
                            print(f"  All API attempts failed for review {idx}")
                            break
                
                if not response_content or len(response_content.strip()) == 0:
                    print(f"No valid response after {max_retries} attempts for review {idx}")
                    failed_count += 1
                    continue
                
                # Clean and parse response
                response_content = response_content.strip()
                
                # Remove markdown formatting if present
                if response_content.startswith('```'):
                    lines = response_content.split('\n')
                    # Remove ```json or ``` lines
                    clean_lines = [line for line in lines if not line.strip().startswith('```')]
                    response_content = '\n'.join(clean_lines).strip()
                
                print(f"  Cleaned response: {response_content[:100]}...")
                
                # Parse JSON with comprehensive error handling
                result = None
                try:
                    result = json.loads(response_content)
                    print(f"   Successfully parsed JSON")
                    
                except json.JSONDecodeError as json_error:
                    print(f"  JSON parse error: {json_error}")
                    print(f"  Problematic content: '{response_content[:200]}...'")
                    
                    # Try to extract valid JSON from the response
                    start_idx = response_content.find('{')
                    end_idx = response_content.rfind('}')
                    
                    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                        json_part = response_content[start_idx:end_idx+1]
                        print(f"  Trying to parse extracted JSON: {json_part[:100]}...")
                        try:
                            result = json.loads(json_part)
                            print(f"   Successfully extracted and parsed JSON")
                        except json.JSONDecodeError as inner_error:
                            print(f"  Failed to parse extracted JSON: {inner_error}")
                            failed_count += 1
                            continue
                    else:
                        print(f"  No valid JSON structure found in response")
                        failed_count += 1
                        continue
                
                # Validate result structure
                if not isinstance(result, dict):
                    print(f"  Response is not a dictionary: {type(result)}")
                    failed_count += 1
                    continue
                
                # Check if we have the expected aspect structure
                valid_aspects = 0
                for aspect in self.aspects:
                    if aspect in result and isinstance(result[aspect], dict):
                        valid_aspects += 1
                
                if valid_aspects == 0:
                    print(f"  No valid aspects found in response")
                    failed_count += 1
                    continue
                
                processed_count += 1
                print(f"  ✅ Successfully processed review {idx} with {valid_aspects} aspects")
                
                # Extract aspect information with validation
                for aspect in self.aspects:
                    if aspect in result and isinstance(result[aspect], dict):
                        try:
                            aspect_data = result[aspect]
                            df.at[idx, f'{aspect}_mentioned'] = bool(aspect_data.get('mentioned', False))
                            df.at[idx, f'{aspect}_sentiment'] = str(aspect_data.get('sentiment', 'neutral'))
                            df.at[idx, f'{aspect}_confidence'] = float(aspect_data.get('confidence', 0.5))  # Default confidence
                            
                            # Handle phrases - convert list to string
                            phrases = aspect_data.get('phrases', [])
                            if isinstance(phrases, list) and phrases:
                                # Filter out empty phrases and join with semicolon
                                clean_phrases = [str(p).strip() for p in phrases if str(p).strip()]
                                df.at[idx, f'{aspect}_phrases'] = '; '.join(clean_phrases)
                            else:
                                df.at[idx, f'{aspect}_phrases'] = ''
                                
                        except Exception as aspect_error:
                            print(f"    Error processing aspect {aspect}: {aspect_error}")
                            # Set safe defaults
                            df.at[idx, f'{aspect}_mentioned'] = False
                            df.at[idx, f'{aspect}_sentiment'] = 'neutral'
                            df.at[idx, f'{aspect}_confidence'] = 0.0
                            df.at[idx, f'{aspect}_phrases'] = ''
                
                # Calculate overall sentiment from aspects
                mentioned_sentiments = []
                for aspect in self.aspects:
                    if df.at[idx, f'{aspect}_mentioned']:
                        sentiment = df.at[idx, f'{aspect}_sentiment']
                        confidence = df.at[idx, f'{aspect}_confidence']
                        if sentiment == 'positive':
                            mentioned_sentiments.append(confidence)
                        elif sentiment == 'negative':
                            mentioned_sentiments.append(-confidence)
                        # neutral contributes 0
                
                if mentioned_sentiments:
                    avg_sentiment = np.mean(mentioned_sentiments)
                    df.at[idx, 'llm_sentiment_score'] = avg_sentiment
                    if avg_sentiment > 0.3:
                        df.at[idx, 'llm_overall_sentiment'] = 'positive'
                    elif avg_sentiment < -0.3:
                        df.at[idx, 'llm_overall_sentiment'] = 'negative'
                    else:
                        df.at[idx, 'llm_overall_sentiment'] = 'neutral'
                        
            except Exception as e:
                failed_count += 1
                print(f"LLM analysis failed for review {idx}: {e}")
                
                # Log more details for debugging
                error_type = type(e).__name__
                if 'JSONDecodeError' in error_type:
                    print(f"   JSON parsing failed - likely empty response from OpenAI")
                elif 'RateLimit' in error_type:
                    print(f"   Rate limit hit, waiting before continuing...")
                    time.sleep(60)
                elif 'timeout' in str(e).lower():
                    print(f"   Request timeout - network or API issue")
                else:
                    print(f"   Unexpected error type: {error_type}")
                
                continue
        
        print(f"\nLLM Analysis Summary:")
        print(f"  - Processed: {processed_count}")
        print(f"  - Failed: {failed_count}")
        print(f"  - Total reviews: {len(df)}")
        if processed_count + failed_count > 0:
            print(f"  - Success rate: {(processed_count/(processed_count+failed_count)*100):.1f}%")
        
        return df
    
    def test_llm_single_review(self, review_text):
        """Test LLM analysis on a single review for debugging"""
        try:
            print(f"Testing review: {review_text[:100]}...")
            
            if not self.use_llm:
                print("LLM not available")
                return None
            
            prompt = self.aspect_prompt_template.format(review_text=review_text)
            
            response = self.openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert at analyzing customer sentiment in vacation rental reviews. You must respond with valid JSON. Do not include any explanatory text, only the JSON response."},
                    {"role": "user", "content": prompt}
                ],
                temperature=OPENAI_TEMPERATURE,
                max_tokens=OPENAI_MAX_TOKENS
            )
            
            response_content = response.choices[0].message.content.strip()
            print(f"Raw response: {response_content}")
            
            # Clean the response
            if response_content.startswith('```json'):
                response_content = response_content.replace('```json', '').replace('```', '').strip()
            elif response_content.startswith('```'):
                response_content = response_content.replace('```', '').strip()
            
            print(f"Cleaned response: {response_content}")
            
            result = json.loads(response_content)
            print(f"Parsed JSON: {result}")
            
            return result
            
        except Exception as e:
            print(f"Test failed: {e}")
            return None
    

    
    def _analyze_emotions(self, df):
        """GPU-optimized emotion analysis with dynamic batching"""
        try:
            emotions = []
            
            # Use optimized batch size based on GPU memory
            batch_size = self.optimize_batch_size(len(df))
            # For emotion analysis, use smaller batches to avoid memory issues
            batch_size = min(batch_size, 32)
            
            print(f"Processing emotions in batches of {batch_size}")
            
            for i in tqdm(range(0, len(df), batch_size), desc="GPU Emotion Analysis"):
                batch = df['public_review'].iloc[i:i+batch_size].tolist()
                batch_texts = [str(text)[:512] for text in batch]
                
                try:
                    # Process batch on GPU
                    predictions = self.emotion_analyzer(batch_texts)
                    emotions.extend(predictions)
                    
                    # Clear GPU cache periodically
                    if i % (batch_size * 4) == 0:
                        torch.cuda.empty_cache()
                        
                except Exception as e:
                    print(f"Emotion batch failed: {e}")
                    for _ in batch_texts:
                        emotions.append([{'label': 'neutral', 'score': 0.5}])
            
            # Extract dominant emotion and confidence
            df['primary_emotion'] = [max(pred, key=lambda x: x['score'])['label'] for pred in emotions]
            df['emotion_confidence'] = [max(pred, key=lambda x: x['score'])['score'] for pred in emotions]
            
            # Extract all emotion scores
            emotion_labels = ['joy', 'anger', 'fear', 'sadness', 'surprise', 'disgust', 'neutral']
            for emotion in emotion_labels:
                df[f'emotion_{emotion}'] = [
                    next((score['score'] for score in pred if score['label'] == emotion), 0.0)
                    for pred in emotions
                ]
            
            print(f"✓ Emotion analysis completed for {len(df)} reviews")
                
        except Exception as e:
            print(f"Emotion analysis failed: {e}")
            df['primary_emotion'] = 'neutral'
            df['emotion_confidence'] = 0.5
        
        return df
    
    def _create_ensemble_sentiment(self, df):
        """Create ensemble sentiment scores from LLM and emotion analysis"""
        scores = []
        
        for _, row in df.iterrows():
            # Primary score from LLM
            llm_score = row.get('llm_sentiment_score', 0.0)
            
            # Secondary score from emotions if available
            emotion_adjustment = 0.0
            if 'primary_emotion' in df.columns:
                primary_emotion = row.get('primary_emotion', 'neutral')
                emotion_confidence = row.get('emotion_confidence', 0.0)
                
                # Adjust based on emotion
                if primary_emotion == 'joy' and emotion_confidence > 0.7:
                    emotion_adjustment = 0.2
                elif primary_emotion in ['anger', 'sadness', 'disgust'] and emotion_confidence > 0.7:
                    emotion_adjustment = -0.2
                elif primary_emotion == 'surprise' and emotion_confidence > 0.7:
                    emotion_adjustment = 0.1
            
            # Star rating as tertiary signal (normalized)
            star_score = (row.get('star_rating', 3.0) - 3) / 2
            
            # Ensemble with weights
            if self.use_llm and 'llm_sentiment_score' in df.columns:
                # LLM gets highest weight when available
                ensemble_score = (
                    0.7 * llm_score +
                    0.2 * star_score +
                    0.1 * emotion_adjustment
                )
            else:
                # Fallback to star rating + emotions
                ensemble_score = (
                    0.8 * star_score +
                    0.2 * emotion_adjustment
                )
            
            # Clamp to valid range
            ensemble_score = max(-1.0, min(1.0, ensemble_score))
            scores.append(ensemble_score)
        
        df['ensemble_sentiment_score'] = scores
        df['ensemble_sentiment'] = df['ensemble_sentiment_score'].apply(
            lambda x: 'positive' if x > 0.1 else ('negative' if x < -0.1 else 'neutral')
        )
        
        return df

    def detect_rating_discrepancies(self, df):
        """Detect discrepancies between text sentiment and star ratings"""
        print("Detecting rating-sentiment discrepancies...")
        
        # Normalize star ratings to -1 to 1 scale (assuming 1-5 star system)
        df['normalized_rating'] = (df['star_rating'] - 3) / 2
        
        # Calculate discrepancy
        df['sentiment_rating_discrepancy'] = abs(
            df['ensemble_sentiment_score'] - df['normalized_rating']
        )
        
        # Flag potential anomalies (high discrepancy)
        threshold = df['sentiment_rating_discrepancy'].quantile(0.9)
        df['potential_rating_fraud'] = df['sentiment_rating_discrepancy'] > threshold
        
        return df

    def cluster_reviews(self, df):
        """Cluster reviews for topic discovery using BERTopic"""
        print("Clustering reviews and discovering topics with BERTopic...")
        
        # Prepare text for clustering
        texts = df['public_review'].fillna('').astype(str).tolist()
        
        # Filter out very short texts
        valid_texts = [text for text in texts if len(text.strip()) > 10]
        
        if len(valid_texts) < 3:
            print("Not enough valid texts for topic modeling, using fallback")
            df['topic_cluster'] = 0
            df['dominant_topic'] = 0
            self.topic_words = {0: ['general', 'review', 'stay']}
            return df
        
        try:
            # BERTopic clustering
            topics, probabilities = self.topic_model.fit_transform(texts)
            df['topic_cluster'] = topics
            
            # Get topic information
            topic_info = self.topic_model.get_topic_info()
            print(f"BERTopic found {len(topic_info)} topics")
            
            # Extract topic words for each topic
            self.topic_words = {}
            for topic_id in topic_info['Topic'].unique():
                if topic_id >= 0:  # Exclude outlier topic (-1)
                    topic_words = self.topic_model.get_topic(topic_id)
                    if topic_words:
                        self.topic_words[topic_id] = [word for word, _ in topic_words[:10]]
                    else:
                        self.topic_words[topic_id] = ['topic']
            
            # Map BERTopic results to dominant_topic (for backward compatibility)
            df['dominant_topic'] = df['topic_cluster'].apply(lambda x: max(0, x))
            
            # Still do TF-IDF for other analysis
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            
            # Add 2D representation for visualization
            from sklearn.manifold import TSNE
            if len(texts) > 10:
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, len(texts)-1))
                embeddings_2d = tsne.fit_transform(tfidf_matrix.toarray())
                df['umap_x'] = embeddings_2d[:, 0]
                df['umap_y'] = embeddings_2d[:, 1]
            else:
                df['umap_x'] = 0
                df['umap_y'] = 0
                
        except Exception as e:
            print(f"BERTopic clustering failed: {e}")
            print("Falling back to simple clustering...")
            
            # Fallback to basic TF-IDF + K-means
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            
            # Simple K-means clustering
            n_clusters = min(5, len(texts) // 2)  # Ensure reasonable cluster count
            if n_clusters > 1:
                kmeans = KMeans(n_clusters=n_clusters, random_state=42)
                cluster_labels = kmeans.fit_predict(tfidf_matrix.toarray())
                df['topic_cluster'] = cluster_labels
            else:
                df['topic_cluster'] = 0
            
            df['dominant_topic'] = df['topic_cluster']
            df['umap_x'] = 0
            df['umap_y'] = 0
            
            # Extract basic topic words using TF-IDF + LDA fallback
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            self.topic_words = {}
            
            try:
                # Try LDA topic modeling as fallback
                if hasattr(self, 'lda_model') and self.lda_model is not None:
                    lda_topics = self.lda_model.fit_transform(tfidf_matrix)
                    for topic_idx, topic in enumerate(self.lda_model.components_):
                        top_words_idx = topic.argsort()[-10:][::-1]
                        top_words = [feature_names[i] for i in top_words_idx]
                        self.topic_words[topic_idx] = top_words
                    print(f"Generated {len(self.topic_words)} topics using LDA fallback")
                else:
                    # Initialize LDA if not available
                    from sklearn.decomposition import LatentDirichletAllocation
                    n_topics = min(3, max(2, len(texts) // 20))
                    lda_model = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
                    lda_model.fit(tfidf_matrix)
                    
                    for topic_idx, topic in enumerate(lda_model.components_):
                        top_words_idx = topic.argsort()[-10:][::-1]
                        top_words = [feature_names[i] for i in top_words_idx]
                        self.topic_words[topic_idx] = top_words
                    print(f"Generated {len(self.topic_words)} topics using new LDA model")
                    
            except Exception as lda_error:
                print(f"LDA fallback also failed: {lda_error}")
                # Final fallback - use simple TF-IDF top terms
                if len(feature_names) > 0:
                    mean_scores = tfidf_matrix.mean(axis=0).A1
                    top_indices = mean_scores.argsort()[-10:][::-1]
                    top_words = [feature_names[i] for i in top_indices if mean_scores[i] > 0]
                    
                    # Split into 2-3 topics based on word characteristics
                    mid_point = len(top_words) // 2
                    self.topic_words = {
                        0: top_words[:mid_point] if len(top_words) > 1 else ['general', 'review'],
                        1: top_words[mid_point:] if len(top_words) > 1 else ['stay', 'place']
                    }
                    print(f"Generated {len(self.topic_words)} topics using TF-IDF top terms")
                else:
                    # Absolute fallback
                    self.topic_words = {
                        0: ['general', 'review', 'stay', 'place', 'good'],
                        1: ['nice', 'clean', 'location', 'great', 'amazing']
                    }
                    print("Using absolute fallback topic words")
            
            # Ensure we always have topic words
            if not self.topic_words:
                self.topic_words = {
                    0: ['general', 'review', 'stay', 'place', 'good'],
                    1: ['nice', 'clean', 'location', 'great', 'amazing']
                }
                print("Applied emergency fallback topic words")
        
        return df

    def force_topic_modeling_regeneration(self, df):
        """Force regeneration of topic modeling regardless of existing data"""
        print("Forcing topic modeling regeneration...")
        
        # Clear existing topic words
        self.topic_words = {}
        
        # Run clustering which will regenerate topic words
        df = self.cluster_reviews(df)
        
        # If still no topic words, force generate them
        if not self.topic_words:
            print("Clustering didn't generate topic words, creating from scratch...")
            
            # Prepare text for analysis
            texts = df['public_review'].fillna('').astype(str).tolist()
            valid_texts = [text for text in texts if len(text.strip()) > 10]
            
            if len(valid_texts) >= 3:
                try:
                    from sklearn.feature_extraction.text import TfidfVectorizer
                    from sklearn.decomposition import LatentDirichletAllocation
                    
                    # TF-IDF vectorization
                    vectorizer = TfidfVectorizer(
                        max_features=100,
                        stop_words='english',
                        min_df=2,
                        max_df=0.8,
                        ngram_range=(1, 2)
                    )
                    tfidf_matrix = vectorizer.fit_transform(valid_texts)
                    
                    # LDA topic modeling
                    n_topics = min(5, max(2, len(valid_texts) // 15))
                    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
                    lda.fit(tfidf_matrix)
                    
                    # Extract topic words
                    feature_names = vectorizer.get_feature_names_out()
                    self.topic_words = {}
                    
                    for topic_idx, topic in enumerate(lda.components_):
                        top_words_idx = topic.argsort()[-15:][::-1]
                        top_words = [feature_names[i] for i in top_words_idx if topic[i] > 0.001]
                        if len(top_words) > 0:
                            self.topic_words[topic_idx] = top_words[:12]  # Top 12 words per topic
                        else:
                            self.topic_words[topic_idx] = ['general', 'review', 'topic']
                    
                    print(f"Force-generated {len(self.topic_words)} topics from {len(valid_texts)} reviews")
                    
                except Exception as e:
                    print(f"Force generation failed: {e}")
                    # Absolute fallback
                    self.topic_words = {
                        0: ['stay', 'place', 'clean', 'location', 'great', 'nice', 'good', 'beautiful', 'perfect', 'amazing'],
                        1: ['beach', 'water', 'pool', 'ocean', 'view', 'walk', 'close', 'minutes', 'access', 'area'],
                        2: ['house', 'home', 'property', 'space', 'room', 'comfortable', 'quiet', 'peaceful', 'relaxing', 'cozy']
                    }
                    print("Applied comprehensive fallback topic words")
            else:
                # Not enough data - use predefined topics
                self.topic_words = {
                    0: ['stay', 'place', 'clean', 'location', 'great', 'nice', 'good', 'beautiful', 'perfect', 'amazing'],
                    1: ['beach', 'water', 'pool', 'ocean', 'view', 'walk', 'close', 'minutes', 'access', 'area'],
                    2: ['house', 'home', 'property', 'space', 'room', 'comfortable', 'quiet', 'peaceful', 'relaxing', 'cozy']
                }
                print("Used predefined topic words due to insufficient data")
        
        print(f"Topic modeling regeneration complete: {len(self.topic_words)} topics")
        return df

    def detect_anomalies(self, df):
        """Detect anomalous reviews (potential fake reviews)"""
        print("Detecting review anomalies...")
        
        # Create review length feature
        df['public_review_length'] = df['public_review'].str.len()
        
        # Features for anomaly detection (updated to work without TextBlob)
        features = [
            'public_review_length',
            'ensemble_sentiment_score',
            'star_rating'
        ]
        
        # Add emotion confidence if available
        if 'emotion_confidence' in df.columns:
            features.append('emotion_confidence')
        
        # Add sentiment rating discrepancy if it exists
        if 'sentiment_rating_discrepancy' in df.columns:
            features.append('sentiment_rating_discrepancy')
        
        # Prepare feature matrix
        feature_matrix = df[features].fillna(0)
        scaler = StandardScaler()
        feature_matrix_scaled = scaler.fit_transform(feature_matrix)
        
        # Isolation Forest for anomaly detection
        iso_forest = IForest(contamination=0.1, random_state=42)
        anomaly_labels = iso_forest.fit_predict(feature_matrix_scaled)
        
        df['is_anomaly'] = anomaly_labels == -1
        df['anomaly_score'] = iso_forest.decision_function(feature_matrix_scaled)
        
        return df

    def analyze_temporal_trends(self, df):
        """Analyze sentiment trends over time"""
        print("Analyzing temporal sentiment trends...")
        
        # Ensure date column is datetime - use submitted_at from new schema
        df['review_date'] = pd.to_datetime(df['submitted_at'])
        
        # Create time-based aggregations
        daily_sentiment = df.groupby(df['review_date'].dt.date).agg({
            'ensemble_sentiment_score': 'mean',
            'star_rating': 'mean',
            'review_id': 'count'
        }).reset_index()
        daily_sentiment.columns = ['date', 'avg_sentiment', 'avg_rating', 'review_count']
        
        # Weekly aggregation
        weekly_sentiment = df.groupby(df['review_date'].dt.to_period('W')).agg({
            'ensemble_sentiment_score': 'mean',
            'star_rating': 'mean',
            'review_id': 'count'
        }).reset_index()
        
        # Monthly aggregation
        monthly_sentiment = df.groupby(df['review_date'].dt.to_period('M')).agg({
            'ensemble_sentiment_score': 'mean',
            'star_rating': 'mean',
            'review_id': 'count'
        }).reset_index()
        
        return daily_sentiment, weekly_sentiment, monthly_sentiment

    def create_reviewer_personas(self, df):
        """Cluster reviewers by writing style and sentiment patterns"""
        print("Creating reviewer personas...")
        
        # Aggregate reviewer characteristics using reviewer_id
        reviewer_features = df.groupby('reviewer_id').agg({
            'star_rating': ['mean', 'std', 'count'],
            'ensemble_sentiment_score': ['mean', 'std'],
            'public_review_length': 'mean',
            'emotion_confidence': 'mean',
            'primary_emotion': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'neutral'
        }).reset_index()
        
        # Flatten column names
        reviewer_features.columns = [
            'reviewer_id', 'avg_rating', 'rating_std', 'review_count',
            'avg_sentiment', 'sentiment_std', 'avg_length',
            'avg_emotion_conf', 'dominant_emotion'
        ]
        
        # Fill NaN values
        reviewer_features = reviewer_features.fillna(0)
        
        # Prepare features for clustering
        clustering_features = [
            'avg_rating', 'rating_std', 'avg_sentiment', 'sentiment_std',
            'avg_length', 'avg_emotion_conf'
        ]
        
        feature_matrix = reviewer_features[clustering_features]
        scaler = StandardScaler()
        feature_matrix_scaled = scaler.fit_transform(feature_matrix)
        
        # Cluster reviewers
        persona_clusters = KMeans(n_clusters=5, random_state=42)
        reviewer_features['reviewer_persona'] = persona_clusters.fit_predict(feature_matrix_scaled)
        
        # Define persona names based on characteristics
        persona_names = {
            0: 'Critical Analyst',
            1: 'Positive Enthusiast', 
            2: 'Balanced Reviewer',
            3: 'Brief Commenter',
            4: 'Detailed Critic'
        }
        
        reviewer_features['persona_name'] = reviewer_features['reviewer_persona'].map(persona_names)
        
        return reviewer_features

    def validate_analysis_integrity(self, df):
        """Validate that the analysis results maintain data integrity"""
        print("Validating analysis integrity...")
        
        # Check for required columns
        required_columns = ['unique_review_hash', 'domain', 'review_id']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"⚠️  WARNING: Missing required columns: {missing_columns}")
            return False
        
        # Check for null hashes
        null_hashes = df['unique_review_hash'].isnull().sum()
        if null_hashes > 0:
            print(f"⚠️  WARNING: Found {null_hashes} null hashes")
            return False
        
        # Check hash uniqueness
        total_rows = len(df)
        unique_hashes = df['unique_review_hash'].nunique()
        
        if total_rows != unique_hashes:
            print(f"⚠️  WARNING: Hash collision detected! {total_rows} rows, {unique_hashes} unique hashes")
            return False
        
        # Check for analysis completeness (if LLM columns exist)
        llm_columns = [col for col in df.columns if col.startswith(('llm_', 'ensemble_'))]
        if llm_columns:
            null_analysis = df[llm_columns].isnull().all(axis=1).sum()
            if null_analysis > 0:
                print(f"⚠️  WARNING: Found {null_analysis} rows with incomplete analysis")
        
        print(f"✅ Analysis integrity validated: {total_rows} rows, {unique_hashes} unique hashes")
        return True

    def get_all_analyzed_data(self):
        """Get all analyzed data combining incremental and complete results"""
        # Try to load from main complete results first
        df_complete = self.load_complete_analysis_results()
        
        if not df_complete.empty:
            print(f"Using complete analysis results: {len(df_complete)} reviews")
            return df_complete
        
        # Fallback to incremental results
        df_incremental = self.load_existing_results()
        if not df_incremental.empty:
            print(f"Using incremental analysis results: {len(df_incremental)} reviews")
            return df_incremental
        
        print("No existing analysis results found")
        return pd.DataFrame()

    def save_analysis_results(self, df, output_dir=None, consolidate_with_existing=True):
        """Save all analysis results with optional consolidation of existing data"""
        output_path = Path(output_dir or RESULTS_DIR)
        output_path.mkdir(exist_ok=True)
        
        main_output_file = output_path / "reviews_with_analysis.csv"
        
        if consolidate_with_existing:
            # Load existing complete analysis results
            df_existing = self.load_complete_analysis_results()
            
            if not df_existing.empty:
                print(f"Consolidating {len(df)} new results with {len(df_existing)} existing results")
                
                # Ensure both dataframes have unique_review_hash
                if 'unique_review_hash' not in df_existing.columns:
                    print("Creating hashes for existing complete results...")
                    df_existing = self.create_review_hash(df_existing)
                
                if 'unique_review_hash' not in df.columns:
                    df = self.create_review_hash(df)
                
                # Get existing hashes to avoid duplicates
                existing_hashes = set(df_existing['unique_review_hash'].dropna())
                new_hashes = set(df['unique_review_hash'].dropna())
                
                # Filter out any duplicates from new data
                df_new_unique = df[~df['unique_review_hash'].isin(existing_hashes)].copy()
                
                # Combine dataframes
                if len(df_new_unique) > 0:
                    # Ensure columns match between old and new data
                    common_columns = list(set(df_existing.columns) & set(df_new_unique.columns))
                    df_existing_subset = df_existing[common_columns]
                    df_new_subset = df_new_unique[common_columns]
                    
                    df_consolidated = pd.concat([df_existing_subset, df_new_subset], 
                                              ignore_index=True, sort=False)
                    
                    print(f"Consolidated {len(df_consolidated)} total results ({len(df_new_unique)} new)")
                else:
                    df_consolidated = df_existing
                    print("No new unique results to add")
            else:
                print("No existing results found, saving new results")
                df_consolidated = df.copy()
                if 'unique_review_hash' not in df_consolidated.columns:
                    df_consolidated = self.create_review_hash(df_consolidated)
        else:
            # Just save the current results without consolidation
            df_consolidated = df.copy()
            if 'unique_review_hash' not in df_consolidated.columns:
                df_consolidated = self.create_review_hash(df_consolidated)
        
        # Save consolidated main dataset
        df_consolidated.to_csv(main_output_file, index=False)
        print(f"Saved {len(df_consolidated)} results to {main_output_file}")
        
        # Ensure topic words are always generated and saved
        if not hasattr(self, 'topic_words') or not self.topic_words:
            print("Topic words not found or empty, generating from current data...")
            # Try to regenerate topic words from the consolidated data
            try:
                texts = df_consolidated['public_review'].fillna('').astype(str).tolist()
                valid_texts = [text for text in texts if len(text.strip()) > 10]
                
                if len(valid_texts) >= 3:
                    # Quick topic modeling using TF-IDF + LDA
                    from sklearn.feature_extraction.text import TfidfVectorizer
                    from sklearn.decomposition import LatentDirichletAllocation
                    
                    tfidf_vectorizer = TfidfVectorizer(max_features=100, stop_words='english', min_df=2, max_df=0.8)
                    tfidf_matrix = tfidf_vectorizer.fit_transform(valid_texts)
                    
                    # LDA topic modeling
                    n_topics = min(5, len(valid_texts) // 10)  # Reasonable number of topics
                    if n_topics < 2:
                        n_topics = 2
                    
                    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
                    lda.fit(tfidf_matrix)
                    
                    # Extract topic words
                    feature_names = tfidf_vectorizer.get_feature_names_out()
                    self.topic_words = {}
                    for topic_idx, topic in enumerate(lda.components_):
                        top_words_idx = topic.argsort()[-10:][::-1]
                        top_words = [feature_names[i] for i in top_words_idx]
                        self.topic_words[topic_idx] = top_words
                    
                    print(f"Generated {len(self.topic_words)} topics from {len(valid_texts)} reviews")
                else:
                    # Fallback topic words
                    self.topic_words = {
                        0: ['stay', 'place', 'clean', 'location', 'great', 'nice', 'good', 'beautiful', 'perfect', 'amazing'],
                        1: ['beach', 'water', 'pool', 'ocean', 'view', 'walk', 'close', 'minutes', 'access', 'area']
                    }
                    print("Using fallback topic words due to insufficient data")
            except Exception as e:
                print(f"Failed to generate topic words: {e}")
                # Final fallback
                self.topic_words = {
                    0: ['stay', 'place', 'clean', 'location', 'great', 'nice', 'good', 'beautiful', 'perfect', 'amazing'],
                    1: ['beach', 'water', 'pool', 'ocean', 'view', 'walk', 'close', 'minutes', 'access', 'area']
                }
                print("Using default fallback topic words")
        
        # Save topic words (now guaranteed to exist)
        if hasattr(self, 'topic_words') and self.topic_words:
            # Convert numpy int64 keys to strings for JSON serialization
            topic_words_serializable = {str(k): v for k, v in self.topic_words.items()}
            with open(output_path / "topic_words.json", 'w') as f:
                json.dump(topic_words_serializable, f, indent=2)
            print(f"Saved topic words for {len(self.topic_words)} topics to topic_words.json")
        else:
            print("Warning: Could not generate or save topic words")
        
        # Save model components
        joblib.dump(self.tfidf_vectorizer, output_path / "tfidf_vectorizer.pkl")
        joblib.dump(self.lda_model, output_path / "lda_model.pkl")
        
        print(f"Analysis results saved to {output_path}")
        
        return output_path

    def cleanup_gpu_memory(self):
        """Clean up GPU memory and reset cache"""
        if torch.cuda.is_available():
            print("Cleaning up GPU memory...")
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Get final memory stats
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            cached = torch.cuda.memory_reserved(0) / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            
            print(f"Final GPU Memory: {allocated:.1f}GB allocated, {cached:.1f}GB cached, {total:.1f}GB total")
            print("✓ GPU cleanup complete")

    def __del__(self):
        """Destructor to ensure GPU memory is cleaned up"""
        try:
            self.cleanup_gpu_memory()
        except:
            pass  # Ignore errors during cleanup




# Initialize analyzer
analyzer = AdvancedSentimentAnalyzer()

# Check LLM availability
if analyzer.use_llm:
    print("LLM analysis is enabled")
else:
    print("LLM analysis is disabled - check OpenAI API key")

# Handle data wiping if requested
if WIPE_DATA:
    print("WIPE_DATA=True - Removing all incremental processing data...")
    analyzer.wipe_incremental_data()

# Load data
try:
    df = pd.read_csv("00_data/track_customer_reviews.csv")
    df = df[df['reviewer_role'] == "guest"]
    df_date_filtered = df[df['created_at'] >= ('2025-04-01')]
    
    # Specific domains
    target_domains = ["realjoy_vacations", "village_realty", "vacation_rental_pros", "avada_properties", "meredith_lodging_llc", "southern_vr", "30a_seascapes"]
    df_filtered = df_date_filtered[df_date_filtered['domain'].isin(target_domains)]
    
    print(f"Loaded {len(df_filtered)} reviews from target domains")
    
    # Validate hash uniqueness for data integrity
    analyzer.validate_hash_uniqueness(df_filtered)
    
    # Determine which reviews need processing
    df_to_process = analyzer.get_reviews_to_process(df_filtered, force_reprocess=WIPE_DATA)
    
    if df_to_process.empty:
        print("No new reviews to process. All reviews are up to date.")
        # Load existing results for downstream analysis
        df_all_analyzed = analyzer.get_all_analyzed_data()
        if df_all_analyzed.empty:
            print("No existing analysis results found. Nothing to analyze.")
            exit()
        else:
            print(f"Using {len(df_all_analyzed)} existing analyzed reviews for downstream processing")
            df_limit = df_all_analyzed
    else:
        # Sort by created_at to process newest first
        df_to_process = df_to_process.sort_values('created_at', ascending=False)

        print(f"Processing {len(df_to_process)} new reviews")

        # Debug: Show what reviews we're working with
        print("Sample reviews to process:")
        for i, review in enumerate(df_to_process['public_review'].head(3)):
            print(f"  {i}: {str(review)[:100]}...")
    
except FileNotFoundError:
    print("Error: track_customer_reviews.csv not found. Please run data extraction first.")
    exit()




# Run comprehensive analysis pipeline
if not df_to_process.empty:
    print("\n=== Starting Incremental Analysis Pipeline for New Reviews ===")

    # 1. Comprehensive sentiment analysis with incremental saving
    df_limit = analyzer.analyze_sentiment_comprehensive(df_limit, save_incremental=True)

    # 2. Rating discrepancy detection
    df_limit = analyzer.detect_rating_discrepancies(df_limit)

    # 3. Clustering and topic modeling (forced regeneration)
    df_limit = analyzer.force_topic_modeling_regeneration(df_limit)

    # 4. Anomaly detection
    df_limit = analyzer.detect_anomalies(df_limit)

    print("\n=== Consolidating Results with Existing Data ===")
    
    # 5. Save results with consolidation - this will merge with existing complete results
    output_path = analyzer.save_analysis_results(df_limit, consolidate_with_existing=True)
    
    # 6. Validate the consolidated results
    df_consolidated_check = analyzer.load_complete_analysis_results()
    if not df_consolidated_check.empty:
        analyzer.validate_analysis_integrity(df_consolidated_check)
    
    # 7. Clean up incremental files after successful consolidation
    analyzer.cleanup_after_consolidation()
    
    # 8. Load the consolidated dataset for downstream analysis
    df_all_data = analyzer.get_all_analyzed_data()
    
    print(f"\n=== Running Analysis on Complete Dataset ({len(df_all_data)} reviews) ===")
    
    # 9. Temporal analysis on complete dataset
    daily, weekly, monthly = analyzer.analyze_temporal_trends(df_all_data)

    # 10. Reviewer personas on complete dataset
    personas = analyzer.create_reviewer_personas(df_all_data)

    print("\n=== Incremental Analysis Complete ===")
    print(f"Results saved to: {output_path}")
    print(f"Processed {len(df_limit)} new reviews")
    print(f"Total analyzed reviews: {len(df_all_data)}")
    print(f"Incremental results: {analyzer.incremental_output_file}")
    
    # Use complete dataset for final operations
    df_limit = df_all_data

else:
    print("\n=== No New Reviews - Using Existing Analysis Results ===")
    
    # Load all existing analyzed data
    df_all_data = analyzer.get_all_analyzed_data()
    
    if not df_all_data.empty:
        print(f"Running analysis on {len(df_all_data)} existing analyzed reviews")
        
        # Run analysis steps that can be re-computed on the full dataset
        df_all_data = analyzer.detect_rating_discrepancies(df_all_data)
        df_all_data = analyzer.force_topic_modeling_regeneration(df_all_data)
        df_all_data = analyzer.detect_anomalies(df_all_data)
        
        # Temporal analysis and personas
        daily, weekly, monthly = analyzer.analyze_temporal_trends(df_all_data)
        personas = analyzer.create_reviewer_personas(df_all_data)
        
        # Save updated analysis
        output_path = analyzer.save_analysis_results(df_all_data, consolidate_with_existing=False)
        print(f"Updated complete analysis saved to: {output_path}")
        
        # Use complete dataset for final operations
        df_limit = df_all_data
    else:
        print("No existing analysis data found.")
        df_limit = pd.DataFrame()

print("\n=== Processing Complete ===")
print(f"Total processed reviews available: {len(df_limit) if not df_limit.empty else 0}")

# Clean up GPU memory after processing
print("\n=== GPU Cleanup ===")
analyzer.cleanup_gpu_memory()

# Display final results
if not df_limit.empty:
    # Quick look at final dataset
    try:
        reviews_with_analysis = pd.read_csv("analysis_results/reviews_with_analysis.csv")
        print(f"\nFinal dataset shape: {reviews_with_analysis.shape}")
        
        # Show hash coverage
        if 'unique_review_hash' in reviews_with_analysis.columns:
            unique_hashes = reviews_with_analysis['unique_review_hash'].nunique()
            total_rows = len(reviews_with_analysis)
            print(f"Unique review hashes: {unique_hashes} (total rows: {total_rows})")
        
        from utils.personal import glimpse
        glimpse(reviews_with_analysis)
        print("\nFirst few rows:")
        print(reviews_with_analysis.head())
        
    except FileNotFoundError:
        print("Final results file not found - there may have been an error in processing")
    except Exception as e:
        print(f"Error loading final results: {e}")
else:
    print("No processed data available to display")

# Glimpse at final dataset
try:
    reviews_with_analysis = pd.read_csv("analysis_results/reviews_with_analysis.csv")
    glimpse(reviews_with_analysis)
    reviews_with_analysis.head()
except Exception as e:
    print(f"Could not load final results for display: {e}")


