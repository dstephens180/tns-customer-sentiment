#!/usr/bin/env python3
"""
Setup script for Customer Review Sentiment Analysis System
Handles initial setup, dependency checking, and configuration
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_requirements():
    """Install Python requirements"""
    print("\n📦 Installing Python dependencies...")
    
    requirements_files = ["requirements.txt", "requirements_optional.txt"]
    
    for req_file in requirements_files:
        if Path(req_file).exists():
            print(f"Installing from {req_file}...")
            try:
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", "-r", req_file
                ])
                print(f"✅ {req_file} installed successfully")
            except subprocess.CalledProcessError as e:
                print(f"⚠️ Warning: Some packages from {req_file} failed to install: {e}")
                if req_file == "requirements.txt":
                    return False
        else:
            print(f"⚠️ {req_file} not found, skipping...")
    
    return True

def download_nltk_data():
    """Download required NLTK data"""
    print("\n📚 Downloading NLTK data...")
    
    try:
        import nltk
        
        # Download essential NLTK data
        datasets = [
            'punkt',
            'stopwords', 
            'wordnet',
            'vader_lexicon',
            'averaged_perceptron_tagger'
        ]
        
        for dataset in datasets:
            try:
                nltk.download(dataset, quiet=True)
                print(f"✅ Downloaded {dataset}")
            except Exception as e:
                print(f"⚠️ Failed to download {dataset}: {e}")
        
        return True
        
    except ImportError:
        print("⚠️ NLTK not installed, skipping NLTK data download")
        return False

def setup_directories():
    """Create necessary directories"""
    print("\n📁 Setting up directories...")
    
    directories = [
        "00_data",
        "analysis_results", 
        "analysis_results/visualizations",
        "models_cache",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created {directory}/")
    
    return True

def check_aws_cli():
    """Check if AWS CLI is installed"""
    print("\n☁️ Checking AWS CLI...")
    
    try:
        result = subprocess.run(["aws", "--version"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ AWS CLI found: {result.stdout.strip()}")
            return True
        else:
            print("❌ AWS CLI not found")
            return False
    except FileNotFoundError:
        print("❌ AWS CLI not installed")
        print("💡 Install from: https://aws.amazon.com/cli/")
        return False

def check_git():
    """Check if Git is installed"""
    print("\n🔧 Checking Git...")
    
    try:
        result = subprocess.run(["git", "--version"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Git found: {result.stdout.strip()}")
            return True
        else:
            print("❌ Git not found")
            return False
    except FileNotFoundError:
        print("❌ Git not installed")
        print("💡 Install from: https://git-scm.com/")
        return False

def create_env_template():
    """Create .env template file if it doesn't exist"""
    env_file = Path(".env")
    
    if env_file.exists():
        print("✅ .env file already exists")
        return True
    
    print("\n⚙️ Creating .env template...")
    
    template = """# Database Connection (SSH Tunnel)
SSH_HOST="your-ssh-gateway.com"
SSH_PORT=8022
SSH_USER="your_username"
SSH_PASSWORD="your_password"
SSH_PKEY="/path/to/your/ssh/key.pem"

# Database Connection (Direct)
TRACK_HOST="your-database-host.com"
TRACK_PORT=3306
TRACK_USER="your_db_username"
TRACK_PASSWORD="your_db_password"

# AWS Configuration
AWS_PROFILE="your-aws-profile"
AWS_BUCKET="your-s3-bucket"
AWS_REGION="us-west-2"
AWS_ACCESS_KEY_ID="your-access-key"
AWS_SECRET_ACCESS_KEY="your-secret-key"
AWS_SESSION_TOKEN="your-session-token"

# Optional: OpenAI API for enhanced analysis
# OPENAI_API_KEY="your-openai-key"
# OPENAI_MODEL="gpt-4"

# Optional: Google Sheets integration
# GOOGLE_APPLICATION_CREDENTIALS="path/to/service-account.json"
# GOOGLE_SHEET_ID="your-sheet-id"
"""
    
    try:
        with open(env_file, 'w') as f:
            f.write(template)
        print("✅ Created .env template file")
        print("🔧 Please edit .env with your actual credentials")
        return True
    except Exception as e:
        print(f"❌ Failed to create .env template: {e}")
        return False

def check_system_requirements():
    """Check system requirements"""
    print("\n💻 Checking system requirements...")
    
    # Check memory
    try:
        import psutil
        memory_gb = psutil.virtual_memory().total / (1024**3)
        print(f"📊 System Memory: {memory_gb:.1f} GB")
        
        if memory_gb < 4:
            print("⚠️ Warning: Less than 4GB RAM detected")
            print("💡 Consider using lighter models or processing smaller batches")
        else:
            print("✅ Sufficient memory available")
    except ImportError:
        print("ℹ️ psutil not available, skipping memory check")
    
    # Check platform
    print(f"🖥️ Platform: {platform.system()} {platform.release()}")
    
    return True

def run_basic_test():
    """Run a basic functionality test"""
    print("\n🧪 Running basic functionality test...")
    
    try:
        # Test core imports
        import pandas as pd
        print("✅ pandas import successful")
        
        import numpy as np
        print("✅ numpy import successful")
        
        # Test optional imports
        try:
            import transformers
            print("✅ transformers import successful")
        except ImportError:
            print("⚠️ transformers not available")
        
        try:
            import plotly
            print("✅ plotly import successful")
        except ImportError:
            print("⚠️ plotly not available")
        
        try:
            import streamlit
            print("✅ streamlit import successful")
        except ImportError:
            print("⚠️ streamlit not available")
        
        print("✅ Basic functionality test passed")
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 Customer Review Sentiment Analysis Setup")
    print("=" * 50)
    
    success = True
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check system tools
    git_available = check_git()
    aws_available = check_aws_cli()
    
    # Setup directories
    if not setup_directories():
        success = False
    
    # Install dependencies
    if not install_requirements():
        success = False
    
    # Download NLTK data
    download_nltk_data()
    
    # Create configuration template
    create_env_template()
    
    # Check system requirements
    check_system_requirements()
    
    # Run basic test
    if not run_basic_test():
        success = False
    
    print("\n" + "=" * 50)
    
    if success:
        print("🎉 Setup completed successfully!")
        print("\n📋 Next steps:")
        print("1. Edit .env file with your credentials")
        print("2. Configure AWS CLI: aws configure sso")
        print("3. Test data extraction: python 01_review_data_extract.py")
        print("4. Run full pipeline: python main.py --full")
        print("5. Launch dashboard: streamlit run 03_visualization_dashboard.py")
        
        if not aws_available:
            print("\n⚠️ Warning: AWS CLI not found")
            print("   S3 upload functionality will not work")
        
        if not git_available:
            print("\n⚠️ Warning: Git not found")
            print("   Version control features may not work")
        
    else:
        print("❌ Setup completed with warnings")
        print("Please review the warnings above and fix any issues")
    
    return success

if __name__ == "__main__":
    main()
