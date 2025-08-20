#!/usr/bin/env python3
"""
Test script to verify the sentiment analysis environment is set up correctly.
"""

import sys
import traceback
from pathlib import Path

def test_basic_imports():
    """Test basic Python package imports."""
    print("🧪 Testing basic package imports...")
    
    packages = [
        ('pandas', 'pd'),
        ('numpy', 'np'),
        ('streamlit', 'st'),
        ('transformers', None),
        ('torch', None),
        ('sklearn', None),
        ('textblob', None),
        ('vaderSentiment', None),
        ('plotly', None),
        ('folium', None),
        ('boto3', None),
    ]
    
    for package, alias in packages:
        try:
            if alias:
                exec(f"import {package} as {alias}")
            else:
                exec(f"import {package}")
            print(f"  ✅ {package}")
        except ImportError as e:
            print(f"  ❌ {package}: {e}")
            return False
    
    return True

def test_sentiment_models():
    """Test that sentiment analysis models can be loaded."""
    print("\n🧪 Testing sentiment analysis models...")
    
    try:
        from textblob import TextBlob
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        
        # Test TextBlob
        blob = TextBlob("This is a test sentence.")
        sentiment = blob.sentiment.polarity
        print(f"  ✅ TextBlob: sentiment score = {sentiment}")
        
        # Test VADER
        analyzer = SentimentIntensityAnalyzer()
        scores = analyzer.polarity_scores("This is a test sentence.")
        print(f"  ✅ VADER: compound score = {scores['compound']}")
        
        return True
    except Exception as e:
        print(f"  ❌ Sentiment models: {e}")
        return False

def test_project_structure():
    """Test that project files exist."""
    print("\n🧪 Testing project structure...")
    
    required_files = [
        '01_review_data_extract.py',
        '02_sentiment_analysis.py', 
        '03_visualization_dashboard.py',
        'main.py',
        'requirements.txt',
        'utils/aws_credentials_manager.py',
        'utils/aws_upload.py'
    ]
    
    project_root = Path(__file__).parent
    all_exist = True
    
    for file_path in required_files:
        full_path = project_root / file_path
        if full_path.exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} (missing)")
            all_exist = False
    
    return all_exist

def test_directory_creation():
    """Test that required directories can be created."""
    print("\n🧪 Testing directory creation...")
    
    directories = [
        'logs',
        'models_cache', 
        'analysis_results',
        '00_data'
    ]
    
    project_root = Path(__file__).parent
    
    for dir_name in directories:
        dir_path = project_root / dir_name
        try:
            dir_path.mkdir(exist_ok=True)
            print(f"  ✅ {dir_name}")
        except Exception as e:
            print(f"  ❌ {dir_name}: {e}")
            return False
    
    return True

def main():
    """Run all tests."""
    print("🚀 Customer Sentiment Analysis Environment Test")
    print("=" * 50)
    
    tests = [
        ("Basic Package Imports", test_basic_imports),
        ("Sentiment Models", test_sentiment_models),
        ("Project Structure", test_project_structure),
        ("Directory Creation", test_directory_creation)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ {test_name} failed with error: {e}")
            traceback.print_exc()
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"  {status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 Environment is ready for sentiment analysis!")
        print("\nNext steps:")
        print("  1. Update database connection details in 01_review_data_extract.py")  
        print("  2. Configure AWS credentials for S3 upload")
        print("  3. Run: python main.py --help")
    else:
        print("\n⚠️  Some tests failed. Please address the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
