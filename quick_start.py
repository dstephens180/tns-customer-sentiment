#!/usr/bin/env python3
"""
Quick Start Example for Incremental Processing
"""

from config import WIPE_DATA, SAVE_BATCH_SIZE

print("=== Incremental LLM Processing System ===")
print()

print("CURRENT CONFIGURATION:")
print(f"- WIPE_DATA: {WIPE_DATA}")
print(f"- SAVE_BATCH_SIZE: {SAVE_BATCH_SIZE}")
print()

print("HOW TO USE:")
print()

if WIPE_DATA:
    print("🔄 FRESH START MODE")
    print("Current setting will start processing from scratch")
    print("- Removes any existing progress")
    print("- Processes all reviews")
    print("- Saves progress every 50 reviews")
    print()
    print("TO RUN:")
    print("python 02_sentiment_analysis.py")
else:
    print("⚡ INCREMENTAL MODE")
    print("Current setting will only process new reviews")
    print("- Loads existing progress")
    print("- Only processes reviews newer than last processed date")
    print("- Continues from where you left off")
    print()
    print("TO RUN:")
    print("python 02_sentiment_analysis.py")

print()
print("TO CHANGE MODE:")
print("Edit config.py and change WIPE_DATA setting:")
print("- WIPE_DATA = True   # Start fresh")  
print("- WIPE_DATA = False  # Incremental processing")
print()

print("FOR LARGE DATASETS (100k+ reviews):")
print("Consider increasing batch size in config.py:")
print("- SAVE_BATCH_SIZE = 200  # Save every 200 reviews")
print()

print("MONITORING PROGRESS:")
print("- Progress file: analysis_results/processing_progress.json")
print("- Results file: analysis_results/reviews_with_analysis_incremental.csv")
print()

print("The system is ready to process your reviews!")
