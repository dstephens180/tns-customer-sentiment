# Incremental Processing Guide

This guide explains how to use the new incremental processing system for LLM-based sentiment analysis that can handle 100k+ reviews without losing progress on crashes.

## Key Features

✅ **Incremental Processing**: Only processes new reviews based on `created_at` date  
✅ **Batch Saving**: Saves progress every N reviews (configurable)  
✅ **Crash Recovery**: Can resume from where it left off  
✅ **Data Wiping**: Option to start fresh when needed  
✅ **Progress Tracking**: Detailed progress logging and monitoring  

## Configuration

Edit `config.py` to control the behavior:

```python
# Incremental Processing Settings
WIPE_DATA = False  # Set to True to start fresh and remove all progress
SAVE_BATCH_SIZE = 50  # Save progress every N reviews
PROGRESS_FILE = Path("analysis_results/processing_progress.json")
INCREMENTAL_OUTPUT_FILE = Path("analysis_results/reviews_with_analysis_incremental.csv")
```

## Usage

### 1. First Time Setup (or Starting Fresh)

```python
# In config.py
WIPE_DATA = True  # This will remove all existing progress

# Run the analysis
python 02_sentiment_analysis.py
```

This will:
- Remove any existing progress files
- Process all reviews from scratch
- Save results incrementally every 50 reviews (or your configured batch size)

### 2. Incremental Processing (Normal Operation)

```python
# In config.py  
WIPE_DATA = False  # Default setting

# Run the analysis
python 02_sentiment_analysis.py
```

This will:
- Check for existing progress
- Only process reviews newer than the latest processed date
- Continue saving incrementally
- Skip processing if no new reviews found

### 3. Handling Large Datasets (100k+ reviews)

For large datasets, consider these optimizations:

```python
# In config.py - increase batch size for better performance
SAVE_BATCH_SIZE = 200  # Save every 200 reviews instead of 50

# Consider rate limiting to avoid API limits
LLM_BATCH_SIZE = 5  # Process 5 reviews in parallel (be careful with rate limits)
```

## File Structure

The system creates and maintains these files:

```
analysis_results/
├── processing_progress.json          # Progress tracking
├── reviews_with_analysis_incremental.csv  # Incremental results
├── reviews_with_analysis.csv         # Final consolidated results
├── topic_words.json                  # Topic modeling results
├── tfidf_vectorizer.pkl              # Model artifacts
└── lda_model.pkl                     # Model artifacts
```

## Progress Monitoring

### Check Progress File
```python
import json
with open('analysis_results/processing_progress.json', 'r') as f:
    progress = json.load(f)
    
print(f"Processed: {progress['processed_count']}")
print(f"Failed: {progress['failed_count']}")
print(f"Total: {progress['total_count']}")
print(f"Success Rate: {progress['processed_count']/progress['total_count']*100:.1f}%")
```

### Check Incremental Results
```python
import pandas as pd
df = pd.read_csv('analysis_results/reviews_with_analysis_incremental.csv')
print(f"Reviews processed: {len(df)}")
print(f"Latest review date: {pd.to_datetime(df['created_at']).max()}")
```

## Crash Recovery

If the process crashes:

1. **Don't set WIPE_DATA = True** (unless you want to start over)
2. Simply run `python 02_sentiment_analysis.py` again
3. The system will automatically resume from where it left off
4. It reads the progress file and continues from the last saved state

## Example Workflow for 100k Reviews

```bash
# 1. Initial setup
# Set WIPE_DATA = True in config.py
python 02_sentiment_analysis.py

# 2. Monitor progress (in another terminal)
watch -n 30 'tail -5 analysis_results/processing_progress.json'

# 3. If process crashes, simply restart
# Set WIPE_DATA = False in config.py (if not already)
python 02_sentiment_analysis.py

# 4. Check final results
python -c "
import pandas as pd
df = pd.read_csv('analysis_results/reviews_with_analysis_incremental.csv')
print(f'Total processed: {len(df)}')
print(f'LLM columns: {[col for col in df.columns if \"llm_\" in col]}')
"
```

## Performance Considerations

### API Rate Limits
- OpenAI has rate limits (requests per minute/day)
- The system includes retry logic with exponential backoff
- Consider adjusting `LLM_BATCH_SIZE` if you hit rate limits

### Batch Size Tuning
- Smaller batches (25-50): More frequent saves, less loss on crash
- Larger batches (100-200): Better performance, more loss on crash
- For 100k+ reviews, consider batch sizes of 100-200

### Memory Usage
- Each batch is held in memory during processing
- Large batches may use more RAM
- Monitor system memory usage during large runs

## Troubleshooting

### Problem: "No new reviews to process"
**Solution**: This is normal if all reviews are already processed. Check the latest processed date in the incremental output file.

### Problem: Progress file corrupted
**Solution**: Delete the progress file and incremental output file, then set `WIPE_DATA = True` to restart.

### Problem: API rate limit errors
**Solution**: Reduce `LLM_BATCH_SIZE` and ensure you have sufficient API quota.

### Problem: Out of memory errors
**Solution**: Reduce `SAVE_BATCH_SIZE` to process smaller chunks at a time.

## Testing the System

Run the test script to verify setup:

```bash
python test_incremental_processing.py
```

This will show:
- Current configuration
- Existing progress (if any)
- What would be processed on next run
- Usage examples

## Data Safety

The incremental system is designed to be safe:

- ✅ **Never overwrites existing good data** (unless WIPE_DATA=True)
- ✅ **Saves progress frequently** to minimize loss
- ✅ **Validates data** before saving
- ✅ **Handles API failures gracefully**
- ✅ **Creates backups** (incremental + final files)

Always test with a small dataset first before running on 100k+ reviews!
