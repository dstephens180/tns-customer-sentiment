# 🏨 Customer Review Sentiment Analysis System

A comprehensive sentiment analysis tool for customer reviews that goes beyond simple positive/negative classification. This system provides advanced analytics including LLM-powered aspect analysis, emotion detection, anomaly detection, and an interactive dashboard.

## 🚀 Features

### Core Sentiment Analysis
- **Multi-Model Ensemble**: Combines VADER, TextBlob, and LLM-based analysis
- **LLM-Powered Aspect Analysis**: Uses OpenAI GPT models for sophisticated aspect-based sentiment analysis
- **Emotion Classification**: Detects joy, anger, surprise, disappointment, trust beyond basic sentiment
- **Confidence Scoring**: Provides confidence levels for all predictions

### Advanced Analytics
- **Intelligent Aspect-Based Sentiment Analysis (ABSA)**: LLM-powered analysis of specific aspects like cleanliness, location, communication, amenities
- **Topic Evolution Tracking**: Monitors how topics change over time and detects emerging issues
- **Rating Discrepancy Detection**: Identifies mismatches between text sentiment and star ratings
- **Reviewer Persona Clustering**: Groups reviewers by writing style and sentiment patterns
- **Anomaly Detection**: Spots unusual reviews that may be fake or template-based

### Interactive Dashboard
- **Multi-Tab Interface**: Dashboard, Reviews, Sentences, Tags, and Summaries tabs
- **Real-Time Filtering**: Filter by sentiment, rating, topic, date range, and channel
- **Time-Series Visualization**: Temporal sentiment trends and review volume
- **Aspect Analysis**: Detailed breakdown of sentiment by aspect
- **Strengths & Improvements**: Automated identification of top strengths and areas for improvement

## 📁 Project Structure

```
tns-customer-sentiment/
├── 01_review_data_extract.py    # Database extraction with SSH tunneling
├── 02_sentiment_analysis.py     # Core sentiment analysis engine (LLM-powered)
├── dashboard.py                 # Interactive Streamlit dashboard
├── run_dashboard.py            # Dashboard launcher script
├── config.py                   # Configuration settings
├── main.py                     # Pipeline orchestrator
├── requirements.txt            # Python dependencies
├── .env.template              # Environment configuration template
├── utils/                     # Utility modules
│   ├── aws_upload.py          # S3 upload functionality
│   ├── aws_credentials_manager.py # AWS SSO credential management
│   └── __init__.py
├── 00_data/                   # Data directory
├── analysis_results/          # Analysis outputs
├── models_cache/             # Cached ML models
└── README.md                 # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- OpenAI API key (for LLM-powered analysis)
- AWS CLI configured with SSO (optional)
- Database access credentials
- 8GB+ RAM recommended for ML models

### Setup

1. **Clone the repository**

   ```bash
   git clone <repository_url>
   cd tns-customer-sentiment
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment**

   Copy `.env.template` to `.env` and update with your credentials:
   
   ```bash
   cp .env.template .env
   # Edit .env with your OpenAI API key and other credentials
   ```

4. **Set up OpenAI API Key**

   Get your API key from [OpenAI Platform](https://platform.openai.com/api-keys) and add it to your `.env` file:
   
   ```bash
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## 🔧 Configuration

Update the `.env` file with your settings:

```bash
# OpenAI Configuration (Required for LLM analysis)
OPENAI_API_KEY=your_openai_api_key_here

# Database Connection (Optional - for data extraction)
SSH_HOST="your-ssh-gateway.com"
SSH_PORT=8022
SSH_USER="username"
SSH_PASSWORD="password"
SSH_PKEY="/path/to/ssh/key.pem"

TRACK_HOST="your-database-host.com"
TRACK_PORT=3306
TRACK_USER="db_username"
TRACK_PASSWORD="db_password"

# AWS Configuration (Optional)
AWS_PROFILE="your-aws-profile"
AWS_BUCKET="your-s3-bucket"
AWS_REGION="us-west-2"

# Optional: OpenAI API for enhanced analysis
OPENAI_API_KEY="your-openai-key"
```

## 🚀 Usage

### Quick Start - Run Analysis

1. **Extract and analyze reviews** (if you have database access):

   ```bash
   python main.py --full
   ```

2. **Or run sentiment analysis on existing data**:

   ```bash
   python 02_sentiment_analysis.py
   ```

3. **Launch the interactive dashboard**:

   ```bash
   python run_dashboard.py
   ```

### Dashboard Features

The interactive dashboard provides five main tabs:

- **📊 Dashboard**: Overview metrics, sentiment distribution, time series, and aspect analysis
- **📝 Reviews**: Detailed review analysis by channel, sentiment vs rating correlation
- **📄 Sentences**: Table view of topic-based sentences with filtering
- **🏷️ Tags**: Emotion analysis and topic clustering (future: keyword tagging)
- **📋 Summaries**: Automated strengths and improvement recommendations

### Step-by-Step Execution

1. **Extract Review Data** (optional - if you have database access):

   ```bash
   python 01_review_data_extract.py
   ```

2. **Run LLM-Powered Sentiment Analysis**:

   ```bash
   python 02_sentiment_analysis.py
   ```

3. **Launch Dashboard**:

   ```bash
   streamlit run dashboard.py
   ```

4. **Create Summary Report**
   ```bash
   python main.py --report
   ```

### Interactive Dashboard
```bash
streamlit run 03_visualization_dashboard.py
```

### Individual Components

#### Data Extraction Only
```bash
python 01_review_data_extract.py
```

#### Sentiment Analysis Only
```bash
python 02_sentiment_analysis.py
```

#### Custom Analysis
```bash
python main.py --analyze --input-file "path/to/your/reviews.csv"
```

## 📊 Output Files

The system generates comprehensive analysis results:

### Data Files
- `00_data/customer_reviews.csv` - Extracted and cleaned review data
- `analysis_results/reviews_with_analysis.csv` - Complete analysis results
- `analysis_results/daily_sentiment_trends.csv` - Daily aggregated trends
- `analysis_results/weekly_sentiment_trends.csv` - Weekly aggregated trends
- `analysis_results/monthly_sentiment_trends.csv` - Monthly aggregated trends
- `analysis_results/reviewer_personas.csv` - Reviewer clustering results

### Visualizations
- `analysis_results/visualizations/` - Static charts and maps
- Interactive dashboard accessible via Streamlit

### Models & Metadata
- `analysis_results/topic_words.json` - Discovered topic keywords
- `models_cache/` - Cached ML models for faster subsequent runs

## 🔍 Key Features Explained

### Aspect-Based Sentiment Analysis
Analyzes sentiment toward specific aspects:
- **Cleanliness**: Clean, dirty, tidy, messy, spotless, hygiene
- **Location**: Area, neighborhood, accessible, convenient, distance
- **Communication**: Host responsiveness, helpfulness, friendliness
- **Amenities**: WiFi, kitchen, bathroom, parking, facilities
- **Value**: Price, money, expensive, worth, cost, affordable
- **Comfort**: Spacious, cramped, quiet, noisy, peaceful
- **Check-in**: Process, keys, entry, access, instructions
- **Accuracy**: Description accuracy, photo matching, misleading

### Anomaly Detection
Identifies potentially problematic reviews:
- Unusually short or long reviews
- High sentiment-rating discrepancies
- Template-like or repetitive language
- Statistical outliers in sentiment patterns

### Reviewer Personas
Clusters reviewers into behavioral groups:
- **Critical Analyst**: Detailed, balanced reviews with specific feedback
- **Positive Enthusiast**: Generally positive, emotional language
- **Balanced Reviewer**: Moderate sentiment, fair assessments
- **Brief Commenter**: Short, concise reviews
- **Detailed Critic**: Long reviews with specific complaints

### Time-Series Analysis
- Daily, weekly, monthly sentiment trends
- Seasonal pattern detection
- Emerging issue identification
- Predictive sentiment forecasting

## 🎛️ Dashboard Features

The Streamlit dashboard provides:

### Interactive Filters
- Date range selection
- Sentiment category filtering
- Star rating range
- Property-specific analysis

### Visualization Tabs
1. **📊 Overview**: Sentiment distribution, rating correlations
2. **📈 Temporal Analysis**: Time-series trends and patterns
3. **🎯 Aspect Analysis**: Aspect-specific sentiment breakdown
4. **🚨 Anomaly Detection**: Unusual review identification
5. **🗺️ Geographic Analysis**: Location-based sentiment mapping
6. **📝 Topic Analysis**: Topic clustering and word clouds

## 🔧 Customization

### Adding New Aspects
Update the `aspect_keywords` dictionary in `02_sentiment_analysis.py`:

```python
self.aspect_keywords = {
    'your_aspect': ['keyword1', 'keyword2', 'keyword3'],
    # ... existing aspects
}
```

### Custom Sentiment Models
Add new models to the `AdvancedSentimentAnalyzer` class:

```python
def _init_custom_model(self):
    self.custom_model = pipeline("sentiment-analysis", model="your-model")
```

### Database Schema Adaptation
Modify queries in `01_review_data_extract.py` to match your database schema:

```sql
Q_FULL = """
SELECT your_columns
FROM your_review_table
WHERE your_conditions;
"""
```

## 🚨 Troubleshooting

### Common Issues

1. **Database Connection Failures**
   - Verify SSH tunnel connectivity
   - Check database credentials
   - Ensure firewall allows connections

2. **AWS Upload Errors**
   - Refresh SSO credentials: `aws sso login --profile your-profile`
   - Verify S3 bucket permissions
   - Check AWS region configuration

3. **Memory Issues with Large Datasets**
   - Process data in chunks
   - Increase system RAM
   - Use lighter sentiment models

4. **Model Download Failures**
   - Check internet connectivity
   - Clear model cache: `rm -rf models_cache/`
   - Update transformers library: `pip install --upgrade transformers`

### Performance Optimization

```python
# Reduce batch sizes for limited memory
batch_size = 8  # Instead of 16

# Use CPU-only models if GPU unavailable
device = "cpu"

# Cache frequently used models
model_cache_dir = "models_cache"
```

## 📈 Performance Metrics

Typical processing speeds:
- **Data Extraction**: 1,000 reviews/minute
- **Sentiment Analysis**: 100-500 reviews/minute (depending on model complexity)
- **Visualization Generation**: 10,000 reviews/minute

Memory requirements:
- **Minimum**: 4GB RAM
- **Recommended**: 8GB+ RAM
- **GPU**: Optional but speeds up transformer models 3-5x

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Transformers Library**: Hugging Face for pre-trained models
- **VADER Sentiment**: Social media optimized sentiment analysis
- **Plotly**: Interactive visualization framework
- **Streamlit**: Dashboard framework
- **UMAP**: Dimensionality reduction for clustering visualization

## 📞 Support

For questions or issues:
1. Check the troubleshooting section above
2. Review the logs in `sentiment_analysis.log`
3. Open an issue on GitHub with detailed error information

---

*Built with ❤️ for better customer experience insights*
