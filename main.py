"""
Main Orchestrator for Customer Review Sentiment Analysis Pipeline
Coordinates data extraction, analysis, and visualization
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import argparse
import logging

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import our modules
try:
    import importlib.util
    import sys
    
    # Import 01_review_data_extract module
    spec = importlib.util.spec_from_file_location("review_extract", "01_review_data_extract.py")
    extract_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extract_module)
    
    # Import 02_sentiment_analysis module  
    spec = importlib.util.spec_from_file_location("sentiment_analysis", "02_sentiment_analysis.py")
    analysis_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis_module)
    
    # Import 03_visualization_dashboard module
    spec = importlib.util.spec_from_file_location("visualization_dashboard", "dashboard.py")
    dashboard_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dashboard_module)
    
    from utils.aws_credentials_manager import AWSCredentialsManager
    
    # Get functions/classes from modules
    extract_reviews = extract_module.extract_reviews
    clean_and_anonymize_reviews = extract_module.clean_and_anonymize_reviews  
    upload_to_s3 = extract_module.upload_to_s3
    AdvancedSentimentAnalyzer = analysis_module.AdvancedSentimentAnalyzer
    SentimentDashboard = dashboard_module.SentimentDashboard
    
except ImportError as e:
    print(f"Warning: Could not import all modules: {e}")
    print("Some features may not be available.")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('sentiment_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SentimentAnalysisPipeline:
    """
    Main pipeline orchestrator for the customer sentiment analysis system
    """
    
    def __init__(self, config_file=".env"):
        """Initialize the pipeline with configuration"""
        self.config_file = config_file
        self.data_dir = Path("00_data")
        self.results_dir = Path("analysis_results")
        self.models_dir = Path("models_cache")
        
        # Create directories
        self.data_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        
        # Load environment variables
        from dotenv import load_dotenv
        load_dotenv(config_file)
        
        # Initialize components
        self.analyzer = None
        self.dashboard = None
        
        logger.info("Pipeline initialized")
    
    def extract_data(self, force_refresh=False):
        """
        Extract customer review data from database
        
        Args:
            force_refresh (bool): Force re-extraction even if data exists
        
        Returns:
            bool: True if successful
        """
        logger.info("=== Data Extraction Phase ===")
        
        review_file = self.data_dir / "customer_reviews.csv"
        
        # Check if data already exists
        if review_file.exists() and not force_refresh:
            logger.info(f"Review data already exists: {review_file}")
            return True
        
        try:
            # Import and run extraction
            # Functions already imported globally above
            
            # Extract raw reviews
            raw_reviews = extract_reviews()
            
            if raw_reviews is not None and not raw_reviews.empty:
                # Clean and anonymize
                processed_reviews = clean_and_anonymize_reviews(raw_reviews)
                
                if processed_reviews is not None:
                    # Save locally
                    processed_reviews.to_csv(review_file, index=False)
                    logger.info(f"Saved {len(processed_reviews)} reviews to {review_file}")
                    
                    # Upload to S3
                    upload_to_s3(processed_reviews, str(review_file))
                    
                    return True
                else:
                    logger.error("Failed to process reviews")
                    return False
            else:
                logger.error("No reviews extracted from database")
                return False
                
        except Exception as e:
            logger.error(f"Data extraction failed: {e}")
            return False
    
    def analyze_sentiment(self, input_file=None):
        """
        Run comprehensive sentiment analysis on review data
        
        Args:
            input_file (str): Path to input CSV file (default: extracted reviews)
        
        Returns:
            bool: True if successful
        """
        logger.info("=== Sentiment Analysis Phase ===")
        
        # Determine input file
        if input_file is None:
            input_file = self.data_dir / "customer_reviews.csv"
        else:
            input_file = Path(input_file)
        
        if not input_file.exists():
            logger.error(f"Input file not found: {input_file}")
            return False
        
        try:
            # Load data
            import pandas as pd
            df = pd.read_csv(input_file)
            logger.info(f"Loaded {len(df)} reviews for analysis")
            
            # Initialize analyzer if not already done
            if self.analyzer is None:
                # Class already imported globally above
                self.analyzer = AdvancedSentimentAnalyzer(str(self.models_dir))
            
            # Run comprehensive analysis
            logger.info("Starting comprehensive sentiment analysis...")
            df = self.analyzer.analyze_sentiment_comprehensive(df)
            
            # Rating discrepancy detection
            logger.info("Detecting rating discrepancies...")
            df = self.analyzer.detect_rating_discrepancies(df)
            
            # Clustering and topic modeling
            logger.info("Running clustering and topic modeling...")
            df = self.analyzer.cluster_reviews(df)
            
            # Anomaly detection
            logger.info("Detecting anomalies...")
            df = self.analyzer.detect_anomalies(df)
            
            # Temporal analysis
            logger.info("Analyzing temporal trends...")
            daily, weekly, monthly = self.analyzer.analyze_temporal_trends(df)
            
            # Reviewer personas
            logger.info("Creating reviewer personas...")
            personas = self.analyzer.create_reviewer_personas(df)
            
            # Save results
            logger.info("Saving analysis results...")
            output_path = self.analyzer.save_analysis_results(df, str(self.results_dir))
            
            # Save temporal analysis
            daily.to_csv(self.results_dir / "daily_sentiment_trends.csv", index=False)
            weekly.to_csv(self.results_dir / "weekly_sentiment_trends.csv", index=False)
            monthly.to_csv(self.results_dir / "monthly_sentiment_trends.csv", index=False)
            personas.to_csv(self.results_dir / "reviewer_personas.csv", index=False)
            
            logger.info(f"Analysis complete. Results saved to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def create_visualizations(self, save_static=True):
        """
        Create visualization dashboard and static reports
        
        Args:
            save_static (bool): Save static visualization files
        
        Returns:
            bool: True if successful
        """
        logger.info("=== Visualization Phase ===")
        
        analysis_file = self.results_dir / "reviews_with_analysis.csv"
        
        if not analysis_file.exists():
            logger.error(f"Analysis results not found: {analysis_file}")
            return False
        
        try:
            # Initialize dashboard
            # Class already imported globally above
            self.dashboard = SentimentDashboard(str(analysis_file))
            
            if save_static:
                # Create static visualizations
                viz_dir = self.results_dir / "visualizations"
                viz_dir.mkdir(exist_ok=True)
                
                logger.info("Creating static visualizations...")
                
                # Save overview charts
                overview_fig = self.dashboard.create_sentiment_overview()
                overview_fig.write_html(str(viz_dir / "sentiment_overview.html"))
                overview_fig.write_image(str(viz_dir / "sentiment_overview.png"))
                
                # Save temporal analysis
                temporal_fig = self.dashboard.create_temporal_analysis()
                temporal_fig.write_html(str(viz_dir / "temporal_analysis.html"))
                temporal_fig.write_image(str(viz_dir / "temporal_analysis.png"))
                
                # Save aspect analysis
                aspect_fig = self.dashboard.create_aspect_analysis()
                aspect_fig.write_html(str(viz_dir / "aspect_analysis.html"))
                aspect_fig.write_image(str(viz_dir / "aspect_analysis.png"))
                
                # Save anomaly analysis
                anomaly_fig = self.dashboard.create_anomaly_analysis()
                anomaly_fig.write_html(str(viz_dir / "anomaly_analysis.html"))
                anomaly_fig.write_image(str(viz_dir / "anomaly_analysis.png"))
                
                # Save topic visualization
                topic_fig = self.dashboard.create_topic_visualization()
                topic_fig.write_html(str(viz_dir / "topic_analysis.html"))
                topic_fig.write_image(str(viz_dir / "topic_analysis.png"))
                
                # Create and save geographic visualization
                geo_map = self.dashboard.create_geospatial_analysis()
                if geo_map:
                    geo_map.save(str(viz_dir / "geographic_sentiment.html"))
                
                # Create word clouds
                wordclouds = self.dashboard.create_wordcloud_by_sentiment()
                for sentiment, wc in wordclouds.items():
                    wc.to_file(str(viz_dir / f"wordcloud_{sentiment}.png"))
                
                logger.info(f"Static visualizations saved to {viz_dir}")
            
            return True
            
        except Exception as e:
            logger.error(f"Visualization creation failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def run_full_pipeline(self, force_refresh=False):
        """
        Run the complete sentiment analysis pipeline
        
        Args:
            force_refresh (bool): Force re-extraction of data
        
        Returns:
            bool: True if entire pipeline successful
        """
        logger.info("=== Starting Full Sentiment Analysis Pipeline ===")
        start_time = datetime.now()
        
        # Step 1: Data Extraction
        if not self.extract_data(force_refresh=force_refresh):
            logger.error("Pipeline failed at data extraction step")
            return False
        
        # Step 2: Sentiment Analysis
        if not self.analyze_sentiment():
            logger.error("Pipeline failed at sentiment analysis step")
            return False
        
        # Step 3: Visualizations
        if not self.create_visualizations():
            logger.error("Pipeline failed at visualization step")
            return False
        
        # Calculate runtime
        end_time = datetime.now()
        runtime = end_time - start_time
        
        logger.info("=== Pipeline Complete ===")
        logger.info(f"Total runtime: {runtime}")
        logger.info(f"Results available in: {self.results_dir}")
        
        return True
    
    def generate_summary_report(self):
        """Generate a summary report of the analysis"""
        logger.info("Generating summary report...")
        
        try:
            import pandas as pd
            
            # Load analysis results
            df = pd.read_csv(self.results_dir / "reviews_with_analysis.csv")
            
            report = []
            report.append("# Customer Review Sentiment Analysis Report")
            report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append("")
            
            # Basic statistics
            report.append("## Overview")
            report.append(f"- Total Reviews Analyzed: {len(df):,}")
            report.append(f"- Date Range: {df['review_date'].min()} to {df['review_date'].max()}")
            report.append(f"- Average Star Rating: {df['star_rating'].mean():.2f}")
            report.append(f"- Average Sentiment Score: {df['ensemble_sentiment_score'].mean():.3f}")
            report.append("")
            
            # Sentiment distribution
            sentiment_dist = df['ensemble_sentiment'].value_counts()
            report.append("## Sentiment Distribution")
            for sentiment, count in sentiment_dist.items():
                percentage = (count / len(df)) * 100
                report.append(f"- {sentiment.title()}: {count:,} ({percentage:.1f}%)")
            report.append("")
            
            # Anomalies
            if 'is_anomaly' in df.columns:
                anomaly_count = df['is_anomaly'].sum()
                anomaly_pct = (anomaly_count / len(df)) * 100
                report.append(f"## Anomaly Detection")
                report.append(f"- Anomalous Reviews: {anomaly_count:,} ({anomaly_pct:.1f}%)")
                report.append("")
            
            # Rating discrepancies
            if 'potential_rating_fraud' in df.columns:
                fraud_count = df['potential_rating_fraud'].sum()
                fraud_pct = (fraud_count / len(df)) * 100
                report.append(f"## Rating Discrepancies")
                report.append(f"- Potential Rating Issues: {fraud_count:,} ({fraud_pct:.1f}%)")
                report.append("")
            
            # Top topics
            if 'topic_cluster' in df.columns:
                topic_dist = df['topic_cluster'].value_counts().head(5)
                report.append("## Top Review Topics")
                for i, (topic, count) in enumerate(topic_dist.items(), 1):
                    report.append(f"{i}. Topic {topic}: {count:,} reviews")
                report.append("")
            
            # Save report
            report_content = "\n".join(report)
            with open(self.results_dir / "summary_report.md", 'w') as f:
                f.write(report_content)
            
            logger.info("Summary report saved to summary_report.md")
            print("\n" + report_content)
            
        except Exception as e:
            logger.error(f"Failed to generate summary report: {e}")

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="Customer Review Sentiment Analysis Pipeline")
    parser.add_argument("--extract", action="store_true", help="Extract review data from database")
    parser.add_argument("--analyze", action="store_true", help="Run sentiment analysis")
    parser.add_argument("--visualize", action="store_true", help="Create visualizations")
    parser.add_argument("--full", action="store_true", help="Run full pipeline")
    parser.add_argument("--report", action="store_true", help="Generate summary report")
    parser.add_argument("--force-refresh", action="store_true", help="Force refresh of data")
    parser.add_argument("--input-file", type=str, help="Input file for analysis")
    parser.add_argument("--config", type=str, default=".env", help="Configuration file")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = SentimentAnalysisPipeline(config_file=args.config)
    
    success = True
    
    if args.full:
        success = pipeline.run_full_pipeline(force_refresh=args.force_refresh)
    else:
        if args.extract:
            success &= pipeline.extract_data(force_refresh=args.force_refresh)
        
        if args.analyze:
            success &= pipeline.analyze_sentiment(input_file=args.input_file)
        
        if args.visualize:
            success &= pipeline.create_visualizations()
    
    if args.report:
        pipeline.generate_summary_report()
    
    if success:
        print("\n✅ Pipeline completed successfully!")
        print(f"📊 Results available in: {pipeline.results_dir}")
        print("\n🚀 To start the interactive dashboard, run:")
        print("streamlit run dashboard.py")
    else:
        print("\n❌ Pipeline failed. Check logs for details.")
        sys.exit(1)

if __name__ == "__main__":
    main()
