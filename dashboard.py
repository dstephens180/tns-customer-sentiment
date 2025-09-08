"""
Interactive Dashboard for Customer Review Sentiment Analysis
Includes multiple tabs: Dashboard, Reviews, Sentences, Tags, and Summaries
"""

import streamlit as st
import pandas as pd
import os
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(".env", override=True)

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

# Set page configuration
st.set_page_config(
    page_title="Customer Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .positive-metric {
        border-left-color: #2ca02c;
    }
    .negative-metric {
        border-left-color: #d62728;
    }
    .neutral-metric {
        border-left-color: #ff7f0e;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the analysis results"""
    try:
        df = pd.read_csv("analysis_results/reviews_with_analysis.csv")
        
        # Always try to merge node_name data if it doesn't exist
        if 'node_name' not in df.columns:
            try:
                # load tables    
                property_df = pd.read_csv("00_data/track_customer_reviews.csv")[['domain', 'unit_id', 'node_id']]
                property_df = property_df.drop_duplicates(subset=['domain', 'unit_id'])
                
                nodes_df = pd.read_csv("00_data/track_node_details.csv")[['domain', 'id', 'node_name']].rename(columns={'id': 'node_id'})
                
                # Join tables to add node_name
                df = df.merge(property_df, on=['domain', 'unit_id'], how='left')
                df = df.merge(nodes_df, on=['domain', 'node_id'], how='left')
            except Exception as e:
                st.warning(f"Could not load node data: {e}")
        
        # Only load and merge property names if 'name' column doesn't exist
        if 'name' not in df.columns:
            try:
                # This code is for property names, separate from node names
                st.info("Loading property names...")
            except Exception as e:
                st.warning(f"Could not load property names: {e}")
        
        # Create review_date from submitted_at
        if 'submitted_at' in df.columns:
            df['review_date'] = pd.to_datetime(df['submitted_at'])
        elif 'created_at' in df.columns:
            df['review_date'] = pd.to_datetime(df['created_at'])
        
        return df
    except FileNotFoundError:
        st.error("Analysis results not found. Please run the sentiment analysis first.")
        return None

def create_filters(df):
    """Create sidebar filters"""
    st.sidebar.header("🔍 Filters")
    
    # Domain filter (new)
    if 'domain' in df.columns:
        domains = ['All'] + list(df['domain'].dropna().unique())
        selected_domain = st.sidebar.selectbox("Domain", domains)
    else:
        selected_domain = 'All'
    
    # Node Name filter (new) - filtered by domain
    if 'node_name' in df.columns:
        if selected_domain == 'All':
            # Show all node names when all domains are selected
            available_nodes = df['node_name'].dropna().unique()
        else:
            # Filter node names by selected domain
            available_nodes = df[df['domain'] == selected_domain]['node_name'].dropna().unique()
        
        nodes = ['All'] + sorted(available_nodes.tolist())
        selected_node = st.sidebar.selectbox("Node Name", nodes, placeholder="Filter by node")
    else:
        selected_node = 'All'
    
    # Property filter (new) - filtered by domain and node_name
    if 'name' in df.columns:
        # Start with all data
        property_filter_df = df.copy()
        
        # Apply domain filter if selected
        if selected_domain != 'All':
            property_filter_df = property_filter_df[property_filter_df['domain'] == selected_domain]
        
        # Apply node filter if selected
        if selected_node != 'All' and 'node_name' in property_filter_df.columns:
            property_filter_df = property_filter_df[property_filter_df['node_name'] == selected_node]
        
        available_properties = property_filter_df['name'].dropna().unique()
        properties = ['All'] + sorted(available_properties.tolist())
        selected_property = st.sidebar.selectbox("Property", properties, placeholder="Filter by property")
    else:
        selected_property = 'All'
    
    # Sentiment filter
    sentiment_column = None
    if 'ensemble_sentiment' in df.columns:
        sentiment_column = 'ensemble_sentiment'
    elif 'llm_overall_sentiment' in df.columns:
        sentiment_column = 'llm_overall_sentiment'
    
    if sentiment_column:
        sentiment_options = ['All'] + list(df[sentiment_column].dropna().unique())
        selected_sentiment = st.sidebar.selectbox("Sentiment", sentiment_options)
    else:
        selected_sentiment = 'All'
    
    # Rating filter
    if 'star_rating' in df.columns and df['star_rating'].notna().any():
        # Clean and convert star_rating to numeric, handling non-numeric values
        df['star_rating'] = pd.to_numeric(df['star_rating'], errors='coerce')
        # Filter out NaN values after conversion
        valid_ratings = df['star_rating'].dropna()
        
        if len(valid_ratings) > 0:
            min_rating = float(valid_ratings.min())
            max_rating = float(valid_ratings.max())
            rating_range = st.sidebar.slider(
                "Star Rating Range", 
                min_value=min_rating, 
                max_value=max_rating, 
                value=(min_rating, max_rating),
                step=0.5
            )
        else:
            rating_range = (1.0, 5.0)
    else:
        rating_range = (1.0, 5.0)
    
    # Topic/Aspect filter
    aspects = ['All', 'cleanliness', 'location', 'communication', 'amenities', 'value', 'comfort', 'check_in', 'accuracy']
    selected_aspect = st.sidebar.selectbox("Topic/Aspect", aspects)
    
    # Date range filter
    if 'review_date' in df.columns and df['review_date'].notna().any():
        # Convert to datetime if not already
        df['review_date'] = pd.to_datetime(df['review_date'], errors='coerce')
        min_date = df['review_date'].min().date()
        max_date = df['review_date'].max().date()
        date_range = st.sidebar.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )
    else:
        date_range = None
    
    # Anomaly filter (new)
    if 'is_anomaly' in df.columns:
        anomaly_filter = st.sidebar.selectbox("Review Type", ['All', 'Normal Reviews', 'Anomalous Reviews'])
    else:
        anomaly_filter = 'All'
    
    # Emotion filter (new)
    if 'primary_emotion' in df.columns:
        emotions = ['All'] + list(df['primary_emotion'].dropna().unique())
        selected_emotion = st.sidebar.selectbox("Primary Emotion", emotions)
    else:
        selected_emotion = 'All'
    
    return {
        'domain': selected_domain,
        'node_name': selected_node,
        'property': selected_property,
        'sentiment': selected_sentiment,
        'sentiment_column': sentiment_column,
        'rating_range': rating_range,
        'aspect': selected_aspect,
        'date_range': date_range,
        'anomaly': anomaly_filter,
        'emotion': selected_emotion
    }

def apply_filters(df, filters):
    """Apply filters to the dataframe"""
    filtered_df = df.copy()
    
    if filters['domain'] != 'All' and 'domain' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['domain'] == filters['domain']]
    
    if filters['node_name'] != 'All' and 'node_name' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['node_name'] == filters['node_name']]
    
    if filters['property'] != 'All' and 'name' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['name'] == filters['property']]
    
    if filters['sentiment'] != 'All' and filters['sentiment_column']:
        filtered_df = filtered_df[filtered_df[filters['sentiment_column']] == filters['sentiment']]
    
    if 'star_rating' in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df['star_rating'] >= filters['rating_range'][0]) &
            (filtered_df['star_rating'] <= filters['rating_range'][1])
        ]
    
    if filters['aspect'] != 'All':
        aspect_col = f"{filters['aspect']}_mentioned"
        if aspect_col in filtered_df.columns:
            # Handle both boolean and string representations
            aspect_mask = (filtered_df[aspect_col] == True) | (filtered_df[aspect_col] == 'True') | (filtered_df[aspect_col] == 1)
            filtered_df = filtered_df[aspect_mask]
    
    if filters['date_range'] and len(filters['date_range']) == 2 and 'review_date' in filtered_df.columns:
        start_date, end_date = filters['date_range']
        # Ensure review_date is datetime
        filtered_df['review_date'] = pd.to_datetime(filtered_df['review_date'], errors='coerce')
        filtered_df = filtered_df[
            (filtered_df['review_date'].dt.date >= start_date) &
            (filtered_df['review_date'].dt.date <= end_date)
        ]
    
    if filters['anomaly'] != 'All' and 'is_anomaly' in filtered_df.columns:
        if filters['anomaly'] == 'Anomalous Reviews':
            # Handle both boolean and string representations
            anomaly_mask = (filtered_df['is_anomaly'] == True) | (filtered_df['is_anomaly'] == 'True') | (filtered_df['is_anomaly'] == 1)
            filtered_df = filtered_df[anomaly_mask]
        elif filters['anomaly'] == 'Normal Reviews':
            # Handle both boolean and string representations  
            normal_mask = (filtered_df['is_anomaly'] == False) | (filtered_df['is_anomaly'] == 'False') | (filtered_df['is_anomaly'] == 0)
            filtered_df = filtered_df[normal_mask]
    
    if filters['emotion'] != 'All' and 'primary_emotion' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['primary_emotion'] == filters['emotion']]
    
    return filtered_df

def dashboard_tab(df):
    """Main dashboard with overview metrics and charts"""
    st.header("Dashboard Overview")
    
    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        total_reviews = len(df)
        st.metric("Total Reviews 📋", total_reviews)
    
    with col2:
        if 'name' in df.columns:
            property_count = df['name'].nunique()
            st.metric("Properties 🏢", property_count)
        else:
            # Show both domain and node counts when property names aren't available
            if 'domain' in df.columns and 'node_name' in df.columns:
                domain_count = df['domain'].nunique()
                node_count = df['node_name'].nunique()
                st.metric("Domains & Nodes 🌐", f"{domain_count} / {node_count}")
            elif 'domain' in df.columns:
                domain_count = df['domain'].nunique()
                st.metric("Domains 🌐", domain_count)
            elif 'node_name' in df.columns:
                node_count = df['node_name'].nunique()
                st.metric("Nodes 🏢", node_count)

    with col3:
        avg_rating = df['star_rating'].mean() if 'star_rating' in df.columns else 0
        st.metric("Average Rating ⭐", f"{avg_rating:.2f}", "")

    with col4:
        sentiment_column = None
        if 'ensemble_sentiment' in df.columns:
            sentiment_column = 'ensemble_sentiment'
        elif 'llm_overall_sentiment' in df.columns:
            sentiment_column = 'llm_overall_sentiment'
            
        if sentiment_column:
            positive_pct = (df[sentiment_column] == 'positive').mean() * 100
            st.metric("Positive Sentiment 😊", f"{positive_pct:.1f}%")
        else:
            st.metric("Positive Sentiment", "N/A")
    
    with col5:
        if sentiment_column:
            negative_pct = (df[sentiment_column] == 'negative').mean() * 100
            st.metric("Negative Sentiment 😞", f"{negative_pct:.1f}%")
        else:
            st.metric("Negative Sentiment", "N/A")



    
    # Charts row 1
    col1, col2 = st.columns(2)
    
    with col1:
        # Sentiment distribution
        sentiment_column = None
        if 'ensemble_sentiment' in df.columns:
            sentiment_column = 'ensemble_sentiment'
        elif 'llm_overall_sentiment' in df.columns:
            sentiment_column = 'llm_overall_sentiment'
            
        if sentiment_column:
            sentiment_counts = df[sentiment_column].value_counts()
            fig_sentiment = px.pie(
                values=sentiment_counts.values,
                names=sentiment_counts.index,
                title="Sentiment Distribution",
                color_discrete_map={
                    'positive': '#2ca02c',
                    'negative': '#d62728',
                    'neutral': '#ff7f0e'
                }
            )
            st.plotly_chart(fig_sentiment, use_container_width=True)
        else:
            st.info("Sentiment data not available")
    
    with col2:
        # Rating distribution
        if 'star_rating' in df.columns:
            rating_counts = df['star_rating'].value_counts().sort_index()
            fig_rating = px.bar(
                x=rating_counts.index,
                y=rating_counts.values,
                title="Rating Distribution",
                labels={'x': 'Star Rating', 'y': 'Count'}
            )
            fig_rating.update_layout(xaxis_title="Star Rating", yaxis_title="Count")
            st.plotly_chart(fig_rating, use_container_width=True)
    
    # Domain analysis (new)
    if 'domain' in df.columns:
        st.subheader("Domain Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            # Reviews by domain
            domain_counts = df['domain'].value_counts().sort_values(ascending=True)
            fig_domains = px.bar(
                x=domain_counts.values,
                y=domain_counts.index,
                orientation='h',
                title="Reviews by Domain",
                labels={'x': 'Number of Reviews', 'y': 'Domain'}
            )
            st.plotly_chart(fig_domains, use_container_width=True)
        
        with col2:
            # Sentiment by domain
            score_column = None
            if 'ensemble_sentiment_score' in df.columns:
                score_column = 'ensemble_sentiment_score'
            elif 'llm_sentiment_score' in df.columns:
                score_column = 'llm_sentiment_score'
                
            if score_column:
                domain_sentiment = df.groupby('domain')[score_column].mean().sort_values(ascending=True)
                fig_domain_sentiment = px.bar(
                    x=domain_sentiment.values,
                    y=domain_sentiment.index,
                    orientation='h',
                    color_continuous_midpoint=0,
                    range_color=[-1, 1],
                    title="Average Sentiment by Domain",
                    color=domain_sentiment.values,
                    color_continuous_scale=['red', 'yellow', 'green'],
                    labels={'x': 'Average Sentiment Score', 'y': 'Domain'}
                )
                fig_domain_sentiment.add_vline(x=0, line_dash="dash", line_color="gray")
                st.plotly_chart(fig_domain_sentiment, use_container_width=True)
            else:
                st.info("Sentiment score data not available for domain analysis")
    
    # Node analysis (new)
    if 'node_name' in df.columns:
        st.subheader("Node Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            # Reviews by node
            node_counts = df['node_name'].value_counts().sort_values(ascending=True)
            fig_nodes = px.bar(
                x=node_counts.values,
                y=node_counts.index,
                orientation='h',
                title="Reviews by Node",
                labels={'x': 'Number of Reviews', 'y': 'Node Name'}
            )
            st.plotly_chart(fig_nodes, use_container_width=True)
        
        with col2:
            # Sentiment by node
            score_column = None
            if 'ensemble_sentiment_score' in df.columns:
                score_column = 'ensemble_sentiment_score'
            elif 'llm_sentiment_score' in df.columns:
                score_column = 'llm_sentiment_score'
                
            if score_column:
                node_sentiment = df.groupby('node_name')[score_column].mean().sort_values(ascending=True)
                fig_node_sentiment = px.bar(
                    x=node_sentiment.values,
                    y=node_sentiment.index,
                    orientation='h',
                    color_continuous_midpoint=0,
                    range_color=[-1, 1],
                    title="Average Sentiment by Node",
                    color=node_sentiment.values,
                    color_continuous_scale=['red', 'yellow', 'green'],
                    labels={'x': 'Average Sentiment Score', 'y': 'Node Name'}
                )
                fig_node_sentiment.add_vline(x=0, line_dash="dash", line_color="gray")
                st.plotly_chart(fig_node_sentiment, use_container_width=True)
            else:
                st.info("Sentiment score data not available for node analysis")
    
    # Time series charts
    if 'review_date' in df.columns and df['review_date'].notna().any():
        st.subheader("Trends Over Time")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Reviews over time
            daily_reviews = df.set_index('review_date').resample('D').size()
            fig_reviews_time = px.line(
                x=daily_reviews.index,
                y=daily_reviews.values,
                title="Reviews Over Time",
                labels={'x': 'Date', 'y': 'Number of Reviews'}
            )
            st.plotly_chart(fig_reviews_time, use_container_width=True)
        
        with col2:
            # Sentiment over time
            score_column = None
            if 'ensemble_sentiment_score' in df.columns:
                score_column = 'ensemble_sentiment_score'
            elif 'llm_sentiment_score' in df.columns:
                score_column = 'llm_sentiment_score'
                
            if score_column:
                daily_sentiment = df.set_index('review_date').resample('D')[score_column].mean()
                fig_sentiment_time = px.line(
                    x=daily_sentiment.index,
                    y=daily_sentiment.values,
                    title="Average Sentiment Over Time",
                    labels={'x': 'Date', 'y': 'Sentiment Score'}
                )
                fig_sentiment_time.add_hline(y=0, line_dash="dash", line_color="gray")
                st.plotly_chart(fig_sentiment_time, use_container_width=True)
            else:
                st.info("Sentiment score data not available for time series analysis")
    
    # Aspect analysis
    st.subheader("Aspect Analysis")
    aspects = ['cleanliness', 'location', 'communication', 'amenities', 'value', 'comfort', 'check_in', 'accuracy']
    
    aspect_data = []
    for aspect in aspects:
        mentioned_col = f"{aspect}_mentioned"
        sentiment_col = f"{aspect}_sentiment"
        
        if mentioned_col in df.columns and sentiment_col in df.columns:
            # Handle boolean columns that might be strings
            mentioned_mask = (df[mentioned_col] == True) | (df[mentioned_col] == 'True') | (df[mentioned_col] == 1)
            mentioned_count = int(mentioned_mask.sum())
            if mentioned_count > 0:
                aspect_reviews = df[mentioned_mask]
                
                # Calculate sentiment scores
                sentiment_scores = aspect_reviews[sentiment_col].apply(
                    lambda x: 1 if x == 'positive' else (-1 if x == 'negative' else 0)
                )
                avg_sentiment = sentiment_scores.mean()
                
                aspect_data.append({
                    'aspect': aspect,
                    'mentions': mentioned_count,
                    'avg_sentiment': avg_sentiment
                })
    
    if aspect_data:
        aspect_df = pd.DataFrame(aspect_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_mentions = px.bar(
                x=aspect_df['aspect'],
                y=aspect_df['mentions'],
                title="Aspect Mentions Count",
                labels={'x': 'Aspect', 'y': 'Mentions'}
            )
            fig_mentions.update_layout(xaxis_title="Aspect", yaxis_title="Mentions")
            st.plotly_chart(fig_mentions, use_container_width=True)
        
        with col2:
            fig_aspect_sentiment = px.bar(
                x=aspect_df['aspect'],
                y=aspect_df['avg_sentiment'],
                title="Average Sentiment by Aspect",
                color=aspect_df['avg_sentiment'],
                color_continuous_scale=['red', 'yellow', 'green'],
                color_continuous_midpoint=0,
                range_color=[-1, 1],
                labels={'x': 'Aspect', 'y': 'Average Sentiment'}
            )
            fig_aspect_sentiment.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_aspect_sentiment.update_layout(xaxis_title="Aspect", yaxis_title="Average Sentiment")
            st.plotly_chart(fig_aspect_sentiment, use_container_width=True)
                
def reviews_tab(df):
    """Reviews analysis tab"""
    st.header("Reviews Analysis")
    
    # Summary metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Reviews", len(df))
    
    with col2:
        avg_rating = df['star_rating'].mean() if 'star_rating' in df.columns else 0
        st.metric("Average Rating", f"{avg_rating:.2f} ⭐")
    
    with col3:
        if 'public_review_length' in df.columns:
            avg_length = df['public_review_length'].mean()
            st.metric("Avg Review Length", f"{avg_length:.0f} chars")
        else:
            avg_length = df['public_review'].str.len().mean()
            st.metric("Avg Review Length", f"{avg_length:.0f} chars")
    
    with col4:
        if 'domain' in df.columns:
            domain_count = df['domain'].nunique()
            st.metric("Domains", domain_count)
    
    with col5:
        if 'node_name' in df.columns:
            node_count = df['node_name'].nunique()
            st.metric("Nodes", node_count)
    
    # Sentiment by domain (updated from channel)
    if 'domain' in df.columns:
        sentiment_column = None
        if 'ensemble_sentiment' in df.columns:
            sentiment_column = 'ensemble_sentiment'
        elif 'llm_overall_sentiment' in df.columns:
            sentiment_column = 'llm_overall_sentiment'
            
        if sentiment_column:
            st.subheader("Sentiment by Domain")
            
            domain_sentiment = df.groupby(['domain', sentiment_column]).size().unstack(fill_value=0)
            domain_sentiment_pct = domain_sentiment.div(domain_sentiment.sum(axis=1), axis=0) * 100
            
            fig_domain = px.bar(
                domain_sentiment_pct,
                title="Sentiment Distribution by Domain (%)",
                color_discrete_map={
                    'positive': '#2ca02c',
                    'negative': '#d62728',
                    'neutral': '#ff7f0e'
                }
            )
            st.plotly_chart(fig_domain, use_container_width=True)
    
    # Sentiment by node (new)
    if 'node_name' in df.columns:
        sentiment_column = None
        if 'ensemble_sentiment' in df.columns:
            sentiment_column = 'ensemble_sentiment'
        elif 'llm_overall_sentiment' in df.columns:
            sentiment_column = 'llm_overall_sentiment'
            
        if sentiment_column:
            st.subheader("Sentiment by Node")
            
            node_sentiment = df.groupby(['node_name', sentiment_column]).size().unstack(fill_value=0)
            node_sentiment_pct = node_sentiment.div(node_sentiment.sum(axis=1), axis=0) * 100
            
            fig_node = px.bar(
                node_sentiment_pct,
                title="Sentiment Distribution by Node (%)",
                color_discrete_map={
                    'positive': '#2ca02c',
                    'negative': '#d62728',
                    'neutral': '#ff7f0e'
                }
            )
            st.plotly_chart(fig_node, use_container_width=True)
    
    # # LLM vs Ensemble Sentiment comparison (new)
    # if 'llm_sentiment_score' in df.columns and 'ensemble_sentiment_score' in df.columns:
    #     st.subheader("LLM vs Ensemble Sentiment Comparison")
        
    #     col1, col2 = st.columns(2)
        
    #     with col1:
    #         fig_comparison = px.scatter(
    #             df,
    #             x='llm_sentiment_score',
    #             y='ensemble_sentiment_score',
    #             color='ensemble_sentiment',
    #             title="LLM vs Ensemble Sentiment Scores",
    #             labels={'x': 'LLM Sentiment Score', 'y': 'Ensemble Sentiment Score'},
    #             color_discrete_map={
    #                 'positive': '#2ca02c',
    #                 'negative': '#d62728',
    #                 'neutral': '#ff7f0e'
    #             }
    #         )
    #         # Add diagonal line
    #         fig_comparison.add_shape(
    #             type="line", x0=-1, y0=-1, x1=1, y1=1,
    #             line=dict(dash="dash", color="gray")
    #         )
    #         st.plotly_chart(fig_comparison, use_container_width=True)
        
    #     with col2:
    #         # Sentiment discrepancy analysis
    #         if 'sentiment_rating_discrepancy' in df.columns:
    #             fig_discrepancy = px.histogram(
    #                 df,
    #                 x='sentiment_rating_discrepancy',
    #                 title="Sentiment-Rating Discrepancy Distribution",
    #                 labels={'x': 'Discrepancy Score', 'y': 'Count'}
    #             )
    #             st.plotly_chart(fig_discrepancy, use_container_width=True)
    
    # # Anomaly detection insights (new)
    # if 'is_anomaly' in df.columns:
    #     st.subheader("Anomaly Detection")
        
    #     col1, col2 = st.columns(2)
        
    #     with col1:
    #         # Handle both boolean and string representations
    #         anomaly_mask = (df['is_anomaly'] == True) | (df['is_anomaly'] == 'True') | (df['is_anomaly'] == 1)
    #         anomaly_counts = anomaly_mask.value_counts()
            
    #         # Create proper labels based on actual data
    #         labels = []
    #         for value in anomaly_counts.index:
    #             if value:
    #                 labels.append('Anomalous')
    #             else:
    #                 labels.append('Normal')
            
    #         fig_anomaly = px.pie(
    #             values=anomaly_counts.values,
    #             names=labels,
    #             title="Normal vs Anomalous Reviews"
    #         )
    #         st.plotly_chart(fig_anomaly, use_container_width=True)
        
    #     with col2:
    #         if 'anomaly_score' in df.columns:
    #             fig_anomaly_score = px.histogram(
    #                 df,
    #                 x='anomaly_score',
    #                 color='is_anomaly',
    #                 title="Anomaly Score Distribution",
    #                 labels={'x': 'Anomaly Score', 'y': 'Count'}
    #             )
    #             st.plotly_chart(fig_anomaly_score, use_container_width=True)
    
    # # Sentiment vs Rating correlation
    # if 'star_rating' in df.columns:
    #     sentiment_column = None
    #     score_column = None
        
    #     if 'ensemble_sentiment' in df.columns:
    #         sentiment_column = 'ensemble_sentiment'
    #     elif 'llm_overall_sentiment' in df.columns:
    #         sentiment_column = 'llm_overall_sentiment'
            
    #     if 'ensemble_sentiment_score' in df.columns:
    #         score_column = 'ensemble_sentiment_score'
    #     elif 'llm_sentiment_score' in df.columns:
    #         score_column = 'llm_sentiment_score'
            
    #     if sentiment_column and score_column:
    #         st.subheader("Sentiment vs Rating Analysis")
            
    #         col1, col2 = st.columns(2)
            
    #         with col1:
    #             # Scatter plot
    #             fig_scatter = px.scatter(
    #                 df,
    #                 x='star_rating',
    #                 y=score_column,
    #                 color=sentiment_column,
    #                 title="Sentiment Score vs Star Rating",
    #                 color_discrete_map={
    #                     'positive': '#2ca02c',
    #                     'negative': '#d62728',
    #                     'neutral': '#ff7f0e'
    #                 }
    #             )
    #             st.plotly_chart(fig_scatter, use_container_width=True)
            
    #         with col2:
    #             # Box plot
    #             fig_box = px.box(
    #                 df,
    #                 x='star_rating',
    #                 y=score_column,
    #                 title="Sentiment Distribution by Rating"
    #             )
    #             st.plotly_chart(fig_box, use_container_width=True)
    
    # Recent reviews table
    st.subheader("Most Recent Reviews")
    
    display_columns = ['review_date', 'public_review', 'star_rating']
    if 'name' in df.columns:
        display_columns.insert(1, 'name')
    elif 'node_name' in df.columns and 'domain' in df.columns:
        display_columns.insert(1, 'node_name')
        display_columns.insert(2, 'domain')
    elif 'node_name' in df.columns:
        display_columns.insert(1, 'node_name')
    elif 'domain' in df.columns:
        display_columns.insert(1, 'domain')
    
    # Add sentiment columns if available
    if 'ensemble_sentiment' in df.columns:
        display_columns.append('ensemble_sentiment')
    elif 'llm_overall_sentiment' in df.columns:
        display_columns.append('llm_overall_sentiment')
        
    if 'ensemble_sentiment_score' in df.columns:
        display_columns.append('ensemble_sentiment_score')
    elif 'llm_sentiment_score' in df.columns:
        display_columns.append('llm_sentiment_score')
        
    if 'is_anomaly' in df.columns:
        display_columns.append('is_anomaly')
    
    # Filter columns that actually exist in the dataframe
    display_columns = [col for col in display_columns if col in df.columns]
    
    recent_reviews = df.nlargest(10, 'review_date')[display_columns]
    st.dataframe(recent_reviews, use_container_width=True)

def sentences_tab(df):
    """Sentences analysis tab with emotion and topic breakdown"""
    st.header("Sentences Analysis")
    
    # Check if we have sentence-level data
    sentence_columns = [col for col in df.columns if col.startswith('sentence_') and col.endswith('_text')]
    
    if sentence_columns:
        # Sentence-level analysis (LLM processed data)
        st.subheader("📝 Sentence-level Analysis")
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        sentence_count = 0
        positive_sentences = 0
        negative_sentences = 0
        emotion_diversity = 0
        
        for i in range(1, 6):  # Assuming up to 5 sentences
            text_col = f'sentence_{i}_text'
            sentiment_col = f'sentence_{i}_sentiment'
            emotion_col = f'sentence_{i}_emotions'
            
            if text_col in df.columns:
                non_null_sentences = df[text_col].notna().sum()
                sentence_count += non_null_sentences
                
                if sentiment_col in df.columns:
                    positive_sentences += (df[sentiment_col] == 'positive').sum()
                    negative_sentences += (df[sentiment_col] == 'negative').sum()
                
                if emotion_col in df.columns:
                    unique_emotions = df[emotion_col].dropna().str.split(', ').explode().nunique()
                    emotion_diversity = max(emotion_diversity, unique_emotions)
        
        with col1:
            st.metric("Total Sentences", sentence_count)
        
        with col2:
            if sentence_count > 0:
                positive_pct = (positive_sentences / sentence_count) * 100
                st.metric("Positive Sentences", f"{positive_pct:.1f}%")
            else:
                st.metric("Positive Sentences", "0%")
        
        with col3:
            if sentence_count > 0:
                negative_pct = (negative_sentences / sentence_count) * 100
                st.metric("Negative Sentences", f"{negative_pct:.1f}%")
            else:
                st.metric("Negative Sentences", "0%")
        
        with col4:
            st.metric("Emotion Types", emotion_diversity)
        
        # Sentence-level emotion analysis
        if any(f'sentence_{i}_emotions' in df.columns for i in range(1, 6)):
            st.subheader("😊 Sentence-level Emotions")
            
            emotion_data = []
            for i in range(1, 6):
                emotion_col = f'sentence_{i}_emotions'
                if emotion_col in df.columns:
                    emotions = df[emotion_col].dropna().str.split(', ').explode().tolist()
                    emotion_data.extend(emotions)
            
            if emotion_data:
                emotion_counts = pd.Series(emotion_data).value_counts().head(10)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_emotion_bar = px.bar(
                        x=emotion_counts.values,
                        y=emotion_counts.index,
                        orientation='h',
                        title="Top 10 Emotions in Sentences",
                        labels={'x': 'Count', 'y': 'Emotion'}
                    )
                    st.plotly_chart(fig_emotion_bar, use_container_width=True)
                
                with col2:
                    fig_emotion_pie = px.pie(
                        values=emotion_counts.values,
                        names=emotion_counts.index,
                        title="Emotion Distribution"
                    )
                    st.plotly_chart(fig_emotion_pie, use_container_width=True)
        
        # Sample sentences table
        st.subheader("📋 Sample Sentences")
        
        sample_sentences = []
        for _, row in df.head(10).iterrows():
            for i in range(1, 6):
                text_col = f'sentence_{i}_text'
                sentiment_col = f'sentence_{i}_sentiment'
                emotion_col = f'sentence_{i}_emotions'
                
                if text_col in df.columns and pd.notna(row[text_col]):
                    sentence_data = {
                        'Text': row[text_col][:100] + '...' if len(str(row[text_col])) > 100 else row[text_col],
                        'Sentiment': row[sentiment_col] if sentiment_col in df.columns else 'N/A',
                        'Emotions': row[emotion_col] if emotion_col in df.columns else 'N/A'
                    }
                    sample_sentences.append(sentence_data)
        
        if sample_sentences:
            sample_df = pd.DataFrame(sample_sentences)
            st.dataframe(sample_df, use_container_width=True)
    
    # Aspect-based topic analysis (fallback)
    st.subheader("Aspect-based Topic Analysis")
    
    # Create sentences dataframe from aspect analysis
    sentences_data = []
    aspects = ['cleanliness', 'location', 'communication', 'amenities', 'value', 'comfort', 'check_in', 'accuracy']
    
    for idx, row in df.iterrows():
        review_text = str(row['public_review'])
        review_date = row['review_date'] if 'review_date' in row else None
        unit_name = row.get('name', row.get('unit_name', 'Unknown'))  # Use property name if available
        domain = row.get('domain', 'Unknown')
        node_name = row.get('node_name', 'Unknown')
        
        for aspect in aspects:
            mentioned_col = f"{aspect}_mentioned"
            sentiment_col = f"{aspect}_sentiment"
            phrases_col = f"{aspect}_phrases"
            
            if (mentioned_col in row and row[mentioned_col] and 
                sentiment_col in row and phrases_col in row):
                
                # Check if mentioned is actually True (handle string/boolean variations)
                is_mentioned = (row[mentioned_col] == True or row[mentioned_col] == 'True' or row[mentioned_col] == 1)
                
                if is_mentioned:
                    sentiment = row[sentiment_col]
                    phrases = row[phrases_col] if pd.notna(row[phrases_col]) else ""
                    
                    sentences_data.append({
                        'topic': aspect,
                        'tags_sentiments': f"{sentiment} ({phrases})",
                        'text': review_text[:200] + "..." if len(review_text) > 200 else review_text,
                        'property': unit_name,
                        'domain': domain,
                        'node_name': node_name,
                        'date': review_date,
                        'full_sentiment': sentiment
                    })
    
    if sentences_data:
        sentences_df = pd.DataFrame(sentences_data)
        
        # Topic filter
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            topic_filter = st.selectbox("Filter by Topic", ['All'] + list(sentences_df['topic'].unique()))
        
        with col2:
            sentiment_filter = st.selectbox("Filter by Sentiment", ['All'] + list(sentences_df['full_sentiment'].unique()))
        
        with col3:
            domain_filter = st.selectbox("Filter by Domain", ['All'] + list(sentences_df['domain'].unique()))
        
        with col4:
            node_filter = st.selectbox("Filter by Node", ['All'] + list(sentences_df['node_name'].unique()))
        
        with col5:
            st.metric("Total Topic Mentions", len(sentences_df))
        
        # Apply filters
        filtered_sentences = sentences_df.copy()
        if topic_filter != 'All':
            filtered_sentences = filtered_sentences[filtered_sentences['topic'] == topic_filter]
        if sentiment_filter != 'All':
            filtered_sentences = filtered_sentences[filtered_sentences['full_sentiment'] == sentiment_filter]
        if domain_filter != 'All':
            filtered_sentences = filtered_sentences[filtered_sentences['domain'] == domain_filter]
        if node_filter != 'All':
            filtered_sentences = filtered_sentences[filtered_sentences['node_name'] == node_filter]
        
        # Display table
        display_columns = ['topic', 'tags_sentiments', 'text', 'property', 'node_name', 'domain', 'date']
        st.dataframe(filtered_sentences[display_columns], use_container_width=True)
        
        # Topic distribution chart
        st.subheader("Topic Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            topic_counts = filtered_sentences['topic'].value_counts()
            fig_topics = px.bar(
                x=topic_counts.index,
                y=topic_counts.values,
                title="Number of Mentions by Topic",
                labels={'x': 'Topic', 'y': 'Count'}
            )
            fig_topics.update_layout(xaxis_title="Topic", yaxis_title="Count")
            st.plotly_chart(fig_topics, use_container_width=True)
        
        with col2:
            # Topic sentiment breakdown
            topic_sentiment = pd.crosstab(filtered_sentences['topic'], filtered_sentences['full_sentiment'])
            fig_topic_sent = px.bar(
                topic_sentiment,
                title="Topic Sentiment Breakdown",
                color_discrete_map={
                    'positive': '#2ca02c',
                    'negative': '#d62728',
                    'neutral': '#ff7f0e'
                }
            )
            st.plotly_chart(fig_topic_sent, use_container_width=True)
    else:
        st.info("No topic analysis data available. Make sure sentiment analysis has been run.")

def tags_tab(df):
    """Tags and keywords analysis with emotions and themes"""
    st.header("Tags & Themes Analysis")
    
    # Primary emotion analysis
    if 'primary_emotion' in df.columns:
        st.subheader("Primary Emotion Analysis")
        
        col1, col2, col3, col4 = st.columns(4)
        
        emotion_counts = df['primary_emotion'].value_counts()
        total_emotions = len(emotion_counts)
        most_common_emotion = emotion_counts.index[0] if len(emotion_counts) > 0 else 'None'
        emotion_diversity = len(emotion_counts.index)
        
        with col1:
            st.metric("Most Common Emotion", most_common_emotion)
        
        with col2:
            st.metric("Total Emotion Types", emotion_diversity)
        
        with col3:
            if len(emotion_counts) > 0:
                dominant_pct = (emotion_counts.iloc[0] / emotion_counts.sum()) * 100
                st.metric("Dominant Emotion %", f"{dominant_pct:.1f}%")
        
        with col4:
            # Emotion-sentiment alignment
            if 'ensemble_sentiment' in df.columns:
                positive_emotions = df[df['ensemble_sentiment'] == 'positive']['primary_emotion'].count()
                emotion_alignment = (positive_emotions / len(df)) * 100
                st.metric("Positive Alignment", f"{emotion_alignment:.1f}%")
        
        # Emotion distribution
        col1, col2 = st.columns(2)
        
        with col1:
            fig_emotions = px.pie(
                values=emotion_counts.values,
                names=emotion_counts.index,
                title="Primary Emotions Distribution"
            )
            st.plotly_chart(fig_emotions, use_container_width=True)
        
        with col2:
            # Emotion by sentiment
            if 'ensemble_sentiment' in df.columns:
                emotion_sentiment = pd.crosstab(df['primary_emotion'], df['ensemble_sentiment'])
                fig_emotion_sent = px.bar(
                    emotion_sentiment,
                    title="Emotion by Sentiment Breakdown",
                    color_discrete_map={
                        'positive': '#2ca02c',
                        'negative': '#d62728',
                        'neutral': '#ff7f0e'
                    }
                )
                st.plotly_chart(fig_emotion_sent, use_container_width=True)
    
    # Secondary emotions analysis
    if 'secondary_emotions' in df.columns:
        st.subheader("🎭 Secondary Emotions Analysis")
        
        # Extract all secondary emotions
        secondary_emotions = []
        for emotions in df['secondary_emotions'].dropna():
            if isinstance(emotions, str) and emotions.strip():
                emotion_list = [e.strip() for e in emotions.split(',') if e.strip()]
                secondary_emotions.extend(emotion_list)
        
        if secondary_emotions:
            secondary_counts = pd.Series(secondary_emotions).value_counts().head(10)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_secondary = px.bar(
                    x=secondary_counts.values,
                    y=secondary_counts.index,
                    orientation='h',
                    title="Top 10 Secondary Emotions",
                    labels={'x': 'Count', 'y': 'Emotion'}
                )
                st.plotly_chart(fig_secondary, use_container_width=True)
            
            with col2:
                # Emotion complexity (reviews with multiple secondary emotions)
                complex_emotions = df['secondary_emotions'].dropna().str.count(',').fillna(0)
                complexity_counts = complex_emotions.value_counts().sort_index()
                
                fig_complexity = px.bar(
                    x=complexity_counts.index,
                    y=complexity_counts.values,
                    title="Emotion Complexity (Secondary Emotions Count)",
                    labels={'x': 'Number of Secondary Emotions', 'y': 'Review Count'}
                )
                st.plotly_chart(fig_complexity, use_container_width=True)
    
    # Domain-based tagging
    if 'domain' in df.columns:
        st.subheader("Domain-based Analysis")
        
        domain_emotion = pd.crosstab(df['domain'], df['primary_emotion']) if 'primary_emotion' in df.columns else None
        
        if domain_emotion is not None:
            # Domain emotion heatmap
            fig_heatmap = px.imshow(
                domain_emotion.values,
                x=domain_emotion.columns,
                y=domain_emotion.index,
                aspect='auto',
                title="Domain vs Emotion Heatmap",
                labels={'x': 'Emotion', 'y': 'Domain', 'color': 'Count'}
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Node-based tagging
    if 'node_name' in df.columns:
        st.subheader("Node-based Analysis")
        
        node_emotion = pd.crosstab(df['node_name'], df['primary_emotion']) if 'primary_emotion' in df.columns else None
        
        if node_emotion is not None:
            # Node emotion heatmap
            fig_heatmap_node = px.imshow(
                node_emotion.values,
                x=node_emotion.columns,
                y=node_emotion.index,
                aspect='auto',
                title="Node vs Emotion Heatmap",
                labels={'x': 'Emotion', 'y': 'Node Name', 'color': 'Count'}
            )
            st.plotly_chart(fig_heatmap_node, use_container_width=True)
    
    # Theme extraction from aspects
    st.subheader("Aspect-based Themes")
    
    aspects = ['cleanliness', 'location', 'communication', 'amenities', 'value', 'comfort', 'check_in', 'accuracy']
    theme_data = []
    
    for aspect in aspects:
        mentioned_col = f"{aspect}_mentioned"
        sentiment_col = f"{aspect}_sentiment"
        phrases_col = f"{aspect}_phrases"
        
        if all(col in df.columns for col in [mentioned_col, sentiment_col, phrases_col]):
            # Robust handling of mentioned_count - handle all possible data types
            try:
                # First, try to get the sum directly
                raw_sum = df[mentioned_col].sum()
                if isinstance(raw_sum, (int, float)):
                    mentioned_count = int(raw_sum)
                else:
                    # If sum is a string, count True-like values manually
                    true_mask = (df[mentioned_col] == True) | (df[mentioned_col] == 'True') | (df[mentioned_col] == 1) | (df[mentioned_col] == '1')
                    mentioned_count = int(true_mask.sum())
            except (ValueError, TypeError, AttributeError) as e:
                # Final fallback: count True-like values
                true_mask = (df[mentioned_col] == True) | (df[mentioned_col] == 'True') | (df[mentioned_col] == 1) | (df[mentioned_col] == '1')
                mentioned_count = int(true_mask.sum())
            
            # Ensure mentioned_count is definitely an integer
            mentioned_count = int(mentioned_count) if mentioned_count is not None else 0
            
            if mentioned_count > 0:
                # Create a consistent boolean mask for filtering
                mentioned_mask = (df[mentioned_col] == True) | (df[mentioned_col] == 'True') | (df[mentioned_col] == 1) | (df[mentioned_col] == '1')
                
                positive_count = int((mentioned_mask & (df[sentiment_col] == 'positive')).sum())
                negative_count = int((mentioned_mask & (df[sentiment_col] == 'negative')).sum())
                
                theme_data.append({
                    'Aspect': aspect.title(),
                    'Total Mentions': mentioned_count,
                    'Positive': positive_count,
                    'Negative': negative_count,
                    'Sentiment Ratio': (positive_count / mentioned_count) if mentioned_count > 0 else 0
                })
    
    if theme_data:
        theme_df = pd.DataFrame(theme_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Aspect mentions
            fig_aspects = px.bar(
                theme_df,
                x='Aspect',
                y='Total Mentions',
                title="Aspect Mention Frequency",
                labels={'x': 'Aspect', 'y': 'Total Mentions'}
            )
            fig_aspects.update_xaxes(tickangle=45)
            st.plotly_chart(fig_aspects, use_container_width=True)
        
        with col2:
            # Sentiment ratio
            fig_ratio = px.bar(
                theme_df,
                x='Aspect',
                y='Sentiment Ratio',
                title="Aspect Sentiment Ratio (Positive/Total)",
                labels={'x': 'Aspect', 'y': 'Positive Sentiment Ratio'},
                color='Sentiment Ratio',
                color_continuous_midpoint=0,
                range_color=[-1, 1],
                color_continuous_scale='RdYlGn'
            )
            fig_ratio.update_xaxes(tickangle=45)
            st.plotly_chart(fig_ratio, use_container_width=True)

    
    # Aspect Details and Keyword Extraction side by side
    col1, col2 = st.columns(2)
    
    with col1:
        # Aspect details table (moved here)
        if theme_data:
            st.subheader("Aspect Details")
            st.dataframe(theme_df, use_container_width=True)
    
    with col2:
        # Tag extraction and keyword analysis (moved here)
        st.subheader("Keyword Extraction")
        
        # TF-IDF based keyword extraction
        if 'public_review' in df.columns and len(df) > 0:
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
                from collections import Counter
                import re
                
                # Clean and prepare text
                reviews_text = df['public_review'].dropna().tolist()
                
                if len(reviews_text) > 0:
                    # Basic keyword extraction using TF-IDF
                    vectorizer = TfidfVectorizer(
                        max_features=50,
                        stop_words='english',
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.8
                    )
                    
                    try:
                        tfidf_matrix = vectorizer.fit_transform(reviews_text)
                        feature_names = vectorizer.get_feature_names_out()
                        
                        # Get average TF-IDF scores
                        mean_scores = tfidf_matrix.mean(axis=0).A1
                        keyword_scores = list(zip(feature_names, mean_scores))
                        keyword_scores.sort(key=lambda x: x[1], reverse=True)

                        # Top keywords by TF-IDF score
                        top_keywords = keyword_scores[:15]
                        keyword_df = pd.DataFrame(top_keywords, columns=['Keyword', 'TF-IDF Score'])
                        
                        # Sort for display so highest scores are at the top
                        keyword_df_sorted = keyword_df.sort_values('TF-IDF Score', ascending=True)
                        
                        fig_keywords = px.bar(
                            keyword_df_sorted,
                            x='TF-IDF Score',
                            y='Keyword',
                            orientation='h',
                            labels={'x': 'TF-IDF Score', 'y': 'Keyword'}
                        )
                        st.plotly_chart(fig_keywords, use_container_width=True)
                            
                    except Exception as e:
                        st.warning(f"TF-IDF analysis failed: {e}")
                        # Fallback to simple word frequency
                        all_text = ' '.join(reviews_text).lower()
                        words = re.findall(r'\b[a-zA-Z]{3,}\b', all_text)
                        
                        # Filter out common stop words
                        stop_words = {'the', 'and', 'was', 'were', 'are', 'is', 'it', 'to', 'of', 'for', 'in', 'on', 'at', 'by', 'with', 'from', 'this', 'that', 'they', 'we', 'you', 'have', 'had', 'has', 'will', 'would', 'could', 'should', 'very', 'really', 'just', 'only', 'also', 'but', 'so', 'as', 'an', 'a'}
                        filtered_words = [word for word in words if word not in stop_words and len(word) > 3]
                        
                        word_counts = Counter(filtered_words).most_common(15)
                        
                        if word_counts:
                            word_df = pd.DataFrame(word_counts, columns=['Word', 'Frequency'])
                            
                            fig_words = px.bar(
                                word_df,
                                x='Frequency',
                                y='Word',
                                orientation='h',
                                title="Most Frequent Words",
                                labels={'x': 'Frequency', 'y': 'Word'}
                            )
                            st.plotly_chart(fig_words, use_container_width=True)
                else:
                    st.info("No review text available for keyword extraction.")
                    
            except ImportError:
                st.warning("scikit-learn not available for TF-IDF analysis. Install with: pip install scikit-learn")
            except Exception as e:
                st.error(f"Error in keyword extraction: {e}")
        else:
            st.info("No review text available for keyword extraction.")
    


def summaries_tab(df):
    """Property-specific LLM summaries tab"""
    st.header("Property Summaries")
    
    # Import required libraries for LLM
    try:
        from openai import OpenAI
        import json
        from config import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_TEMPERATURE, OPENAI_MAX_TOKENS
    except ImportError as e:
        st.error(f"Required libraries not available: {e}")
        return
    
    # Check if we have property data
    if 'name' not in df.columns:
        st.error("Property name data not available. Please ensure property data is loaded.")
        return
    
    # Create summary CSV file path
    summary_file = Path("analysis_results/property_summaries.csv")
    
    # Load existing summaries if they exist
    existing_summaries = {}
    if summary_file.exists():
        try:
            summary_df = pd.read_csv(summary_file)
            existing_summaries = {row['property_name']: row for _, row in summary_df.iterrows()}
            st.sidebar.success(f"✅ Loaded {len(existing_summaries)} existing summaries")
        except Exception as e:
            st.sidebar.warning(f"⚠️ Could not load existing summaries: {e}")
    
    # Property selection
    available_properties = sorted(df['name'].dropna().unique().tolist())


    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        selected_property = st.selectbox(
            "Select Property for Summary",
            available_properties,
            help="Choose a property to generate or view its summary"
        )
        
    # Date range filter for summary generation (separate from sidebar filters)
    with col2:
        if 'review_date' in df.columns and df['review_date'].notna().any():
            # Convert to datetime if not already
            df['review_date'] = pd.to_datetime(df['review_date'], errors='coerce')
            
            # Get date range for selected property if one is selected, otherwise for all data
            if selected_property:
                property_data = df[df['name'] == selected_property]
                if len(property_data) > 0:
                    min_date = property_data['review_date'].min().date()
                    max_date = property_data['review_date'].max().date()
                else:
                    min_date = df['review_date'].min().date()
                    max_date = df['review_date'].max().date()
            else:
                min_date = df['review_date'].min().date()
                max_date = df['review_date'].max().date()
            
            # Single date range input
            date_range = st.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                help="Select the date range for reviews to include in the AI summary"
            )
            
            # Extract start and end dates
            if date_range and len(date_range) == 2:
                start_date, end_date = date_range
                # Validate date range
                if start_date > end_date:
                    st.error("❌ Start date must be before or equal to end date.")
                    return
            else:
                start_date = None
                end_date = None
        else:
            start_date = None
            end_date = None
    
    with col3:
        generate_button = st.button(
            "Generate Summary", 
            type="primary",
            help="Generate AI-powered summary for the selected property"
        )
    

    
    if selected_property:
        # Filter reviews for selected property
        property_reviews = df[df['name'] == selected_property].copy()
        
        # Apply date filter if dates are selected
        if start_date and end_date and 'review_date' in property_reviews.columns:
            property_reviews = property_reviews[
                (property_reviews['review_date'].dt.date >= start_date) &
                (property_reviews['review_date'].dt.date <= end_date)
            ]
        
        # Property overview metrics
        st.subheader(f"{selected_property}")
        
        # Show date range info if applied
        if start_date and end_date:
            st.info(f"📅 Analyzing reviews from {start_date.strftime('%B %d, %Y')} to {end_date.strftime('%B %d, %Y')}")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            review_count = len(property_reviews)
            st.metric("Reviews in Range", review_count)
        
        with col2:
            if 'star_rating' in property_reviews.columns and len(property_reviews) > 0:
                avg_rating = property_reviews['star_rating'].mean()
                st.metric("Average Rating", f"{avg_rating:.2f}/5.0")
            else:
                st.metric("Average Rating", "N/A")
        
        with col3:
            if 'domain' in property_reviews.columns:
                domain = property_reviews['domain'].iloc[0] if len(property_reviews) > 0 else 'Unknown'
                st.metric("Domain", domain)
        
        with col4:
            # Check if summary exists
            has_existing_summary = selected_property in existing_summaries
            status = "✅ Generated" if has_existing_summary else "❌ Not Generated"
            st.metric("Summary Status", status)
        
        # Generate or display summary
        if generate_button:
            if review_count == 0:
                st.error("No reviews found for this property.")
            else:
                # Generate new summary
                with st.spinner(f"Generating AI summary for {selected_property}..."):
                    summary_result = generate_property_summary(property_reviews, selected_property)
                    
                    if summary_result:
                        # Save to CSV
                        save_summary_to_csv(summary_result, summary_file)
                        existing_summaries[selected_property] = summary_result
                        st.success("✅ Summary generated and saved!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to generate summary. Please try again.")
        
        # Display summary if it exists
        if selected_property in existing_summaries:
            summary_data = existing_summaries[selected_property]
            
            st.markdown("---")
            st.subheader("📝 AI-Generated Summary")
            
            # Show generation date
            if 'generated_at' in summary_data:
                st.caption(f"Generated on: {summary_data['generated_at']}")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### ✅ **Strengths**")
                strengths_text = summary_data.get('strengths', '') or ''
                # Ensure it's a string
                strengths_text = str(strengths_text) if strengths_text is not None else ''
                if strengths_text and strengths_text.strip():
                    # Parse bullet points
                    strengths_lines = [line.strip() for line in strengths_text.split('\n') if line.strip()]
                    for strength in strengths_lines:
                        if strength.startswith('•') or strength.startswith('-') or strength.startswith('*'):
                            st.markdown(f"✅ {strength[1:].strip()}")
                        else:
                            st.markdown(f"✅ {strength}")
                else:
                    st.info("No specific strengths identified.")
            
            with col2:
                st.markdown("### ⚠️ **Areas for Improvement**")
                improvements_text = summary_data.get('improvements', '') or ''
                # Ensure it's a string
                improvements_text = str(improvements_text) if improvements_text is not None else ''
                if improvements_text and improvements_text.strip():
                    # Parse bullet points
                    improvement_lines = [line.strip() for line in improvements_text.split('\n') if line.strip()]
                    for improvement in improvement_lines:
                        if improvement.startswith('•') or improvement.startswith('-') or improvement.startswith('*'):
                            st.markdown(f"⚠️ {improvement[1:].strip()}")
                        else:
                            st.markdown(f"⚠️ {improvement}")
                else:
                    st.info("No specific improvements suggested.")
            
            # Show raw reviews used for summary
            with st.expander(f"📖 View Reviews Used ({review_count} reviews)"):
                display_cols = ['review_date', 'public_review', 'star_rating']
                # Add sentiment columns if available
                if 'llm_overall_sentiment' in property_reviews.columns:
                    display_cols.append('llm_overall_sentiment')
                elif 'ensemble_sentiment' in property_reviews.columns:
                    display_cols.append('ensemble_sentiment')
                
                # Filter to existing columns
                display_cols = [col for col in display_cols if col in property_reviews.columns]
                
                st.dataframe(
                    property_reviews[display_cols].sort_values('review_date', ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
        
        elif review_count > 0:
            st.info("💡 Click 'Generate Summary' to create an AI-powered analysis of this property's reviews.")
        
        # Summary management section
        if existing_summaries:
            st.markdown("---")
            st.subheader("📊 Summary Management")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Summaries Generated", len(existing_summaries))
            
            with col2:
                if st.button("🗑️ Clear All Summaries", type="secondary", help="Delete all generated summaries"):
                    if summary_file.exists():
                        summary_file.unlink()
                        st.success("All summaries cleared!")
                        st.rerun()

def generate_property_summary(property_reviews, property_name):
    """Generate LLM-based summary for a property"""
    try:
        from openai import OpenAI
        from config import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_TEMPERATURE, OPENAI_MAX_TOKENS
        
        # Validate API key
        if not OPENAI_API_KEY:
            st.error("OpenAI API key not configured")
            return None
        
        # Initialize OpenAI client
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Prepare reviews text
        reviews_text = ""
        for _, review in property_reviews.iterrows():
            rating = f"Rating: {review.get('star_rating', 'N/A')}/5"
            review_content = review.get('public_review', '')
            reviews_text += f"{rating}\n{review_content}\n\n"
        
        # Create prompt
        prompt = f"""
You are analyzing customer reviews for a vacation rental property named "{property_name}".

Please analyze all the reviews below and provide:
1. Up to 4 bullet points for STRENGTHS (what guests love most)
2. Up to 4 bullet points for IMPROVEMENTS (areas that need attention)

If there are no clear strengths or improvements to identify, leave that section blank.

Reviews to analyze:
{reviews_text}

Respond in JSON format:
{{
    "strengths": "• Strength 1\\n• Strength 2\\n• Strength 3\\n• Strength 4",
    "improvements": "• Improvement 1\\n• Improvement 2\\n• Improvement 3\\n• Improvement 4"
}}

Important: Only include bullet points that are clearly supported by the reviews. If there are fewer than 4 points for either category, that's fine. If there are no points for a category, use an empty string.
        """
        
        # Make API call
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are an expert at analyzing customer feedback for vacation rental properties. You must respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=OPENAI_TEMPERATURE,
            max_tokens=OPENAI_MAX_TOKENS
        )
        
        response_content = response.choices[0].message.content.strip()
        
        # Clean response
        if response_content.startswith('```json'):
            response_content = response_content.replace('```json', '').replace('```', '').strip()
        elif response_content.startswith('```'):
            response_content = response_content.replace('```', '').strip()
        
        # Parse JSON
        result = json.loads(response_content)
        
        # Ensure strengths and improvements are strings
        if 'strengths' in result:
            result['strengths'] = str(result['strengths']) if result['strengths'] is not None else ''
        else:
            result['strengths'] = ''
            
        if 'improvements' in result:
            result['improvements'] = str(result['improvements']) if result['improvements'] is not None else ''
        else:
            result['improvements'] = ''
        
        # Add metadata
        result['property_name'] = property_name
        result['review_count'] = len(property_reviews)
        result['average_rating'] = property_reviews['star_rating'].mean() if 'star_rating' in property_reviews.columns else None
        result['generated_at'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return result
        
    except Exception as e:
        st.error(f"Error generating summary: {e}")
        return None

def save_summary_to_csv(summary_data, file_path):
    """Save or update summary data to CSV file"""
    try:
        # Create directory if it doesn't exist
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing data if file exists
        if file_path.exists():
            existing_df = pd.read_csv(file_path)
            # Remove existing entry for this property if it exists
            existing_df = existing_df[existing_df['property_name'] != summary_data['property_name']]
        else:
            existing_df = pd.DataFrame()
        
        # Add new summary
        new_row = pd.DataFrame([summary_data])
        updated_df = pd.concat([existing_df, new_row], ignore_index=True)
        
        # Save to CSV
        updated_df.to_csv(file_path, index=False)
        
    except Exception as e:
        st.error(f"Error saving summary: {e}")

def main():
    """Main dashboard application"""
    st.title("Customer Sentiment Analysis Dashboard")
    st.markdown("---")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Create filters
    filters = create_filters(df)
    
    # Apply filters
    filtered_df = apply_filters(df, filters)
    
    # Show filtered data info
    st.sidebar.markdown(f"**Showing {len(filtered_df)} of {len(df)} reviews**")
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "📝 Reviews", "📄 Sentences", "🏷️ Tags", "📋 Summaries"])
    
    with tab1:
        dashboard_tab(filtered_df)
    
    with tab2:
        reviews_tab(filtered_df)
    
    with tab3:
        sentences_tab(filtered_df)
    
    with tab4:
        tags_tab(filtered_df)
    
    with tab5:
        summaries_tab(df)  # Pass original df so summaries can apply its own filtering

if __name__ == "__main__":
    main()
