import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import os
import json
import urllib.request
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from datetime import datetime, timedelta
import re
from collections import deque
import warnings
import time
import random

# Suppress warnings
warnings.filterwarnings('ignore')

# Set up the page
st.set_page_config(
    page_title="AI Stock Market Predictor with Sentiment Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .positive {
        color: #2ecc71;
        font-weight: bold;
    }
    .negative {
        color: #e74c3c;
        font-weight: bold;
    }
    .card {
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 15px;
        background-color: #f8f9fa;
    }
    .sentiment-score {
        font-size: 1.8rem;
        font-weight: bold;
        text-align: center;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .positive-bg {
        background-color: #d4edda;
        color: #155724;
    }
    .negative-bg {
        background-color: #f8d7da;
        color: #721c24;
    }
    .neutral-bg {
        background-color: #e2e3e5;
        color: #383d41;
    }
    .prediction-positive {
        border-left: 5px solid #2ecc71;
        padding-left: 10px;
        background: linear-gradient(90deg, #d4edda, #f8f9fa);
    }
    .prediction-negative {
        border-left: 5px solid #e74c3c;
        padding-left: 10px;
        background: linear-gradient(90deg, #f8d7da, #f8f9fa);
    }
    .prediction-hold {
        border-left: 5px solid #ffc107;
        padding-left: 10px;
        background: linear-gradient(90deg, #fff3cd, #f8f9fa);
    }
</style>
""", unsafe_allow_html=True)

# App title
st.markdown('<h1 class="main-header">🤖 AI Stock Market Predictor with Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown("""
This advanced application combines technical stock analysis with real-time news sentiment analysis 
to provide comprehensive market insights.
""")

# Initialize session states
if 'news_data' not in st.session_state:
    st.session_state.news_data = pd.DataFrame(columns=['Title', 'Description', 'Sentiment', 'Confidence', 'Timestamp'])
if 'sentiment_history' not in st.session_state:
    st.session_state.sentiment_history = deque(maxlen=50)
if 'last_fetch_time' not in st.session_state:
    st.session_state.last_fetch_time = None
if 'analysis_report' not in st.session_state:
    st.session_state.analysis_report = ""
if 'stock_cache' not in st.session_state:
    st.session_state.stock_cache = {}

# ==================== SENTIMENT ANALYSIS FUNCTIONS ====================

def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r'[^a-zA-Z\s]', ' ', str(text))
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def create_sample_dataset():
    """Create a guaranteed sample dataset for training"""
    sample_data = pd.DataFrame({
        'Sentence': [
            # Positive samples
            'Company shares surge after positive earnings report',
            'Stock market reaches all time high records',
            'Profits increase significantly this quarter',
            'New product launch exceeds expectations',
            'Company announces major expansion plans',
            'Revenue growth beats analyst predictions',
            'Dividend increase announced for shareholders',
            'Merger creates market leading company',
            'Innovation drives competitive advantage',
            'Strong demand boosts sales figures',
            # Negative samples
            'Stock prices plummet due to market uncertainty',
            'Company reports significant financial losses',
            'Sales decline amid economic slowdown',
            'Layoffs announced due to restructuring',
            'Competition intensifies affecting market share',
            'Regulatory challenges impact operations',
            'Supply chain disruptions cause delays',
            'Debt levels rise creating financial pressure',
            'Product recall affects company reputation',
            'Management changes create uncertainty',
        ],
        'Sentiment': ['positive'] * 10 + ['negative'] * 10
    })
    sample_data['Sentence'] = sample_data['Sentence'].apply(clean_text)
    return sample_data

@st.cache_resource
def load_sentiment_model():
    try:
        data = create_sample_dataset()
        
        # Try to load additional datasets
        for filename in ["Sentiment_Stock_data.csv", "Sentiment_Stock_data_enhanced.csv"]:
            try:
                if os.path.exists(filename):
                    additional_data = pd.read_csv(filename)
                    if len(additional_data) > 0:
                        additional_data['Sentence'] = additional_data['Sentence'].apply(clean_text)
                        additional_data = additional_data[additional_data['Sentiment'].isin(['positive', 'negative'])]
                        additional_data = additional_data[additional_data['Sentence'].str.len() > 0]
                        if len(additional_data) > 0:
                            data = pd.concat([data, additional_data], ignore_index=True)
            except Exception:
                continue
        
        data = data.drop_duplicates()
        
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True,
            min_df=1,
            max_features=1000
        )

        X = vectorizer.fit_transform(data['Sentence'])
        
        if len(vectorizer.vocabulary_) == 0:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                lowercase=True,
                min_df=1,
                max_features=1000,
                stop_words=None
            )
            X = vectorizer.fit_transform(data['Sentence'])
        
        NB = MultinomialNB()
        NB.fit(X, data['Sentiment'])
        
        return vectorizer, NB, data
    except Exception as e:
        st.error(f"Error loading sentiment model: {str(e)}")
        # Fallback
        data = create_sample_dataset()
        vectorizer = TfidfVectorizer(ngram_range=(1, 1), stop_words=None, lowercase=True, min_df=1)
        X = vectorizer.fit_transform(data['Sentence'])
        NB = MultinomialNB()
        NB.fit(X, data['Sentiment'])
        return vectorizer, NB, data

# Load sentiment model
vectorizer, sentiment_model, sentiment_data = load_sentiment_model()

def fetch_news(stock_symbol=None):
    try:
        apikey = "0235be61680e03536cfdc55b496c48dc"  # Replace with your API key
        base_url = "https://gnews.io/api/v4/top-headlines"
        
        if stock_symbol:
            # Try to fetch news specific to the stock
            url = f"{base_url}?q={stock_symbol}&lang=en&max=10&apikey={apikey}"
        else:
            # Fallback to general business news
            url = f"{base_url}?category=business&lang=en&country=us&max=10&apikey={apikey}"
        
        with urllib.request.urlopen(url) as response:
            data = json.loads(response.read().decode("utf-8"))
            articles = data.get("articles", [])
            
            new_articles = []
            for article in articles:
                text_to_analyze = clean_text(f"{article['title']} {article.get('description', '')}")
                
                if len(text_to_analyze) > 0:
                    X_input = vectorizer.transform([text_to_analyze])
                    confidence_scores = sentiment_model.predict_proba(X_input)[0]
                    
                    negative_confidence = confidence_scores[0]
                    positive_confidence = confidence_scores[1]
                    
                    if positive_confidence > 0.5:
                        predicted_class = 'positive'
                        confidence = positive_confidence
                    else:
                        predicted_class = 'negative'
                        confidence = negative_confidence
                    
                    new_articles.append({
                        'Title': article['title'],
                        'Description': article.get('description', ''),
                        'Sentiment': predicted_class,
                        'Confidence': confidence,
                        'Timestamp': datetime.now()
                    })
            
            return new_articles
    except Exception as e:
        st.error(f"Error fetching news: {str(e)}")
        return []

def analyze_sentiment(text):
    cleaned_text = clean_text(text)
    if len(cleaned_text) == 0:
        return None, None
    
    try:
        X_input = vectorizer.transform([cleaned_text])
        confidence_scores = sentiment_model.predict_proba(X_input)[0]
        
        negative_confidence = confidence_scores[0]
        positive_confidence = confidence_scores[1]
        
        if positive_confidence > 0.5:
            predicted_class = 'positive'
            confidence = positive_confidence
        else:
            predicted_class = 'negative'
            confidence = negative_confidence
        
        return predicted_class, confidence
    except Exception as e:
        st.error(f"Error during sentiment prediction: {str(e)}")
        return None, None

def generate_sentiment_report(news_df):
    if len(news_df) == 0:
        return "No news data available for analysis.", 0.5, "neutral"
    
    sentiment_scores = [1 if s == 'positive' else 0 for s in news_df['Sentiment']]
    avg_sentiment = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0
    positive_count = sum(1 for s in sentiment_scores if s == 1)
    negative_count = len(sentiment_scores) - positive_count
    
    report = f"## Market Sentiment Analysis Report\n\n"
    report += f"**Analysis Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    report += f"**Total News Analyzed:** {len(news_df)}\n\n"
    report += f"**Positive News:** {positive_count} ({positive_count/len(news_df)*100:.1f}%)\n\n"
    report += f"**Negative News:** {negative_count} ({negative_count/len(news_df)*100:.1f}%)\n\n"
    report += f"**Overall Sentiment Score:** {avg_sentiment:.2f}/1.00\n\n"
    
    # Sentiment interpretation
    if avg_sentiment >= 0.7:
        report += "**Market Outlook:** 🟢 Strongly Positive\n\n"
        sentiment_impact = "positive"
    elif avg_sentiment >= 0.6:
        report += "**Market Outlook:** 🟡 Moderately Positive\n\n"
        sentiment_impact = "slightly_positive"
    elif avg_sentiment >= 0.4:
        report += "**Market Outlook:** ⚪ Neutral\n\n"
        sentiment_impact = "neutral"
    elif avg_sentiment >= 0.3:
        report += "**Market Outlook:** 🟠 Moderately Negative\n\n"
        sentiment_impact = "slightly_negative"
    else:
        report += "**Market Outlook:** 🔴 Strongly Negative\n\n"
        sentiment_impact = "negative"
    
    return report, avg_sentiment, sentiment_impact

def fetch_and_analyze_news(stock_symbol=None):
    with st.spinner("Fetching and analyzing latest news..."):
        new_articles = fetch_news(stock_symbol)
        
        if new_articles:
            new_df = pd.DataFrame(new_articles)
            
            if len(st.session_state.news_data) == 0:
                st.session_state.news_data = new_df
            else:
                st.session_state.news_data = pd.concat([st.session_state.news_data, new_df], ignore_index=True)
            
            st.session_state.news_data = st.session_state.news_data.drop_duplicates(subset=['Title'])
            
            sentiment_score = sum(1 if s == 'positive' else 0 for s in new_df['Sentiment']) / len(new_df)
            st.session_state.sentiment_history.append({
                'timestamp': datetime.now(),
                'score': sentiment_score,
                'positive_count': sum(1 for s in new_df['Sentiment'] if s == 'positive'),
                'negative_count': sum(1 for s in new_df['Sentiment'] if s == 'negative')
            })
            
            st.session_state.last_fetch_time = datetime.now()
            
            report, avg_sentiment, sentiment_impact = generate_sentiment_report(st.session_state.news_data)
            st.session_state.analysis_report = report
            
            st.success(f"Fetched and analyzed {len(new_df)} news articles!")
            return avg_sentiment, sentiment_impact
        else:
            st.error("No news articles were fetched.")
            return 0.5, "neutral"  # Default neutral sentiment

# ==================== STOCK ANALYSIS FUNCTIONS ====================

def simple_moving_average(data, window=20):
    """Calculate simple moving average"""
    return data.rolling(window=window).mean()

def calculate_rsi(data, window=14):
    """Calculate Relative Strength Index"""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def get_stock_data_with_retry(stock_symbol, start_date, end_date, max_retries=3):
    """Get stock data with retry logic and caching"""
    
    # Check cache first
    cache_key = f"{stock_symbol}_{start_date}_{end_date}"
    if cache_key in st.session_state.stock_cache:
        return st.session_state.stock_cache[cache_key]
    
    for attempt in range(max_retries):
        try:
            # Add delay between retries
            if attempt > 0:
                delay = random.uniform(2, 5)  # Random delay between 2-5 seconds
                time.sleep(delay)
                st.info(f"Retry {attempt + 1}/{max_retries} for {stock_symbol}...")
            
            # Try different yfinance parameters
            data = yf.download(
                stock_symbol, 
                start=start_date, 
                end=end_date, 
                auto_adjust=True, 
                progress=False,
                threads=False  # Disable threading to reduce rate limits
            )
            
            if data.empty:
                # Try alternative approach - use Ticker instead
                ticker = yf.Ticker(stock_symbol)
                hist = ticker.history(start=start_date, end=end_date, auto_adjust=True)
                
                if not hist.empty:
                    data = hist
                else:
                    # Try with a different date range
                    st.warning(f"Attempt {attempt + 1}: No data found for {stock_symbol}. Trying alternative approach...")
                    continue
            
            # If we get here with data, cache and return it
            if not data.empty:
                st.session_state.stock_cache[cache_key] = data
                return data
                
        except Exception as e:
            error_msg = str(e)
            if "rate limit" in error_msg.lower() or "too many requests" in error_msg.lower():
                st.warning(f"Rate limit hit on attempt {attempt + 1}. Waiting...")
                time.sleep(10)  # Longer wait for rate limits
                continue
            else:
                st.error(f"Error fetching {stock_symbol}: {error_msg}")
    
    # If all retries failed, try using sample data as fallback
    st.error(f"Failed to fetch data for {stock_symbol} after {max_retries} attempts.")
    return create_sample_stock_data(stock_symbol)

def create_sample_stock_data(symbol):
    """Create sample stock data when real data is unavailable"""
    dates = pd.date_range(start='2023-01-01', end=datetime.now(), freq='D')
    np.random.seed(42)  # For reproducible results
    
    # Create realistic-looking stock data
    base_price = 150 if symbol == 'AAPL' else 100
    returns = np.random.normal(0.001, 0.02, len(dates))  # Daily returns
    prices = base_price * (1 + returns).cumprod()
    
    data = pd.DataFrame({
        'Open': prices * 0.99,
        'High': prices * 1.02,
        'Low': prices * 0.98,
        'Close': prices,
        'Volume': np.random.randint(1000000, 50000000, len(dates))
    }, index=dates)
    
    st.info(f"Using sample data for {symbol} (real data unavailable due to rate limits)")
    return data

def predict_stock_trend(stock_symbol, start_date, end_date):
    """Simple trend prediction using technical indicators"""
    try:
        # Fetch stock data with retry logic
        data = get_stock_data_with_retry(stock_symbol, start_date, end_date)
        if data is None or data.empty:
            st.error(f"No data available for {stock_symbol}")
            return None, None, None
        
        # Ensure we have the Close column
        if 'Close' not in data.columns:
            st.error("No 'Close' price data available")
            return None, None, None
        
        # Calculate technical indicators
        data['SMA_20'] = simple_moving_average(data['Close'], 20)
        data['SMA_50'] = simple_moving_average(data['Close'], 50)
        data['RSI'] = calculate_rsi(data['Close'])
        
        # Get the last valid values (avoid NaN issues)
        last_valid_data = data.dropna()
        
        if len(last_valid_data) == 0:
            st.error("Insufficient data for analysis after calculating indicators.")
            return None, None, None
            
        # Get the latest values
        current_price = last_valid_data['Close'].iloc[-1]
        sma_20 = last_valid_data['SMA_20'].iloc[-1]
        sma_50 = last_valid_data['SMA_50'].iloc[-1]
        rsi = last_valid_data['RSI'].iloc[-1]
        
        # Generate simple prediction based on technical indicators
        if pd.notna(current_price) and pd.notna(sma_20) and pd.notna(sma_50) and pd.notna(rsi):
            if current_price > sma_20 and current_price > sma_50 and rsi < 70:
                trend = "bullish"
                confidence = 0.7
            elif current_price < sma_20 and current_price < sma_50 and rsi > 30:
                trend = "bearish"
                confidence = 0.7
            else:
                trend = "neutral"
                confidence = 0.5
        else:
            trend = "neutral"
            confidence = 0.5
        
        return data, trend, confidence
        
    except Exception as e:
        st.error(f"An error occurred during analysis: {e}")
        return None, None, None

def generate_trading_recommendation(data, sentiment_impact, sentiment_score):
    """Generate trading recommendation based on technical and sentiment analysis"""
    
    if data is None:
        return "Insufficient data for recommendation", "neutral"
    
    try:
        # Get the last valid data points
        last_valid_data = data.dropna()
        
        if len(last_valid_data) == 0:
            return "Insufficient data for analysis", "neutral"
            
        # Calculate technical indicators
        current_price = last_valid_data['Close'].iloc[-1]
        sma_20 = last_valid_data['SMA_20'].iloc[-1] if 'SMA_20' in last_valid_data.columns else current_price
        sma_50 = last_valid_data['SMA_50'].iloc[-1] if 'SMA_50' in last_valid_data.columns else current_price
        rsi = last_valid_data['RSI'].iloc[-1] if 'RSI' in last_valid_data.columns else 50
        
        # Determine technical trend
        if pd.notna(current_price) and pd.notna(sma_20) and pd.notna(sma_50):
            if current_price > sma_20 and current_price > sma_50:
                technical_trend = "bullish"
            elif current_price < sma_20 and current_price < sma_50:
                technical_trend = "bearish"
            else:
                technical_trend = "neutral"
        else:
            technical_trend = "neutral"
        
        # RSI analysis
        if pd.notna(rsi):
            if rsi < 30:
                rsi_signal = "oversold"
            elif rsi > 70:
                rsi_signal = "overbought"
            else:
                rsi_signal = "neutral"
        else:
            rsi_signal = "neutral"
        
        # Generate recommendation based on combined analysis
        if (sentiment_impact == "positive" and technical_trend == "bullish" and rsi_signal != "overbought"):
            recommendation = "STRONG BUY"
            confidence = "high"
            reasoning = "Positive sentiment combined with bullish technical indicators and reasonable RSI levels."
        elif (sentiment_impact == "negative" and technical_trend == "bearish" and rsi_signal != "oversold"):
            recommendation = "STRONG SELL"
            confidence = "high"
            reasoning = "Negative sentiment combined with bearish technical indicators and high RSI levels."
        elif sentiment_impact == "positive" and technical_trend != "bearish":
            recommendation = "BUY"
            confidence = "medium"
            reasoning = "Positive sentiment with neutral to positive technical indicators."
        elif sentiment_impact == "negative" and technical_trend != "bullish":
            recommendation = "SELL"
            confidence = "medium"
            reasoning = "Negative sentiment with neutral to negative technical indicators."
        elif rsi_signal == "oversold" and sentiment_score > 0.4:
            recommendation = "BUY"
            confidence = "medium"
            reasoning = "Oversold conditions with neutral to positive sentiment."
        elif rsi_signal == "overbought" and sentiment_score < 0.6:
            recommendation = "SELL"
            confidence = "medium"
            reasoning = "Overbought conditions with neutral to negative sentiment."
        else:
            recommendation = "HOLD"
            confidence = "low"
            reasoning = "Mixed signals from technical and sentiment analysis. Wait for clearer trends."
        
        full_recommendation = f"{recommendation} (Confidence: {confidence})"
        
        detailed_report = f"""
## Trading Recommendation: {full_recommendation}

### Analysis Summary:
- **Sentiment Impact**: {sentiment_impact.replace('_', ' ').title()}
- **Sentiment Score**: {sentiment_score:.2f}/1.00
- **Technical Trend**: {technical_trend.title()}
- **RSI Signal**: {rsi_signal.title()} (RSI: {rsi:.1f})
- **Current Price**: ${current_price:.2f}
- **vs 20-day SMA**: {'Above' if current_price > sma_20 else 'Below'} (${sma_20:.2f})
- **vs 50-day SMA**: {'Above' if current_price > sma_50 else 'Below'} (${sma_50:.2f})

### Reasoning:
{reasoning}

### Key Factors:
1. Market sentiment analysis from recent news
2. Technical analysis (Moving Averages, RSI)
3. Combined risk assessment
"""
        
        return detailed_report, recommendation.lower()
    
    except Exception as e:
        return f"Error generating recommendation: {str(e)}", "neutral"

# ==================== STREAMLIT UI ====================

# Sidebar
with st.sidebar:
    st.header("Stock Analysis Settings")
    
    stock = st.text_input("Enter Stock Symbol:", "AAPL")
    start_date = st.date_input("Start Date", pd.to_datetime("2024-01-01"))  # Shorter period
    end_date = st.date_input("End Date", pd.to_datetime(datetime.now().date() + timedelta(days=1)))
    
    st.header("Sentiment Analysis")
    
    if st.button("Fetch Related News", use_container_width=True):
        with st.spinner("Fetching news..."):
            sentiment_score, sentiment_impact = fetch_and_analyze_news(stock)
    
    auto_fetch = st.toggle("Auto-fetch news", value=False)
    
    st.header("Model Information")
    st.info(f"Sentiment Model: {len(sentiment_data)} training samples")
    
    # Popular stock examples
    st.header("Popular Stocks")
    popular_stocks = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "META", "NFLX", "NVDA"]
    cols = st.columns(4)
    for i, stock_example in enumerate(popular_stocks):
        if cols[i % 4].button(stock_example):
            st.session_state.stock_symbol = stock_example
            st.rerun()

    # Rate limit info
    st.header("⚠️ Rate Limit Info")
    st.warning("Yahoo Finance has rate limits. If you see errors, wait a few minutes and try again.")

# Set stock from session state if available
if 'stock_symbol' in st.session_state:
    stock = st.session_state.stock_symbol

# Main content
tab1, tab2, tab3 = st.tabs(["📊 Stock Analysis", "📰 Sentiment Analysis", "💡 Trading Recommendation"])

with tab1:
    st.subheader("Technical Stock Analysis")
    
    if st.button("Analyze Stock", type="primary", use_container_width=True):
        with st.spinner("Analyzing stock data (may take a moment due to rate limits)..."):
            # Run stock analysis
            data, trend, confidence = predict_stock_trend(stock, start_date, end_date)
            
            if data is not None:
                # Fetch and analyze news for sentiment
                sentiment_score, sentiment_impact = fetch_and_analyze_news(stock)
                
                # Display results
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("Technical Analysis Chart")
                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
                    
                    # Price chart
                    ax1.plot(data.index, data['Close'], label='Close Price', color='blue', linewidth=2)
                    if 'SMA_20' in data.columns:
                        ax1.plot(data.index, data['SMA_20'], label='20-day SMA', color='orange', linestyle='--', alpha=0.8)
                    if 'SMA_50' in data.columns:
                        ax1.plot(data.index, data['SMA_50'], label='50-day SMA', color='red', linestyle='--', alpha=0.8)
                    ax1.set_title(f'{stock} Stock Price & Moving Averages', fontweight='bold')
                    ax1.set_ylabel('Price ($)')
                    ax1.legend()
                    ax1.grid(True, alpha=0.3)
                    
                    # RSI chart
                    if 'RSI' in data.columns:
                        ax2.plot(data.index, data['RSI'], label='RSI', color='purple', linewidth=2)
                        ax2.axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
                        ax2.axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
                        ax2.set_title('Relative Strength Index (RSI)')
                        ax2.set_ylabel('RSI')
                        ax2.set_xlabel('Date')
                        ax2.legend()
                        ax2.grid(True, alpha=0.3)
                        ax2.set_ylim(0, 100)
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                
                with col2:
                    st.subheader("Analysis Summary")
                    
                    # Get last valid data
                    last_valid_data = data.dropna()
                    if len(last_valid_data) > 0:
                        current_price = last_valid_data['Close'].iloc[-1]
                        sma_20 = last_valid_data['SMA_20'].iloc[-1] if 'SMA_20' in last_valid_data.columns else None
                        sma_50 = last_valid_data['SMA_50'].iloc[-1] if 'SMA_50' in last_valid_data.columns else None
                        rsi = last_valid_data['RSI'].iloc[-1] if 'RSI' in last_valid_data.columns else None
                        
                        st.metric("Current Price", f"${current_price:.2f}")
                        if sma_20 is not None:
                            st.metric("20-day SMA", f"${sma_20:.2f}")
                        if sma_50 is not None:
                            st.metric("50-day SMA", f"${sma_50:.2f}")
                        if rsi is not None:
                            st.metric("RSI", f"{rsi:.1f}")
                        
                        # Trend indicator
                        trend_color = "🟢" if trend == "bullish" else "🔴" if trend == "bearish" else "🟡"
                        st.metric("Trend Analysis", f"{trend_color} {trend.title()}")
                        
                        # Sentiment indicator
                        sentiment_class = "positive-bg" if sentiment_score >= 0.5 else "negative-bg"
                        if 0.4 <= sentiment_score < 0.6:
                            sentiment_class = "neutral-bg"
                            
                        st.markdown(f'<div class="sentiment-score {sentiment_class}">Market Sentiment: {sentiment_score:.2f}/1.00</div>', unsafe_allow_html=True)
                    else:
                        st.error("No valid data available for display")
            else:
                st.error("Failed to analyze stock data. This is likely due to Yahoo Finance rate limits. Please wait a few minutes and try again.")

with tab2:
    st.subheader("Market Sentiment Analysis")
    
    if st.session_state.last_fetch_time:
        st.write(f"Last fetch: {st.session_state.last_fetch_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    if len(st.session_state.news_data) > 0:
        # Current sentiment
        sentiment_scores = [1 if s == 'positive' else 0 for s in st.session_state.news_data['Sentiment']]
        current_sentiment = sum(sentiment_scores) / len(sentiment_scores)
        
        sentiment_class = "positive-bg" if current_sentiment >= 0.5 else "negative-bg"
        if 0.4 <= current_sentiment < 0.6:
            sentiment_class = "neutral-bg"
            
        st.markdown(f'<div class="sentiment-score {sentiment_class}">Current Sentiment: {current_sentiment:.2f}/1.00</div>', unsafe_allow_html=True)
        
        # News display
        col1, col2 = st.columns(2)
        
        with col1:
            positive_news = st.session_state.news_data[st.session_state.news_data['Sentiment'] == 'positive']
            st.subheader(f"✅ Positive News ({len(positive_news)})")
            for _, news in positive_news.head(5).iterrows():
                with st.container():
                    st.markdown(f"**{news['Title']}**")
                    if news['Description']:
                        st.markdown(f"*{news['Description']}*")
                    st.markdown(f"Confidence: <span class='positive'>{news['Confidence']:.2%}</span>", unsafe_allow_html=True)
                    st.markdown("---")
        
        with col2:
            negative_news = st.session_state.news_data[st.session_state.news_data['Sentiment'] == 'negative']
            st.subheader(f"❌ Negative News ({len(negative_news)})")
            for _, news in negative_news.head(5).iterrows():
                with st.container():
                    st.markdown(f"**{news['Title']}**")
                    if news['Description']:
                        st.markdown(f"*{news['Description']}*")
                    st.markdown(f"Confidence: <span class='negative'>{news['Confidence']:.2%}</span>", unsafe_allow_html=True)
                    st.markdown("---")
        
        # Sentiment trends
        if st.session_state.sentiment_history:
            history_dates = [entry['timestamp'] for entry in st.session_state.sentiment_history]
            history_scores = [entry['score'] for entry in st.session_state.sentiment_history]
            
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(history_dates, history_scores, marker='o', linestyle='-', color='#1f77b4')
            ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.3, label='Neutral Line')
            ax.set_title('Sentiment Trend Over Time')
            ax.set_ylabel('Sentiment Score (0-1)')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.legend()
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
    else:
        st.info("No news data available. Click 'Fetch Related News' to get started.")

with tab3:
    st.subheader("AI Trading Recommendation")
    
    if st.button("Generate Trading Advice", type="primary", use_container_width=True):
        with st.spinner("Generating comprehensive trading recommendation..."):
            # Get analysis data
            data, trend, confidence = predict_stock_trend(stock, start_date, end_date)
            
            if data is not None:
                # Get sentiment analysis
                sentiment_score, sentiment_impact = fetch_and_analyze_news(stock)
                
                # Generate recommendation
                recommendation, rec_type = generate_trading_recommendation(
                    data,
                    sentiment_impact,
                    sentiment_score
                )
                
                # Display recommendation with appropriate styling
                if "buy" in rec_type:
                    st.markdown(f'<div class="prediction-positive">{recommendation}</div>', unsafe_allow_html=True)
                elif "sell" in rec_type:
                    st.markdown(f'<div class="prediction-negative">{recommendation}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="prediction-hold">{recommendation}</div>', unsafe_allow_html=True)
                
                # Additional metrics
                if data is not None:
                    last_valid_data = data.dropna()
                    if len(last_valid_data) > 0:
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Market Sentiment", f"{sentiment_score:.2f}/1.00")
                        
                        with col2:
                            if len(last_valid_data) > 1:
                                current_volatility = last_valid_data['Close'].pct_change().std() * 100
                                st.metric("Price Volatility", f"{current_volatility:.2f}%")
                            else:
                                st.metric("Price Volatility", "N/A")
                        
                        with col3:
                            if len(last_valid_data) > 10:
                                price_change = ((last_valid_data['Close'].iloc[-1] - last_valid_data['Close'].iloc[-10]) / last_valid_data['Close'].iloc[-10]) * 100
                                recent_trend = f"📈 {price_change:+.1f}%"
                            else:
                                recent_trend = "📊 Insufficient Data"
                            st.metric("10-day Change", recent_trend)
            else:
                st.error("Could not generate trading recommendation due to rate limits. Please try again in a few minutes.")

# Manual news analysis section
st.markdown("---")
st.subheader("Manual News Analysis")

news_input = st.text_area(
    "Enter stock news to analyze separately:",
    height=100,
    placeholder="Paste news article or headline here..."
)

if st.button("Analyze Text", use_container_width=True):
    if news_input:
        sentiment, confidence = analyze_sentiment(news_input)
        if sentiment:
            st.subheader("Analysis Result")
            if sentiment == 'positive':
                st.markdown(f'**Sentiment**: <span class="positive">Positive 📈</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'**Sentiment**: <span class="negative">Negative 📉</span>', unsafe_allow_html=True)
            st.markdown(f'**Confidence**: {confidence:.2%}')
        else:
            st.error("Could not analyze the text.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; font-size: 0.9rem;'>
        <p><strong>Disclaimer:</strong> This tool provides AI-generated insights for educational purposes only. 
        Always conduct your own research and consult with financial advisors before making investment decisions.</p>
        <p>Stock predictions and sentiment analysis may not be accurate and should not be considered as financial advice.</p>
        <p><strong>Note:</strong> Yahoo Finance rate limits may affect data availability. If you encounter errors, please wait a few minutes.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Auto-fetch functionality
if auto_fetch and (st.session_state.last_fetch_time is None or 
                  (datetime.now() - st.session_state.last_fetch_time).seconds >= 3600):
    fetch_and_analyze_news(stock)
    st.rerun()