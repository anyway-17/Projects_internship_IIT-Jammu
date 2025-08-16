# Financial Data Extractor and Reporter
# Optimized for Google Colab with OpenAI integration

# Install required packages
!pip install yfinance openai matplotlib seaborn plotly requests-cache

import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import openai
from google.colab import userdata
import warnings
warnings.filterwarnings('ignore')

# Set up OpenAI API
openai.api_key = userdata.get('OPENAI_API_KEY')

class FinancialDataExtractor:
    """
    A comprehensive financial data extractor and analyzer
    """
    
    def __init__(self):
        self.data = None
        self.symbol = None
        self.period = None
        
    def fetch_stock_data(self, symbol, period="1y"):
        """
        Fetch stock data using yfinance
        
        Args:
            symbol (str): Stock symbol (e.g., 'AAPL', 'TSLA')
            period (str): Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
        """
        try:
            self.symbol = symbol.upper()
            self.period = period
            
            # Create ticker object
            ticker = yf.Ticker(symbol)
            
            # Get historical data
            self.data = ticker.history(period=period)
            
            # Get additional info
            self.info = ticker.info
            
            print(f"✅ Successfully fetched data for {self.symbol}")
            print(f"📊 Data range: {self.data.index[0].strftime('%Y-%m-%d')} to {self.data.index[-1].strftime('%Y-%m-%d')}")
            print(f"📈 Current price: ${self.data['Close'][-1]:.2f}")
            
            return self.data
            
        except Exception as e:
            print(f"❌ Error fetching data for {symbol}: {str(e)}")
            return None
    
    def fetch_crypto_data(self, symbol, period="1y"):
        """
        Fetch cryptocurrency data
        
        Args:
            symbol (str): Crypto symbol (e.g., 'BTC-USD', 'ETH-USD')
        """
        if not symbol.endswith('-USD'):
            symbol += '-USD'
            
        return self.fetch_stock_data(symbol, period)
    
    def calculate_technical_indicators(self):
        """
        Calculate common technical indicators
        """
        if self.data is None:
            print("❌ No data available. Please fetch data first.")
            return None
            
        df = self.data.copy()
        
        # Simple Moving Averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # Exponential Moving Average
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        
        self.technical_data = df
        return df
    
    def create_price_chart(self):
        """
        Create an interactive price chart with technical indicators
        """
        if self.data is None:
            print("❌ No data available. Please fetch data first.")
            return None
            
        # Calculate technical indicators
        df = self.calculate_technical_indicators()
        
        # Create subplots
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(f'{self.symbol} Price Chart', 'MACD', 'RSI', 'Volume'),
            row_width=[0.3, 0.2, 0.2, 0.3]
        )
        
        # Price chart with moving averages
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                name=f'{self.symbol}'
            ),
            row=1, col=1
        )
        
        # Moving averages
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], name='SMA 20', line=dict(color='orange')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name='SMA 50', line=dict(color='blue')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], name='SMA 200', line=dict(color='red')), row=1, col=1)
        
        # Bollinger Bands
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_Upper'], name='BB Upper', line=dict(color='gray', dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_Lower'], name='BB Lower', line=dict(color='gray', dash='dash')), row=1, col=1)
        
        # MACD
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], name='MACD', line=dict(color='blue')), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD_Signal'], name='Signal', line=dict(color='red')), row=2, col=1)
        fig.add_trace(go.Bar(x=df.index, y=df['MACD_Histogram'], name='Histogram'), row=2, col=1)
        
        # RSI
        fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI', line=dict(color='purple')), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
        
        # Volume
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='Volume', marker_color='lightblue'), row=4, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['Volume_SMA'], name='Volume SMA', line=dict(color='darkblue')), row=4, col=1)
        
        # Update layout
        fig.update_layout(
            title=f'{self.symbol} Technical Analysis Dashboard',
            height=1000,
            showlegend=True,
            xaxis_rangeslider_visible=False
        )
        
        fig.show()
        return fig
    
    def generate_summary_stats(self):
        """
        Generate summary statistics
        """
        if self.data is None:
            print("❌ No data available. Please fetch data first.")
            return None
            
        df = self.data
        current_price = df['Close'][-1]
        
        # Calculate returns
        daily_returns = df['Close'].pct_change().dropna()
        
        # Summary statistics
        stats = {
            'Current Price': f"${current_price:.2f}",
            'Period': self.period,
            'Total Return': f"{((df['Close'][-1] / df['Close'][0]) - 1) * 100:.2f}%",
            'Daily Volatility': f"{daily_returns.std() * 100:.2f}%",
            'Annualized Volatility': f"{daily_returns.std() * np.sqrt(252) * 100:.2f}%",
            'Max Drawdown': f"{((df['Close'] / df['Close'].expanding().max()) - 1).min() * 100:.2f}%",
            'Sharpe Ratio': f"{(daily_returns.mean() / daily_returns.std()) * np.sqrt(252):.2f}",
            '52W High': f"${df['High'].max():.2f}",
            '52W Low': f"${df['Low'].min():.2f}",
            'Average Volume': f"{df['Volume'].mean():,.0f}"
        }
        
        print("📊 SUMMARY STATISTICS")
        print("=" * 50)
        for key, value in stats.items():
            print(f"{key:<20}: {value}")
        
        return stats
    
    def get_ai_analysis(self):
        """
        Get AI-powered analysis and recommendations using OpenAI
        """
        if self.data is None:
            print("❌ No data available. Please fetch data first.")
            return None
            
        # Prepare data for analysis
        df = self.calculate_technical_indicators()
        current_price = df['Close'][-1]
        price_change = ((df['Close'][-1] / df['Close'][-30]) - 1) * 100  # 30-day change
        
        # Get latest technical indicators
        latest_rsi = df['RSI'].iloc[-1]
        latest_macd = df['MACD'].iloc[-1]
        latest_signal = df['MACD_Signal'].iloc[-1]
        
        # Price relative to moving averages
        above_sma20 = current_price > df['SMA_20'].iloc[-1]
        above_sma50 = current_price > df['SMA_50'].iloc[-1]
        above_sma200 = df['SMA_200'].iloc[-1] if not pd.isna(df['SMA_200'].iloc[-1]) else None
        
        # Volume analysis
        avg_volume = df['Volume'].rolling(30).mean().iloc[-1]
        recent_volume = df['Volume'].iloc[-5:].mean()
        volume_trend = "increasing" if recent_volume > avg_volume else "decreasing"
        
        # Create analysis prompt
        prompt = f"""
        As a financial analyst, provide a comprehensive analysis of {self.symbol} based on the following data:

        CURRENT METRICS:
        - Current Price: ${current_price:.2f}
        - 30-day Price Change: {price_change:.2f}%
        - RSI: {latest_rsi:.2f}
        - MACD: {latest_macd:.4f}
        - MACD Signal: {latest_signal:.4f}
        
        TECHNICAL POSITION:
        - Above 20-day SMA: {above_sma20}
        - Above 50-day SMA: {above_sma50}
        - Above 200-day SMA: {above_sma200 is not None and current_price > above_sma200 if above_sma200 else 'N/A'}
        - Volume Trend: {volume_trend}
        
        Please provide:
        1. Technical Analysis Summary (2-3 sentences)
        2. Key Support and Resistance Levels
        3. Short-term Outlook (1-2 weeks)
        4. Medium-term Outlook (1-3 months)
        5. Risk Assessment
        6. Trading Recommendation (Buy/Hold/Sell) with rationale
        
        Keep the analysis concise, practical, and based on the technical data provided.
        """
        
        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are an expert financial analyst providing technical analysis based on market data."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.7
            )
            
            analysis = response.choices[0].message.content
            
            print("