import pandas as pd
import yfinance as yf
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

def load_financial_data(ticker, start_date, end_date):
    """
    Fetch financial data from Yahoo Finance.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL').
        start_date (str): Start date in 'YYYY-MM-DD' format.
        end_date (str): End date in 'YYYY-MM-DD' format.
        
    Returns:
        pd.DataFrame: DataFrame with financial data.
    """
    logger.info(f"Fetching financial data for {ticker} from {start_date} to {end_date}...")
    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if df.empty:
            logger.warning(f"No data found for {ticker}")
            return None
        
        # Reset index to make Date a column
        df = df.reset_index()
        
        # Flatten MultiIndex columns if present (e.g. ('Close', 'AAPL') -> 'Close')
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # Ensure Date is datetime
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        
        logger.info(f"Successfully fetched {len(df)} rows for {ticker}")
        return df
    except Exception as e:
        logger.error(f"Error fetching financial data: {e}")
        return None

def load_sentiment_data(file_path):
    """
    Load pre-computed sentiment data from CSV.
    
    Args:
        file_path (str): Path to the CSV file.
        
    Returns:
        pd.DataFrame: DataFrame with sentiment data.
    """
    logger.info(f"Loading sentiment data from {file_path}...")
    try:
        df = pd.read_csv(file_path)
        
        # Rename columns to match expected format if needed
        # Expected: 'Hisse_Adi' -> 'Ticker', 'Tarih' -> 'Date'
        df = df.rename(columns={
            'Hisse_Adi': 'Ticker', 
            'Tarih': 'Date'
        })
        
        # Convert Date to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        
        logger.info(f"Successfully loaded {len(df)} rows of sentiment data")
        return df
    except Exception as e:
        logger.error(f"Error loading sentiment data: {e}")
        return None

def merge_data(financial_df, sentiment_df, ticker):
    """
    Merge financial and sentiment data on Date.
    
    Args:
        financial_df (pd.DataFrame): Financial data.
        sentiment_df (pd.DataFrame): Sentiment data (containing multiple tickers).
        ticker (str): Ticker to filter sentiment data for.
        
    Returns:
        pd.DataFrame: Merged DataFrame.
    """
    logger.info(f"Merging data for {ticker}...")
    
    # Filter sentiment for specific ticker
    sentiment_subset = sentiment_df[sentiment_df['Ticker'] == ticker].copy()
    
    if sentiment_subset.empty:
        logger.warning(f"No sentiment data found for {ticker}")
        return financial_df # Return just financial data if no sentiment
        
    # Merge
    # Use 'left' join on financial data to keep all trading days
    merged_df = pd.merge(financial_df, sentiment_subset, on='Date', how='left')
    
    # Fill missing sentiment values (e.g. weekends/holidays if financial data exists but news doesn't, 
    # though usually it's the other way around for crypto/24h markets, but stocks are closed weekends.
    # If news exists on weekends but stock doesn't, left join drops weekend news.
    # We might want to forward fill sentiment from weekend to Monday? 
    # For now, let's just fill NaNs with 0 or neutral values.
    
    merged_df['Sentiment_Skoru'] = merged_df['Sentiment_Skoru'].fillna(0)
    merged_df['Haber_Sayisi'] = merged_df['Haber_Sayisi'].fillna(0)
    
    logger.info(f"Merged data shape: {merged_df.shape}")
    return merged_df

if __name__ == "__main__":
    # Test
    logging.basicConfig(level=logging.INFO)
    stock = load_financial_data("AAPL", "2023-01-01", "2023-01-10")
    print(stock.head())
