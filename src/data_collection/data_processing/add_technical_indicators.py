"""
Script to add technical indicators to the merged market data using the ta library and parallel processing.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
import logging
from typing import List
from ta.trend import EMAIndicator, SMAIndicator, MACD, ADXIndicator, CCIIndicator
from ta.momentum import RSIIndicator, StochasticOscillator, WilliamsRIndicator
from ta.volume import VolumeWeightedAveragePrice, OnBalanceVolumeIndicator, ChaikinMoneyFlowIndicator, MFIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.others import DailyReturnIndicator, CumulativeReturnIndicator
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("technical_indicators")

# Add this constant at the top
PLACEHOLDER_VALUE = -999.0

# Data directory (repo root is three levels up from this file)
DATA_DIR = str(Path(__file__).resolve().parents[3] / "data" / "processed")

def get_valid_tickers(columns: List[str]) -> List[str]:
    """Extract valid tickers from column names."""
    # Get all column prefixes (before the underscore)
    prefixes = set(col.split('_')[0] for col in columns)
    
    # Filter out non-ticker columns
    valid_tickers = []
    for prefix in prefixes:
        # Check if this prefix has all required price columns
        required_columns = [f"{prefix}_high", f"{prefix}_low", f"{prefix}_adjusted_close", f"{prefix}_volume"]
        if all(col in columns for col in required_columns):
            valid_tickers.append(prefix)
    
    return sorted(valid_tickers)

def calculate_indicators_for_ticker(ticker: str, df: pd.DataFrame) -> pd.DataFrame:
    """Calculate all technical indicators for a single ticker using the ta library."""
    try:
        # Get price data for the current ticker (using adjusted close for better accuracy)
        high = df[f"{ticker}_high"]
        low = df[f"{ticker}_low"]
        close = df[f"{ticker}_adjusted_close"]  # Use adjusted close instead of regular close
        volume = df[f"{ticker}_volume"]
        
        # Filter out placeholder values for calculations
        valid_mask = (high != PLACEHOLDER_VALUE) & (low != PLACEHOLDER_VALUE) & \
                    (close != PLACEHOLDER_VALUE) & (volume != PLACEHOLDER_VALUE)
        
        # Use only valid data for calculations
        valid_high = high[valid_mask]
        valid_low = low[valid_mask]
        valid_close = close[valid_mask]
        valid_volume = volume[valid_mask]
        
        # Check if we have enough data points for calculations
        min_required_points = 50  # Most indicators need at least 20-30 points, using 50 to be safe
        if len(valid_close) < min_required_points:
            # Use debug level instead of warning to reduce log spam
            logger.debug(f"Not enough valid data points for {ticker}: {len(valid_close)} < {min_required_points}")
            # Return all placeholder values
            indicators = {}
            for feature in ['ema10', 'ema50', 'ema200', 'sma50', 'sma200', 'macd', 
                           'macd_signal', 'macd_histogram', 'rsi', 'vwap', 'bb_upper', 
                           'bb_middle', 'bb_lower', 'bb_width', 'bb_position', 'atr', 
                           'adx', 'cci', 'stoch_k', 'stoch_d', 'williams_r', 'mfi', 
                           'obv', 'cmf', 'pivot_point', 'support_1', 'resistance_1']:
                indicators[feature] = [PLACEHOLDER_VALUE] * len(df)
            return pd.DataFrame(indicators)
        
        # Create a dictionary to store all indicators
        indicators = {}
        
        # Calculate indicators using valid data
        try:
            # EMAs
            ema10 = EMAIndicator(close=valid_close, window=10)
            ema50 = EMAIndicator(close=valid_close, window=50)
            ema200 = EMAIndicator(close=valid_close, window=200)
            indicators[f"{ticker}_ema10"] = ema10.ema_indicator()
            indicators[f"{ticker}_ema50"] = ema50.ema_indicator()
            indicators[f"{ticker}_ema200"] = ema200.ema_indicator()
        except:
            indicators[f"{ticker}_ema10"] = [PLACEHOLDER_VALUE] * len(valid_close)
            indicators[f"{ticker}_ema50"] = [PLACEHOLDER_VALUE] * len(valid_close)
            indicators[f"{ticker}_ema200"] = [PLACEHOLDER_VALUE] * len(valid_close)
        
        # SMAs
        sma50 = SMAIndicator(close=valid_close, window=50)
        sma200 = SMAIndicator(close=valid_close, window=200)
        indicators[f"{ticker}_sma50"] = sma50.sma_indicator()
        indicators[f"{ticker}_sma200"] = sma200.sma_indicator()
        
        # MACD
        macd = MACD(close=valid_close)
        indicators[f"{ticker}_macd"] = macd.macd()
        indicators[f"{ticker}_macd_signal"] = macd.macd_signal()
        indicators[f"{ticker}_macd_hist"] = macd.macd_diff()
        
        # VWAP
        vwap = VolumeWeightedAveragePrice(high=valid_high, low=valid_low, close=valid_close, volume=valid_volume)
        indicators[f"{ticker}_vwap"] = vwap.volume_weighted_average_price()
        
        # Momentum Indicators
        # RSI
        rsi = RSIIndicator(close=valid_close)
        indicators[f"{ticker}_rsi"] = rsi.rsi()
        
        # Stochastic Oscillator
        stoch = StochasticOscillator(high=valid_high, low=valid_low, close=valid_close)
        indicators[f"{ticker}_stoch_k"] = stoch.stoch()
        indicators[f"{ticker}_stoch_d"] = stoch.stoch_signal()
        
        # Price Momentum (fixed warning by setting fill_method=None)
        indicators[f"{ticker}_momentum"] = valid_close.pct_change(periods=10, fill_method=None)
        
        # Volatility Indicators
        # True Range
        atr = AverageTrueRange(high=valid_high, low=valid_low, close=valid_close)
        indicators[f"{ticker}_tr"] = atr.average_true_range()
        
        # Bollinger Bands
        bb = BollingerBands(close=valid_close)
        indicators[f"{ticker}_bb_upper"] = bb.bollinger_hband()
        indicators[f"{ticker}_bb_middle"] = bb.bollinger_mavg()
        indicators[f"{ticker}_bb_lower"] = bb.bollinger_lband()
        
        # Volume Indicators
        # Money Flow Index
        mfi = MFIIndicator(high=valid_high, low=valid_low, close=valid_close, volume=valid_volume)
        indicators[f"{ticker}_mfi"] = mfi.money_flow_index()
        
        # Chaikin Money Flow
        cmf = ChaikinMoneyFlowIndicator(high=valid_high, low=valid_low, close=valid_close, volume=valid_volume)
        indicators[f"{ticker}_chaikin"] = cmf.chaikin_money_flow()
        
        # Chandelier Exit (using ATR)
        atr_value = atr.average_true_range()
        highest_high = valid_high.rolling(window=22).max()
        lowest_low = valid_low.rolling(window=22).min()
        indicators[f"{ticker}_ce_long"] = highest_high - (atr_value * 3)
        indicators[f"{ticker}_ce_short"] = lowest_low + (atr_value * 3)
        
        # Create full-length arrays with placeholders for invalid data
        full_indicators = {}
        for feature, values in indicators.items():
            # Create a Series with the original DataFrame index, filled with placeholders
            full_series = pd.Series(PLACEHOLDER_VALUE, index=df.index)
            # Fill in the valid values at their correct positions
            valid_indices = valid_mask[valid_mask].index
            for i, val in enumerate(values):
                if i < len(valid_indices):
                    full_series.loc[valid_indices[i]] = val
            full_indicators[feature] = full_series.values.tolist()
        
        return pd.DataFrame(full_indicators)
        
    except Exception as e:
        logger.error(f"Error processing ticker {ticker}: {str(e)}")
        # Return all placeholders on error
        indicators = {}
        for feature in ['ema10', 'ema50', 'ema200', 'sma50', 'sma200', 'macd', 
                       'macd_signal', 'macd_hist', 'vwap', 'rsi', 'stoch_k', 
                       'stoch_d', 'momentum', 'tr', 'bb_upper', 'bb_middle', 
                       'bb_lower', 'mfi', 'chaikin', 'ce_long', 'ce_short']:
            indicators[f"{ticker}_{feature}"] = [PLACEHOLDER_VALUE] * len(df)
        return pd.DataFrame(indicators)

def process_chunk(chunk_args):
    """Process a chunk of tickers and return the path to the temporary file."""
    chunk_id, tickers, df = chunk_args
    
    logger.info(f"Processing chunk {chunk_id} with {len(tickers)} tickers")
    
    # Create a temporary file for this chunk
    temp_file = f"/tmp/technical_indicators_chunk_{chunk_id}.csv"
    
    # Process each ticker in the chunk
    chunk_results = []
    processed_count = 0
    
    for ticker in tickers:
        try:
            result = calculate_indicators_for_ticker(ticker, df)
            chunk_results.append(result)
            processed_count += 1
            
            # Log progress every 10 tickers
            if processed_count % 10 == 0:
                logger.info(f"Chunk {chunk_id}: Processed {processed_count}/{len(tickers)} tickers")
                
        except Exception as e:
            logger.error(f"Error processing ticker {ticker}: {e}")
            # Create a placeholder result for failed tickers
            placeholder_result = pd.DataFrame()
            for feature in ['ema10', 'ema50', 'ema200', 'sma50', 'sma200', 'macd', 
                           'macd_signal', 'macd_histogram', 'rsi', 'vwap', 'bb_upper', 
                           'bb_middle', 'bb_lower', 'bb_width', 'bb_position', 'atr', 
                           'adx', 'cci', 'stoch_k', 'stoch_d', 'williams_r', 'mfi', 
                           'obv', 'cmf', 'pivot_point', 'support_1', 'resistance_1']:
                placeholder_result[f"{ticker}_{feature}"] = [PLACEHOLDER_VALUE] * len(df)
            chunk_results.append(placeholder_result)
            processed_count += 1
    
    logger.info(f"Chunk {chunk_id}: Completed processing {processed_count}/{len(tickers)} tickers")
    
    # Combine all results for this chunk
    if chunk_results:
        combined_chunk = pd.concat(chunk_results, axis=1)
        combined_chunk.to_csv(temp_file, index=False)
        logger.info(f"Chunk {chunk_id}: Saved results to {temp_file}")
        return temp_file
    else:
        logger.warning(f"Chunk {chunk_id}: No results to save")
        return None

def main():
    """Main function to add technical indicators to market data."""
    try:
        # Read the merged market data
        input_file = os.path.join(DATA_DIR, "merged_market_data.csv")
        logger.info(f"Reading merged market data from {input_file}")
        
        df = pd.read_csv(input_file, index_col=0, parse_dates=True)
        
        # Get valid tickers
        tickers = get_valid_tickers(df.columns)
        logger.info(f"Found {len(tickers)} valid tickers to process: {tickers}")
        
        # Determine number of CPU cores to use
        num_cores = min(mp.cpu_count(), 7)  # Limit to 7 cores
        logger.info(f"Using {num_cores} CPU cores for parallel processing")
        
        # Split tickers into chunks
        chunk_size = len(tickers) // num_cores + 1
        ticker_chunks = [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]
        
        # Create chunk arguments with the full DataFrame for each chunk
        chunk_args = [(i, ticker_chunk, df) for i, ticker_chunk in enumerate(ticker_chunks)]
        
        # Process chunks in parallel
        with mp.Pool(num_cores) as pool:
            temp_files = list(tqdm(
                pool.imap(process_chunk, chunk_args),
                total=len(chunk_args),
                desc="Processing chunks"
            ))
        
        # Filter out None results
        temp_files = [f for f in temp_files if f is not None]
        
        if not temp_files:
            logger.error("No chunks were processed successfully")
            return False
        
        # Combine all temporary files
        logger.info("Combining chunk results...")
        combined_results = []
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                chunk_data = pd.read_csv(temp_file)
                combined_results.append(chunk_data)
                os.remove(temp_file)  # Clean up temporary file
        
        if not combined_results:
            logger.error("No results to combine")
            return False
        
        # Concatenate all technical indicator results
        technical_indicators = pd.concat(combined_results, axis=1)
        
        # Add the date index back to technical indicators
        technical_indicators.index = df.index
        
        # Combine original EOD data with technical indicators
        logger.info("Combining original EOD data with technical indicators...")
        final_result = pd.concat([df, technical_indicators], axis=1)
        
        # Save the final result
        output_file = os.path.join(DATA_DIR, "market_data_with_indicators.csv")
        final_result.to_csv(output_file)
        
        logger.info(f"Technical indicators added successfully. Output saved to {output_file}")
        logger.info(f"Final dataset shape: {final_result.shape}")
        logger.info(f"Original EOD data columns: {len(df.columns)}")
        logger.info(f"Technical indicator columns: {len(technical_indicators.columns)}")
        logger.info(f"Total columns: {len(final_result.columns)}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error in main function: {str(e)}")
        return False

if __name__ == "__main__":
    exit(0 if main() else 1) 