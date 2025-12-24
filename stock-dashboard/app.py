from flask import Flask, jsonify, request
from flask_cors import CORS
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import threading
import time

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Cache untuk menyimpan data sementara
data_cache = {}
cache_lock = threading.Lock()
CACHE_DURATION = 300  # 5 menit

def calculate_rsi(prices, period=14):
    """Calculate RSI indicator dengan handling yang lebih robust"""
    if len(prices) < period:
        return [50] * len(prices)  # Default value jika data kurang
    
    try:
        delta = pd.Series(prices).diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.fillna(50).tolist()  # Fill NaN dengan 50
    except Exception as e:
        print(f"Error calculating RSI: {e}")
        return [50] * len(prices)

def calculate_moving_average(prices, window):
    """Calculate moving average"""
    return pd.Series(prices).rolling(window=window).mean().fillna(method='bfill').tolist()

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """Calculate MACD indicator"""
    if len(prices) < slow:
        return [0] * len(prices), [0] * len(prices), [0] * len(prices)
    
    try:
        exp1 = pd.Series(prices).ewm(span=fast).mean()
        exp2 = pd.Series(prices).ewm(span=slow).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal).mean()
        histogram = macd - signal_line
        
        return macd.tolist(), signal_line.tolist(), histogram.tolist()
    except Exception as e:
        print(f"Error calculating MACD: {e}")
        return [0] * len(prices), [0] * len(prices), [0] * len(prices)

def simulate_trades(rsi_values, prices, buy_rsi, sell_rsi, stop_loss_pct=15, take_profit_pct=25):
    """Simulate trades dengan risk management - FIXED VERSION"""
    in_position = False
    entry_price = 0
    total_return = 0
    trades = []
    entry_index = 0
    
    for i in range(1, len(prices)):
        current_rsi = rsi_values[i]
        current_price = prices[i]
        
        if not in_position and current_rsi <= buy_rsi:
            # BUY signal
            in_position = True
            entry_price = current_price
            entry_index = i
            
        elif in_position:
            # CHECK STOP LOSS & TAKE PROFIT FIRST (risk management!)
            current_return_pct = (current_price - entry_price) / entry_price * 100
            
            # Stop loss hit
            if current_return_pct <= -stop_loss_pct:
                trades.append({
                    "buyDate": prices.dates[entry_index] if hasattr(prices, 'dates') else f"Day {entry_index}",
                    "buyPrice": round(entry_price, 2),
                    "sellDate": prices.dates[i] if hasattr(prices, 'dates') else f"Day {i}",
                    "sellPrice": round(current_price, 2),
                    "return": round(current_return_pct, 2),
                    "duration": i - entry_index,
                    "type": "STOP_LOSS"
                })
                total_return += current_return_pct
                in_position = False
                continue
                
            # Take profit hit  
            elif current_return_pct >= take_profit_pct:
                trades.append({
                    "buyDate": prices.dates[entry_index] if hasattr(prices, 'dates') else f"Day {entry_index}",
                    "buyPrice": round(entry_price, 2),
                    "sellDate": prices.dates[i] if hasattr(prices, 'dates') else f"Day {i}",
                    "sellPrice": round(current_price, 2),
                    "return": round(current_return_pct, 2),
                    "duration": i - entry_index,
                    "type": "TAKE_PROFIT"
                })
                total_return += current_return_pct
                in_position = False
                continue
                
            # RSI sell signal
            elif current_rsi >= sell_rsi:
                trades.append({
                    "buyDate": prices.dates[entry_index] if hasattr(prices, 'dates') else f"Day {entry_index}",
                    "buyPrice": round(entry_price, 2),
                    "sellDate": prices.dates[i] if hasattr(prices, 'dates') else f"Day {i}",
                    "sellPrice": round(current_price, 2),
                    "return": round(current_return_pct, 2),
                    "duration": i - entry_index,
                    "type": "RSI_EXIT"
                })
                total_return += current_return_pct
                in_position = False
    
    # Handle open position at the end
    if in_position:
        current_return_pct = (prices[-1] - entry_price) / entry_price * 100
        trades.append({
            "buyDate": prices.dates[entry_index] if hasattr(prices, 'dates') else f"Day {entry_index}",
            "buyPrice": round(entry_price, 2),
            "sellDate": prices.dates[-1] if hasattr(prices, 'dates') else f"Day {len(prices)-1}",
            "sellPrice": round(prices[-1], 2),
            "return": round(current_return_pct, 2),
            "duration": len(prices) - 1 - entry_index,
            "type": "OPEN_POSITION"
        })
        total_return += current_return_pct
    
    return total_return, trades

def find_optimal_rsi_levels(rsi_values, prices, dates, train_ratio=0.7):
    """Walk-forward optimization untuk menghindari look-ahead bias - FIXED VERSION"""
    if len(rsi_values) < 60:  # Minimum data points
        return 30, 70  # Fallback default
    
    try:
        # Split data into training and testing
        split_idx = int(len(prices) * train_ratio)
        
        train_prices = prices[:split_idx]
        train_rsi = rsi_values[:split_idx]
        
        # Optimize hanya di training data
        best_return = -float('inf')
        best_buy = 30
        best_sell = 70
        
        for buy_rsi in range(20, 40):  # Expanded range
            for sell_rsi in range(60, 85):
                if buy_rsi >= sell_rsi - 5:  # Minimum spread 5 points
                    continue
                    
                # Train hanya di training set
                train_return, _ = simulate_trades(train_rsi, train_prices, buy_rsi, sell_rsi)
                
                if train_return > best_return:
                    best_return = train_return
                    best_buy = buy_rsi
                    best_sell = sell_rsi
        
        # Validate di test set (unseen data)
        test_prices = prices[split_idx:]
        test_rsi = rsi_values[split_idx:]
        test_return, test_trades = simulate_trades(test_rsi, test_prices, best_buy, best_sell)
        
        # Jika test performance terlalu jelek, gunakan default
        if test_return < -10:  # Jika loss lebih dari 10% di test set
            print(f"Fallback to default: Test return {test_return:.2f}% too low")
            return 30, 70  # Fallback ke conservative levels
        
        print(f"Optimized levels: Buy at {best_buy}, Sell at {best_sell}, Test Return: {test_return:.2f}%")
        return best_buy, best_sell
        
    except Exception as e:
        print(f"Error in optimization: {e}")
        return 30, 70  # Fallback jika ada error

def generate_trade_history(rsi_values, prices, dates, buy_rsi, sell_rsi, stop_loss_pct=15, take_profit_pct=25):
    """Generate trade history dengan risk management - FIXED VERSION"""
    trades = []
    in_position = False
    entry_index = 0
    entry_price = 0
    trade_type = "RSI"  # Default trade type
    
    for i in range(1, len(prices)):
        current_rsi = rsi_values[i]
        current_price = prices[i]
        current_date = dates[i] if i < len(dates) else f"Day {i}"
        
        if not in_position and current_rsi <= buy_rsi:
            # BUY signal
            in_position = True
            entry_index = i
            entry_price = current_price
            trade_type = "RSI_ENTRY"
            
        elif in_position:
            current_return_pct = (current_price - entry_price) / entry_price * 100
            
            # STOP LOSS check
            if current_return_pct <= -stop_loss_pct:
                trades.append({
                    "buyDate": dates[entry_index] if entry_index < len(dates) else f"Day {entry_index}",
                    "buyPrice": round(entry_price, 2),
                    "sellDate": current_date,
                    "sellPrice": round(current_price, 2),
                    "return": round(current_return_pct, 2),
                    "duration": (datetime.strptime(current_date, '%Y-%m-%d') - datetime.strptime(dates[entry_index], '%Y-%m-%d')).days if entry_index < len(dates) else i - entry_index,
                    "type": "STOP_LOSS"
                })
                in_position = False
                continue
                
            # TAKE PROFIT check
            elif current_return_pct >= take_profit_pct:
                trades.append({
                    "buyDate": dates[entry_index] if entry_index < len(dates) else f"Day {entry_index}",
                    "buyPrice": round(entry_price, 2),
                    "sellDate": current_date,
                    "sellPrice": round(current_price, 2),
                    "return": round(current_return_pct, 2),
                    "duration": (datetime.strptime(current_date, '%Y-%m-%d') - datetime.strptime(dates[entry_index], '%Y-%m-%d')).days if entry_index < len(dates) else i - entry_index,
                    "type": "TAKE_PROFIT"
                })
                in_position = False
                continue
                
            # RSI SELL signal
            elif current_rsi >= sell_rsi:
                trades.append({
                    "buyDate": dates[entry_index] if entry_index < len(dates) else f"Day {entry_index}",
                    "buyPrice": round(entry_price, 2),
                    "sellDate": current_date,
                    "sellPrice": round(current_price, 2),
                    "return": round(current_return_pct, 2),
                    "duration": (datetime.strptime(current_date, '%Y-%m-%d') - datetime.strptime(dates[entry_index], '%Y-%m-%d')).days if entry_index < len(dates) else i - entry_index,
                    "type": "RSI_EXIT"
                })
                in_position = False
    
    # Handle open position at the end
    if in_position:
        current_return_pct = (prices[-1] - entry_price) / entry_price * 100
        last_date = dates[-1] if dates else f"Day {len(prices)-1}"
        trades.append({
            "buyDate": dates[entry_index] if entry_index < len(dates) else f"Day {entry_index}",
            "buyPrice": round(entry_price, 2),
            "sellDate": last_date,
            "sellPrice": round(prices[-1], 2),
            "return": round(current_return_pct, 2),
            "duration": (datetime.strptime(last_date, '%Y-%m-%d') - datetime.strptime(dates[entry_index], '%Y-%m-%d')).days if entry_index < len(dates) else len(prices) - 1 - entry_index,
            "type": "OPEN_POSITION"
        })
    
    return trades

def calculate_performance_metrics(trades, prices):
    """Calculate realistic trading performance metrics - ENHANCED VERSION"""
    if not trades:
        return {
            "totalReturnSimple": 0,
            "totalReturnCompounded": 0,
            "bestTrade": 0,
            "worstTrade": 0,
            "profitFactor": 0,
            "sharpeRatio": 0,
            "avgReturn": 0,
            "avgHoldDays": 0,
            "winRate": 0,
            "maxDrawdown": 0,
            "totalTrades": 0,
            "expectancy": 0,
            "avgWinningTrade": 0,
            "avgLosingTrade": 0
        }
    
    returns = [trade['return'] for trade in trades]
    
    # Basic metrics
    total_return_simple = sum(returns)
    
    # Compounded return
    compounded_return = 1
    for ret in returns:
        compounded_return *= (1 + ret / 100)
    total_return_compounded = (compounded_return - 1) * 100
    
    # Win rate
    winning_trades = len([r for r in returns if r > 0])
    win_rate = (winning_trades / len(returns)) * 100
    
    # Profit factor
    gross_profit = sum(r for r in returns if r > 0)
    gross_loss = abs(sum(r for r in returns if r < 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Expectancy (average return per trade)
    expectancy = np.mean(returns)
    
    # Average winning and losing trades
    avg_winning = np.mean([r for r in returns if r > 0]) if winning_trades > 0 else 0
    avg_losing = np.mean([r for r in returns if r < 0]) if len(returns) - winning_trades > 0 else 0
    
    # Sharpe ratio (annualized)
    avg_return = np.mean(returns)
    std_return = np.std(returns) if len(returns) > 1 else 0
    sharpe_ratio = (avg_return / std_return) * np.sqrt(252) if std_return > 0 else 0
    
    # Maximum drawdown calculation
    peak = prices[0]
    max_drawdown = 0
    for price in prices:
        if price > peak:
            peak = price
        drawdown = (peak - price) / peak * 100
        if drawdown > max_drawdown:
            max_drawdown = drawdown
    
    avg_hold_days = np.mean([trade['duration'] for trade in trades]) if trades else 0
    
    return {
        "totalReturnSimple": round(total_return_simple, 2),
        "totalReturnCompounded": round(total_return_compounded, 2),
        "bestTrade": round(max(returns), 2) if returns else 0,
        "worstTrade": round(min(returns), 2) if returns else 0,
        "profitFactor": round(profit_factor, 2) if profit_factor != float('inf') else 'Inf',
        "sharpeRatio": round(sharpe_ratio, 3),
        "avgReturn": round(avg_return, 2),
        "avgHoldDays": round(avg_hold_days, 1),
        "winRate": round(win_rate, 2),
        "maxDrawdown": round(max_drawdown, 2),
        "totalTrades": len(trades),
        "expectancy": round(expectancy, 2),
        "avgWinningTrade": round(avg_winning, 2),
        "avgLosingTrade": round(avg_losing, 2)
    }

def calculate_returns_distribution(trades):
    """Calculate returns distribution for visualization"""
    if not trades:
        return []
    
    returns = [trade['return'] for trade in trades]
    
    distribution = [
        {"range": "Stop Loss (< -10%)", "count": len([r for r in returns if r <= -10]), "returns": [r for r in returns if r <= -10]},
        {"range": "Small Loss (-10% to 0%)", "count": len([r for r in returns if -10 < r < 0]), "returns": [r for r in returns if -10 < r < 0]},
        {"range": "Small Win (0% to +10%)", "count": len([r for r in returns if 0 <= r <= 10]), "returns": [r for r in returns if 0 <= r <= 10]},
        {"range": "Medium Win (+10% to +25%)", "count": len([r for r in returns if 10 < r <= 25]), "returns": [r for r in returns if 10 < r <= 25]},
        {"range": "Big Win (+25% to +50%)", "count": len([r for r in returns if 25 < r <= 50]), "returns": [r for r in returns if 25 < r <= 50]},
        {"range": "Huge Win (+50%+)", "count": len([r for r in returns if r > 50]), "returns": [r for r in returns if r > 50]}
    ]
    
    # Filter out empty ranges
    return [item for item in distribution if item['count'] > 0]

def get_stock_data(ticker, period="1y"):
    """Get stock data from Yahoo Finance dengan error handling yang lebih baik"""
    cache_key = f"{ticker}_{period}"
    
    # Check cache first
    with cache_lock:
        if cache_key in data_cache:
            cached_data, timestamp = data_cache[cache_key]
            if time.time() - timestamp < CACHE_DURATION:
                print(f"Using cached data for {ticker}")
                return cached_data
    
    try:
        # Add .JK untuk saham Indonesia
        yahoo_ticker = f"{ticker}.JK"
        print(f"Fetching data for {yahoo_ticker}...")
        
        stock = yf.Ticker(yahoo_ticker)
        
        # Get historical data
        hist = stock.history(period=period)
        
        if hist.empty:
            return {"error": f"No data found for {ticker}. Pastikan kode saham benar."}
        
        if len(hist) < 30:
            return {"error": f"Data terlalu sedikit ({len(hist)} days). Coba period lebih panjang."}
        
        # Calculate indicators - TAMBAHKAN VOLUME & MACD
        closes = hist['Close'].tolist()
        volumes = hist['Volume'].tolist()  # ✅ VOLUME DATA
        dates = hist.index.strftime('%Y-%m-%d').tolist()
        
        # Calculate technical indicators
        rsi_values = calculate_rsi(closes)
        ma_30 = calculate_moving_average(closes, 30)
        ma_50 = calculate_moving_average(closes, 50)
        macd_line, macd_signal, macd_histogram = calculate_macd(closes)  # ✅ MACD DATA
        
        # Find optimal RSI levels dengan walk-forward optimization
        print(f"Optimizing RSI levels for {ticker}...")
        optimal_buy, optimal_sell = find_optimal_rsi_levels(rsi_values, closes, dates)
        
        # Generate trading signals berdasarkan optimal levels
        trades = generate_trade_history(rsi_values, closes, dates, optimal_buy, optimal_sell)
        
        # Calculate performance metrics
        performance = calculate_performance_metrics(trades, closes)
        
        # Prepare response data - TAMBAHKAN VOLUME & MACD
        response_data = {
            "name": stock.info.get('longName', ticker),
            "symbol": f"{ticker}.JK",
            "period": period,
            "rsiBuy": optimal_buy,
            "rsiSell": optimal_sell,
            "rsiPeriod": 14,
            "dataPoints": len(closes),
            "trades": trades,
            "performance": performance,
            "priceData": {
                "dates": dates,
                "prices": closes,
                "volumes": volumes,  # ✅ VOLUME
                "ma30": ma_30,
                "ma50": ma_50,
                "rsi": rsi_values,
                "macdLine": macd_line,  # ✅ MACD LINE
                "macdSignal": macd_signal,  # ✅ MACD SIGNAL
                "macdHistogram": macd_histogram  # ✅ MACD HISTOGRAM
            },
            "returnsDistribution": calculate_returns_distribution(trades)
        }
        
        # Cache the data
        with cache_lock:
            data_cache[cache_key] = (response_data, time.time())
        
        print(f"Successfully processed {ticker}: {len(trades)} trades, Return: {performance['totalReturnSimple']}%")
        return response_data
        
    except Exception as e:
        error_msg = f"Error fetching data for {ticker}: {str(e)}"
        print(error_msg)
        return {"error": error_msg}

@app.route('/api/stock/<ticker>')
def get_stock_data_route(ticker):
    """API endpoint untuk get stock data"""
    period = request.args.get('period', '1y')
    
    # Basic validation
    if not ticker or len(ticker) > 10:
        return jsonify({"error": "Invalid ticker symbol"}), 400
    
    data = get_stock_data(ticker, period)
    
    if "error" in data:
        return jsonify({"error": data["error"]}), 404
    
    return jsonify(data)

@app.route('/api/lq45-scan')
def lq45_scan():
    """API endpoint untuk scan LQ45 stocks"""
    # Daftar saham LQ45 utama (reduced for performance)
    lq45_stocks = ['BBCA', 'BBRI', 'BMRI', 'BBNI', 'TLKM', 'ASII', 'UNVR', 'INDF', 'ICBP', 'UNTR', 
                  'ANTM', 'ADRO', 'CPIN', 'INCO', 'ITMG', 'JPFA', 'JSMR', 'KLBF', 'MNCN', 'PGAS',
                  'PTBA', 'SMGR', 'SRIL', 'TKIM', 'TPIA', 'WRAA', 'ACES', 'BRPT', 'EMTK', 'EXCL',
                  'GGRM', 'HRUM', 'ICRA', 'INTP', 'LPPF', 'MAPI', 'MDKA', 'MIKA', 'MTEL', 'PNBN',
                  'PTPP', 'SIDO', 'SMRA', 'TINS', 'TOWR', 'WIKA', 'WSKT', 'WTON']
    
    results = []
    
    for ticker in lq45_stocks[:15]:  # Limit to 15 for performance
        try:
            print(f"Scanning {ticker}...")
            data = get_stock_data(ticker, "1y")
            if "error" not in data:
                results.append({
                    "ticker": ticker,
                    "name": data["name"],
                    "bestBuyRSI": data["rsiBuy"],
                    "bestSellRSI": data["rsiSell"],
                    "totalReturn": data["performance"]["totalReturnSimple"],
                    "sharpeRatio": data["performance"]["sharpeRatio"],
                    "winRate": data["performance"]["winRate"],
                    "maxDrawdown": data["performance"]["maxDrawdown"],
                    "totalTrades": data["performance"]["totalTrades"]
                })
            time.sleep(0.5)  # Rate limiting untuk menghindari block
        except Exception as e:
            print(f"Error scanning {ticker}: {e}")
            continue
    
    # Sort by total return
    results.sort(key=lambda x: x["totalReturn"], reverse=True)
    
    return jsonify(results)

@app.route('/api/health')
def health_check():
    return jsonify({"status": "RSI Backtesting API is running!", "timestamp": datetime.now().isoformat()})

@app.route('/')
def home():
    return jsonify({
        "message": "Quantitative RSI Backtesting API", 
        "endpoints": {
            "stock_analysis": "/api/stock/<ticker>?period=1y",
            "lq45_scan": "/api/lq45-scan", 
            "health": "/api/health"
        }
    })

if __name__ == '__main__':
    print("🚀 Starting QUANTITATIVE RSI Backtesting API Server...")
    print("📊 Endpoints:")
    print("   GET /api/stock/<ticker>?period=1y")
    print("   GET /api/lq45-scan") 
    print("   GET /api/health")
    print("\n🔗 Example: http://localhost:5001/api/stock/BBRI?period=1y")
    print("=" * 50)
    print("✅ NEW FEATURES: Volume Data & MACD Indicators")
    print("✅ Data Structure:")
    print("   - prices, volumes, dates")
    print("   - macdLine, macdSignal, macdHistogram") 
    print("   - rsi, ma30, ma50")
    print("=" * 50)

if __name__ == "__main__":
    app.run()
