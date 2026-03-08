import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from hmmlearn.hmm import GaussianHMM
import backtrader as bt
import requests
import time
import warnings
import optuna
import matplotlib.pyplot as plt
from optuna.samplers import TPESampler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING) 

try:
    import yfinance as yf
except ImportError:
    print("VAROVÁNÍ: Knihovna yfinance není nainstalována.")

# ==========================================
# 1. FUNKCE PRO ZÍSKÁNÍ DAT
# ==========================================

def get_binance_ohlcv(symbol="BTCUSDT", interval="1h", days=720):
    print(f"Stahuji 1H data {symbol} z Binance API...")
    klines = []
    end_time = int(time.time() * 1000)
    start_time = end_time - (days * 24 * 60 * 60 * 1000)
    
    while start_time < end_time:
        url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&startTime={start_time}&limit=1000"
        try:
            res = requests.get(url, timeout=10).json()
            if not res or type(res) is dict: break
            klines.extend(res)
            start_time = res[-1][0] + 1 
        except Exception:
            break
        time.sleep(0.1) 
        
    df = pd.DataFrame(klines, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume', 'close_time', 'qav', 'num_trades', 'taker_base_vol', 'taker_quote_vol', 'ignore'])
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('datetime', inplace=True)
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = df[col].astype(float)
    return df[['Open', 'High', 'Low', 'Close', 'Volume']]

def get_deribit_dvol():
    try:
        now = int(time.time() * 1000)
        start = now - (365 * 24 * 3600 * 1000)
        url = f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC&start_timestamp={start}&end_timestamp={now}&resolution=3600"
        resp = requests.get(url, timeout=5).json()
        data = resp.get('result', {}).get('data', [])
        df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close'])
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('datetime', inplace=True)
        return df[['close']].rename(columns={'close': 'DVOL'})
    except Exception:
        return pd.DataFrame()

def get_dxy(days=720):
    try:
        # Opravená a stabilnější metoda přes yf.Ticker
        tkr = yf.Ticker('DX-Y.NYB')
        df = tkr.history(period=f'{min(days, 730)}d', interval='1h')
        if not df.empty:
            df = df[['Close']].rename(columns={'Close': 'DXY'})
            df.index = df.index.tz_localize(None)
            return df
    except Exception as e:
        print(f"Nepodařilo se stáhnout DXY: {e}")
    return pd.DataFrame()

def get_blockchain_info(chart_name):
    url = f"https://api.blockchain.info/charts/{chart_name}?timespan=2years&format=json&sampled=false"
    try:
        res = requests.get(url, timeout=10).json()
        df = pd.DataFrame(res['values'])
        df['datetime'] = pd.to_datetime(df['x'], unit='s')
        df.set_index('datetime', inplace=True)
        df = df[['y']].rename(columns={'y': chart_name.replace('-', '_')})
        return df
    except Exception:
        return pd.DataFrame()

def get_data():
    btc = get_binance_ohlcv(days=720)
    btc.index = btc.index.tz_localize(None)
    dvol_df = get_deribit_dvol()
    dxy_df = get_dxy(days=720)
    hash_df = get_blockchain_info('hash-rate')
    tx_df = get_blockchain_info('n-transactions')
    
    df = btc.copy()
    hist_vol = df['Close'].pct_change().rolling(24).std() * np.sqrt(365*24) * 100
    
    if not dvol_df.empty:
        dvol_df.index = dvol_df.index.tz_localize(None)
        df = df.join(dvol_df, how='left')
        df['DVOL'] = df['DVOL'].ffill().fillna(hist_vol)
    else:
        df['DVOL'] = hist_vol

    if not dxy_df.empty:
        df = df.join(dxy_df, how='left')
        df['DXY'] = df['DXY'].ffill().bfill()
    else:
        df['DXY'] = 100.0 
        
    if not hash_df.empty:
        hash_df.index = hash_df.index.tz_localize(None)
        df = df.join(hash_df, how='left')
        df['hash_rate'] = df['hash_rate'].ffill().bfill()
    else:
        df['hash_rate'] = 1.0
        
    if not tx_df.empty:
        tx_df.index = tx_df.index.tz_localize(None)
        df = df.join(tx_df, how='left')
        df['n_transactions'] = df['n_transactions'].ffill().bfill()
    else:
        df['n_transactions'] = 1.0
    
    return df.dropna()

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

def apply_rolling_hmm(returns_series, model, window=240):
    vals = returns_series.values.reshape(-1, 1)
    states = np.zeros(len(vals), dtype=int)
    for i in range(len(vals)):
        if i == 0: states[i] = 0 
        elif i < window: states[i] = model.predict(vals[:i+1])[-1]
        else: states[i] = model.predict(vals[i-window+1:i+1])[-1]
    return states

def add_symmetric_barrier(df, horizon=24, barrier_mult=1.5):
    labels = np.ones(len(df)) 
    close_arr = df['Close'].values
    dvol_arr = df['DVOL'].values / 100.0 / np.sqrt(365) 
    
    for i in range(len(df) - horizon):
        p0 = close_arr[i]
        vol = dvol_arr[i] * barrier_mult
        ub = p0 * (1 + vol)
        lb = p0 * (1 - vol)
        hit = 1 
        for j in range(1, horizon + 1):
            if close_arr[i+j] >= ub:
                hit = 2 
                break
            elif close_arr[i+j] <= lb:
                hit = 0 
                break
        labels[i] = hit
    df['Target'] = labels
    return df

def build_features(df):
    print("Vypočítávám indikátory...")
    
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['Dist_EMA200'] = df['Close'] / df['EMA_200'] - 1.0
    df['Ret_1h'] = np.log(df['Close'] / df['Close'].shift(1).replace(0, np.nan))
    df['Ret_4h'] = np.log(df['Close'] / df['Close'].shift(4).replace(0, np.nan))
    df['Ret_24h'] = np.log(df['Close'] / df['Close'].shift(24).replace(0, np.nan))
    
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    tr = high_low.combine(high_close, np.maximum).combine(low_close, np.maximum)
    df['ATR'] = tr.rolling(24).mean()
    df['ATR_Pct'] = df['ATR'] / df['Close']
    
    df['Vol_Mom'] = df['Volume'].rolling(24).mean() / df['Volume'].rolling(168).mean() - 1.0
    df['DVOL_Spread'] = df['DVOL'] - df['DVOL'].rolling(24).mean()
    df['DXY_Mom'] = df['DXY'].pct_change(periods=24)
    df['HashRate_Mom'] = df['hash_rate'].pct_change(periods=168)
    df['Tx_Mom'] = df['n_transactions'].pct_change(periods=168)
    
    df = df.dropna(subset=['Ret_24h', 'EMA_200', 'DVOL_Spread', 'DXY_Mom', 'HashRate_Mom', 'Tx_Mom', 'ATR_Pct', 'Vol_Mom'])
    df = add_symmetric_barrier(df, horizon=24, barrier_mult=1.5)
    
    return df.iloc[:-24].copy()

# ==========================================
# 3. BACKTRADER TŘÍDA
# ==========================================

class MLDataFeed(bt.feeds.PandasData):
    lines = ('dvol', 'prob_down', 'prob_up')
    params = (('dvol', 'DVOL'), ('prob_down', 'Prob_Down'), ('prob_up', 'Prob_Up'))

class SingleStrategy(bt.Strategy):
    params = (
        ('risk_per_trade', 0.02),
        ('prob_threshold', 0.45),  
        ('sl_mult', 1.5),          
        ('trail_act_mult', 0.8),   
        ('trail_dist_mult', 0.4),  
        ('max_dvol', 80), 
        ('hold_period', 24),       
        ('print_log', True)       
    )

    def __init__(self):
        self.order = None
        self.entry_price = 0.0
        self.highest_price = 0.0
        self.lowest_price = float('inf')
        self.trailing_active = False
        self.bar_executed = 0

    def notify_order(self, order):
        if order.status in [order.Completed]:
            if order.exectype == bt.Order.Market:
                self.entry_price = order.executed.price
                self.highest_price = self.entry_price
                self.lowest_price = self.entry_price
                self.trailing_active = False
                self.bar_executed = len(self)
        if not order.alive():
            self.order = None

    def next(self):
        dt = self.data.datetime.datetime(0)
        current_price = self.data.close[0]

        if self.position:
            bars_held = len(self) - self.bar_executed
            
            if current_price > self.highest_price: self.highest_price = current_price
            if current_price < self.lowest_price: self.lowest_price = current_price

            pnl_pct = (current_price / self.entry_price - 1.0) if self.position.size > 0 else (self.entry_price / current_price - 1.0)
            daily_vol_pct = (self.data.dvol[0] / 100.0) / np.sqrt(365)
            
            trail_act_pct = daily_vol_pct * self.params.trail_act_mult
            trail_dist_pct = daily_vol_pct * self.params.trail_dist_mult
            sl_pct = daily_vol_pct * self.params.sl_mult

            if pnl_pct <= -sl_pct:
                if self.params.print_log: print(f"[{dt.strftime('%Y-%m-%d %H:00')}] 💥 ZASAŽEN STOP LOSS | PNL: 🔴 {pnl_pct*100:.2f}%")
                self.close()
                return

            if not self.trailing_active and pnl_pct >= trail_act_pct:
                self.trailing_active = True
                if self.params.print_log: print(f"[{dt.strftime('%Y-%m-%d %H:00')}] 🛡️ TRAILING AKTIVOVÁN (+{pnl_pct*100:.2f}%)")

            if self.trailing_active:
                if self.position.size > 0:
                    trail_level = self.highest_price * (1.0 - trail_dist_pct)
                    if current_price <= trail_level:
                        icon = "🟢" if pnl_pct > 0 else "🔴"
                        if self.params.print_log: print(f"[{dt.strftime('%Y-%m-%d %H:00')}] 💸 TRAILING EXIT | PNL: {icon} {pnl_pct*100:.2f}%")
                        self.close()
                        return
                elif self.position.size < 0:
                    trail_level = self.lowest_price * (1.0 + trail_dist_pct)
                    if current_price >= trail_level:
                        icon = "🟢" if pnl_pct > 0 else "🔴"
                        if self.params.print_log: print(f"[{dt.strftime('%Y-%m-%d %H:00')}] 💸 TRAILING EXIT | PNL: {icon} {pnl_pct*100:.2f}%")
                        self.close()
                        return
            
            if bars_held >= self.params.hold_period:
                icon = "🟢" if pnl_pct > 0 else "🔴"
                if self.params.print_log:
                    print(f"[{dt.strftime('%Y-%m-%d %H:00')}] ⏱️ ČASOVÝ EXIT (24H) | PNL: {icon} {pnl_pct*100:.2f}%")
                self.close() 
                
            return

        if self.order: return

        is_weekend = (dt.weekday() == 4 and dt.hour >= 20) or (dt.weekday() == 5) or (dt.weekday() == 6 and dt.hour <= 23)
        if is_weekend: return

        prob_down = self.data.prob_down[0]
        prob_up = self.data.prob_up[0]
        dvol = self.data.dvol[0]
        
        if dvol > self.params.max_dvol: return

        portfolio_val = self.broker.get_value()
        threshold = self.params.prob_threshold
        risk_usd = portfolio_val * self.params.risk_per_trade
        
        daily_vol_pct = (dvol / 100.0) / np.sqrt(365)
        sl_distance = current_price * daily_vol_pct * self.params.sl_mult
        
        ideal_size = risk_usd / sl_distance
        size = min(ideal_size, (portfolio_val * 0.95) / current_price)

        if prob_up > threshold:
            if self.params.print_log: print(f"[{dt.strftime('%Y-%m-%d %H:00')}] 🚀 VSTUP LONG  | Prob: {prob_up*100:.1f}%")
            self.order = self.buy(size=size)
        elif prob_down > threshold:
            if self.params.print_log: print(f"[{dt.strftime('%Y-%m-%d %H:00')}] 📉 VSTUP SHORT | Prob: {prob_down*100:.1f}%")
            self.order = self.sell(size=size)

# ==========================================
# 4. FUNKCE PRO OPTUNU A ROBUSTNOST
# ==========================================

def run_backtest(df_data, threshold, trail_act_mult, trail_dist_mult, print_log=False):
    cerebro = bt.Cerebro()
    cerebro.adddata(MLDataFeed(dataname=df_data))
    cerebro.addstrategy(
        SingleStrategy, 
        prob_threshold=threshold, 
        trail_act_mult=trail_act_mult, 
        trail_dist_mult=trail_dist_mult, 
        print_log=print_log
    )
    
    start_cash = 10000.0
    cerebro.broker.setcash(start_cash)
    cerebro.broker.setcommission(commission=0.001)
    
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', riskfreerate=0.0, timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='timereturn')
    
    results = cerebro.run()
    strat = results[0]
    
    end_cash = cerebro.broker.getvalue()
    net_profit = ((end_cash - start_cash) / start_cash) * 100
    
    sharpe = strat.analyzers.sharpe.get_analysis().get('sharperatio')
    trades_analysis = strat.analyzers.trades.get_analysis()
    total_trades = trades_analysis.total.closed if 'total' in trades_analysis and 'closed' in trades_analysis.total else 0
    dd = strat.analyzers.drawdown.get_analysis().max.drawdown
    returns = strat.analyzers.timereturn.get_analysis()
    
    return {
        'profit': net_profit, 
        'sharpe': sharpe if sharpe is not None else -10.0, 
        'trades': total_trades, 
        'drawdown': dd,
        'timereturn': returns
    }

def objective(trial, df_val):
    prob_threshold = trial.suggest_float('prob_threshold', 0.40, 0.51)
    trail_act_mult = trial.suggest_float('trail_act_mult', 0.4, 1.0)
    trail_dist_mult = trial.suggest_float('trail_dist_mult', 0.1, 0.3)
    
    tscv = TimeSeriesSplit(n_splits=3)
    sharpes = []
    total_trades = 0
    
    for train_idx, test_idx in tscv.split(df_val):
        split_data = df_val.iloc[test_idx]
        if len(split_data) < 100: continue
        res = run_backtest(split_data, prob_threshold, trail_act_mult, trail_dist_mult)
        sharpes.append(res['sharpe'])
        total_trades += res['trades']
        
    avg_sharpe = np.mean(sharpes) if sharpes else -10.0
    
    if total_trades < 15: 
        return -10.0
        
    return avg_sharpe

def run_sensitivity_grid(df_test, base_thresh, base_trail_act, base_trail_dist):
    print("\n" + "="*40)
    print(" ROBUSTNOSTNÍ TEST: SENZITIVITA PARAMETRŮ")
    print("="*40)
    
    thresholds = np.linspace(base_thresh * 0.95, base_thresh * 1.05, 5)
    trails = np.linspace(base_trail_act * 0.8, base_trail_act * 1.2, 5)
    
    results_grid = pd.DataFrame(index=np.round(thresholds, 4), columns=np.round(trails, 4))
    
    print("Testuji kombinace, čekejte prosím...")
    for t in thresholds:
        for tr in trails:
            res = run_backtest(df_test, t, tr, base_trail_dist, print_log=False)
            results_grid.loc[np.round(t, 4), np.round(tr, 4)] = f"{res['profit']:.2f}% ({res['trades']})"
            
    print("\nTabulka ziskovosti a počtu obchodů (Profit % (Počet obchodů)):")
    print(results_grid)
    print("\n[Vysvětlivky:]")
    print("Řádky: Prob_Threshold (Jistota modelu)")
    print("Sloupce: Trail_Act_Mult (Aktivace trailing stopu)")
    print("="*40)

# ==========================================
# 5. HLAVNÍ PIPELINE
# ==========================================

if __name__ == '__main__':
    df = get_data()
    df = build_features(df)
    
    train_idx = int(len(df) * 0.70)
    val_idx = int(len(df) * 0.85)
    
    df_train = df.iloc[:train_idx].copy()
    df_val = df.iloc[train_idx:val_idx].copy()
    df_test = df.iloc[val_idx:].copy() 
    
    print(f"Trénuji definici režimů HMM na In-Sample datech...")
    hmm_model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100, random_state=42)
    X_returns_train = df_train[['Ret_1h']].values
    hmm_model.fit(X_returns_train)
    
    print(f"Aplikuji HMM přes iterativní rolling window...")
    df_train['HMM_State'] = apply_rolling_hmm(df_train['Ret_1h'], hmm_model, window=240)
    df_val['HMM_State'] = apply_rolling_hmm(df_val['Ret_1h'], hmm_model, window=240)
    df_test['HMM_State'] = apply_rolling_hmm(df_test['Ret_1h'], hmm_model, window=240)
    
    all_features = [
        'Ret_1h', 'Ret_4h', 'Ret_24h', 
        'DVOL', 'DVOL_Spread', 
        'DXY_Mom', 'HashRate_Mom', 'Tx_Mom',
        'Dist_EMA200', 'HMM_State', 'ATR_Pct', 'Vol_Mom'
    ]
    
    print("\n" + "="*40)
    print(" FÁZE 1: AUTOMATICKÁ FEATURE IMPORTANCE ANALÝZA")
    print("="*40)
    
    X_train_all, y_train_all = df_train[all_features], df_train['Target'].astype(int)
    weights_all = compute_sample_weight(class_weight='balanced', y=y_train_all)
    
    analyzer_model = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.03, subsample=0.8, random_state=42, objective='multi:softprob', num_class=3)
    analyzer_model.fit(X_train_all, y_train_all, sample_weight=weights_all)
    
    importances = analyzer_model.feature_importances_
    importance_df = pd.DataFrame({'Feature': all_features, 'Importance': importances})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    
    print("\nZjištěná důležitost všech parametrů:")
    for idx, row in importance_df.iterrows():
        print(f" - {row['Feature']}: {row['Importance']*100:.2f}%")
    
    best_features = importance_df[importance_df['Importance'] > 0.02]['Feature'].tolist()
    print(f"\nVYHODIL JSEM ŠUM (< 2%). Použiji tyto příznaky: {best_features}")
    
    print("\n" + "="*40)
    print(f" FÁZE 2: TRÉNUJI HLAVNÍ XGBOOST MODEL (Fixní Hyperparametry)")
    print("="*40)
    
    X_train_final, y_train_final = df_train[best_features], df_train['Target'].astype(int)
    weights_final = compute_sample_weight(class_weight='balanced', y=y_train_final)
    
    model = XGBClassifier(
        n_estimators=150, 
        max_depth=4, 
        learning_rate=0.03, 
        subsample=0.8, 
        random_state=42, 
        objective='multi:softprob', 
        num_class=3
    )
    model.fit(X_train_final, y_train_final, sample_weight=weights_final)
    model.save_model('xgboost_master_model.json')
    
    print(f"Generuji predikce pro Validation a Test data...")
    val_probs = model.predict_proba(df_val[best_features])
    df_val['Prob_Down'] = val_probs[:, 0]
    df_val['Prob_Up'] = val_probs[:, 2]
    
    test_probs = model.predict_proba(df_test[best_features])
    df_test['Prob_Down'] = test_probs[:, 0]
    df_test['Prob_Up'] = test_probs[:, 2]
    
    print(f"\nFÁZE 3: Spouštím Time-Series CV Bayesovskou optimalizaci (Optuna)...")
    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(lambda trial: objective(trial, df_val), n_trials=30)
    
    best_trial = study.best_trial
    best_thresh = best_trial.params['prob_threshold']
    best_t_act = best_trial.params['trail_act_mult']
    best_t_dist = best_trial.params['trail_dist_mult']
    
    print(f"\nFÁZE 4: Spouštím finální nedotčený OOS Backtest pro NEJLEPŠÍ parametry...")
    final_res = run_backtest(df_test, best_thresh, best_t_act, best_t_dist, print_log=True)
    
    print("\n" + "="*40)
    print(" VÝSLEDKY OOS BACKTESTU")
    print("="*40)
    print(f"Hranice Jistoty Modelu:      {best_thresh*100:.1f} %")
    print(f"Aktivace Trailingu (DVOL):   {best_t_act:.2f}x")
    print(f"Odstup Trailingu (DVOL):     {best_t_dist:.2f}x")
    print("-" * 20)
    print(f"Čistý zisk:                  {final_res['profit']:.2f} %")
    print(f"Max Drawdown:                {final_res['drawdown']:.2f} %")
    sharpe_str = f"{final_res['sharpe']:.2f}" if final_res['sharpe'] != -10.0 else "N/A"
    print(f"Sharpe Ratio:                {sharpe_str}")
    print(f"Počet obchodů:               {final_res['trades']}")
    print("="*40)
    
    run_sensitivity_grid(df_test, best_thresh, best_t_act, best_t_dist)

    # Zobrazení grafu Equity Křivky
    try:
        returns = final_res['timereturn']
        eq_curve = pd.Series(returns).add(1).cumprod() * 10000
        
        plt.figure(figsize=(10, 5))
        plt.plot(eq_curve.index, eq_curve.values, color='green', linewidth=2)
        plt.title('Out-Of-Sample Equity Curve')
        plt.ylabel('Portfolio Value ($)')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        print("\nZobrazuji graf equity křivky. Skript čeká na zavření okna grafu...")
        plt.show(block=True)
    except Exception as e:
        print(f"\nNepodařilo se vykreslit graf: {e}")