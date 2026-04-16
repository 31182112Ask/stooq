
import argparse
import io
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO

import numpy as np
import pandas as pd

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except Exception:  # pragma: no cover
    tk = None
    messagebox = None
    ttk = None

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
except Exception:  # pragma: no cover
    FigureCanvasTkAgg = None
    Figure = None


SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
STOOQ_URL = "https://stooq.com/q/d/l/?s={symbol}&i=d"
YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/"
    "{symbol}?range=3mo&interval=1d&includePrePost=false&events=div,splits"
)

DEFAULT_DAYS = 30
DEFAULT_LIMIT = 500
DEFAULT_WORKERS = 8
DEFAULT_INITIAL_CAPITAL = 100000.0
DEFAULT_PORTFOLIO_SIZE = 5
DEFAULT_TRANSACTION_COST = 0.001
DEFAULT_STOP_LOSS = 0.03
DEFAULT_TAKE_PROFIT = 0.08
DOWNLOAD_TIMEOUT = 20
HISTORY_BUFFER_DAYS = 25
SEED = 42

PALETTE = {
    "bg": "#050505",
    "panel": "#101010",
    "accent": "#39FF14",
    "accent_soft": "#133013",
    "text": "#F5F5F5",
    "muted": "#8A8A8A",
    "up": "#39FF14",
    "down": "#FF2D55",
    "grid": "#242424",
    "white_line": "#F5F5F5",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download 500 stocks for the last 30 trading days and visualize them."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help="Number of recent trading days to keep for each stock.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Target number of stocks to load.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Concurrent download workers.",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in terminal instead of launching the GUI.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use generated demo data instead of network downloads.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=DEFAULT_INITIAL_CAPITAL,
        help="Starting capital for the portfolio simulation.",
    )
    parser.add_argument(
        "--portfolio-size",
        type=int,
        default=DEFAULT_PORTFOLIO_SIZE,
        help="How many stocks to hold in the portfolio each day.",
    )
    parser.add_argument(
        "--transaction-cost",
        type=float,
        default=DEFAULT_TRANSACTION_COST,
        help="Cost drag applied on portfolio turnover.",
    )
    parser.add_argument(
        "--stop-loss",
        type=float,
        default=DEFAULT_STOP_LOSS,
        help="Stop-loss threshold, e.g. 0.03 for 3%%.",
    )
    parser.add_argument(
        "--take-profit",
        type=float,
        default=DEFAULT_TAKE_PROFIT,
        help="Take-profit threshold, e.g. 0.08 for 8%%.",
    )
    return parser.parse_args()


def validate_inputs(
    days,
    limit,
    workers,
    initial_capital=None,
    portfolio_size=None,
    transaction_cost=None,
    stop_loss=None,
    take_profit=None,
):
    if days < 10:
        raise ValueError("days must be at least 10.")
    if limit < 10:
        raise ValueError("limit must be at least 10.")
    if limit > 503:
        raise ValueError("limit cannot exceed 503 because the S&P 500 table currently has 503 rows.")
    if workers < 1 or workers > 32:
        raise ValueError("workers must be between 1 and 32.")
    if initial_capital is not None and initial_capital <= 0:
        raise ValueError("initial capital must be greater than 0.")
    if portfolio_size is not None and portfolio_size < 1:
        raise ValueError("portfolio size must be at least 1.")
    if portfolio_size is not None and portfolio_size > limit:
        raise ValueError("portfolio size cannot exceed the stock limit.")
    if transaction_cost is not None and transaction_cost < 0:
        raise ValueError("transaction cost cannot be negative.")
    if stop_loss is not None and not 0 < stop_loss < 1:
        raise ValueError("stop loss must be between 0 and 1.")
    if take_profit is not None and not 0 < take_profit < 1:
        raise ValueError("take profit must be between 0 and 1.")


def fetch_text(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
        return response.read().decode("utf-8", errors="ignore")


def ticker_to_stooq(symbol):
    return f"{symbol.lower().replace('.', '-')}.us"


def ticker_to_yahoo(symbol):
    return symbol.upper().replace(".", "-")


def fetch_sp500_constituents(limit=DEFAULT_LIMIT, demo=False):
    if demo:
        return generate_demo_constituents(limit)

    try:
        html = fetch_text(SP500_URL)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Failed to download the current S&P 500 list. Check your network or run with --demo."
        ) from exc

    tables = pd.read_html(StringIO(html))
    if not tables:
        raise RuntimeError("Could not parse the S&P 500 constituent table.")

    table = tables[0].copy()
    needed = ["Symbol", "Security", "GICS Sector"]
    missing = [column for column in needed if column not in table.columns]
    if missing:
        raise RuntimeError(f"S&P 500 table is missing expected columns: {missing}")

    table = table[needed].copy()
    table["StooqSymbol"] = table["Symbol"].map(ticker_to_stooq)
    table["Order"] = np.arange(len(table), dtype=int)

    candidate_count = min(len(table), max(limit + 15, int(limit * 1.05)))
    return table.iloc[:candidate_count].reset_index(drop=True)


def generate_demo_constituents(limit):
    sectors = [
        "Information Technology",
        "Financials",
        "Health Care",
        "Industrials",
        "Consumer Discretionary",
        "Communication Services",
        "Energy",
        "Materials",
        "Utilities",
        "Real Estate",
        "Consumer Staples",
    ]

    rows = []
    for idx in range(limit):
        rows.append(
            {
                "Symbol": f"STK{idx + 1:03d}",
                "Security": f"Demo Stock {idx + 1:03d}",
                "GICS Sector": sectors[idx % len(sectors)],
                "StooqSymbol": f"stk{idx + 1:03d}.us",
                "Order": idx,
            }
        )
    return pd.DataFrame(rows)


def fetch_stooq_history(stooq_symbol):
    url = STOOQ_URL.format(symbol=stooq_symbol.lower())
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    try:
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
            raw = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download {stooq_symbol} from Stooq.") from exc

    text = raw.decode("utf-8", errors="ignore").strip()
    if text == "No data":
        raise RuntimeError(f"Stooq returned no data for {stooq_symbol}.")
    if "Exceeded the daily hits limit" in text:
        raise RuntimeError("Exceeded the daily hits limit")

    df = pd.read_csv(io.BytesIO(raw))
    if df.empty or "Date" not in df.columns:
        raise RuntimeError(f"Stooq returned no usable rows for {stooq_symbol}.")

    normalized = {column.lower(): column for column in df.columns}
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in normalized]
    if missing:
        raise RuntimeError(f"Missing columns for {stooq_symbol}: {missing}")

    rename_map = {normalized[column]: column.capitalize() for column in required}
    df = df.rename(columns=rename_map)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    if df.empty:
        raise RuntimeError(f"No valid rows remain for {stooq_symbol}.")
    return df


def fetch_yahoo_history(symbol, max_attempts=3):
    yahoo_symbol = ticker_to_yahoo(symbol)
    url = YAHOO_URL.format(symbol=yahoo_symbol)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                payload = json.load(response)

            result = payload.get("chart", {}).get("result")
            if not result:
                raise RuntimeError(f"Yahoo returned no chart data for {symbol}.")

            result = result[0]
            timestamps = result.get("timestamp") or []
            quote = result.get("indicators", {}).get("quote", [{}])[0]
            if not timestamps:
                raise RuntimeError(f"Yahoo returned no timestamps for {symbol}.")

            df = pd.DataFrame(
                {
                    "Date": pd.to_datetime(timestamps, unit="s"),
                    "Open": quote.get("open", []),
                    "High": quote.get("high", []),
                    "Low": quote.get("low", []),
                    "Close": quote.get("close", []),
                    "Volume": quote.get("volume", []),
                }
            )
            df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
            df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
            df = df.replace([np.inf, -np.inf], np.nan).dropna()

            if df.empty:
                raise RuntimeError(f"Yahoo produced no valid OHLCV rows for {symbol}.")
            return df
        except Exception as exc:
            last_error = exc
            if attempt < max_attempts:
                time.sleep(0.8 * attempt)

    raise RuntimeError(str(last_error))

def generate_demo_prices(symbol, days, seed=SEED):
    rng = np.random.default_rng(seed + sum(ord(ch) for ch in symbol))
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)

    prev_close = 80.0 + rng.uniform(-10, 25)
    rows = []
    for _ in dates:
        overnight = rng.normal(0.0001, 0.006)
        intraday = rng.normal(0.0003, 0.018)
        day_open = prev_close * (1.0 + overnight)
        day_close = day_open * (1.0 + intraday)
        high_pad = abs(rng.normal(0.006, 0.002))
        low_pad = abs(rng.normal(0.006, 0.002))
        day_high = max(day_open, day_close) * (1.0 + high_pad)
        day_low = min(day_open, day_close) * max(0.7, 1.0 - low_pad)
        volume = rng.integers(900_000, 12_000_000)
        rows.append((day_open, day_high, day_low, day_close, volume))
        prev_close = day_close

    return pd.DataFrame(
        rows,
        index=dates,
        columns=["Open", "High", "Low", "Close", "Volume"],
    )


def prepare_price_window(df, days, extra_days=0):
    recent = df.sort_index().tail(days + extra_days).copy()
    recent["Return1D"] = recent["Close"].pct_change().fillna(0.0)
    return recent


def fetch_price_history(symbol, stooq_symbol, max_attempts=2):
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            return fetch_stooq_history(stooq_symbol), "Stooq"
        except Exception as exc:
            last_error = exc
            if "Exceeded the daily hits limit" in str(exc):
                break
            if attempt < max_attempts:
                time.sleep(0.6 * attempt)

    try:
        return fetch_yahoo_history(symbol), "Yahoo"
    except Exception as exc:
        raise RuntimeError(
            f"Both Stooq and Yahoo failed for {symbol}. "
            f"Stooq error: {last_error}. Yahoo error: {exc}"
        ) from exc


def download_stock_record(row, days, demo=False):
    symbol = row["Symbol"]
    stooq_symbol = row["StooqSymbol"]

    if demo:
        prices = generate_demo_prices(symbol, days)
        source = "Demo"
    else:
        prices, source = fetch_price_history(symbol, stooq_symbol)

    history = prepare_price_window(prices, days, extra_days=HISTORY_BUFFER_DAYS)
    prices = history.tail(days).copy()
    if len(prices) < max(10, min(days, 15)):
        raise RuntimeError(f"{symbol} does not have enough recent trading rows.")

    return {
        "order": int(row["Order"]),
        "symbol": symbol,
        "security": row["Security"],
        "sector": row["GICS Sector"],
        "stooq_symbol": stooq_symbol,
        "source": source,
        "history": history,
        "prices": prices,
    }


def download_stock_batch(constituents, days, limit, workers, demo=False, progress_callback=None):
    row_lookup = {row["Symbol"]: row.to_dict() for _, row in constituents.iterrows()}
    results = {}
    errors = {}
    total = len(constituents)
    max_workers = max(1, min(workers, total))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(download_stock_record, payload, days, demo): symbol
            for symbol, payload in row_lookup.items()
        }

        completed = 0
        for future in as_completed(future_map):
            completed += 1
            symbol = future_map[future]
            try:
                results[symbol] = future.result()
                ok = True
                message = ""
            except Exception as exc:
                errors[symbol] = str(exc)
                ok = False
                message = str(exc)

            if progress_callback is not None:
                progress_callback(
                    {
                        "completed": completed,
                        "total": total,
                        "loaded": len(results),
                        "symbol": symbol,
                        "ok": ok,
                        "message": message,
                    }
                )

    # A slower sequential pass usually recovers the last few transient failures.
    if not demo and len(results) < limit and errors:
        for symbol in list(errors.keys()):
            if len(results) >= limit:
                break
            try:
                results[symbol] = download_stock_record(row_lookup[symbol], days, demo=False)
                del errors[symbol]
                if progress_callback is not None:
                    progress_callback(
                        {
                            "completed": total,
                            "total": total,
                            "loaded": len(results),
                            "symbol": symbol,
                            "ok": True,
                            "message": "retry",
                        }
                    )
            except Exception as exc:
                errors[symbol] = str(exc)

    ordered = sorted(results.values(), key=lambda item: item["order"])
    selected = ordered[:limit]
    if not selected:
        raise RuntimeError("No stocks were downloaded successfully.")
    return selected, sorted(errors.items())


def compute_stock_summary(record):
    prices = record["prices"]
    close = prices["Close"]
    returns = close.pct_change().dropna()

    latest = prices.iloc[-1]
    ret_1d = float(close.iloc[-1] / close.iloc[-2] - 1.0) if len(close) > 1 else 0.0
    ret_5d = float(close.iloc[-1] / close.iloc[-6] - 1.0) if len(close) > 5 else float(close.iloc[-1] / close.iloc[0] - 1.0)
    ret_30d = float(close.iloc[-1] / close.iloc[0] - 1.0)
    vol_20d = float(returns.tail(20).std(ddof=0) * np.sqrt(252.0)) if len(returns) > 1 else 0.0
    avg_volume = float(prices["Volume"].mean())
    avg_turnover = float((prices["Close"] * prices["Volume"]).mean())
    ma_10 = float(close.tail(min(10, len(close))).mean())
    above_ma = float(close.iloc[-1] / ma_10 - 1.0) if ma_10 else 0.0

    signal_score = (ret_5d * 0.45) + (ret_30d * 0.35) + (above_ma * 0.20) - (vol_20d * 0.05)

    return {
        "symbol": record["symbol"],
        "security": record["security"],
        "sector": record["sector"],
        "source": record["source"],
        "latest_date": prices.index[-1],
        "open": float(latest["Open"]),
        "high": float(latest["High"]),
        "low": float(latest["Low"]),
        "close": float(latest["Close"]),
        "volume": float(latest["Volume"]),
        "return_1d": ret_1d,
        "return_5d": ret_5d,
        "return_30d": ret_30d,
        "volatility_20d": vol_20d,
        "avg_volume": avg_volume,
        "avg_turnover": avg_turnover,
        "signal_score": float(signal_score),
    }


def build_summary(records):
    summary = pd.DataFrame([compute_stock_summary(record) for record in records])
    if summary.empty:
        raise RuntimeError("No summary rows were produced.")
    summary = summary.sort_values(["signal_score", "return_30d"], ascending=[False, False]).reset_index(drop=True)
    summary["rank"] = np.arange(1, len(summary) + 1)
    return summary


def build_signal_history(history):
    frame = history.copy()
    frame["ret_3"] = frame["Close"].pct_change(3)
    frame["ret_5"] = frame["Close"].pct_change(5)
    frame["ret_10"] = frame["Close"].pct_change(10)
    frame["ma_5_gap"] = frame["Close"] / frame["Close"].rolling(5).mean() - 1.0
    frame["vol_10"] = frame["Return1D"].rolling(10).std(ddof=0).mul(np.sqrt(252.0))
    frame["signal_score"] = (
        frame["ret_5"].fillna(0.0) * 0.40
        + frame["ret_10"].fillna(0.0) * 0.35
        + frame["ma_5_gap"].fillna(0.0) * 0.25
        - frame["vol_10"].fillna(0.0) * 0.03
    )
    frame["next_trade_return"] = (
        frame["Close"].shift(-1) - frame["Open"].shift(-1)
    ) / frame["Open"].shift(-1)
    frame["next_low_return"] = (
        frame["Low"].shift(-1) - frame["Open"].shift(-1)
    ) / frame["Open"].shift(-1)
    frame["next_high_return"] = (
        frame["High"].shift(-1) - frame["Open"].shift(-1)
    ) / frame["Open"].shift(-1)
    return frame


def calculate_max_drawdown(series):
    rolling_max = series.cummax()
    drawdown = series / rolling_max - 1.0
    return float(drawdown.min())


def apply_trade_guards(close_return, low_return, high_return, stop_loss, take_profit):
    if pd.isna(close_return):
        return np.nan, False, False

    stop_hit = bool(stop_loss is not None and not pd.isna(low_return) and low_return <= -stop_loss)
    take_hit = bool(take_profit is not None and not pd.isna(high_return) and high_return >= take_profit)

    if stop_hit and take_hit:
        return -stop_loss, True, False
    if stop_hit:
        return -stop_loss, True, False
    if take_hit:
        return take_profit, False, True
    return float(close_return), False, False


def simulate_portfolio(
    records,
    days,
    initial_capital,
    portfolio_size,
    transaction_cost,
    stop_loss,
    take_profit,
):
    common_dates = None
    signal_frames = {}
    for record in records:
        signal_frames[record["symbol"]] = build_signal_history(record["history"])
        display_dates = record["prices"].index
        common_dates = display_dates if common_dates is None else common_dates.intersection(display_dates)

    if common_dates is None or len(common_dates) < 2:
        raise RuntimeError("Not enough overlapping dates for portfolio simulation.")

    decision_dates = common_dates[:-1]
    capital = float(initial_capital)
    benchmark_capital = float(initial_capital)
    previous_holdings = set()
    rows = []

    for date in decision_dates:
        scores = {}
        next_returns = {}
        market_returns = []

        for symbol, frame in signal_frames.items():
            if date not in frame.index:
                continue

            next_trade_return = frame.at[date, "next_trade_return"]
            next_low_return = frame.at[date, "next_low_return"]
            next_high_return = frame.at[date, "next_high_return"]
            score = frame.at[date, "signal_score"]
            adjusted_return, stop_hit, take_hit = apply_trade_guards(
                next_trade_return,
                next_low_return,
                next_high_return,
                stop_loss,
                take_profit,
            )
            if pd.isna(adjusted_return):
                continue

            next_returns[symbol] = {
                "adjusted_return": float(adjusted_return),
                "close_return": float(next_trade_return),
                "stop_hit": bool(stop_hit),
                "take_hit": bool(take_hit),
            }
            market_returns.append(float(next_trade_return))
            if not pd.isna(score):
                scores[symbol] = float(score)

        ranked = pd.Series(scores).sort_values(ascending=False) if scores else pd.Series(dtype=float)
        selected = ranked[ranked > 0].head(portfolio_size)
        selected_symbols = selected.index.tolist()
        current_holdings = set(selected_symbols)

        gross_return = (
            float(np.mean([next_returns[symbol]["adjusted_return"] for symbol in selected_symbols]))
            if selected_symbols
            else 0.0
        )
        stop_hits = sum(1 for symbol in selected_symbols if next_returns[symbol]["stop_hit"])
        take_hits = sum(1 for symbol in selected_symbols if next_returns[symbol]["take_hit"])
        turnover_count = len(current_holdings.symmetric_difference(previous_holdings))
        cost_drag = (
            transaction_cost * (turnover_count / max(2 * portfolio_size, 1))
            if turnover_count
            else 0.0
        )
        net_return = gross_return - cost_drag

        opening_capital = capital
        capital *= 1.0 + net_return

        benchmark_return = float(np.mean(market_returns)) if market_returns else 0.0
        benchmark_capital *= 1.0 + benchmark_return

        rows.append(
            {
                "date": date,
                "positions": len(selected_symbols),
                "gross_return": gross_return,
                "net_return": net_return,
                "turnover": turnover_count,
                "stop_hits": stop_hits,
                "take_hits": take_hits,
                "capital_before": opening_capital,
                "capital": capital,
                "pnl": capital - opening_capital,
                "benchmark_return": benchmark_return,
                "benchmark_capital": benchmark_capital,
                "selected_symbols": ", ".join(selected_symbols) if selected_symbols else "CASH",
            }
        )
        previous_holdings = current_holdings

    history = pd.DataFrame(rows).set_index("date")
    if history.empty:
        raise RuntimeError("Portfolio simulation produced no daily rows.")

    stats = {
        "initial_capital": float(initial_capital),
        "final_capital": float(history["capital"].iloc[-1]),
        "total_profit": float(history["capital"].iloc[-1] - initial_capital),
        "total_return": float(history["capital"].iloc[-1] / initial_capital - 1.0),
        "benchmark_final_capital": float(history["benchmark_capital"].iloc[-1]),
        "benchmark_total_return": float(history["benchmark_capital"].iloc[-1] / initial_capital - 1.0),
        "trading_days": int(len(history)),
        "winning_days": int((history["net_return"] > 0).sum()),
        "win_rate": float((history["net_return"] > 0).mean()),
        "avg_daily_return": float(history["net_return"].mean()),
        "avg_positions": float(history["positions"].mean()),
        "cash_days": int((history["positions"] == 0).sum()),
        "stop_loss_hits": int(history["stop_hits"].sum()),
        "take_profit_hits": int(history["take_hits"].sum()),
        "max_drawdown": calculate_max_drawdown(history["capital"]),
        "benchmark_max_drawdown": calculate_max_drawdown(history["benchmark_capital"]),
        "latest_holdings": str(history["selected_symbols"].iloc[-1]),
        "portfolio_size": int(portfolio_size),
        "stop_loss": float(stop_loss) if stop_loss is not None else None,
        "take_profit": float(take_profit) if take_profit is not None else None,
    }

    return {"history": history, "stats": stats}


def build_market_views(records, summary):
    close_frames = []
    return_frames = []
    for record in records:
        prices = record["prices"]
        symbol = record["symbol"]
        normalized_close = prices["Close"] / prices["Close"].iloc[0]
        close_frames.append(normalized_close.rename(symbol))
        return_frames.append(prices["Return1D"].rename(symbol))

    close_panel = pd.concat(close_frames, axis=1).sort_index().ffill()
    return_panel = pd.concat(return_frames, axis=1).sort_index().fillna(0.0)

    equal_weight_curve = close_panel.mean(axis=1)
    breadth_series = (return_panel > 0).mean(axis=1)
    sector_return = summary.groupby("sector")["return_30d"].mean().sort_values()
    top_movers = summary.nlargest(8, "return_30d")[["symbol", "return_30d"]]
    bottom_movers = summary.nsmallest(8, "return_30d")[['symbol', 'return_30d']]

    market_stats = {
        "loaded": int(len(summary)),
        "advancers": int((summary["return_1d"] > 0).sum()),
        "decliners": int((summary["return_1d"] < 0).sum()),
        "flat": int((summary["return_1d"] == 0).sum()),
        "avg_return_30d": float(summary["return_30d"].mean()),
        "median_return_30d": float(summary["return_30d"].median()),
        "avg_volatility_20d": float(summary["volatility_20d"].mean()),
        "source_counts": summary["source"].value_counts().to_dict(),
    }

    return {
        "close_panel": close_panel,
        "equal_weight_curve": equal_weight_curve,
        "breadth_series": breadth_series,
        "sector_return": sector_return,
        "top_movers": top_movers,
        "bottom_movers": bottom_movers,
        "market_stats": market_stats,
    }


def run_analysis(
    days,
    limit,
    workers,
    demo=False,
    progress_callback=None,
    initial_capital=DEFAULT_INITIAL_CAPITAL,
    portfolio_size=DEFAULT_PORTFOLIO_SIZE,
    transaction_cost=DEFAULT_TRANSACTION_COST,
    stop_loss=DEFAULT_STOP_LOSS,
    take_profit=DEFAULT_TAKE_PROFIT,
):
    validate_inputs(
        days,
        limit,
        workers,
        initial_capital,
        portfolio_size,
        transaction_cost,
        stop_loss,
        take_profit,
    )
    constituents = fetch_sp500_constituents(limit=limit, demo=demo)
    records, errors = download_stock_batch(
        constituents=constituents,
        days=days,
        limit=limit,
        workers=workers,
        demo=demo,
        progress_callback=progress_callback,
    )

    summary = build_summary(records)
    views = build_market_views(records, summary)
    portfolio = simulate_portfolio(
        records=records,
        days=days,
        initial_capital=initial_capital,
        portfolio_size=portfolio_size,
        transaction_cost=transaction_cost,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )
    return {
        "records": records,
        "summary": summary,
        "views": views,
        "portfolio": portfolio,
        "errors": errors,
        "requested": limit,
        "days": days,
    }

def format_pct(value):
    return f"{value * 100:,.2f}%"


def format_float(value):
    return f"{value:,.2f}"


def format_large_number(value):
    absolute = abs(value)
    if absolute >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f}B"
    if absolute >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"
    if absolute >= 1_000:
        return f"{value / 1_000:,.2f}K"
    return f"{value:,.0f}"


def print_cli_report(result):
    summary = result["summary"]
    views = result["views"]
    portfolio = result["portfolio"]
    errors = result["errors"]
    stats = views["market_stats"]
    portfolio_stats = portfolio["stats"]
    window_label = f"{result['days']}D"
    source_counts = ", ".join(f"{name}:{count}" for name, count in stats["source_counts"].items())

    print("\nMarket overview")
    print(f"loaded stocks   : {stats['loaded']} / {result['requested']}")
    print(f"advancers       : {stats['advancers']}")
    print(f"decliners       : {stats['decliners']}")
    print(f"average {window_label:<6}: {format_pct(stats['avg_return_30d'])}")
    print(f"median {window_label:<7}: {format_pct(stats['median_return_30d'])}")
    print(f"average vol 20d : {format_pct(stats['avg_volatility_20d'])}")
    print(f"data sources    : {source_counts}")

    print("\nPortfolio simulation")
    print(f"initial capital : {format_float(portfolio_stats['initial_capital'])}")
    print(f"final capital   : {format_float(portfolio_stats['final_capital'])}")
    print(f"total profit    : {format_float(portfolio_stats['total_profit'])}")
    print(f"portfolio return: {format_pct(portfolio_stats['total_return'])}")
    print(f"benchmark return: {format_pct(portfolio_stats['benchmark_total_return'])}")
    print(f"win rate        : {format_pct(portfolio_stats['win_rate'])}")
    print(f"max drawdown    : {format_pct(portfolio_stats['max_drawdown'])}")
    print(f"avg positions   : {portfolio_stats['avg_positions']:.2f}")
    print(f"cash days       : {portfolio_stats['cash_days']}")
    print(f"stop loss       : {format_pct(portfolio_stats['stop_loss'])}")
    print(f"take profit     : {format_pct(portfolio_stats['take_profit'])}")
    print(f"stop hits       : {portfolio_stats['stop_loss_hits']}")
    print(f"take hits       : {portfolio_stats['take_profit_hits']}")
    print(f"latest holdings : {portfolio_stats['latest_holdings']}")

    recent_history = portfolio["history"].tail(10).copy()
    recent_history["net_return"] = recent_history["net_return"].map(format_pct)
    recent_history["capital"] = recent_history["capital"].map(format_float)
    recent_history["pnl"] = recent_history["pnl"].map(format_float)
    recent_history = recent_history.loc[:, ["positions", "stop_hits", "take_hits", "net_return", "capital", "pnl", "selected_symbols"]]
    print("\nRecent portfolio days")
    print(recent_history.to_string())

    columns = [
        "rank",
        "symbol",
        "source",
        "security",
        "sector",
        "close",
        "return_1d",
        "return_5d",
        "return_30d",
        "volatility_20d",
        "signal_score",
    ]
    preview = summary.loc[:, columns].head(20).copy()
    for column in ["return_1d", "return_5d", "return_30d", "volatility_20d", "signal_score"]:
        preview[column] = preview[column].map(format_pct)
    preview["close"] = preview["close"].map(format_float)
    preview = preview.rename(columns={"return_30d": window_label.lower()})

    print("\nTop 20 by signal score")
    print(preview.to_string(index=False))

    if errors:
        print(f"\nWarnings: {len(errors)} symbols still failed to load. Sample:")
        for symbol, message in errors[:10]:
            print(f"  {symbol}: {message}")


class StockDashboard(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.title("AI Market Research Dashboard")
        self.geometry("1560x940")
        self.configure(bg=PALETTE["bg"])

        self.queue = queue.Queue()
        self.loading = False
        self.result = None
        self.record_map = {}

        self.days_var = tk.StringVar(value=str(args.days))
        self.limit_var = tk.StringVar(value=str(args.limit))
        self.initial_capital_var = tk.StringVar(value=f"{args.initial_capital:.0f}")
        self.portfolio_size_var = tk.StringVar(value=str(args.portfolio_size))
        self.stop_loss_var = tk.StringVar(value=f"{args.stop_loss:.3f}")
        self.take_profit_var = tk.StringVar(value=f"{args.take_profit:.3f}")
        self.demo_var = tk.BooleanVar(value=bool(args.demo))
        self.status_var = tk.StringVar(value="Ready. Load a 500-stock market snapshot.")
        self.market_var = tk.StringVar(value="No data loaded.")
        self.portfolio_var = tk.StringVar(value="Portfolio simulation is waiting for data.")
        self.selection_var = tk.StringVar(value="Select a stock to inspect its 30-day detail.")

        self._configure_style()
        self._build_layout()
        self.after(150, self._process_queue)

    def _configure_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("Card.TFrame", background=PALETTE["panel"])
        style.configure("Header.TLabel", background=PALETTE["bg"], foreground=PALETTE["text"], font=("Segoe UI", 18, "bold"))
        style.configure("Sub.TLabel", background=PALETTE["panel"], foreground=PALETTE["muted"], font=("Segoe UI", 10))
        style.configure("Stat.TLabel", background=PALETTE["panel"], foreground=PALETTE["text"], font=("Segoe UI", 10))
        style.configure("Action.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 8), background="#1A1A1A", foreground=PALETTE["accent"])
        style.map("Action.TButton", background=[("active", PALETTE["accent_soft"])], foreground=[("active", PALETTE["accent"])])
        style.configure("TEntry", fieldbackground="#151515", foreground=PALETTE["accent"], bordercolor=PALETTE["grid"])
        style.configure("TCheckbutton", background=PALETTE["bg"], foreground=PALETTE["text"])
        style.map("TCheckbutton", background=[("active", PALETTE["bg"])])
        style.configure(
            "Treeview",
            background=PALETTE["panel"],
            fieldbackground=PALETTE["panel"],
            foreground=PALETTE["text"],
            borderwidth=0,
            rowheight=26,
            font=("Consolas", 10),
        )
        style.configure(
            "Treeview.Heading",
            background="#151515",
            foreground=PALETTE["muted"],
            font=("Segoe UI", 10, "bold"),
            relief="flat",
        )
        style.map("Treeview", background=[("selected", PALETTE["accent_soft"])], foreground=[("selected", PALETTE["accent"])])
        style.configure("Horizontal.TProgressbar", troughcolor="#151515", background=PALETTE["accent"], borderwidth=0)

    def _build_layout(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, style="Card.TFrame", padding=16)
        header.grid(row=0, column=0, sticky="nsew", padx=14, pady=(14, 8))
        header.columnconfigure(14, weight=1)

        ttk.Label(header, text="500 Stock Market Research", style="Header.TLabel").grid(row=0, column=0, columnspan=15, sticky="w")
        ttk.Label(header, text="Days", style="Sub.TLabel").grid(row=1, column=0, sticky="w", pady=(12, 0))
        ttk.Entry(header, textvariable=self.days_var, width=8).grid(row=1, column=1, sticky="w", padx=(8, 16), pady=(12, 0))
        ttk.Label(header, text="Stocks", style="Sub.TLabel").grid(row=1, column=2, sticky="w", pady=(12, 0))
        ttk.Entry(header, textvariable=self.limit_var, width=8).grid(row=1, column=3, sticky="w", padx=(8, 16), pady=(12, 0))
        ttk.Label(header, text="Capital", style="Sub.TLabel").grid(row=1, column=4, sticky="w", pady=(12, 0))
        ttk.Entry(header, textvariable=self.initial_capital_var, width=12).grid(row=1, column=5, sticky="w", padx=(8, 16), pady=(12, 0))
        ttk.Label(header, text="Basket", style="Sub.TLabel").grid(row=1, column=6, sticky="w", pady=(12, 0))
        ttk.Entry(header, textvariable=self.portfolio_size_var, width=8).grid(row=1, column=7, sticky="w", padx=(8, 16), pady=(12, 0))
        ttk.Label(header, text="Stop", style="Sub.TLabel").grid(row=1, column=8, sticky="w", pady=(12, 0))
        ttk.Entry(header, textvariable=self.stop_loss_var, width=8).grid(row=1, column=9, sticky="w", padx=(8, 16), pady=(12, 0))
        ttk.Label(header, text="Take", style="Sub.TLabel").grid(row=1, column=10, sticky="w", pady=(12, 0))
        ttk.Entry(header, textvariable=self.take_profit_var, width=8).grid(row=1, column=11, sticky="w", padx=(8, 16), pady=(12, 0))
        ttk.Checkbutton(header, text="Demo mode", variable=self.demo_var).grid(row=1, column=12, sticky="w", pady=(12, 0))

        self.load_button = ttk.Button(header, text="Load Market Snapshot", style="Action.TButton", command=self._start_load)
        self.load_button.grid(row=1, column=13, sticky="w", padx=(18, 12), pady=(10, 0))

        ttk.Label(header, textvariable=self.status_var, style="Sub.TLabel").grid(row=1, column=14, sticky="e", padx=(12, 0), pady=(12, 0))

        self.progress = ttk.Progressbar(header, orient="horizontal", mode="determinate")
        self.progress.grid(row=2, column=0, columnspan=15, sticky="ew", pady=(14, 0))

        body = ttk.Frame(self, style="Card.TFrame", padding=10)
        body.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=6)
        body.rowconfigure(1, weight=1)

        summary_card = ttk.Frame(body, style="Card.TFrame", padding=(8, 10))
        summary_card.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        summary_card.columnconfigure(0, weight=1)
        summary_card.columnconfigure(1, weight=1)

        ttk.Label(summary_card, textvariable=self.market_var, style="Stat.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(summary_card, textvariable=self.portfolio_var, style="Stat.TLabel").grid(row=0, column=1, sticky="e")
        ttk.Label(summary_card, textvariable=self.selection_var, style="Stat.TLabel").grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        left = ttk.Frame(body, style="Card.TFrame", padding=(8, 8))
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        self.summary_tree = ttk.Treeview(
            left,
            columns=("rank", "symbol", "source", "security", "sector", "close", "r1", "r5", "r30", "vol20", "score"),
            show="headings",
        )
        headings = {
            "rank": "Rank",
            "symbol": "Symbol",
            "source": "Src",
            "security": "Security",
            "sector": "Sector",
            "close": "Close",
            "r1": "1D",
            "r5": "5D",
            "r30": "Window",
            "vol20": "Vol20",
            "score": "Score",
        }
        widths = {
            "rank": 50,
            "symbol": 70,
            "source": 55,
            "security": 155,
            "sector": 135,
            "close": 78,
            "r1": 65,
            "r5": 65,
            "r30": 65,
            "vol20": 70,
            "score": 75,
        }
        for column in self.summary_tree["columns"]:
            self.summary_tree.heading(column, text=headings[column])
            self.summary_tree.column(column, width=widths[column], anchor="center")
        self.summary_tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll = ttk.Scrollbar(left, orient="vertical", command=self.summary_tree.yview)
        tree_scroll.grid(row=0, column=1, sticky="ns")
        self.summary_tree.configure(yscrollcommand=tree_scroll.set)
        self.summary_tree.bind("<<TreeviewSelect>>", self._on_summary_select)

        right = ttk.Frame(body, style="Card.TFrame", padding=(8, 8))
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=5)
        right.rowconfigure(1, weight=3)

        self.figure = Figure(figsize=(9.5, 7.1), dpi=100, facecolor=PALETTE["bg"])
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        detail = ttk.Frame(right, style="Card.TFrame")
        detail.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        detail.columnconfigure(0, weight=1)
        detail.rowconfigure(1, weight=1)

        ttk.Label(detail, text="Selected Stock Daily Rows", style="Sub.TLabel").grid(row=0, column=0, sticky="w", padx=4, pady=(2, 6))

        self.detail_tree = ttk.Treeview(
            detail,
            columns=("date", "open", "high", "low", "close", "volume", "ret"),
            show="headings",
            height=8,
        )
        detail_headings = {
            "date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "ret": "1D Return",
        }
        detail_widths = {
            "date": 90,
            "open": 85,
            "high": 85,
            "low": 85,
            "close": 85,
            "volume": 100,
            "ret": 80,
        }
        for column in self.detail_tree["columns"]:
            self.detail_tree.heading(column, text=detail_headings[column])
            self.detail_tree.column(column, width=detail_widths[column], anchor="center")
        self.detail_tree.grid(row=1, column=0, sticky="nsew")
        detail_scroll = ttk.Scrollbar(detail, orient="vertical", command=self.detail_tree.yview)
        detail_scroll.grid(row=1, column=1, sticky="ns")
        self.detail_tree.configure(yscrollcommand=detail_scroll.set)

    def _start_load(self):
        if self.loading:
            return

        try:
            days = int(self.days_var.get())
            limit = int(self.limit_var.get())
            initial_capital = float(self.initial_capital_var.get())
            portfolio_size = int(self.portfolio_size_var.get())
            stop_loss = float(self.stop_loss_var.get())
            take_profit = float(self.take_profit_var.get())
            workers = self.args.workers
            validate_inputs(
                days,
                limit,
                workers,
                initial_capital,
                portfolio_size,
                self.args.transaction_cost,
                stop_loss,
                take_profit,
            )
        except Exception as exc:
            self._show_error(str(exc))
            return

        self.loading = True
        self.progress["value"] = 0
        self.progress["maximum"] = max(limit + 15, limit)
        self.load_button.state(["disabled"])
        self.status_var.set("Downloading constituent list and market data...")
        self.market_var.set("Loading market snapshot...")
        self.selection_var.set("Charts will update when the first stock is ready.")

        worker = threading.Thread(
            target=self._load_worker,
            args=(
                days,
                limit,
                workers,
                bool(self.demo_var.get()),
                initial_capital,
                portfolio_size,
                stop_loss,
                take_profit,
            ),
            daemon=True,
        )
        worker.start()

    def _load_worker(
        self,
        days,
        limit,
        workers,
        demo,
        initial_capital,
        portfolio_size,
        stop_loss,
        take_profit,
    ):
        try:
            result = run_analysis(
                days=days,
                limit=limit,
                workers=workers,
                demo=demo,
                progress_callback=self.queue.put,
                initial_capital=initial_capital,
                portfolio_size=portfolio_size,
                transaction_cost=self.args.transaction_cost,
                stop_loss=stop_loss,
                take_profit=take_profit,
            )
            self.queue.put({"type": "done", "result": result})
        except Exception as exc:
            self.queue.put({"type": "error", "message": str(exc)})

    def _process_queue(self):
        try:
            while True:
                message = self.queue.get_nowait()
                self._handle_message(message)
        except queue.Empty:
            pass
        self.after(150, self._process_queue)

    def _handle_message(self, message):
        if "completed" in message and "total" in message:
            self.progress["maximum"] = max(self.progress["maximum"], message["total"])
            self.progress["value"] = min(message["completed"], self.progress["maximum"])
            status = "Loaded" if message["ok"] else "Skipped"
            self.status_var.set(
                f"{status} {message['symbol']} | {message['loaded']} valid / {message['completed']} processed"
            )
            return

        if message.get("type") == "done":
            self.loading = False
            self.load_button.state(["!disabled"])
            self.progress["value"] = self.progress["maximum"]
            self.result = message["result"]
            self._apply_result()
            return

        if message.get("type") == "error":
            self.loading = False
            self.load_button.state(["!disabled"])
            self.status_var.set("Load failed.")
            self._show_error(message["message"])

    def _apply_result(self):
        summary = self.result["summary"]
        views = self.result["views"]
        portfolio = self.result["portfolio"]
        errors = self.result["errors"]
        window_label = f"{self.result['days']}D"
        stats = views["market_stats"]
        portfolio_stats = portfolio["stats"]
        source_counts = ", ".join(f"{name}:{count}" for name, count in stats["source_counts"].items())

        self.record_map = {record["symbol"]: record for record in self.result["records"]}
        self._fill_summary_tree(summary)
        self.market_var.set(
            f"Loaded {stats['loaded']} stocks | Advancers {stats['advancers']} | Decliners {stats['decliners']} | "
            f"Avg {window_label} {format_pct(stats['avg_return_30d'])} | Sources {source_counts}"
        )
        self.portfolio_var.set(
            f"Capital {format_float(portfolio_stats['initial_capital'])} -> {format_float(portfolio_stats['final_capital'])} | "
            f"Return {format_pct(portfolio_stats['total_return'])} | Win Rate {format_pct(portfolio_stats['win_rate'])} | "
            f"SL {format_pct(portfolio_stats['stop_loss'])} / TP {format_pct(portfolio_stats['take_profit'])} | "
            f"Holdings {portfolio_stats['latest_holdings']}"
        )
        self.status_var.set(f"Market snapshot ready. {len(errors)} symbols still failed to load.")

        if not summary.empty:
            first_symbol = str(summary.iloc[0]["symbol"])
            first_items = self.summary_tree.get_children()
            if first_items:
                self.summary_tree.selection_set(first_items[0])
                self.summary_tree.focus(first_items[0])
            self._update_selection(first_symbol)

    def _fill_summary_tree(self, summary):
        for item in self.summary_tree.get_children():
            self.summary_tree.delete(item)

        for _, row in summary.iterrows():
            self.summary_tree.insert(
                "",
                "end",
                iid=row["symbol"],
                values=(
                    int(row["rank"]),
                    row["symbol"],
                    row["source"],
                    row["security"],
                    row["sector"],
                    format_float(row["close"]),
                    format_pct(row["return_1d"]),
                    format_pct(row["return_5d"]),
                    format_pct(row["return_30d"]),
                    format_pct(row["volatility_20d"]),
                    format_pct(row["signal_score"]),
                ),
            )

    def _on_summary_select(self, _event):
        selection = self.summary_tree.selection()
        if selection:
            self._update_selection(selection[0])

    def _update_selection(self, symbol):
        record = self.record_map.get(symbol)
        if record is None:
            return

        summary_row = self.result["summary"].set_index("symbol").loc[symbol]
        latest_holdings = self.result["portfolio"]["stats"]["latest_holdings"].split(", ")
        window_label = f"{self.result['days']}D"
        in_portfolio = symbol in latest_holdings
        self.selection_var.set(
            f"{symbol} | {record['security']} | {record['sector']} | Source {record['source']} | "
            f"In portfolio {'Yes' if in_portfolio else 'No'} | "
            f"{window_label} {format_pct(summary_row['return_30d'])} | Avg Volume {format_large_number(summary_row['avg_volume'])}"
        )
        self._fill_detail_tree(record["prices"])
        self._draw_figure(symbol)

    def _fill_detail_tree(self, prices):
        for item in self.detail_tree.get_children():
            self.detail_tree.delete(item)

        for date, row in prices.sort_index(ascending=False).iterrows():
            self.detail_tree.insert(
                "",
                "end",
                values=(
                    date.strftime("%Y-%m-%d"),
                    format_float(float(row["Open"])),
                    format_float(float(row["High"])),
                    format_float(float(row["Low"])),
                    format_float(float(row["Close"])),
                    format_large_number(float(row["Volume"])),
                    format_pct(float(row["Return1D"])),
                ),
            )

    def _draw_figure(self, selected_symbol):
        self.figure.clear()
        self.figure.patch.set_facecolor(PALETTE["bg"])
        grid = self.figure.add_gridspec(2, 2, hspace=0.34, wspace=0.28)

        views = self.result["views"]
        summary = self.result["summary"]
        portfolio = self.result["portfolio"]
        close_panel = views["close_panel"]
        portfolio_history = portfolio["history"]
        initial_capital = portfolio["stats"]["initial_capital"]
        window_label = f"{self.result['days']}D"

        ax_curve = self.figure.add_subplot(grid[0, 0])
        ax_curve.plot(
            portfolio_history.index,
            portfolio_history["capital"],
            color=PALETTE["accent"],
            linewidth=2.0,
            label="Portfolio",
        )
        ax_curve.plot(
            portfolio_history.index,
            portfolio_history["benchmark_capital"],
            color=PALETTE["white_line"],
            linewidth=1.5,
            label="Benchmark",
        )
        ax_curve.set_title("Compounding Portfolio Capital", fontsize=11, color=PALETTE["text"])
        ax_curve.set_facecolor(PALETTE["panel"])
        ax_curve.grid(True, alpha=0.15, color=PALETTE["grid"])
        ax_curve.tick_params(colors=PALETTE["muted"], labelsize=8)
        ax_curve2 = ax_curve.twinx()
        ax_curve2.plot(portfolio_history.index, portfolio_history["positions"], color="#FFB000", linewidth=1.2, alpha=0.75)
        ax_curve2.tick_params(colors=PALETTE["muted"], labelsize=8)
        ax_curve2.set_ylabel("Positions", color=PALETTE["muted"], fontsize=8)
        legend = ax_curve.legend(loc="upper left", facecolor=PALETTE["panel"], edgecolor="#333333", fontsize=8)
        for text in legend.get_texts():
            text.set_color(PALETTE["text"])

        ax_sector = self.figure.add_subplot(grid[0, 1])
        sector_return = views["sector_return"]
        sector_colors = [PALETTE["up"] if value >= 0 else PALETTE["down"] for value in sector_return.values]
        ax_sector.barh(sector_return.index, sector_return.values * 100.0, color=sector_colors, alpha=0.88)
        ax_sector.set_title("Sector Momentum", fontsize=11, color=PALETTE["text"])
        ax_sector.set_facecolor(PALETTE["panel"])
        ax_sector.grid(True, axis="x", alpha=0.15, color=PALETTE["grid"])
        ax_sector.tick_params(colors=PALETTE["muted"], labelsize=8)

        ax_movers = self.figure.add_subplot(grid[1, 0])
        top = views["top_movers"].copy()
        bottom = views["bottom_movers"].copy()
        movers = pd.concat([bottom, top], axis=0)
        mover_colors = [PALETTE["down"]] * len(bottom) + [PALETTE["up"]] * len(top)
        ax_movers.barh(movers["symbol"], movers["return_30d"] * 100.0, color=mover_colors, alpha=0.88)
        ax_movers.set_title(f"Bottom / Top {window_label} Movers", fontsize=11, color=PALETTE["text"])
        ax_movers.set_facecolor(PALETTE["panel"])
        ax_movers.grid(True, axis="x", alpha=0.15, color=PALETTE["grid"])
        ax_movers.tick_params(colors=PALETTE["muted"], labelsize=8)

        ax_stock = self.figure.add_subplot(grid[1, 1])
        record = self.record_map[selected_symbol]
        prices = record["prices"]
        summary_row = summary.set_index("symbol").loc[selected_symbol]
        stock_norm = prices["Close"] / prices["Close"].iloc[0]
        portfolio_norm = portfolio_history["capital"] / initial_capital
        benchmark_norm = portfolio_history["benchmark_capital"] / initial_capital

        rng = np.random.default_rng(SEED)
        sample_size = min(50, close_panel.shape[1])
        if sample_size > 0:
            sample_symbols = rng.choice(close_panel.columns.to_numpy(), size=sample_size, replace=False)
            for symbol in sample_symbols:
                ax_stock.plot(close_panel.index, close_panel[symbol], color=PALETTE["white_line"], alpha=0.05, linewidth=0.6)

        ax_stock.plot(benchmark_norm.index, benchmark_norm.values, color=PALETTE["white_line"], linewidth=1.4, label="Market Base")
        ax_stock.plot(portfolio_norm.index, portfolio_norm.values, color="#FFB000", linewidth=1.6, label="Portfolio")
        ax_stock.plot(stock_norm.index, stock_norm.values, color=PALETTE["accent"], linewidth=2.3, label=selected_symbol)
        ax_stock.set_title(
            f"Selected Stock vs Portfolio | 5D {format_pct(summary_row['return_5d'])} | {window_label} {format_pct(summary_row['return_30d'])}",
            fontsize=11,
            color=PALETTE["text"],
        )
        ax_stock.set_facecolor(PALETTE["bg"])
        ax_stock.grid(False)
        ax_stock.tick_params(colors=PALETTE["muted"], labelsize=8)
        legend = ax_stock.legend(loc="upper left", facecolor=PALETTE["bg"], edgecolor="#333333", fontsize=8)
        for text in legend.get_texts():
            text.set_color(PALETTE["text"])

        for axis in [ax_curve, ax_sector, ax_movers, ax_stock]:
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["left"].set_color(PALETTE["grid"])
            axis.spines["bottom"].set_color(PALETTE["grid"])

        self.figure.tight_layout()
        self.canvas.draw()

    def _show_error(self, message):
        if messagebox is not None:
            messagebox.showerror("stooq.py", message)
        else:
            self.status_var.set(message)


def launch_gui(args):
    if tk is None or ttk is None or FigureCanvasTkAgg is None or Figure is None:
        raise RuntimeError("GUI dependencies are not available. Run with --cli or install tkinter/matplotlib.")
    app = StockDashboard(args)
    app.mainloop()


def main():
    np.random.seed(SEED)
    args = parse_args()

    try:
        if args.cli or tk is None:
            result = run_analysis(
                days=args.days,
                limit=args.limit,
                workers=args.workers,
                demo=args.demo,
                initial_capital=args.initial_capital,
                portfolio_size=args.portfolio_size,
                transaction_cost=args.transaction_cost,
                stop_loss=args.stop_loss,
                take_profit=args.take_profit,
            )
            print_cli_report(result)
        else:
            launch_gui(args)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
