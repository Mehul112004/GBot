# Crypto Analysis Bot — Implementation Roadmap
> XRP/USD · Delta Exchange India · Ollama (local AI) · Python

---

## Overview

A fully local, privacy-first crypto analysis bot that fetches live OHLCV data from Delta Exchange India, runs Smart Money Concept indicators, and uses a locally hosted LLM via Ollama to generate trade signals with entry, SL, and TP levels.

---

## Architecture

```
Delta Exchange API
        ↓
   OHLCV Data (5m, 30m, 1H, 4H)
        ↓
   Indicator Engine
   ┌─────────────────────────┐
   │ • Order Block Detection  │
   │ • EMA 20/50/200         │
   │ • RSI                   │
   │ • BOS Detection         │
   │ • Volume Analysis       │
   │ • S/R Levels            │
   └─────────────────────────┘
        ↓
   Structured JSON Prompt
        ↓
   Ollama (qwen2.5:14b) — runs locally, zero API cost
        ↓
   Signal Output
   • Long / Short / Neutral
   • Entry Zone / SL / TP1 / TP2 / TP3
   • Reasoning + Invalidation condition
        ↓
   Streamlit Dashboard + Telegram Alerts
```

---

## Hardware

| Spec | Value |
|---|---|
| Machine | MacBook Air M4 |
| RAM | 16GB Unified Memory |
| Runtime | Ollama (Metal GPU acceleration) |
| Recommended Model | `qwen2.5:14b` (~9GB) |
| Backup Model | `deepseek-r1:8b` (~5GB) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Exchange API | Delta Exchange REST API |
| Indicators | pandas-ta |
| AI Brain | Ollama — qwen2.5:14b |
| Dashboard | Streamlit |
| Alerts | python-telegram-bot |
| Scheduler | APScheduler |
| Storage | SQLite |

---

## Project Structure

```
crypto-analyst-bot/
├── config/
│   └── settings.py           # symbols, timeframes, ollama model
├── data/
│   └── delta_client.py       # Delta Exchange OHLCV fetcher
├── analysis/
│   ├── indicators.py         # OB detection, EMA, RSI, BOS
│   ├── structure.py          # Market structure classification
│   └── data_packager.py      # Bundles all TF data into prompt-ready dict
├── ai/
│   └── ollama_analyst.py     # Ollama API calls + prompt engineering
├── signals/
│   └── signal_generator.py   # Rule-based scoring on top of AI output
├── alerts/
│   └── telegram_bot.py       # Telegram push notifications
├── dashboard/
│   └── app.py                # Streamlit UI
├── scheduler.py              # APScheduler — runs every 5 min
├── requirements.txt
└── .env                      # API keys — never commit this
```

---

## Ollama Setup

```bash
# 1. Install Ollama
brew install ollama

# 2. Start the Ollama service
ollama serve

# 3. Pull the recommended model (one-time, ~9GB download)
ollama pull qwen2.5:14b

# 4. Pull the backup model
ollama pull deepseek-r1:8b

# 5. Test it works
ollama run qwen2.5:14b "What is an order block in trading?"

# 6. Verify the API is live
curl http://localhost:11434/api/tags
```

---

## Phase 1 — Data Foundation

**Goal:** Pull live OHLCV data from Delta Exchange for any symbol and timeframe.

```python
# data/delta_client.py
import requests
import pandas as pd

class DeltaClient:
    BASE_URL = "https://api.india.delta.exchange"

    def get_ohlcv(self, symbol: str, resolution: str, limit: int = 200):
        # resolution options: 1, 5, 15, 30, 60, 240, 1D
        endpoint = f"{self.BASE_URL}/v2/history/candles"
        params = {
            "resolution": resolution,
            "symbol": symbol,   # e.g. XRPUSDT
            "limit": limit
        }
        response = requests.get(endpoint, params=params)
        data = response.json()["result"]

        df = pd.DataFrame(data)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return df[["time", "open", "high", "low", "close", "volume"]]
```

**Deliverables:**
- Live OHLCV fetcher for any symbol and timeframe
- Auto-refresh every 5 minutes via APScheduler
- Store to SQLite with deduplication

---

## Phase 2 — Indicator Engine

**Goal:** Programmatically detect Order Blocks and key indicators.

```python
# analysis/indicators.py
import pandas_ta as ta

class IndicatorEngine:
    def __init__(self, df):
        self.df = df

    def add_all(self):
        self.add_emas()
        self.add_rsi()
        self.detect_order_blocks()
        self.detect_bos()
        return self.df

    def add_emas(self):
        self.df["ema_20"]  = ta.ema(self.df["close"], length=20)
        self.df["ema_50"]  = ta.ema(self.df["close"], length=50)
        self.df["ema_200"] = ta.ema(self.df["close"], length=200)

    def add_rsi(self):
        self.df["rsi"] = ta.rsi(self.df["close"], length=14)

    def detect_order_blocks(self):
        ob_zones = []
        for i in range(2, len(self.df) - 3):
            candle    = self.df.iloc[i]
            next_move = self.df.iloc[i+1:i+4]

            is_strong_bull = all(next_move["close"] > next_move["open"])
            if candle["close"] < candle["open"] and is_strong_bull:
                ob_zones.append({
                    "type":   "bullish",
                    "top":    candle["open"],
                    "bottom": candle["close"],
                    "time":   str(candle["time"])
                })

            is_strong_bear = all(next_move["close"] < next_move["open"])
            if candle["close"] > candle["open"] and is_strong_bear:
                ob_zones.append({
                    "type":   "bearish",
                    "top":    candle["close"],
                    "bottom": candle["open"],
                    "time":   str(candle["time"])
                })

        return ob_zones

    def detect_bos(self):
        # Break of Structure — compare recent swing highs/lows
        highs = self.df["high"].rolling(5).max()
        lows  = self.df["low"].rolling(5).min()
        last  = self.df.iloc[-1]

        if last["close"] > highs.iloc[-6]:
            return "bullish_bos"
        elif last["close"] < lows.iloc[-6]:
            return "bearish_bos"
        return "none"
```

**Deliverables:**
- EMA 20/50/200 trend filter
- RSI overbought/oversold detection
- Programmatic Order Block detection (bullish + bearish)
- Break of Structure (BOS) detection
- Support/Resistance via pivot points

---

## Phase 3 — Data Packager

**Goal:** Bundle multi-timeframe data into a single dict ready for the AI prompt.

```python
# analysis/data_packager.py

class DataPackager:
    def __init__(self, delta_client, indicator_engine_class):
        self.client  = delta_client
        self.IndicatorEngine = indicator_engine_class

    def pack(self, symbol: str) -> dict:
        timeframes = {"5M": "5", "30M": "30", "1H": "60", "4H": "240"}
        result = {}

        for label, res in timeframes.items():
            df  = self.client.get_ohlcv(symbol, res, limit=50)
            eng = self.IndicatorEngine(df).add_all()

            result[label] = {
                "candles":        df.tail(10).to_dict(orient="records"),
                "current_price":  float(df["close"].iloc[-1]),
                "ema_20":         float(df["ema_20"].iloc[-1]),
                "ema_50":         float(df["ema_50"].iloc[-1]),
                "ema_200":        float(df["ema_200"].iloc[-1]),
                "rsi":            float(df["rsi"].iloc[-1]),
                "order_blocks":   eng.detect_order_blocks()[-3:],
                "bos":            eng.detect_bos(),
                "volume_trend":   "increasing" if df["volume"].iloc[-1] > df["volume"].mean() else "decreasing",
            }

        return result
```

---

## Phase 4 — Ollama AI Analyst

**Goal:** Send structured market data to the local LLM and parse a JSON signal back.

```python
# ai/ollama_analyst.py
import requests
import json

class OllamaAnalyst:
    def __init__(self, model: str = "qwen2.5:14b"):
        self.model    = model
        self.base_url = "http://localhost:11434/api/generate"

    def build_prompt(self, symbol: str, market_data: dict) -> str:
        return f"""
You are an expert crypto trader specialising in Smart Money Concepts (SMC).
Analyse the following multi-timeframe market data for {symbol}.

=== MARKET DATA ===

--- 4H Timeframe (Trend Direction) ---
Candles: {json.dumps(market_data['4H']['candles'], indent=2)}
EMA20: {market_data['4H']['ema_20']}
EMA50: {market_data['4H']['ema_50']}
EMA200: {market_data['4H']['ema_200']}
RSI: {market_data['4H']['rsi']}
Order Blocks: {json.dumps(market_data['4H']['order_blocks'], indent=2)}
BOS: {market_data['4H']['bos']}

--- 1H Timeframe ---
Candles: {json.dumps(market_data['1H']['candles'], indent=2)}
EMA20: {market_data['1H']['ema_20']} | RSI: {market_data['1H']['rsi']}
Order Blocks: {json.dumps(market_data['1H']['order_blocks'], indent=2)}
BOS: {market_data['1H']['bos']}

--- 30M Timeframe ---
Candles: {json.dumps(market_data['30M']['candles'], indent=2)}
EMA20: {market_data['30M']['ema_20']} | RSI: {market_data['30M']['rsi']}
Order Blocks: {json.dumps(market_data['30M']['order_blocks'], indent=2)}

--- 5M Timeframe (Entry Timing) ---
Candles: {json.dumps(market_data['5M']['candles'], indent=2)}
RSI: {market_data['5M']['rsi']}
Current Price: {market_data['5M']['current_price']}
Volume Trend: {market_data['5M']['volume_trend']}

=== INSTRUCTIONS ===
1. Determine HTF (4H + 1H) market structure
2. Identify unmitigated order blocks on each timeframe
3. Determine if 3 of 4 timeframes align on direction
4. Only provide a trade signal if aligned

Respond ONLY in this exact JSON format, no extra text:
{{
  "market_structure": {{
    "4H": "bullish|bearish|ranging",
    "1H": "bullish|bearish|ranging",
    "30M": "bullish|bearish|ranging",
    "5M": "bullish|bearish|ranging",
    "overall": "bullish|bearish|ranging"
  }},
  "key_levels": {{
    "major_resistance": 0.0000,
    "major_support": 0.0000,
    "nearest_ob_above": 0.0000,
    "nearest_ob_below": 0.0000
  }},
  "signal": "LONG|SHORT|NEUTRAL",
  "confidence": 0,
  "entry_zone": {{
    "ideal": 0.0000,
    "range_low": 0.0000,
    "range_high": 0.0000
  }},
  "stop_loss": 0.0000,
  "take_profit": {{
    "tp1": 0.0000,
    "tp2": 0.0000,
    "tp3": 0.0000
  }},
  "risk_reward": 0.0,
  "reasoning": "2-3 sentence explanation",
  "invalidation": "what price action would invalidate this signal"
}}
"""

    def analyse(self, symbol: str, market_data: dict) -> dict:
        prompt = self.build_prompt(symbol, market_data)

        response = requests.post(self.base_url, json={
            "model":  self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,   # low = consistent, logical output
                "top_p":       0.9,
                "num_predict": 1000
            }
        })

        raw = response.json()["response"].strip()

        # Strip markdown fences if model adds them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        return json.loads(raw.strip())
```

> **Important:** Always use `temperature: 0.1` for financial analysis. Higher temperatures introduce randomness — dangerous in trading.

---

## Phase 5 — Signal Generator

**Goal:** Layer rule-based scoring on top of the AI output for confidence filtering.

```python
# signals/signal_generator.py

class SignalGenerator:
    def __init__(self, indicator_data, ai_analysis):
        self.indicators = indicator_data
        self.ai = ai_analysis

    def generate_signal(self) -> dict:
        score   = 0
        reasons = []

        # Rule 1: HTF trend alignment
        if self.ai["market_structure"]["overall"] == "bullish":
            score += 30
            reasons.append("HTF structure bullish")
        elif self.ai["market_structure"]["overall"] == "bearish":
            score -= 30
            reasons.append("HTF structure bearish")

        # Rule 2: AI confidence score
        score += self.ai.get("confidence", 0) * 0.3
        reasons.append(f"AI confidence: {self.ai.get('confidence')}%")

        # Rule 3: RSI not at extremes
        rsi = self.indicators["5M"]["rsi"]
        if 35 < rsi < 65:
            score += 15
            reasons.append(f"RSI neutral at {rsi:.1f}")

        # Rule 4: EMA alignment
        d = self.indicators["1H"]
        if d["ema_20"] > d["ema_50"] > d["ema_200"]:
            score += 20
            reasons.append("EMA stack bullish on 1H")

        # Rule 5: Risk/reward check
        rr = self.ai.get("risk_reward", 0)
        if rr >= 2.0:
            score += 10
            reasons.append(f"R:R is {rr:.1f} — acceptable")

        return {
            "signal":       self.ai["signal"],
            "score":        round(score, 1),
            "entry":        self.ai["entry_zone"]["ideal"],
            "sl":           self.ai["stop_loss"],
            "tp1":          self.ai["take_profit"]["tp1"],
            "tp2":          self.ai["take_profit"]["tp2"],
            "tp3":          self.ai["take_profit"]["tp3"],
            "risk_reward":  rr,
            "reasoning":    self.ai["reasoning"],
            "invalidation": self.ai["invalidation"],
            "reasons":      reasons,
            "tradeable":    score >= 60 or score <= -60
        }
```

---

## Phase 6 — Streamlit Dashboard

```python
# dashboard/app.py
import streamlit as st
import json

st.set_page_config(page_title="Crypto Analyst Bot", layout="wide")
st.title("🤖 Crypto Analysis Bot — Delta Exchange India")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Symbol",       "XRPUSD.P")
col2.metric("Current Price","1.2948", "-0.18%")
col3.metric("Signal",       "SHORT",  "Score: 72/100")
col4.metric("R:R Ratio",    "1:2.8")

st.divider()

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Market Structure")
    st.json(signal["market_structure"])

with col_right:
    st.subheader("Trade Setup")
    st.metric("Entry",       signal["entry"])
    st.metric("Stop Loss",   signal["sl"])
    st.metric("TP1 / TP2",  f"{signal['tp1']} / {signal['tp2']}")

st.subheader("AI Reasoning")
st.info(signal["reasoning"])

st.subheader("Signal Invalidated If")
st.warning(signal["invalidation"])

st.subheader("Signal Scoring Breakdown")
for reason in signal["reasons"]:
    st.write(f"✅ {reason}")
```

---

## Phase 7 — Telegram Alerts

```python
# alerts/telegram_bot.py
import telegram

class TelegramAlerter:
    def __init__(self, token: str, chat_id: str):
        self.bot     = telegram.Bot(token=token)
        self.chat_id = chat_id

    def send_signal(self, signal: dict):
        emoji = "🟢" if signal["signal"] == "LONG" else "🔴" if signal["signal"] == "SHORT" else "⚪"

        msg = f"""
{emoji} *{signal['signal']} Signal — XRPUSD*
━━━━━━━━━━━━━━━━━━
📊 Score: `{signal['score']}/100`
💰 Entry: `{signal['entry']}`
🛑 SL: `{signal['sl']}`
✅ TP1: `{signal['tp1']}`
✅ TP2: `{signal['tp2']}`
📐 R:R: `1:{signal['risk_reward']}`
━━━━━━━━━━━━━━━━━━
💬 _{signal['reasoning']}_
⚠️ Invalidated if: _{signal['invalidation']}_
        """

        self.bot.send_message(
            chat_id=self.chat_id,
            text=msg,
            parse_mode="Markdown"
        )
```

---

## Phase 8 — Scheduler (Main Loop)

```python
# scheduler.py
from apscheduler.schedulers.blocking import BlockingScheduler
from data.delta_client          import DeltaClient
from analysis.indicators        import IndicatorEngine
from analysis.data_packager     import DataPackager
from ai.ollama_analyst          import OllamaAnalyst
from signals.signal_generator   import SignalGenerator
from alerts.telegram_bot        import TelegramAlerter

scheduler = BlockingScheduler()

delta    = DeltaClient()
packager = DataPackager(delta, IndicatorEngine)
analyst  = OllamaAnalyst(model="qwen2.5:14b")
alerter  = TelegramAlerter(token="...", chat_id="...")

@scheduler.scheduled_job("interval", minutes=5)
def run_analysis():
    print("Running analysis...")
    market_data = packager.pack("XRPUSDT")
    ai_result   = analyst.analyse("XRPUSD", market_data)
    signal      = SignalGenerator(market_data, ai_result).generate_signal()

    print(f"Signal: {signal['signal']} | Score: {signal['score']}")

    if signal["tradeable"]:
        alerter.send_signal(signal)

scheduler.start()
```

---

## Requirements

```
# requirements.txt

# Data
requests
pandas
pandas-ta

# Dashboard
streamlit
plotly

# Alerts
python-telegram-bot

# Scheduling
apscheduler

# Utilities
python-dotenv
loguru
```

Install all:

```bash
pip install requests pandas pandas-ta streamlit plotly python-telegram-bot apscheduler python-dotenv loguru
```

---

## Environment Variables

```bash
# .env — never commit this file
DELTA_API_KEY=your_delta_api_key
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
TELEGRAM_CHAT_ID=your_chat_id
OLLAMA_MODEL=qwen2.5:14b
SYMBOL=XRPUSDT
```

---

## Build Order (Step by Step)

```
Step 1 → ollama pull qwen2.5:14b
Step 2 → Build delta_client.py  — test fetching XRP OHLCV
Step 3 → Build indicators.py    — test OB detection on that data
Step 4 → Build data_packager.py — bundle 4TF data into one dict
Step 5 → Build ollama_analyst.py — test prompt → parse JSON output
Step 6 → Build signal_generator.py — score and filter signals
Step 7 → Wire into scheduler.py
Step 8 → Build Streamlit dashboard
Step 9 → Add Telegram alerts
Step 10 → Backtest signals against historical data
```

---

## Timeline

| Week | Phase | Deliverable |
|---|---|---|
| Week 1 | Data + Indicators | Live OHLCV + OB detection working |
| Week 1–2 | Ollama integration | Prompt → JSON signal output working |
| Week 2–3 | Signal engine | MTF confluence scoring |
| Week 3 | Streamlit dashboard | Live UI showing signals |
| Week 4 | Telegram alerts | Push notifications on signal |
| Week 4+ | Backtesting | Validate signals against historical data |

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Data-only (no image) | Fits 16GB RAM, faster inference, structured output |
| qwen2.5:14b | Best reasoning per GB on Apple Silicon |
| temperature: 0.1 | Deterministic output — critical for financial logic |
| 4-timeframe analysis | HTF bias + LTF entry = SMC best practice |
| Rule scoring layer | Adds quantitative filter on top of AI qualitative output |
| Analysis only (no execution) | Safe starting point — human confirms before trading |

---

> ⚠️ **Disclaimer:** This bot is for educational and analysis purposes only. Always apply proper risk management. Never risk more than 1–2% of capital per trade.