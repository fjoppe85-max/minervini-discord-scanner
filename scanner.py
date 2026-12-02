import json
import os
import requests
import pandas as pd
import yfinance as yf

WEBHOOK_URL = os.environ["DISCORD_WEBHOOK_URL"]

with open("tickers.json", "r", encoding="utf-8") as f:
    TICKER_MAP = json.load(f)

def fetch_data(tickers):
    # Henter 18 måneders daglige data for at sikre nok historik til 200 SMA + stigning
    data = yf.download(
        list(tickers),
        period="18mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False
    )
    return data

def calculate_rs_scores(data, tickers):
    # Vægtet 12-måneders performance (inspireret af IBD RS-formel: 40% sidste kvartal, 20% pr. øvrigt kvartal)
    perf = {}
    for t in tickers:
        try:
            df = data[t] if len(tickers) > 1 else data
            close = df["Close"].dropna()
            if len(close) < 252:
                continue
            c_now = close.iloc[-1]
            r3 = c_now / close.iloc[-63]
            r6 = c_now / close.iloc[-126]
            r9 = c_now / close.iloc[-189]
            r12 = c_now / close.iloc[-252]
            perf[t] = (0.4 * r3) + (0.2 * r6) + (0.2 * r9) + (0.2 * r12)
        except Exception:
            continue

    if not perf:
        return {}
    s = pd.Series(perf)
    # Konverter til percentil-rangering fra 1 til 99
    return (s.rank(pct=True) * 99).round(0).to_dict()

def check_minervini(df, rs_rating):
    close = df["Close"].dropna()
    if len(close) < 260:
        return None

    price = close.iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1]
    sma150 = close.rolling(150).mean().iloc[-1]
    sma200 = close.rolling(200).mean().iloc[-1]
    sma200_20d_ago = close.rolling(200).mean().iloc[-21]

    low_52w = close.iloc[-252:].min()
    high_52w = close.iloc[-252:].max()

    conditions = [
        price > sma150 and price > sma200,
        sma150 > sma200,
        sma200 > sma200_20d_ago,
        sma50 > sma150 and sma50 > sma200,
        price > sma50,
        price >= low_52w * 1.30,
        price >= high_52w * 0.75,
        rs_rating >= 70
    ]

    if all(conditions):
        pct_from_high = ((price - high_52w) / high_52w) * 100
        return {
            "price": round(float(price), 2),
            "rs": int(rs_rating),
            "pct_from_high": round(float(pct_from_high), 1)
        }
    return None

def send_discord(matches):
    if not matches:
        content = "**Minervini Daglig Scan:** Ingen aktier opfyldte alle 8 Trend Template-kriterier i dag."
        requests.post(WEBHOOK_URL, json={"content": content}, timeout=15)
        return

    # Sorter efter højeste Relativ Styrke først
    matches.sort(key=lambda x: x["rs"], reverse=True)

    lines = ["**📈 Minervini Stage 2 Scanner (Nordnet-univers)**\n"]
    for m in matches:
        tv_url = f"https://www.tradingview.com/chart/?symbol={m['tv_symbol']}"
        lines.append(
            f"• **{m['ticker']}** | Kurs: `{m['price']}` | RS: `{m['rs']}` | Fra 52u top: `{m['pct_from_high']}%` | [Åbn i TradingView]({tv_url})"
        )

    # Discord har en grænse på 2000 tegn pr. besked
    message = "\n".join(lines)
    for i in range(0, len(message), 1900):
        requests.post(WEBHOOK_URL, json={"content": message[i:i+1900]}, timeout=15)

def main():
    tickers = list(TICKER_MAP.keys())
    data = fetch_data(tickers)
    rs_scores = calculate_rs_scores(data, tickers)

    matches = []
    for t in tickers:
        try:
            df = data[t] if len(tickers) > 1 else data
            rs = rs_scores.get(t, 0)
            result = check_minervini(df, rs)
            if result:
                result["ticker"] = t
                result["tv_symbol"] = TICKER_MAP[t]
                matches.append(result)
        except Exception as e:
            print(f"Fejl ved {t}: {e}")

    send_discord(matches)

if __name__ == "__main__":
    main()
