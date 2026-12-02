import io
import json
import os
import requests
import pandas as pd
import yfinance as yf

WEBHOOK_URL = os.environ["DISCORD_WEBHOOK_URL"]
HEADERS = {"User-Agent": "Mozilla/5.0"}

def fetch_wiki_table(url, col_candidates):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        tables = pd.read_html(io.StringIO(resp.text))
        for df in tables:
            for col in col_candidates:
                if col in df.columns:
                    return df[col].dropna().astype(str).tolist()
    except Exception as e:
        print(f"Kunne ikke hente fra {url}: {e}")
    return []

def build_ticker_universe():
    ticker_map = {}

    # 1. Dine egne aktier fra tickers.json (hvis filen findes)
    if os.path.exists("tickers.json"):
        with open("tickers.json", "r", encoding="utf-8") as f:
            ticker_map.update(json.load(f))

    # 2. S&P 500 (USA - Nordnet)
    for sym in fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", ["Symbol"]):
        yf_sym = sym.replace(".", "-").strip()
        ticker_map[yf_sym] = sym.strip()

    # 3. Nasdaq 100 (USA - Nordnet)
    for sym in fetch_wiki_table("https://en.wikipedia.org/wiki/Nasdaq-100", ["Ticker", "Symbol"]):
        yf_sym = sym.replace(".", "-").strip()
        ticker_map[yf_sym] = f"NASDAQ:{sym.strip()}"

    # 4. DAX 40 (Tyskland - Nordnet)
    for sym in fetch_wiki_table("https://en.wikipedia.org/wiki/DAX", ["Ticker"]):
        clean = sym.replace(".DE", "").strip()
        ticker_map[f"{clean}.DE"] = f"XETR:{clean}"

    # 5. OMX C25 (Danmark - Nordnet)
    for sym in fetch_wiki_table("https://en.wikipedia.org/wiki/OMX_Copenhagen_25", ["Ticker symbol", "Ticker"]):
        clean = sym.replace(".CO", "").strip()
        yf_sym = clean.replace(" ", "-") + ".CO"
        tv_sym = "OMXCOP:" + clean.replace(" ", "_").replace("-", "_")
        ticker_map[yf_sym] = tv_sym

    return ticker_map

def fetch_data_in_batches(tickers, batch_size=100):
    all_data = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        try:
            df = yf.download(
                batch,
                period="18mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True
            )
            if len(batch) == 1:
                all_data[batch[0]] = df
            else:
                for t in batch:
                    if t in df.columns.get_level_values(0):
                        all_data[t] = df[t]
        except Exception as e:
            print(f"Batch-fejl: {e}")
    return all_data

def calculate_rs_scores(data):
    perf = {}
    for t, df in data.items():
        try:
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

def send_discord(matches, total_scanned):
    if not matches:
        content = f"**Minervini Daglig Scan ({total_scanned} aktier):** Ingen aktier opfyldte alle 8 kriterier i dag."
        requests.post(WEBHOOK_URL, json={"content": content}, timeout=15)
        return

    matches.sort(key=lambda x: x["rs"], reverse=True)

    # Begræns til top 30 efter Relativ Styrke, så Discord ikke spammes
    top_matches = matches[:30]

    lines = [f"**📈 Minervini Stage 2 Scanner ({len(matches)} hits ud af {total_scanned} aktier – Top {len(top_matches)} efter RS)**\n"]
    for m in top_matches:
        tv_url = f"https://www.tradingview.com/chart/?symbol={m['tv_symbol']}"
        # < > omkring linket fjerner de store TradingView-billeder i Discord
        lines.append(
            f"• **{m['ticker']}** | Kurs: `{m['price']}` | RS: `{m['rs']}` | Fra 52u top: `{m['pct_from_high']}%` | [TradingView](<{tv_url}>)"
        )

    chunk = ""
    for line in lines:
        if len(chunk) + len(line) + 1 > 1900:
            requests.post(WEBHOOK_URL, json={"content": chunk}, timeout=15)
            chunk = line + "\n"
        else:
            chunk += line + "\n"
    if chunk:
        requests.post(WEBHOOK_URL, json={"content": chunk}, timeout=15)

def main():
    ticker_map = build_ticker_universe()
    tickers = list(ticker_map.keys())
    print(f"Scanner {len(tickers)} aktier...")

    data = fetch_data_in_batches(tickers)
    rs_scores = calculate_rs_scores(data)

    matches = []
    for t, df in data.items():
        try:
            rs = rs_scores.get(t, 0)
            result = check_minervini(df, rs)
            if result:
                result["ticker"] = t
                result["tv_symbol"] = ticker_map[t]
                matches.append(result)
        except Exception:
            continue

    send_discord(matches, len(tickers))

if __name__ == "__main__":
    main()
