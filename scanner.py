import io
import json
import os
import time
from collections import Counter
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

    if os.path.exists("tickers.json"):
        with open("tickers.json", "r", encoding="utf-8") as f:
            ticker_map.update(json.load(f))

    # S&P 500 (USA)
    for sym in fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", ["Symbol"]):
        yf_sym = sym.replace(".", "-").strip()
        ticker_map[yf_sym] = sym.strip()

    # Nasdaq 100 (USA)
    for sym in fetch_wiki_table("https://en.wikipedia.org/wiki/Nasdaq-100", ["Ticker", "Symbol"]):
        yf_sym = sym.replace(".", "-").strip()
        ticker_map[yf_sym] = f"NASDAQ:{sym.strip()}"

    # DAX 40 (Tyskland)
    for sym in fetch_wiki_table("https://en.wikipedia.org/wiki/DAX", ["Ticker"]):
        clean = sym.replace(".DE", "").strip()
        ticker_map[f"{clean}.DE"] = f"XETR:{clean}"

    # OMX C25 (Danmark)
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


def check_minervini_vcp(df, rs_rating):
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(df) < 260:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    price = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma200_20d_ago = float(close.rolling(200).mean().iloc[-21])

    low_52w = float(close.iloc[-252:].min())
    high_52w = float(close.iloc[-252:].max())

    # 1. Minervini Trend Template (8 krav)
    trend_ok = all([
        price > sma150 and price > sma200,
        sma150 > sma200,
        sma200 > sma200_20d_ago,
        sma50 > sma150 and sma50 > sma200,
        price > sma50,
        price >= low_52w * 1.30,
        price >= high_52w * 0.75,
        rs_rating >= 70
    ])
    if not trend_ok:
        return None

    # 2. Ikke "extended" (maks. 12% over 50-dages SMA)
    pct_above_sma50 = ((price - sma50) / sma50) * 100
    if pct_above_sma50 > 12.0:
        return None

    # 3. VCP-stramhed: De seneste 10 dages spænd er under 10% og smallere end de forrige 20 dage
    range_10d = (float(high.iloc[-10:].max()) - float(low.iloc[-10:].min())) / price * 100
    range_prev_20d = (float(high.iloc[-30:-10].max()) - float(low.iloc[-30:-10].min())) / price * 100
    is_tight = range_10d <= 10.0 and range_10d < range_prev_20d

    # 4. Volumen: Enten Volume Dry-Up (før udbrud) eller Breakout (høj volumen nær top)
    vol_sma50 = float(vol.rolling(50).mean().iloc[-1])
    vol_5d = float(vol.iloc[-5:].mean())
    vol_today = float(vol.iloc[-1])
    pct_from_high = ((price - high_52w) / high_52w) * 100

    is_breakout = (vol_sma50 > 0) and (vol_today >= vol_sma50 * 1.40) and (pct_from_high >= -3.0)
    is_dry_up = (vol_sma50 > 0) and (vol_5d < vol_sma50 * 0.90) and is_tight

    if not (is_breakout or is_dry_up):
        return None

    signal = "🔥 Breakout" if is_breakout else "🎯 VCP Tight"

    return {
        "price": round(price, 2),
        "rs": int(rs_rating),
        "pct_from_high": round(pct_from_high, 1),
        "range_10d": round(range_10d, 1),
        "signal": signal
    }


def enrich_fundamentals(matches):
    now = time.time()
    enriched = []
    for m in matches:
        try:
            info = yf.Ticker(m["ticker"]).info
            sector = info.get("sector") or "Ukendt"
            eps_g = info.get("earningsGrowth")
            rev_g = info.get("revenueGrowth")

            eps_str = f"{round(eps_g * 100)}%" if isinstance(eps_g, (int, float)) else "N/A"
            rev_str = f"{round(rev_g * 100)}%" if isinstance(rev_g, (int, float)) else "N/A"

            # Tjek om regnskab ligger inden for de næste 14 dage
            earnings_ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            earnings_warn = ""
            if isinstance(earnings_ts, (int, float)) and now < earnings_ts <= now + (14 * 86400):
                days_left = int((earnings_ts - now) / 86400)
                earnings_warn = f" | ⚠️ Regnskab om {days_left}d"

            m["sector"] = sector
            m["eps_str"] = eps_str
            m["rev_str"] = rev_str
            m["earnings_warn"] = earnings_warn
            m["has_strong_growth"] = (
                (isinstance(eps_g, (int, float)) and eps_g >= 0.20) or
                (isinstance(rev_g, (int, float)) and rev_g >= 0.20)
            )
            enriched.append(m)
        except Exception:
            m["sector"] = "Ukendt"
            m["eps_str"] = "N/A"
            m["rev_str"] = "N/A"
            m["earnings_warn"] = ""
            m["has_strong_growth"] = False
            enriched.append(m)
    return enriched


def send_discord(matches, total_scanned):
    if not matches:
        content = f"**Minervini SEPA Scanner ({total_scanned} aktier):** Ingen aktier opfyldte både Trend Template, VCP-stramhed og volumen-kriterier i dag."
        requests.post(WEBHOOK_URL, json={"content": content}, timeout=15)
        return

    # Sorter: Breakouts og stærk vækst først, derefter højeste RS, derefter tættest på 52u top
    matches.sort(
        key=lambda x: (x["signal"] == "🔥 Breakout", x["has_strong_growth"], x["rs"], x["pct_from_high"]),
        reverse=True
    )

    top_matches = matches[:20]

    # Sektor-oversigt
    sector_counts = Counter(m["sector"] for m in matches if m["sector"] != "Ukendt")
    top_sectors = ", ".join(f"{sec} ({cnt})" for sec, cnt in sector_counts.most_common(3))

    lines = [
        f"**📈 Minervini SEPA Scanner ({len(matches)} kandidater ud af {total_scanned} aktier)**",
        f"**Førende sektorer:** {top_sectors or 'N/A'}\n"
    ]

    for m in top_matches:
        tv_url = f"https://www.tradingview.com/chart/?symbol={m['tv_symbol']}"
        growth_badge = " ⭐" if m["has_strong_growth"] else ""
        lines.append(
            f"• **{m['ticker']}** ({m['signal']}{growth_badge}) | RS: `{m['rs']}` | 52u top: `{m['pct_from_high']}%` | 10d spænd: `{m['range_10d']}%` | EPS: `{m['eps_str']}` / Oms: `{m['rev_str']}` | {m['sector']}{m['earnings_warn']} | [TradingView](<{tv_url}>)"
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
            result = check_minervini_vcp(df, rs)
            if result:
                result["ticker"] = t
                result["tv_symbol"] = ticker_map[t]
                matches.append(result)
        except Exception:
            continue

    print(f"Fandt {len(matches)} tekniske VCP/Breakout-kandidater. Henter regnskabstal...")
    matches = enrich_fundamentals(matches)
    send_discord(matches, len(tickers))


if __name__ == "__main__":
    main()
