import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# =========================================================
# CONFIGURACIÓN
# =========================================================

START_DATE = "2018-01-01"
END_DATE = None  # hasta hoy
HORIZONS = [1, 3, 6, 12]

# CAMBIA ESTO POR TU EMAIL REAL
USER_AGENT_SEC = "edu.carropuyuelo3@gmail.com"

HEADERS = {
    "User-Agent": USER_AGENT_SEC
}

# Universo candidato de 50 empresas
CANDIDATE_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "NFLX", "ADBE", "CSCO", "INTC",
    "PEP", "COST", "AVGO", "TXN", "QCOM", "AMD", "AMGN", "INTU", "SBUX", "BKNG",
    "GILD", "MDLZ", "ADP", "AMAT", "ISRG", "MU", "ADI", "LRCX", "PYPL", "REGN",
    "VRTX", "CSX", "MAR", "MNST", "MELI", "KLAC", "SNPS", "CDNS", "ORLY", "FTNT",
    "NXPI", "KDP", "WDAY", "CTAS", "AEP", "MRVL", "IDXX", "ROST", "PAYX", "ODFL"
]

FINAL_TICKER_COUNT = 36
MIN_VALID_ROWS_PER_TICKER = 18

OUTPUT_RAW = "data/raw/dataset_raw_ml.csv"
OUTPUT_FINAL = "data/processed/dataset_final_ml.csv"
OUTPUT_AUDIT = "data/raw/ticker_audit.csv"
OUTPUT_SELECTED = "data/raw/selected_tickers_final.csv"

CACHE_DIR = Path("sec_cache")
CACHE_DIR.mkdir(exist_ok=True)

FRED_SERIES = {
    "CPIAUCSL": "cpi_index",
    "FEDFUNDS": "fedfunds",
    "UNRATE": "unrate",
    "INDPRO": "indpro"
}

# =========================================================
# UTILIDADES
# =========================================================

def month_end_index(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("ME").last()

def safe_request(url: str, headers=None, pause: float = 0.25):
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    time.sleep(pause)
    return r

def get_json(url: str, headers=None, pause: float = 0.25):
    return safe_request(url, headers=headers, pause=pause).json()

# =========================================================
# PRECIOS Y FEATURES
# =========================================================

def download_monthly_prices(tickers, start_date, end_date=None) -> pd.DataFrame:
    raw = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column"
    )

    if raw.empty:
        raise ValueError("No se han descargado precios desde Yahoo Finance.")

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})

    failed = [col for col in close.columns if close[col].dropna().empty]
    if failed:
        print(f"[WARN] Tickers eliminados por fallo total de precios: {failed}")
        close = close.drop(columns=failed)

    close = month_end_index(close)

    if close.empty or close.shape[1] == 0:
        raise ValueError("No quedan tickers válidos tras la descarga de precios.")

    return close

def make_price_features(monthly_close: pd.DataFrame) -> dict:
    ret_1m = monthly_close.pct_change(1, fill_method=None)
    ret_3m_past = monthly_close.pct_change(3, fill_method=None)
    ret_6m_past = monthly_close.pct_change(6, fill_method=None)
    ret_12m_past = monthly_close.pct_change(12, fill_method=None)

    vol_3m = monthly_close.pct_change(fill_method=None).rolling(3).std()
    vol_6m = monthly_close.pct_change(fill_method=None).rolling(6).std()

    out = {}
    for ticker in monthly_close.columns:
        df = pd.DataFrame(index=monthly_close.index)
        df["close_month_end"] = monthly_close[ticker]
        df["return_1m"] = ret_1m[ticker]
        df["return_3m_past"] = ret_3m_past[ticker]
        df["return_6m_past"] = ret_6m_past[ticker]
        df["return_12m_past"] = ret_12m_past[ticker]
        df["vol_3m"] = vol_3m[ticker]
        df["vol_6m"] = vol_6m[ticker]
        out[ticker] = df

    return out

# =========================================================
# MACRO DESDE FRED PÚBLICO
# =========================================================

def fred_csv_url(series_id: str) -> str:
    return f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

def download_fred_series(series_map: dict) -> pd.DataFrame:
    parts = []

    for series_id, col_name in series_map.items():
        url = fred_csv_url(series_id)
        df = pd.read_csv(url)
        df.columns = ["Date", col_name]
        df["Date"] = pd.to_datetime(df["Date"])
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
        df = df.set_index("Date")
        parts.append(df)

    macro = pd.concat(parts, axis=1).sort_index()
    macro = month_end_index(macro)

    macro["inflation_yoy"] = macro["cpi_index"].pct_change(12, fill_method=None) * 100
    macro["inflation_mom"] = macro["cpi_index"].pct_change(1, fill_method=None) * 100
    macro["fedfunds_change_3m"] = macro["fedfunds"].diff(3)
    macro["unrate_change_3m"] = macro["unrate"].diff(3)
    macro["indpro_yoy"] = macro["indpro"].pct_change(12, fill_method=None) * 100

    keep = [
        "inflation_yoy",
        "inflation_mom",
        "fedfunds",
        "fedfunds_change_3m",
        "unrate",
        "unrate_change_3m",
        "indpro_yoy"
    ]

    return macro[keep]

# =========================================================
# SEC: MAPA TICKER -> CIK
# =========================================================

def get_company_tickers_sec() -> pd.DataFrame:
    url = "https://www.sec.gov/files/company_tickers.json"
    data = get_json(url, headers=HEADERS, pause=0.2)

    rows = []

    if isinstance(data, dict):
        iterable = data.values()
    elif isinstance(data, list):
        iterable = data
    else:
        raise ValueError("Formato inesperado al leer company_tickers.json de SEC.")

    for item in iterable:
        if not isinstance(item, dict):
            continue

        ticker = str(item.get("ticker", "")).upper().strip()
        cik_raw = item.get("cik_str", item.get("cik", None))
        title = item.get("title", item.get("name", ""))

        if not ticker or cik_raw is None:
            continue

        cik = str(int(cik_raw)).zfill(10)

        rows.append({
            "ticker": ticker,
            "cik": cik,
            "title": title
        })

    out = pd.DataFrame(rows).drop_duplicates(subset="ticker")

    if out.empty:
        raise ValueError("No se pudo construir el mapa ticker-CIK de SEC.")

    return out

# =========================================================
# SEC: COMPANYFACTS
# =========================================================

def get_companyfacts(cik: str) -> dict:
    cache_file = CACHE_DIR / f"{cik}.json"

    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    data = get_json(url, headers=HEADERS, pause=0.25)

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(data, f)

    return data

def clean_fact_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    keep_cols = [c for c in ["fy", "fp", "form", "filed", "end", "val", "frame"] if c in df.columns]
    df = df[keep_cols].copy()

    if "filed" in df.columns:
        df["filed"] = pd.to_datetime(df["filed"])

    if "end" in df.columns:
        df["end"] = pd.to_datetime(df["end"])

    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df = df.dropna(subset=["val"])

    return df

def prepare_series_by_filed(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "filed" not in df.columns:
        return pd.DataFrame()
    return df.sort_values("filed").drop_duplicates(subset=["filed"], keep="last")

def latest_asof(df: pd.DataFrame, asof_date):
    if df.empty or "filed" not in df.columns:
        return np.nan
    sub = df[df["filed"] <= asof_date].sort_values("filed")
    if sub.empty:
        return np.nan
    return sub.iloc[-1]["val"]

def get_fact_df(companyfacts, candidate_tags, namespaces=("us-gaap", "dei"), unit_candidates=("USD", "USD/shares", "shares", "pure")):
    facts_root = companyfacts.get("facts", {})

    for namespace in namespaces:
        facts = facts_root.get(namespace, {})
        for tag in candidate_tags:
            if tag in facts:
                units = facts[tag].get("units", {})
                for unit_key in unit_candidates:
                    if unit_key in units:
                        df = pd.DataFrame(units[unit_key])
                        if not df.empty:
                            return df, tag, unit_key

    return pd.DataFrame(), None, None

def build_quarterly_net_income_series(net_income_df: pd.DataFrame) -> pd.DataFrame:
    if net_income_df.empty:
        return pd.DataFrame(columns=["filed", "quarter_income"])

    df = net_income_df.copy()

    valid_forms = ["10-Q", "10-K", "10-Q/A", "10-K/A"]
    valid_fp = ["Q1", "Q2", "Q3", "FY"]

    if "form" not in df.columns or "fp" not in df.columns or "fy" not in df.columns:
        return pd.DataFrame(columns=["filed", "quarter_income"])

    df = df[df["form"].isin(valid_forms)]
    df = df[df["fp"].isin(valid_fp)]

    if df.empty:
        return pd.DataFrame(columns=["filed", "quarter_income"])

    df = df.sort_values(["fy", "filed"]).drop_duplicates(subset=["fy", "fp"], keep="last")

    rows = []

    for fy, g in df.groupby("fy"):
        g = g.sort_values("filed")
        ytd = {}

        for _, row in g.iterrows():
            fp = row["fp"]
            val = row["val"]
            filed = row["filed"]

            quarter_val = np.nan

            if fp == "Q1":
                quarter_val = val
            elif fp == "Q2" and "Q1" in ytd:
                quarter_val = val - ytd["Q1"]
            elif fp == "Q3" and "Q2" in ytd:
                quarter_val = val - ytd["Q2"]
            elif fp == "FY" and "Q3" in ytd:
                quarter_val = val - ytd["Q3"]

            ytd[fp] = val

            rows.append({
                "fy": fy,
                "fp": fp,
                "filed": filed,
                "quarter_income": quarter_val
            })

    out = pd.DataFrame(rows)
    out = out.dropna(subset=["quarter_income"]).sort_values("filed")
    return out

# =========================================================
# FUNDAMENTALES Y RATIOS
# =========================================================

def build_fundamental_monthly_panel(ticker: str, monthly_close_series: pd.Series, cik_map: pd.DataFrame) -> pd.DataFrame:
    row = cik_map[cik_map["ticker"] == ticker.upper()]
    if row.empty:
        raise ValueError("No CIK")

    cik = row.iloc[0]["cik"]
    companyfacts = get_companyfacts(cik)

    net_income_df, _, _ = get_fact_df(
        companyfacts,
        ["NetIncomeLoss", "ProfitLoss"],
        namespaces=("us-gaap",),
        unit_candidates=("USD",)
    )

    assets_df, _, _ = get_fact_df(
        companyfacts,
        ["Assets"],
        namespaces=("us-gaap",),
        unit_candidates=("USD",)
    )

    equity_df, _, _ = get_fact_df(
        companyfacts,
        ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
        namespaces=("us-gaap",),
        unit_candidates=("USD",)
    )

    current_assets_df, _, _ = get_fact_df(
        companyfacts,
        ["AssetsCurrent"],
        namespaces=("us-gaap",),
        unit_candidates=("USD",)
    )

    current_liab_df, _, _ = get_fact_df(
        companyfacts,
        ["LiabilitiesCurrent"],
        namespaces=("us-gaap",),
        unit_candidates=("USD",)
    )

    total_liab_df, _, _ = get_fact_df(
        companyfacts,
        ["Liabilities"],
        namespaces=("us-gaap",),
        unit_candidates=("USD",)
    )

    shares_df, _, _ = get_fact_df(
        companyfacts,
        ["CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"],
        namespaces=("dei", "us-gaap"),
        unit_candidates=("shares", "pure")
    )

    net_income_df = prepare_series_by_filed(clean_fact_df(net_income_df))
    quarterly_income_df = build_quarterly_net_income_series(net_income_df)

    assets_df = prepare_series_by_filed(clean_fact_df(assets_df))
    equity_df = prepare_series_by_filed(clean_fact_df(equity_df))
    current_assets_df = prepare_series_by_filed(clean_fact_df(current_assets_df))
    current_liab_df = prepare_series_by_filed(clean_fact_df(current_liab_df))
    total_liab_df = prepare_series_by_filed(clean_fact_df(total_liab_df))
    shares_df = prepare_series_by_filed(clean_fact_df(shares_df))

    out = pd.DataFrame(index=monthly_close_series.index)

    for dt in out.index:
        price = monthly_close_series.loc[dt]

        q_hist = quarterly_income_df[quarterly_income_df["filed"] <= dt].sort_values("filed")
        last4 = q_hist.tail(4)["quarter_income"].tolist()
        net_income_ttm = np.sum(last4) if len(last4) == 4 else np.nan

        assets = latest_asof(assets_df, dt)
        equity = latest_asof(equity_df, dt)
        current_assets = latest_asof(current_assets_df, dt)
        current_liab = latest_asof(current_liab_df, dt)
        total_liab = latest_asof(total_liab_df, dt)
        shares = latest_asof(shares_df, dt)

        eps_ttm = np.nan
        bvps = np.nan

        if pd.notna(net_income_ttm) and pd.notna(shares) and shares != 0:
            eps_ttm = net_income_ttm / shares

        if pd.notna(equity) and pd.notna(shares) and shares != 0:
            bvps = equity / shares

        pe_ttm = np.nan
        if pd.notna(price) and pd.notna(eps_ttm) and eps_ttm != 0:
            pe_ttm = price / eps_ttm

        roe_ttm = np.nan
        if pd.notna(net_income_ttm) and pd.notna(equity) and equity != 0:
            roe_ttm = net_income_ttm / equity

        roa_ttm = np.nan
        if pd.notna(net_income_ttm) and pd.notna(assets) and assets != 0:
            roa_ttm = net_income_ttm / assets

        debt_to_equity = np.nan
        if pd.notna(total_liab) and pd.notna(equity) and equity != 0:
            debt_to_equity = total_liab / equity

        current_ratio = np.nan
        if pd.notna(current_assets) and pd.notna(current_liab) and current_liab != 0:
            current_ratio = current_assets / current_liab

        price_to_book = np.nan
        if pd.notna(price) and pd.notna(bvps) and bvps != 0:
            price_to_book = price / bvps

        out.loc[dt, "eps_ttm"] = eps_ttm
        out.loc[dt, "pe_ttm"] = pe_ttm
        out.loc[dt, "roe_ttm"] = roe_ttm
        out.loc[dt, "roa_ttm"] = roa_ttm
        out.loc[dt, "debt_to_equity"] = debt_to_equity
        out.loc[dt, "current_ratio"] = current_ratio
        out.loc[dt, "price_to_book"] = price_to_book

    return out

# =========================================================
# TARGETS
# =========================================================

def future_return(series: pd.Series, months_ahead: int) -> pd.Series:
    return (series.shift(-months_ahead) / series) - 1

def build_targets(stock_series: pd.Series, index_series: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=stock_series.index)

    for h in HORIZONS:
        fs = future_return(stock_series, h)
        fi = future_return(index_series, h)

        out[f"future_return_{h}m"] = fs
        out[f"future_index_return_{h}m"] = fi

        valid = fs.notna() & fi.notna()
        target = pd.Series(pd.NA, index=stock_series.index, dtype="Int64")
        target.loc[valid] = (fs.loc[valid] > fi.loc[valid]).astype(int)
        out[f"target_{h}m"] = target

    return out

# =========================================================
# CONSTRUCCIÓN POR TICKER
# =========================================================

CORE_REQUIRED_COLUMNS = [
    "close_month_end",
    "return_1m",
    "return_3m_past",
    "return_6m_past",
    "return_12m_past",
    "vol_3m",
    "vol_6m",
    "inflation_yoy",
    "inflation_mom",
    "fedfunds",
    "fedfunds_change_3m",
    "unrate",
    "unrate_change_3m",
    "indpro_yoy",
    "pe_ttm",
    "roe_ttm",
    "roa_ttm",
    "debt_to_equity"
]

def build_single_ticker_panel(ticker, stock_monthly, price_features, macro, index_monthly, cik_map):
    base = price_features[ticker].copy()
    base = base.join(macro, how="left")

    fundamentals = build_fundamental_monthly_panel(
        ticker=ticker,
        monthly_close_series=stock_monthly[ticker],
        cik_map=cik_map
    )

    base = base.join(fundamentals, how="left")

    targets = build_targets(stock_monthly[ticker], index_monthly)
    base = base.join(targets, how="left")

    base["ticker"] = ticker
    base = base.reset_index().rename(columns={"index": "Date"})
    base = base.sort_values("Date").reset_index(drop=True)

    clean = base.dropna(subset=CORE_REQUIRED_COLUMNS).copy()

    return base, clean

# =========================================================
# PIPELINE PRINCIPAL
# =========================================================

def main():
    print("1/7 Descargando precios del universo candidato...")
    stock_monthly = download_monthly_prices(CANDIDATE_TICKERS, START_DATE, END_DATE)

    print("2/7 Construyendo features de precio...")
    price_features = make_price_features(stock_monthly)

    print("3/7 Descargando índice Nasdaq-100...")
    index_monthly = download_monthly_prices(["^NDX"], START_DATE, END_DATE)["^NDX"]

    print("4/7 Descargando macro pública de FRED...")
    macro = download_fred_series(FRED_SERIES)

    print("5/7 Descargando mapa ticker-CIK de SEC...")
    cik_map = get_company_tickers_sec()

    audit_rows = []
    raw_panels = {}
    clean_panels = {}

    print("6/7 Procesando tickers uno a uno...")
    candidate_available = stock_monthly.columns.tolist()

    for i, ticker in enumerate(candidate_available, start=1):
        print(f"   {i:02d}/{len(candidate_available)} -> {ticker}")

        status = {
            "ticker": ticker,
            "price_download_ok": 0,
            "cik_ok": 0,
            "fundamentals_ok": 0,
            "raw_rows": 0,
            "clean_rows": 0,
            "reason": ""
        }

        try:
            status["price_download_ok"] = 1

            if cik_map[cik_map["ticker"] == ticker].empty:
                status["reason"] = "sin_cik_sec"
                audit_rows.append(status)
                continue

            status["cik_ok"] = 1

            raw_df, clean_df = build_single_ticker_panel(
                ticker=ticker,
                stock_monthly=stock_monthly,
                price_features=price_features,
                macro=macro,
                index_monthly=index_monthly,
                cik_map=cik_map
            )

            status["raw_rows"] = len(raw_df)
            status["clean_rows"] = len(clean_df)

            fundamental_core_cols = [
                "pe_ttm", "roe_ttm", "roa_ttm", "debt_to_equity"
            ]

            if clean_df[fundamental_core_cols].notna().sum().sum() > 0:
                status["fundamentals_ok"] = 1

            if len(clean_df) < MIN_VALID_ROWS_PER_TICKER:
                status["reason"] = "pocas_filas_validas"
            else:
                status["reason"] = "ok"

            raw_panels[ticker] = raw_df
            clean_panels[ticker] = clean_df
            audit_rows.append(status)

        except Exception as e:
            status["reason"] = f"error: {str(e)[:120]}"
            audit_rows.append(status)

    audit_df = pd.DataFrame(audit_rows)

    eligible = audit_df[
        (audit_df["reason"] == "ok") &
        (audit_df["price_download_ok"] == 1) &
        (audit_df["cik_ok"] == 1) &
        (audit_df["fundamentals_ok"] == 1)
    ].copy()

    if eligible.empty:
        audit_df.to_csv(OUTPUT_AUDIT, index=False)
        raise ValueError("No ha pasado ningún ticker. Revisa ticker_audit.csv")

    selected_count = min(FINAL_TICKER_COUNT, len(eligible))

    selected = (
        eligible
        .sort_values(["clean_rows", "ticker"], ascending=[False, True])
        .head(selected_count)
        .copy()
    )

    selected_tickers = selected["ticker"].tolist()

    raw_frames = []
    final_frames = []

    for t in selected_tickers:
        raw_t = raw_panels[t].copy()
        clean_t = clean_panels[t].copy()

        raw_frames.append(raw_t)
        final_frames.append(clean_t)

    raw_df = pd.concat(raw_frames, ignore_index=True).sort_values(["Date", "ticker"]).reset_index(drop=True)
    final_df = pd.concat(final_frames, ignore_index=True).sort_values(["Date", "ticker"]).reset_index(drop=True)

    audit_df.to_csv(OUTPUT_AUDIT, index=False)
    selected.to_csv(OUTPUT_SELECTED, index=False)
    raw_df.to_csv(OUTPUT_RAW, index=False)
    final_df.to_csv(OUTPUT_FINAL, index=False)

    print("\n✅ Proceso terminado")
    print(f"Universo candidato inicial: {len(CANDIDATE_TICKERS)}")
    print(f"Tickers con precios descargados: {len(candidate_available)}")
    print(f"Tickers elegibles: {len(eligible)}")
    print(f"Tickers finales seleccionados: {len(selected_tickers)}")
    print(f"Tamaño dataset bruto: {raw_df.shape}")
    print(f"Tamaño dataset final: {final_df.shape}")
    print(f"Fecha mínima dataset final: {final_df['Date'].min()}")
    print(f"Fecha máxima dataset final: {final_df['Date'].max()}")
    print(f"Archivo auditoría: {OUTPUT_AUDIT}")
    print(f"Archivo tickers finales: {OUTPUT_SELECTED}")
    print(f"Archivo dataset bruto: {OUTPUT_RAW}")
    print(f"Archivo dataset final: {OUTPUT_FINAL}")

if __name__ == "__main__":
    main()