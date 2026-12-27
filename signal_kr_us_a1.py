import os
import ssl
import json
import time
import datetime as dt
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
import urllib3
from requests.adapters import HTTPAdapter

urllib3.disable_warnings()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

# ==============================================================================
# 한·미 4대 지수 최적 통합 전략 (A1 고정 · 단일 페이지)
# - 전체 포트폴리오 = 🇰🇷 한국 일반계좌 50% + 🇺🇸 미국 절세계좌 50%
#   1) 한국 (50%): 코스피200·코스닥150 일간 MA100 + 풀켈리(1.0x) + 차별화 페어(60/40)
#                  + FreeSIS 코스닥 신용과열우회(Z>1.5, lag=1) + 청산동반 스윙(RSI5<20, 최대40%)
#   2) 미국 (50%): S&P 500 (25%) + 나스닥 100 (25%) 독립 운용
#                  각 듀얼MA(20/200) + 변동성타겟 VT 22% + 유휴현금 RSI(2) 2단계 분할 스윙
#   3) 대피/유휴현금: KODEX KOFR금리액티브 (423160)
# ==============================================================================
ETF_META = {
    "k200": {
        "name": "KODEX 200",
        "ticker": "069500",
        "kofia_cd": "KR5105352888",
        "csv": "kodex_200_nav.csv",
        "start_year": 2009,
    },
    "kq": {
        "name": "KODEX 코스닥150",
        "ticker": "229200",
        "kofia_cd": "K55105B74603",
        "csv": "kodex_kosdaq150_nav.csv",
        "start_year": 2015,
    },
    "sp500": {
        "name": "TIGER 미국S&P500",
        "ticker": "360750",
        "kofia_cd": "K55301D79199",
        "csv": "tiger_sp500_nav.csv",
        "start_year": 2020,
    },
    "ndq": {
        "name": "TIGER 미국나스닥100",
        "ticker": "133690",
        "kofia_cd": "KR5225652084",
        "csv": "tiger_nasdaq100_nav.csv",
        "start_year": 2010,
    },
    "kofr": {
        "name": "KODEX KOFR금리액티브",
        "ticker": "423160",
        "kofia_cd": "K55105DR9373",
        "csv": "kodex_kofr_nav.csv",
        "start_year": 2022,
    },
}

CONFIG = {
    "kr_budget": 0.50,
    "us_budget": 0.50,
    "kr_ma_len": 100,
    "kr_confirm_days": 3,
    "kr_breakout_pct": 0.01,
    "kr_mom_days": 120,
    "kr_kelly_mu_win": 120,
    "kr_kelly_prior": 0.07,
    "kr_kelly_mu_cap": 0.14,
    "vol_fast": 20,
    "vol_slow": 60,
    "rebal_band": 0.10,
    "kr_credit_avoid_z": 1.5,
    "kr_pair_long_cap": 0.60,
    "kr_pair_short_cap": 0.40,
    "kr_swing_cap": 0.40,
    "kr_swing_rsi_len": 5,
    "kr_swing_ent1": 20.0,
    "kr_swing_ent2": 15.0,
    "kr_swing_exit": 50.0,
    "kr_swing_max_hold": 5,
    "us_fast_ma": 20,
    "us_slow_ma": 200,
    "us_vt_target": 0.22,
    "us_vol_floor": 0.08,
    "us_swing_rsi_len": 2,
    "us_swing_ent1": 15.0,
    "us_swing_ent2": 10.0,
    "us_swing_exit": 70.0,
    "us_swing_max_hold": 5,
    "inv_drag_ann": 0.0080,
    "fee_oneway": 0.0005,
    "tax_rate": 0.154,
    "bt_start": "2011-01-03",
    "bt_15_start": "2015-01-02",
    "bt_mid_end": "2024-12-31",
}


class LegacySSLAdapter(HTTPAdapter):
    """금융투자협회(KOFIA) 레거시 DH 키 호환용 SSL 어댑터."""
    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context()
        try:
            ctx.set_ciphers("DEFAULT:@SECLEVEL=1")
        except ssl.SSLError:
            pass
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


def get_session() -> requests.Session:
    s = requests.Session()
    s.mount("https://", LegacySSLAdapter())
    return s


def fetch_dis_nav_range(s: requests.Session, standard_cd: str, start_year: int, end_year: int) -> pd.DataFrame:
    url = "https://dis.kofia.or.kr/proframeWeb/XMLSERVICES/"
    headers = {
        "Content-Type": "text/xml; charset=utf-8",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://dis.kofia.or.kr/",
    }
    rows = []
    y = start_year
    while y <= end_year:
        y_end = min(y + 1, end_year)
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            "<message><proframeHeader>"
            "<pfmAppName>FS-DIS2</pfmAppName>"
            "<pfmSvcName>DISFundStdPrcStutSO</pfmSvcName>"
            "<pfmFnName>select</pfmFnName>"
            "</proframeHeader><systemHeader></systemHeader>"
            "<DISCondFuncDTO>"
            f"<tmpV30>{y}0101</tmpV30>"
            f"<tmpV31>{y_end}1231</tmpV31>"
            "<tmpV10>0</tmpV10>"
            f"<tmpV12>{standard_cd}</tmpV12>"
            "</DISCondFuncDTO></message>"
        )
        r = s.post(url, data=xml.encode("utf-8"), headers=headers, timeout=30)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        for it in root.findall(".//selectMeta"):
            d = {c.tag: c.text for c in it}
            if d.get("tmpV1") and d.get("tmpV2"):
                rows.append({
                    "date": d["tmpV1"],
                    "nav": float(d["tmpV2"]),
                    "diff": float(d["tmpV3"]) if d.get("tmpV3") not in (None, "", "-") else np.nan,
                    "tax_base": float(d["tmpV4"]) if d.get("tmpV4") not in (None, "", "-") else np.nan,
                    "cd91": float(d["tmpV10"]) if d.get("tmpV10") not in (None, "", "-") else np.nan,
                })
        y = y_end + 1
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def update_csv_data(s: requests.Session, meta: dict) -> pd.DataFrame:
    data_path = os.path.join(DATA_DIR, meta["csv"])
    root_path = os.path.join(BASE_DIR, meta["csv"])
    cur_year = dt.datetime.now().year

    existing = None
    if os.path.exists(data_path):
        existing = pd.read_csv(data_path, parse_dates=["date"])
    elif os.path.exists(root_path):
        existing = pd.read_csv(root_path, parse_dates=["date"])

    try:
        if existing is not None and len(existing) > 100:
            fetch_from = max(meta["start_year"], cur_year - 1)
            fresh = fetch_dis_nav_range(s, meta["kofia_cd"], fetch_from, cur_year)
            if len(fresh) > 0:
                cols = [c for c in ["date", "nav", "diff", "tax_base", "cd91"] if c in existing.columns]
                merged = pd.concat([existing[cols], fresh[cols]], ignore_index=True)
                merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                merged.to_csv(data_path, index=False)
                return merged
            existing.to_csv(data_path, index=False)
            return existing
        full = fetch_dis_nav_range(s, meta["kofia_cd"], meta["start_year"], cur_year)
        full.to_csv(data_path, index=False)
        return full
    except Exception as e:
        print(f"[경고] {meta['name']} 온라인 갱신 실패({e}) -> 로컬 캐시 사용")
        if existing is not None:
            return existing
        raise


def fetch_freesis_table(s: requests.Session, obj_nm: str, start_ymd: str, end_ymd: str) -> pd.DataFrame:
    url = "https://freesis.kofia.or.kr/meta/getMetaDataList.do"
    headers = {
        "Content-Type": "application/json;charset=UTF-8",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://freesis.kofia.or.kr/",
    }
    payload = {
        "dmSearch": {
            "OBJ_NM": obj_nm,
            "tmpV1": "D",
            "tmpV40": "1000000",
            "tmpV41": "1",
            "tmpV45": start_ymd,
            "tmpV46": end_ymd,
        }
    }
    r = s.post(url, data=json.dumps(payload), headers=headers, timeout=30)
    r.raise_for_status()
    return pd.DataFrame(r.json().get("ds1", []))


def update_freesis_credit_data(s: requests.Session) -> pd.DataFrame:
    data_path = os.path.join(DATA_DIR, "freesis_kosdaq_credit.csv")
    existing = pd.read_csv(data_path, parse_dates=["date"]) if os.path.exists(data_path) else None
    cur_year = dt.datetime.now().year
    try:
        fetch_from = f"{max(2009, cur_year - 1)}0101" if (existing is not None and len(existing) > 500) else "20090101"
        fetch_to = f"{cur_year}1231"
        cr_raw = fetch_freesis_table(s, "STATSCU0100000070BO", fetch_from, fetch_to)
        mc_raw = fetch_freesis_table(s, "STATSCU0100000030BO", fetch_from, fetch_to)
        if len(cr_raw) > 0 and len(mc_raw) > 0:
            cr = pd.DataFrame({
                "date": pd.to_datetime(cr_raw["TMPV1"], format="%Y%m%d"),
                "credit_total_eok": pd.to_numeric(cr_raw["TMPV2"], errors="coerce") / 100.0,
                "credit_kospi_eok": pd.to_numeric(cr_raw["TMPV3"], errors="coerce") / 100.0,
                "credit_kq_eok": pd.to_numeric(cr_raw["TMPV4"], errors="coerce") / 100.0,
            }).sort_values("date").drop_duplicates("date")
            mc = pd.DataFrame({
                "date": pd.to_datetime(mc_raw["TMPV1"], format="%Y%m%d"),
                "kosdaq_index": pd.to_numeric(mc_raw["TMPV2"], errors="coerce"),
                "market_cap_eok": pd.to_numeric(mc_raw["TMPV5"], errors="coerce") / 100.0,
                "foreign_ratio": pd.to_numeric(mc_raw["TMPV7"], errors="coerce"),
            }).sort_values("date").drop_duplicates("date")
            fresh = pd.merge(mc, cr, on="date", how="outer").sort_values("date")
            if existing is not None:
                merged = pd.concat([existing, fresh], ignore_index=True)
                merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
            else:
                merged = fresh.reset_index(drop=True)
            merged["credit_kq_eok"] = merged["credit_kq_eok"].ffill()
            merged["market_cap_eok"] = merged["market_cap_eok"].ffill()
            merged["cr_ratio_pct"] = merged["credit_kq_eok"] / merged["market_cap_eok"] * 100.0
            merged.to_csv(data_path, index=False)
            return merged
    except Exception as e:
        print(f"[경고] FreeSIS 코스닥 신용잔고 온라인 갱신 실패({e}) -> 로컬 캐시 사용")
    if existing is not None:
        return existing
    raise RuntimeError("코스닥 신용잔고 데이터(data/freesis_kosdaq_credit.csv)를 불러올 수 없습니다.")


def reconstruct_total_return_nav(raw_df: pd.DataFrame) -> pd.DataFrame:
    d = raw_df.sort_values("date").drop_duplicates("date").reset_index(drop=True).copy()
    raw_diff = d["nav"].diff()

    early = d.iloc[1:min(80, len(d))]
    early_raw = raw_diff.iloc[1:min(80, len(d))]
    mask = (early_raw.abs() > d["nav"].iloc[0] * 0.003) & early["diff"].notna() & (early["diff"] * early_raw > 0)
    if mask.sum() >= 3:
        f0 = float(np.median((early.loc[mask, "diff"] / early_raw.loc[mask]).values))
        if abs(f0 - 1.0) < 0.002:
            f0 = 1.0
    else:
        f0 = 1.0

    adj = np.empty(len(d), dtype=float)
    adj[0] = d["nav"].iloc[0] * f0
    for i in range(1, len(d)):
        diff_val = d["diff"].iloc[i]
        raw_chg = d["nav"].iloc[i] - d["nav"].iloc[i - 1]
        if i == len(d) - 1 and diff_val == 0.0 and abs(raw_chg) > 1e-6:
            adj[i] = d["nav"].iloc[i] * (adj[i - 1] / d["nav"].iloc[i - 1])
        else:
            adj[i] = adj[i - 1] + (0.0 if np.isnan(diff_val) else diff_val)
    d["adj_nav"] = adj

    aligned = pd.DataFrame({
        "date": d["date"].iloc[:-1].values,
        "nav_close": d["nav"].iloc[1:].values,
        "adj_close": d["adj_nav"].iloc[1:].values,
    })
    if "cd91" in d.columns:
        aligned["cd91"] = d["cd91"].iloc[:-1].replace(0.0, np.nan).ffill().values
    aligned = aligned.set_index("date")
    aligned["price_ret"] = aligned["nav_close"].pct_change().fillna(0.0)
    aligned["total_ret"] = aligned["adj_close"].pct_change().fillna(0.0)
    aligned["div_ret"] = np.maximum(0.0, aligned["total_ret"] - aligned["price_ret"])
    return aligned


def splice_kosdaq_2009(kq_etf_aligned: pd.DataFrame) -> pd.DataFrame:
    pre_path = os.path.join(DATA_DIR, "freesis_kosdaq_2009.csv")
    if not os.path.exists(pre_path):
        return kq_etf_aligned
    kq_old = pd.read_csv(pre_path, parse_dates=["date"]).sort_values("date").drop_duplicates("date")
    first_etf_dt = kq_etf_aligned.index[0]
    first_etf_adj = float(kq_etf_aligned["adj_close"].iloc[0])
    first_etf_nav = float(kq_etf_aligned["nav_close"].iloc[0])

    pre = kq_old[kq_old["date"] < first_etf_dt].set_index("date").sort_index().copy()
    anchor_idx = float(kq_old[kq_old["date"] <= first_etf_dt]["kosdaq_index"].iloc[-1])
    pre_df = pd.DataFrame({
        "nav_close": pre["kosdaq_index"] * (first_etf_nav / anchor_idx),
        "adj_close": pre["kosdaq_index"] * (first_etf_adj / anchor_idx),
    }, index=pre.index)

    combined = pd.concat([pre_df, kq_etf_aligned[["nav_close", "adj_close"]]])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined["price_ret"] = combined["nav_close"].pct_change().fillna(0.0)
    combined["total_ret"] = combined["adj_close"].pct_change().fillna(0.0)
    combined["div_ret"] = np.maximum(0.0, combined["total_ret"] - combined["price_ret"])
    return combined


def build_sp500_krw_series(sp_tiger_aligned: pd.DataFrame, idx: pd.DatetimeIndex) -> tuple:
    """2009~최신 원화 S&P 500 총수익률 & 수정가격(TIGER 기준 스케일) 구성."""
    sam_path = os.path.join(DATA_DIR, "samsung_sp500_mother_2016_2026.csv")
    kb_path = os.path.join(DATA_DIR, "kb_sp500_mother_2009_2026.csv")
    fx_path = os.path.join(DATA_DIR, "bok_usdkrw_2009_2026.csv")

    r_sp = pd.Series(0.0, index=idx)
    if os.path.exists(kb_path) and os.path.exists(fx_path):
        kb_al = reconstruct_total_return_nav(pd.read_csv(kb_path, parse_dates=["date"]))
        fx_df = pd.read_csv(fx_path, parse_dates=["date"]).set_index("date").sort_index()
        fx_mkt = fx_df["usdkrw"].shift(-1).ffill().reindex(idx).ffill().bfill()
        fx_ret = fx_mkt.pct_change().fillna(0.0)
        kb_ret = kb_al["total_ret"].reindex(idx).fillna(0.0)
        r_sp = (1.0 + kb_ret) * (1.0 + fx_ret) - 1.0

    if os.path.exists(sam_path):
        sp_sam = pd.read_csv(sam_path, parse_dates=["date"]).set_index("date").sort_index()
        sam_r = sp_sam["total_ret"].reindex(idx)
        mask_sam = (idx >= sp_sam.index[1]) & sam_r.notna()
        r_sp.loc[mask_sam] = sam_r.loc[mask_sam]

    if sp_tiger_aligned is not None and len(sp_tiger_aligned) > 1:
        tig_r = sp_tiger_aligned["total_ret"].reindex(idx)
        mask_tig = (idx >= sp_tiger_aligned.index[1]) & tig_r.notna()
        r_sp.loc[mask_tig] = tig_r.loc[mask_tig]

    r_sp = r_sp.fillna(0.0)
    raw_px = (1.0 + r_sp).cumprod()
    anchor_dt = sp_tiger_aligned.index[-1]
    scale = float(sp_tiger_aligned["adj_close"].loc[anchor_dt]) / float(raw_px.loc[anchor_dt])
    px_sp = raw_px * scale
    nav_sp = sp_tiger_aligned["nav_close"].reindex(idx).ffill().fillna(px_sp)
    return r_sp, px_sp, nav_sp


def build_ndq_krw_series(ndq_tiger_aligned: pd.DataFrame, idx: pd.DatetimeIndex) -> tuple:
    """2009~2010.10 워밍업 + 2010.10~최신 100% 실제 TIGER 미국나스닥100 시계열 구성."""
    warm_path = os.path.join(DATA_DIR, "mirae_us_idx_warmup_2009_2010.csv")
    r_ndq = pd.Series(0.0, index=idx)
    ndq_first = ndq_tiger_aligned.index[1]
    if os.path.exists(warm_path):
        warm_us = reconstruct_total_return_nav(pd.read_csv(warm_path, parse_dates=["date"]))
        r_ndq.loc[idx < ndq_first] = warm_us["total_ret"].reindex(idx).fillna(0.0).loc[idx < ndq_first]
    r_ndq.loc[idx >= ndq_first] = ndq_tiger_aligned["total_ret"].reindex(idx).loc[idx >= ndq_first].fillna(0.0)
    r_ndq = r_ndq.fillna(0.0)

    raw_px = (1.0 + r_ndq).cumprod()
    anchor_dt = ndq_tiger_aligned.index[-1]
    scale = float(ndq_tiger_aligned["adj_close"].loc[anchor_dt]) / float(raw_px.loc[anchor_dt])
    px_ndq = raw_px * scale
    nav_ndq = ndq_tiger_aligned["nav_close"].reindex(idx).ffill().fillna(px_ndq)
    return r_ndq, px_ndq, nav_ndq


def compute_ma_state(close: pd.Series, ma_len: int, confirm_days: int = 3, brk: float = 0.01) -> pd.DataFrame:
    ma = close.rolling(ma_len).mean()
    disp = close / ma - 1.0
    above = (close > ma).astype(int)
    below = (close < ma).astype(int)
    ab_s = above.groupby((above != above.shift()).cumsum()).cumsum() * above
    bl_s = below.groupby((below != below.shift()).cumsum()).cumsum() * below

    sig = np.zeros(len(close), dtype=int)
    cur = 1 if (not np.isnan(ma.iloc[0]) and close.iloc[0] > ma.iloc[0]) else 0
    for i in range(len(close)):
        if np.isnan(ma.iloc[i]):
            sig[i] = 0
            continue
        if i > 0 and np.isnan(ma.iloc[i - 1]):
            cur = 1 if close.iloc[i] > ma.iloc[i] else 0
        up = (ab_s.iloc[i] >= confirm_days) or (disp.iloc[i] >= brk)
        dn = (bl_s.iloc[i] >= confirm_days) or (disp.iloc[i] <= -brk)
        if cur == 1 and dn:
            cur = 0
        elif cur == 0 and up:
            cur = 1
        sig[i] = cur

    return pd.DataFrame({
        "ma": ma,
        "disp": disp,
        "above_streak": ab_s,
        "below_streak": bl_s,
        "trend_on": sig,
    }, index=close.index)


def compute_rsi(close: pd.Series, period: int = 5) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_credit_bundle(cr_df: pd.DataFrame, idx: pd.DatetimeIndex, bt_idx: pd.DatetimeIndex) -> dict:
    """공시지연 lag=1 엄격 반영."""
    d = cr_df.set_index("date").sort_index()
    cr_lag = d["credit_kq_eok"].reindex(idx).ffill().shift(1)
    mc_lag = d["market_cap_eok"].reindex(idx).ffill().shift(1)
    ratio_lag = (cr_lag / mc_lag) * 100.0
    cr_ma20 = cr_lag.rolling(20).mean()
    rat_mean252 = ratio_lag.rolling(252).mean()
    rat_std252 = ratio_lag.rolling(252).std()
    rat_z252 = (ratio_lag - rat_mean252) / rat_std252.replace(0.0, np.nan)
    cr_delev = (cr_lag <= cr_ma20).fillna(False)

    ld = bt_idx[-1]
    cr_val = float(cr_lag.loc[ld])
    mc_val = float(mc_lag.loc[ld])
    rat_val = float(ratio_lag.loc[ld])
    ma20_val = float(cr_ma20.loc[ld])
    z_val = float(rat_z252.loc[ld]) if not np.isnan(rat_z252.loc[ld]) else 0.0
    is_delev = bool(cr_delev.loc[ld])
    is_overheat = bool(z_val > CONFIG["kr_credit_avoid_z"])
    raw_last_dt = d.dropna(subset=["credit_kq_eok"]).index[-1].strftime("%Y-%m-%d")

    return {
        "rat_z252": rat_z252,
        "cr_delev": cr_delev,
        "live": {
            "ref_date": raw_last_dt,
            "credit_jo": round(cr_val / 10000.0, 2),
            "mcap_jo": round(mc_val / 10000.0, 1),
            "ratio_pct": round(rat_val, 2),
            "z252": round(z_val, 2),
            "cr_vs_ma20_pct": round((cr_val / ma20_val - 1.0) * 100.0, 2) if ma20_val > 0 else 0.0,
            "is_delev": is_delev,
            "is_overheat": is_overheat,
            "status_text": (
                f"신용과열 경보 (Z={z_val:+.2f}>+1.5 · 월말 코스닥 진입 우회)"
                if is_overheat
                else (
                    "신용 감소·청산 구간 (신용≤MA20 · 코스닥 RSI<20 시 40% 스윙 허가)"
                    if is_delev
                    else "신용 확장 구간 (신용>MA20 · 코스닥 과매도 물타기 스윙 보류)"
                )
            ),
        },
    }


def compute_split_swing(
    px_s: pd.Series,
    bt_idx: pd.DatetimeIndex,
    rsi_len: int,
    ent1: float,
    ent2: float,
    ext_rsi: float,
    max_hold: int,
    entry_mask: pd.Series = None,
    label: str = "",
) -> dict:
    rsi_s = compute_rsi(px_s, rsi_len)
    n = len(bt_idx)
    frac = np.zeros(n)
    stage = np.zeros(n, dtype=int)
    days = np.zeros(n, dtype=int)
    reasons = []
    in_pos = False
    cur_f, cur_st, hd = 0.0, 0, 0
    for i, d in enumerate(bt_idx):
        rv = float(rsi_s.loc[d])
        ok = True if entry_mask is None else bool(entry_mask.loc[d])
        if not in_pos:
            if rv < ent1 and ok:
                in_pos = True
                hd = 0
                if rv < ent2:
                    cur_f, cur_st = 1.0, 2
                    rsn = f"{label} 극단 과매도 RSI({rsi_len})={rv:.1f}<{ent2:.0f} → 1·2차 동시 진입"
                else:
                    cur_f, cur_st = 0.5, 1
                    rsn = f"{label} 과매도 RSI({rsi_len})={rv:.1f}<{ent1:.0f} → 1차 분할 진입"
            elif rv < ent1 and not ok:
                cur_f, cur_st = 0.0, 0
                rsn = f"{label} RSI({rsi_len})={rv:.1f}<{ent1:.0f}이나 신용확장(신용>MA20) → 진입 보류"
            else:
                cur_f, cur_st = 0.0, 0
                rsn = f"대기 중 (RSI({rsi_len})={rv:.1f} · 진입 기준 <{ent1:.0f})"
        else:
            hd += 1
            if rv >= ext_rsi:
                in_pos, cur_f, cur_st, hd = False, 0.0, 0, 0
                rsn = f"{label} RSI({rsi_len})={rv:.1f}≥{ext_rsi:.0f} 반등 익절 청산"
            elif hd >= max_hold:
                in_pos, cur_f, cur_st, hd = False, 0.0, 0, 0
                rsn = f"{label} {max_hold}영업일 만기 자동 청산 (RSI={rv:.1f})"
            else:
                if cur_st == 1 and rv < ent2:
                    cur_f, cur_st = 1.0, 2
                    rsn = f"{label} 추가 급락 RSI({rsi_len})={rv:.1f}<{ent2:.0f} → 2차 증액 ({hd}/{max_hold}일)"
                else:
                    rsn = f"{label} 스윙 {cur_st}차 보유 중 ({hd}/{max_hold}일 · RSI={rv:.1f})"
        frac[i], stage[i], days[i] = cur_f, cur_st, hd
        reasons.append(rsn)

    ld = bt_idx[-1]
    return {
        "rsi_series": rsi_s,
        "frac": frac,
        "stage": stage,
        "days": days,
        "reasons": reasons,
        "live": {
            "rsi_len": rsi_len,
            "rsi": round(float(rsi_s.loc[ld]), 1),
            "ent1": ent1,
            "ent2": ent2,
            "exit": ext_rsi,
            "stage": int(stage[-1]),
            "frac": float(frac[-1]),
            "hold_days": int(days[-1]),
            "max_hold": max_hold,
            "remain_days": max(0, max_hold - int(days[-1])) if stage[-1] > 0 else 0,
            "status_text": reasons[-1],
        },
    }


def fmt_pct(v: float) -> str:
    return f"{int(round(v))}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"


def fmt_kr_label(wk2: float, wkq: float, wk2s: float, wkqs: float) -> str:
    p2, pq, p2s, pqs = round(wk2 * 100, 1), round(wkq * 100, 1), round(wk2s * 100, 1), round(wkqs * 100, 1)
    pc = round(max(0.0, 100.0 - p2 - pq - p2s - pqs), 1)
    parts = []
    if p2 >= 0.5:
        parts.append(f"KODEX 200 {fmt_pct(p2)}")
    if pq >= 0.5:
        parts.append(f"코스닥150 {fmt_pct(pq)}")
    if p2s >= 0.5:
        parts.append(f"KODEX인버스 {fmt_pct(p2s)}")
    if pqs >= 0.5:
        parts.append(f"코스닥인버스 {fmt_pct(pqs)}")
    if pc >= 0.5 or not parts:
        parts.append(f"KOFR {fmt_pct(pc)}")
    return " + ".join(parts)


def fmt_us_label(wsp: float, wndq: float) -> str:
    ps, pn = round(wsp * 100, 1), round(wndq * 100, 1)
    pc = round(max(0.0, 100.0 - ps - pn), 1)
    parts = []
    if ps >= 0.5:
        parts.append(f"S&P500 {fmt_pct(ps)}")
    if pn >= 0.5:
        parts.append(f"나스닥100 {fmt_pct(pn)}")
    if pc >= 0.5 or not parts:
        parts.append(f"KOFR {fmt_pct(pc)}")
    return " + ".join(parts)


def calc_period_metrics(eq_sub: pd.Series, ret_sub: pd.Series, rf_sub: pd.Series, w_sub: pd.Series, turn_sum: float, n_events: int) -> dict:
    yrs = (eq_sub.index[-1] - eq_sub.index[0]).days / 365.25
    cagr = (eq_sub.iloc[-1] / eq_sub.iloc[0]) ** (1.0 / yrs) - 1.0
    mdd = (eq_sub / eq_sub.cummax() - 1.0).min()
    vol = ret_sub.iloc[1:].std() * np.sqrt(252.0)
    ex = ret_sub.iloc[1:] - rf_sub.iloc[1:]
    ex_sharpe = (ex.mean() * 252.0) / (ex.std() * np.sqrt(252.0)) if ex.std() > 0 else 0.0
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {
        "bt_start": eq_sub.index[0].strftime("%Y-%m-%d"),
        "bt_end": eq_sub.index[-1].strftime("%Y-%m-%d"),
        "years": round(yrs, 2),
        "final_equity_man": round(float(eq_sub.iloc[-1]) / 1e4, 1),
        "cagr_pct": round(cagr * 100, 2),
        "mdd_pct": round(mdd * 100, 2),
        "vol_pct": round(vol * 100, 2),
        "ex_sharpe": round(ex_sharpe, 2),
        "calmar": round(calmar, 2),
        "avg_weight_pct": round(float(w_sub.mean()) * 100, 1),
        "ann_turnover": round(turn_sum / yrs, 2),
        "total_switches": int(n_events),
    }


def sub_cagr_mdd(ret_s: pd.Series, s_dt: str, e_dt: str) -> tuple:
    sub = ret_s.loc[s_dt:e_dt]
    if len(sub) < 20:
        return 0.0, 0.0
    eq = (1.0 + sub).cumprod()
    yrs = (sub.index[-1] - sub.index[0]).days / 365.25
    return round(((eq.iloc[-1] ** (1.0 / yrs)) - 1.0) * 100, 1), round(((eq / eq.cummax()) - 1.0).min() * 100, 1)


def next_month_end_bday(last_dt: pd.Timestamp) -> tuple:
    """다음 월말 영업일 및 D-영업일 계산."""
    cur_me = last_dt + pd.offsets.BMonthEnd(0)
    if cur_me <= last_dt:
        cur_me = (last_dt + pd.offsets.BDay(1)) + pd.offsets.BMonthEnd(0)
    bdays = len(pd.bdate_range(last_dt + pd.offsets.BDay(1), cur_me))
    return cur_me.strftime("%Y-%m-%d"), int(bdays)


def evaluate_portfolio(
    W_tot: np.ndarray,
    bt_idx: pd.DatetimeIndex,
    ret_pack: dict,
    tax_mode: str,
    events: list,
    sample_idx: np.ndarray,
) -> dict:
    """
    W_tot: (n, 6) = [k2, kq, sp, ndq, k2s, kqs], rest KOFR.
    tax_mode:
      - 'hybrid': 권장 실전 (한국 일반계좌: 국내주식 차익비과세·배당/인버스/KOFR 15.4% + 미국 절세계좌: 0%)
      - 'general': 전액 일반계좌 (미국 ETF 매도차익·인버스·KOFR 모두 15.4%)
      - 'taxfree': 전액 절세계좌 (한국·미국·KOFR 모두 0%)
    """
    n = len(bt_idx)
    fee = CONFIG["fee_oneway"]
    tax = CONFIG["tax_rate"]
    kr_b = CONFIG["kr_budget"]
    us_b = CONFIG["us_budget"]

    if tax_mode == "taxfree":
        r_k2 = ret_pack["k2_gr"]
        r_kq = ret_pack["kq_gr"]
        r_kf_kr = ret_pack["kf_gr"]
        r_kf_us = ret_pack["kf_gr"]
        tr_us = 0.0
        tr_inv = 0.0
    elif tax_mode == "hybrid":
        r_k2 = ret_pack["k2_at"]
        r_kq = ret_pack["kq_at"]
        r_kf_kr = ret_pack["kf_at"]
        r_kf_us = ret_pack["kf_gr"]
        tr_us = 0.0
        tr_inv = tax
    else:  # general
        r_k2 = ret_pack["k2_at"]
        r_kq = ret_pack["kq_at"]
        r_kf_kr = ret_pack["kf_at"]
        r_kf_us = ret_pack["kf_at"]
        tr_us = tax
        tr_inv = tax

    r_sp = ret_pack["sp_gr"]
    r_ndq = ret_pack["ndq_gr"]
    r_k2s = ret_pack["k2s_gr"]
    r_kqs = ret_pack["kqs_gr"]

    eq = np.zeros(n)
    eq[0] = 10_000_000.0
    rets = np.zeros(n)
    turn = np.zeros(n)

    px_t = np.ones(4)  # sp, ndq, k2s, kqs
    avg_t = np.zeros(4)
    tr_vec = np.array([tr_us, tr_us, tr_inv, tr_inv])
    r_tax_cols = np.column_stack([r_sp, r_ndq, r_k2s, r_kqs])

    pw = np.zeros(6)
    pw_ckr = kr_b
    pw_cus = us_b

    for i in range(n):
        if i > 0:
            px_t *= (1.0 + r_tax_cols[i])
            gross = (
                pw[0] * r_k2[i]
                + pw[1] * r_kq[i]
                + pw[2] * r_sp[i]
                + pw[3] * r_ndq[i]
                + pw[4] * r_k2s[i]
                + pw[5] * r_kqs[i]
                + pw_ckr * r_kf_kr[i]
                + pw_cus * r_kf_us[i]
            )
        else:
            gross = 0.0

        nw = np.clip(W_tot[i], 0.0, 1.0)
        nw_ckr = max(0.0, kr_b - (nw[0] + nw[1] + nw[4] + nw[5]))
        nw_cus = max(0.0, us_b - (nw[2] + nw[3]))

        td = 0.0
        if i > 0:
            for ti in range(4):
                ci = ti + 2
                if nw[ci] < pw[ci] and pw[ci] > 0 and avg_t[ti] > 0 and px_t[ti] > avg_t[ti]:
                    td += (pw[ci] - nw[ci]) * ((px_t[ti] - avg_t[ti]) / px_t[ti]) * tr_vec[ti]
                if nw[ci] > pw[ci]:
                    avg_t[ti] = ((pw[ci] * avg_t[ti]) + ((nw[ci] - pw[ci]) * px_t[ti])) / nw[ci] if pw[ci] > 0 else px_t[ti]
                elif nw[ci] == 0:
                    avg_t[ti] = 0.0
            t = 0.5 * (np.abs(nw - pw).sum() + abs(nw_ckr - pw_ckr) + abs(nw_cus - pw_cus))
        else:
            t = 0.0
            for ti in range(4):
                if nw[ti + 2] > 0:
                    avg_t[ti] = px_t[ti]

        turn[i] = t
        rets[i] = gross - t * fee - td
        if i > 0:
            eq[i] = eq[i - 1] * (1.0 + rets[i])
        pw, pw_ckr, pw_cus = nw, nw_ckr, nw_cus

    eq_s = pd.Series(eq, index=bt_idx)
    ret_s = pd.Series(rets, index=bt_idx)
    rf_s = pd.Series(ret_pack["kf_at"], index=bt_idx)
    w_s = pd.Series(W_tot.sum(axis=1), index=bt_idx)

    idx_2015_start = int(np.where(bt_idx >= pd.Timestamp(CONFIG["bt_15_start"]))[0][0])
    idx_2024_end = int(np.where(bt_idx <= pd.Timestamp(CONFIG["bt_mid_end"]))[0][-1])

    ev_14 = sum(1 for ev in events if ev["date"] <= CONFIG["bt_mid_end"])
    ev_15 = sum(1 for ev in events if CONFIG["bt_15_start"] <= ev["date"] <= CONFIG["bt_mid_end"])

    m_11_24 = calc_period_metrics(
        eq_s.iloc[:idx_2024_end + 1],
        ret_s.iloc[:idx_2024_end + 1],
        rf_s.iloc[:idx_2024_end + 1],
        w_s.iloc[:idx_2024_end + 1],
        float(turn[:idx_2024_end + 1].sum()),
        ev_14,
    )
    m_11_24["boxpi_cagr_pct"], m_11_24["boxpi_mdd_pct"] = sub_cagr_mdd(ret_s, "2011-01-03", "2016-12-31")
    m_11_24["post_cagr_pct"], m_11_24["post_mdd_pct"] = sub_cagr_mdd(ret_s, "2017-01-01", "2024-12-31")

    eq_15_24 = eq_s.iloc[idx_2015_start:idx_2024_end + 1] / eq_s.iloc[idx_2015_start] * 10_000_000.0
    m_15_24 = calc_period_metrics(
        eq_15_24,
        ret_s.iloc[idx_2015_start:idx_2024_end + 1],
        rf_s.iloc[idx_2015_start:idx_2024_end + 1],
        w_s.iloc[idx_2015_start:idx_2024_end + 1],
        float(turn[idx_2015_start + 1:idx_2024_end + 1].sum()),
        ev_15,
    )
    m_15_24["first5_cagr_pct"], m_15_24["first5_mdd_pct"] = sub_cagr_mdd(ret_s, "2015-01-02", "2019-12-31")
    m_15_24["last5_cagr_pct"], m_15_24["last5_mdd_pct"] = sub_cagr_mdd(ret_s, "2020-01-01", "2024-12-31")

    m_11_26 = calc_period_metrics(eq_s, ret_s, rf_s, w_s, float(turn.sum()), len(events))
    m_11_26["rally_cagr_pct"], m_11_26["rally_mdd_pct"] = sub_cagr_mdd(ret_s, "2025-01-01", bt_idx[-1].strftime("%Y-%m-%d"))

    dd_s = (eq_s / eq_s.cummax() - 1.0) * 100.0
    yearly = [
        {"year": int(yr), "ret_pct": round(float((1.0 + grp).prod() - 1.0) * 100.0, 1)}
        for yr, grp in ret_s.groupby(bt_idx.year)
    ]

    return {
        "metrics_11_24": m_11_24,
        "metrics_15_24": m_15_24,
        "metrics_11_26": m_11_26,
        "yearly": yearly,
        "series": {
            "strategy": [round(float(eq[j]) / 1e4, 1) for j in sample_idx],
            "dd_pct": [round(float(dd_s.iloc[j]), 2) for j in sample_idx],
        },
    }


def run_a1_engine(aligned: dict, cr_raw: pd.DataFrame) -> dict:
    idx = aligned["k200"].index.intersection(aligned["kq"].index).sort_values()
    bt_idx = idx[idx >= pd.Timestamp(CONFIG["bt_start"])]
    n = len(bt_idx)

    # 1. Build full 2009~latest series for all 4 assets + KOFR
    px_k2 = aligned["k200"]["adj_close"].loc[idx]
    px_kq = aligned["kq"]["adj_close"].loc[idx]
    r_sp_s, px_sp, nav_sp = build_sp500_krw_series(aligned["sp500"], idx)
    r_ndq_s, px_ndq, nav_ndq = build_ndq_krw_series(aligned["ndq"], idx)

    r_k2_gr_s = aligned["k200"]["total_ret"].loc[idx]
    r_kq_gr_s = aligned["kq"]["total_ret"].loc[idx]
    tax = CONFIG["tax_rate"]
    r_k2_at_s = (aligned["k200"]["total_ret"] - tax * aligned["k200"]["div_ret"]).loc[idx]
    r_kq_at_s = (aligned["kq"]["total_ret"] - tax * aligned["kq"]["div_ret"]).loc[idx]

    kofr_ret = aligned["kofr"]["total_ret"].reindex(idx)
    cd91_s = aligned["k200"]["cd91"].reindex(idx).replace(0.0, np.nan).ffill().bfill()
    kofr_ret = kofr_ret.fillna((1.0 + cd91_s / 100.0) ** (1.0 / 252.0) - 1.0)
    kofr_at = kofr_ret * (1.0 - tax)

    inv_drag = CONFIG["inv_drag_ann"] / 252.0
    r_k2s_gr = (-aligned["k200"]["price_ret"].loc[idx] + 0.5 * kofr_ret - inv_drag).clip(lower=-0.30).loc[bt_idx].values
    r_kqs_gr = (-aligned["kq"]["price_ret"].loc[idx] + 0.5 * kofr_ret - inv_drag).clip(lower=-0.30).loc[bt_idx].values

    # 2. Credit & Indicators (computed on full 2009~latest -> zero cold-start!)
    cr_bundle = compute_credit_bundle(cr_raw, idx, bt_idx)
    rat_z = cr_bundle["rat_z252"].loc[bt_idx].values

    m_k2 = px_k2.pct_change(CONFIG["kr_mom_days"])
    m_kq = px_kq.pct_change(CONFIG["kr_mom_days"])
    m_sp = px_sp.pct_change(CONFIG["kr_mom_days"])
    m_ndq = px_ndq.pct_change(CONFIG["kr_mom_days"])

    st_k2 = compute_ma_state(px_k2, CONFIG["kr_ma_len"], CONFIG["kr_confirm_days"], CONFIG["kr_breakout_pct"])
    st_kq = compute_ma_state(px_kq, CONFIG["kr_ma_len"], CONFIG["kr_confirm_days"], CONFIG["kr_breakout_pct"])

    sp_ma20 = px_sp.rolling(CONFIG["us_fast_ma"]).mean()
    sp_ma200 = px_sp.rolling(CONFIG["us_slow_ma"]).mean()
    sp_dma_on = (sp_ma20 > sp_ma200).astype(int)

    ndq_ma20 = px_ndq.rolling(CONFIG["us_fast_ma"]).mean()
    ndq_ma200 = px_ndq.rolling(CONFIG["us_slow_ma"]).mean()
    ndq_dma_on = (ndq_ma20 > ndq_ma200).astype(int)

    def calc_vol_kelly(rs: pd.Series):
        lm = ((rs - kofr_ret).expanding(min_periods=120).mean() * 252.0).clip(0.0, CONFIG["kr_kelly_mu_cap"])
        sm = ((rs - kofr_ret).rolling(CONFIG["kr_kelly_mu_win"]).mean() * 252.0).clip(0.0, CONFIG["kr_kelly_mu_cap"])
        mu = (0.50 * CONFIG["kr_kelly_prior"] + 0.25 * lm + 0.25 * sm).fillna(CONFIG["kr_kelly_prior"])
        vc = np.maximum(rs.rolling(CONFIG["vol_fast"]).std() * np.sqrt(252.0), rs.rolling(CONFIG["vol_slow"]).std() * np.sqrt(252.0))
        fs = (mu / (vc ** 2).replace(0.0, np.nan)).fillna(0.0)
        return mu, vc, fs

    mu_k2, vol_k2, fs_k2 = calc_vol_kelly(r_k2_gr_s)
    mu_kq, vol_kq, fs_kq = calc_vol_kelly(r_kq_gr_s)
    _, vol_sp, _ = calc_vol_kelly(r_sp_s)
    _, vol_ndq, _ = calc_vol_kelly(r_ndq_s)

    # 3. Three Split Swings (KOSDAQ Q4 RSI5, S&P500 RSI2, NASDAQ100 RSI2)
    sw_kq = compute_split_swing(
        px_kq, bt_idx,
        CONFIG["kr_swing_rsi_len"], CONFIG["kr_swing_ent1"], CONFIG["kr_swing_ent2"],
        CONFIG["kr_swing_exit"], CONFIG["kr_swing_max_hold"],
        entry_mask=cr_bundle["cr_delev"], label="코스닥150(청산)",
    )
    sw_sp = compute_split_swing(
        px_sp, bt_idx,
        CONFIG["us_swing_rsi_len"], CONFIG["us_swing_ent1"], CONFIG["us_swing_ent2"],
        CONFIG["us_swing_exit"], CONFIG["us_swing_max_hold"],
        entry_mask=None, label="S&P500",
    )
    sw_ndq = compute_split_swing(
        px_ndq, bt_idx,
        CONFIG["us_swing_rsi_len"], CONFIG["us_swing_ent1"], CONFIG["us_swing_ent2"],
        CONFIG["us_swing_exit"], CONFIG["us_swing_max_hold"],
        entry_mask=None, label="나스닥100",
    )

    # Month-end flags
    is_me = np.zeros(n, dtype=bool)
    is_me[0] = True
    for i in range(n - 1):
        if bt_idx[i].month != bt_idx[i + 1].month:
            is_me[i] = True
    if (bt_idx[-1] + pd.offsets.BDay(1)).month != bt_idx[-1].month:
        is_me[-1] = True

    # 4. Run Korea Block (100% scale inside KR account)
    W_kr = np.zeros((n, 4))  # [k2, kq, k2s, kqs]
    kr_reasons = []
    kr_events = []
    tr_a, tr_w = None, 0.0
    pk2, pkq, pk2s, pkqs, psw_kq = 0.0, 0.0, 0.0, 0.0, 0.0
    kr_state_meta = []

    for i in range(n):
        d = bt_idx[i]
        mk2, mkq = float(m_k2.loc[d]), float(m_kq.loc[d])
        on2, onq = int(st_k2.loc[d, "trend_on"]), int(st_kq.loc[d, "trend_on"])
        rz = float(rat_z[i]) if not np.isnan(rat_z[i]) else np.nan
        kq_blk = (not np.isnan(rz)) and (rz > CONFIG["kr_credit_avoid_z"])
        pa, pw = tr_a, tr_w
        tr_rsn = ""

        if is_me[i]:
            cands = []
            if not np.isnan(mk2) and mk2 > 0 and on2 == 1:
                cands.append((mk2, 0))
            if not np.isnan(mkq) and mkq > 0 and onq == 1 and (not kq_blk):
                cands.append((mkq, 1))
            cands.sort(reverse=True)
            na = cands[0][1] if cands else None
            if na != pa:
                if kq_blk and not np.isnan(mkq) and mkq > 0 and onq == 1:
                    tr_rsn = f"월말 코스닥 신용과열(Z={rz:+.2f}>1.5) 우회 → " + ("KODEX 200 선정" if na == 0 else "KOFR 대피")
                elif na == 0:
                    tr_rsn = "월말 모멘텀 1위 KODEX 200 선정"
                elif na == 1:
                    tr_rsn = "월말 모멘텀 1위 코스닥150 선정"
                else:
                    tr_rsn = "월말 국내 전 종목 추세이탈 → KOFR 대피"
        else:
            na = tr_a
            if tr_a == 0 and on2 == 0:
                na = None
                tr_rsn = "월중 KODEX 200 MA100 이탈 → KOFR 대피"
            elif tr_a == 1 and onq == 0:
                na = None
                tr_rsn = "월중 코스닥150 MA100 이탈 → KOFR 대피"

        if na is None:
            nw = 0.0
            rf = 0.0
        else:
            rf = float(fs_k2.loc[d]) if na == 0 else float(fs_kq.loc[d])
            tw = float(np.clip(rf, 0.0, 1.0))
            if na == pa and not is_me[i] and abs(tw - pw) < CONFIG["rebal_band"]:
                nw = pw
            else:
                nw = round(tw * 20) / 20.0
                if na == pa and abs(nw - pw) >= 0.01:
                    tr_rsn = f"켈리 비중 {'확대' if nw > pw else '축소'} ({int(pw*100)}%→{int(nw*100)}%, f*={rf:.2f})"
                if nw == 0.0:
                    na = None
                    tr_rsn = f"켈리 기대우위 소멸(f*={rf:.2f}) → KOFR 대피"

        wk2, wkq, wk2s, wkqs, sw_w = 0.0, 0.0, 0.0, 0.0, 0.0
        pair_mode = None
        if na == 0 and not np.isnan(mk2) and mk2 > 0 and onq == 0 and not np.isnan(mkq) and mkq < 0:
            lw = min(nw, CONFIG["kr_pair_long_cap"])
            sw = round(min(1.0 - lw, CONFIG["kr_pair_short_cap"] * min(1.0, nw / CONFIG["kr_pair_long_cap"])) * 20) / 20.0
            wk2, wkqs = lw, sw
            pair_mode = f"차별화 페어 (K200 {int(round(lw*100))}% 롱 + 코스닥인버스 {int(round(sw*100))}% 숏)"
        elif na == 1 and not np.isnan(mkq) and mkq > 0 and on2 == 0 and not np.isnan(mk2) and mk2 < 0:
            lw = min(nw, CONFIG["kr_pair_long_cap"])
            sw = round(min(1.0 - lw, CONFIG["kr_pair_short_cap"] * min(1.0, nw / CONFIG["kr_pair_long_cap"])) * 20) / 20.0
            wkq, wk2s = lw, sw
            pair_mode = f"차별화 페어 (코스닥 {int(round(lw*100))}% 롱 + KODEX인버스 {int(round(sw*100))}% 숏)"
        else:
            if na == 0:
                wk2 = nw
            elif na == 1:
                wkq = nw
            idle = max(0.0, 1.0 - wk2 - wkq)
            sw_w = min(idle, CONFIG["kr_swing_cap"] * float(sw_kq["frac"][i]))
            wkq += sw_w

        tr_chg = (na != pa) or (abs(nw - pw) >= 0.01)
        sw_chg = abs(sw_w - psw_kq) >= 0.01
        pr_chg = (abs(wk2s - pk2s) >= 0.01) or (abs(wkqs - pkqs) >= 0.01)

        if pr_chg:
            rsn = f"{tr_rsn + ' · ' if tr_chg and tr_rsn else ''}{pair_mode}" if pair_mode else f"{tr_rsn or '차별화 해소'} → 페어 인버스 청산"
        elif tr_chg and sw_chg:
            rsn = f"{tr_rsn or '추세 조정'} + {sw_kq['reasons'][i]}"
        elif tr_chg:
            rsn = tr_rsn or "추세 비중 조정"
        elif sw_chg:
            rsn = sw_kq["reasons"][i]
        else:
            rsn = f"유지 · {pair_mode}" if pair_mode else ("기존 포지션 유지" if sw_w == 0 else f"추세 유지 · {sw_kq['reasons'][i]}")

        W_kr[i] = [wk2, wkq, wk2s, wkqs]
        kr_reasons.append(rsn)
        kr_state_meta.append({"tr_asset": na, "tr_w": nw, "sw_w": sw_w, "pair_mode": pair_mode})

        if i > 0 and (abs(wk2 - pk2) >= 0.005 or abs(wkq - pkq) >= 0.005 or abs(wk2s - pk2s) >= 0.005 or abs(wkqs - pkqs) >= 0.005):
            kr_events.append({
                "date": d.strftime("%Y-%m-%d"),
                "region": "KR",
                "from": fmt_kr_label(pk2, pkq, pk2s, pkqs),
                "to": fmt_kr_label(wk2, wkq, wk2s, wkqs),
                "reason": rsn,
            })

        tr_a, tr_w = na, nw
        pk2, pkq, pk2s, pkqs, psw_kq = wk2, wkq, wk2s, wkqs, sw_w

    # 5. Run US Block (100% scale inside US account = 50% S&P500 sleeve + 50% NASDAQ100 sleeve)
    def run_us_sleeve(dma_on_s, vol_s, sw_bundle, label):
        W_sl = np.zeros(n)
        tr_hist = np.zeros(n)
        sw_hist = np.zeros(n)
        rsns = []
        prev_tr, prev_on, prev_sw = 0.0, 0, 0.0
        for i in range(n):
            d = bt_idx[i]
            on = int(dma_on_s.loc[d])
            vc = float(vol_s.loc[d]) if not np.isnan(vol_s.loc[d]) else 0.20
            tr_r = ""
            if on == 0:
                tr_w = 0.0
                if prev_on == 1:
                    tr_r = f"{label} 듀얼MA(20/200) 데드크로스 이탈 → 대피"
            else:
                tw = float(np.clip(CONFIG["us_vt_target"] / max(CONFIG["us_vol_floor"], vc), 0.0, 1.0))
                if prev_on == 1 and abs(tw - prev_tr) < CONFIG["rebal_band"]:
                    tr_w = prev_tr
                else:
                    tr_w = round(tw * 20) / 20.0
                    if prev_on == 0:
                        tr_r = f"{label} 듀얼MA(20/200) 골든크로스 진입 (VT22%→{int(tr_w*100)}%)"
                    elif abs(tr_w - prev_tr) >= 0.01:
                        tr_r = f"{label} VT22% 비중 {'확대' if tr_w > prev_tr else '축소'} ({int(prev_tr*100)}%→{int(tr_w*100)}%)"
            idle = max(0.0, 1.0 - tr_w)
            sw_w = min(idle, float(sw_bundle["frac"][i]))
            W_sl[i] = tr_w + sw_w
            tr_hist[i], sw_hist[i] = tr_w, sw_w

            tc = abs(tr_w - prev_tr) >= 0.01
            sc = abs(sw_w - prev_sw) >= 0.01
            if tc and sc:
                r = f"{tr_r} + {sw_bundle['reasons'][i]}"
            elif tc:
                r = tr_r or f"{label} 추세 비중 조정"
            elif sc:
                r = sw_bundle["reasons"][i]
            else:
                r = "기존 포지션 유지" if sw_w == 0 else f"추세 유지 · {sw_bundle['reasons'][i]}"
            rsns.append(r)
            prev_tr, prev_on, prev_sw = tr_w, on, sw_w
        return W_sl, tr_hist, sw_hist, rsns

    w_sp_sl, sp_tr_h, sp_sw_h, sp_rsns = run_us_sleeve(sp_dma_on, vol_sp, sw_sp, "S&P500")
    w_ndq_sl, ndq_tr_h, ndq_sw_h, ndq_rsns = run_us_sleeve(ndq_dma_on, vol_ndq, sw_ndq, "나스닥100")

    W_us = np.column_stack([0.50 * w_sp_sl, 0.50 * w_ndq_sl])  # inside US account (sum <= 1.0)
    us_events = []
    for i in range(1, n):
        if abs(W_us[i, 0] - W_us[i - 1, 0]) >= 0.005 or abs(W_us[i, 1] - W_us[i - 1, 1]) >= 0.005:
            parts = []
            if abs(W_us[i, 0] - W_us[i - 1, 0]) >= 0.005:
                parts.append(sp_rsns[i])
            if abs(W_us[i, 1] - W_us[i - 1, 1]) >= 0.005:
                parts.append(ndq_rsns[i])
            us_events.append({
                "date": bt_idx[i].strftime("%Y-%m-%d"),
                "region": "US",
                "from": fmt_us_label(W_us[i - 1, 0], W_us[i - 1, 1]),
                "to": fmt_us_label(W_us[i, 0], W_us[i, 1]),
                "reason": " / ".join(parts),
            })

    all_events = sorted(kr_events + us_events, key=lambda x: (x["date"], x["region"]))

    # 6. Combine Total A1 Portfolio Weights: 50% KR + 50% US -> (n, 6) = [k2, kq, sp, ndq, k2s, kqs]
    kr_b, us_b = CONFIG["kr_budget"], CONFIG["us_budget"]
    W_tot = np.column_stack([
        kr_b * W_kr[:, 0],
        kr_b * W_kr[:, 1],
        us_b * W_us[:, 0],
        us_b * W_us[:, 1],
        kr_b * W_kr[:, 2],
        kr_b * W_kr[:, 3],
    ])

    # Downsample chart points (weekly + key cutoffs + last day)
    idx_2015_start = int(np.where(bt_idx >= pd.Timestamp(CONFIG["bt_15_start"]))[0][0])
    idx_2024_end = int(np.where(bt_idx <= pd.Timestamp(CONFIG["bt_mid_end"]))[0][-1])
    sample_set = set(range(0, n, 5))
    sample_set.update([0, idx_2015_start, idx_2024_end, n - 1])
    sample_idx = np.array(sorted(sample_set), dtype=int)
    pos_2015 = int(np.where(sample_idx == idx_2015_start)[0][0])
    pos_2024 = int(np.where(sample_idx == idx_2024_end)[0][0])

    ret_pack = {
        "k2_gr": r_k2_gr_s.loc[bt_idx].values,
        "kq_gr": r_kq_gr_s.loc[bt_idx].values,
        "k2_at": r_k2_at_s.loc[bt_idx].values,
        "kq_at": r_kq_at_s.loc[bt_idx].values,
        "sp_gr": r_sp_s.loc[bt_idx].values,
        "ndq_gr": r_ndq_s.loc[bt_idx].values,
        "k2s_gr": r_k2s_gr,
        "kqs_gr": r_kqs_gr,
        "kf_gr": kofr_ret.loc[bt_idx].values,
        "kf_at": kofr_at.loc[bt_idx].values,
    }

    tax_views = {
        "hybrid": evaluate_portfolio(W_tot, bt_idx, ret_pack, "hybrid", all_events, sample_idx),
        "general": evaluate_portfolio(W_tot, bt_idx, ret_pack, "general", all_events, sample_idx),
        "taxfree": evaluate_portfolio(W_tot, bt_idx, ret_pack, "taxfree", all_events, sample_idx),
    }

    # Benchmarks (Buy & Hold for S&P500, NASDAQ100, KOSPI200, KOSDAQ150)
    def make_bh(r_arr):
        eq = np.zeros(n)
        eq[0] = 10_000_000.0
        for i in range(1, n):
            eq[i] = eq[i - 1] * (1.0 + r_arr[i])
        rs = pd.Series(r_arr, index=bt_idx)
        rs.iloc[0] = 0.0
        yrs_14 = (bt_idx[idx_2024_end] - bt_idx[0]).days / 365.25
        yrs_15 = (bt_idx[idx_2024_end] - bt_idx[idx_2015_start]).days / 365.25
        yrs_16 = (bt_idx[-1] - bt_idx[0]).days / 365.25
        eq_s = pd.Series(eq, index=bt_idx)
        dd_16 = round(float((eq_s / eq_s.cummax() - 1.0).min() * 100.0), 1)
        return {
            "series": [round(float(eq[j]) / 1e4, 1) for j in sample_idx],
            "cagr_11_24": round(((eq[idx_2024_end] / eq[0]) ** (1.0 / yrs_14) - 1.0) * 100.0, 2),
            "cagr_15_24": round(((eq[idx_2024_end] / eq[idx_2015_start]) ** (1.0 / yrs_15) - 1.0) * 100.0, 2),
            "cagr_11_26": round(((eq[-1] / eq[0]) ** (1.0 / yrs_16) - 1.0) * 100.0, 2),
            "mdd_11_26": dd_16,
            "yearly": [
                {"year": int(yr), "ret_pct": round(float((1.0 + grp).prod() - 1.0) * 100.0, 1)}
                for yr, grp in rs.groupby(bt_idx.year)
            ],
        }

    benchmarks = {
        "dates": [bt_idx[j].strftime("%Y-%m-%d") for j in sample_idx],
        "start_2015_pos": pos_2015,
        "end_2024_pos": pos_2024,
        "sp500": make_bh(ret_pack["sp_gr"]),
        "ndq": make_bh(ret_pack["ndq_gr"]),
        "k200": make_bh(ret_pack["k2_at"]),
        "kq": make_bh(ret_pack["kq_at"]),
    }

    # 7. Latest Day Live Signal & Action Summary
    ld = bt_idx[-1]
    prev_i = max(0, n - 2)

    kr_now = W_kr[-1]
    kr_prev = W_kr[prev_i]
    kr_changed = bool(np.max(np.abs(kr_now - kr_prev)) >= 0.005)
    kr_pos_str = fmt_kr_label(kr_now[0], kr_now[1], kr_now[2], kr_now[3])
    kr_prev_str = fmt_kr_label(kr_prev[0], kr_prev[1], kr_prev[2], kr_prev[3])

    us_now = W_us[-1]
    us_prev = W_us[prev_i]
    us_changed = bool(np.max(np.abs(us_now - us_prev)) >= 0.005)
    us_pos_str = fmt_us_label(us_now[0], us_now[1])
    us_prev_str = fmt_us_label(us_prev[0], us_prev[1])

    if kr_changed and us_changed:
        action_code = "ACTION_BOTH"
        action_title = "⚡ 한국 · 미국 두 계좌 모두 리밸런싱 필요"
        action_detail = f"한국: {kr_reasons[-1]} | 미국: {sp_rsns[-1] if abs(us_now[0]-us_prev[0])>=0.005 else ''} {ndq_rsns[-1] if abs(us_now[1]-us_prev[1])>=0.005 else ''}".strip()
    elif kr_changed:
        action_code = "ACTION_KR"
        action_title = f"⚡ 한국 계좌 액션: {kr_pos_str}"
        action_detail = kr_reasons[-1]
    elif us_changed:
        action_code = "ACTION_US"
        action_title = f"⚡ 미국 계좌 액션: {us_pos_str}"
        us_r_parts = []
        if abs(us_now[0] - us_prev[0]) >= 0.005:
            us_r_parts.append(sp_rsns[-1])
        if abs(us_now[1] - us_prev[1]) >= 0.005:
            us_r_parts.append(ndq_rsns[-1])
        action_detail = " / ".join(us_r_parts)
    else:
        action_code = "HOLD"
        action_title = "✅ 오늘 매매 없음 — 기존 포지션 유지 (HOLD)"
        action_detail = f"한국({kr_pos_str}) · 미국({us_pos_str}) 전일과 동일"

    next_me_dt, bdays_me = next_month_end_bday(ld)

    # Individual live asset cards
    def build_kr_asset_card(key, name, ticker, df_al, px_s, m_s, st_df, vol_s, fs_s, w_acct, sw_live=None):
        nav_c = float(df_al["nav_close"].loc[ld])
        day_r = float(df_al["total_ret"].loc[ld]) * 100.0
        ma_v = float(st_df["ma"].loc[ld])
        disp = float(st_df["disp"].loc[ld]) * 100.0
        on = bool(int(st_df["trend_on"].loc[ld]) == 1)
        m6 = float(m_s.loc[ld]) * 100.0
        vol = float(vol_s.loc[ld]) * 100.0
        fs = float(fs_s.loc[ld])
        return {
            "key": key,
            "name": name,
            "ticker": ticker,
            "region": "KR",
            "nav_close": round(nav_c, 0),
            "day_ret_pct": round(day_r, 2),
            "mom_6m_pct": round(m6, 1),
            "ma_label": f"MA{CONFIG['kr_ma_len']}",
            "disp_pct": round(disp, 1),
            "trend_on": on,
            "vol_pct": round(vol, 1),
            "sizing_label": "풀 켈리 f*",
            "sizing_val": f"{fs:.2f} (목표 {min(100, int(round(max(0.0, fs)*20)*5))}%)",
            "acct_weight_pct": round(w_acct * 100, 1),
            "total_weight_pct": round(w_acct * kr_b * 100, 1),
            "swing_live": sw_live,
        }

    def build_us_asset_card(key, name, ticker, nav_s, r_s, m_s, ma20_s, ma200_s, on_s, vol_s, tr_w, sw_w, w_acct, sw_live):
        nav_c = float(nav_s.loc[ld])
        day_r = float(r_s.loc[ld]) * 100.0
        m20, m200 = float(ma20_s.loc[ld]), float(ma200_s.loc[ld])
        disp = (m20 / m200 - 1.0) * 100.0 if m200 > 0 else 0.0
        on = bool(int(on_s.loc[ld]) == 1)
        m6 = float(m_s.loc[ld]) * 100.0
        vol = float(vol_s.loc[ld]) * 100.0
        vt_raw = float(np.clip(CONFIG["us_vt_target"] / max(CONFIG["us_vol_floor"], vol / 100.0), 0.0, 1.0)) * 100.0
        return {
            "key": key,
            "name": name,
            "ticker": ticker,
            "region": "US",
            "nav_close": round(nav_c, 0),
            "day_ret_pct": round(day_r, 2),
            "mom_6m_pct": round(m6, 1),
            "ma_label": "듀얼MA(20/200)",
            "disp_pct": round(disp, 1),
            "trend_on": on,
            "vol_pct": round(vol, 1),
            "sizing_label": "VT 22% 목표",
            "sizing_val": f"{vt_raw:.0f}% (추세 {int(round(tr_w*100))}% + 스윙 {int(round(sw_w*100))}%)",
            "acct_weight_pct": round(w_acct * 100, 1),
            "total_weight_pct": round(w_acct * us_b * 100, 1),
            "swing_live": sw_live,
        }

    kr_alloc = {
        "k200": round(float(kr_now[0]) * 100, 1),
        "kq": round(float(kr_now[1]) * 100, 1),
        "k200_inv": round(float(kr_now[2]) * 100, 1),
        "kq_inv": round(float(kr_now[3]) * 100, 1),
        "kofr": round(max(0.0, 100.0 - float(kr_now.sum()) * 100), 1),
    }
    kr_prev_alloc = {
        "k200": round(float(kr_prev[0]) * 100, 1),
        "kq": round(float(kr_prev[1]) * 100, 1),
        "k200_inv": round(float(kr_prev[2]) * 100, 1),
        "kq_inv": round(float(kr_prev[3]) * 100, 1),
        "kofr": round(max(0.0, 100.0 - float(kr_prev.sum()) * 100), 1),
    }
    us_alloc = {
        "sp500": round(float(us_now[0]) * 100, 1),
        "ndq": round(float(us_now[1]) * 100, 1),
        "kofr": round(max(0.0, 100.0 - float(us_now.sum()) * 100), 1),
    }
    us_prev_alloc = {
        "sp500": round(float(us_prev[0]) * 100, 1),
        "ndq": round(float(us_prev[1]) * 100, 1),
        "kofr": round(max(0.0, 100.0 - float(us_prev.sum()) * 100), 1),
    }

    now_kst = (dt.datetime.utcnow() + dt.timedelta(hours=9)).strftime("%Y-%m-%d %H:%M:%S KST")
    kofr_live_nav = round(float(aligned["kofr"]["nav_close"].iloc[-1]), 0)

    return {
        "generated_at_kst": now_kst,
        "as_of_date": ld.strftime("%Y-%m-%d"),
        "next_rebal_date": next_me_dt,
        "bdays_to_rebal": bdays_me,
        "action_code": action_code,
        "action_title": action_title,
        "action_detail": action_detail,
        "kr_account": {
            "changed": kr_changed,
            "pos_summary": kr_pos_str,
            "prev_summary": kr_prev_str,
            "reason": kr_reasons[-1],
            "pair_mode": kr_state_meta[-1]["pair_mode"],
            "alloc": kr_alloc,
            "prev_alloc": kr_prev_alloc,
        },
        "us_account": {
            "changed": us_changed,
            "pos_summary": us_pos_str,
            "prev_summary": us_prev_str,
            "reason": f"S&P500: {sp_rsns[-1]} · 나스닥100: {ndq_rsns[-1]}",
            "alloc": us_alloc,
            "prev_alloc": us_prev_alloc,
        },
        "kofr_nav": kofr_live_nav,
        "live_credit": cr_bundle["live"],
        "live_swings": {
            "kq": sw_kq["live"],
            "sp500": sw_sp["live"],
            "ndq": sw_ndq["live"],
        },
        "assets": [
            build_kr_asset_card("k200", "KODEX 200", "069500", aligned["k200"], px_k2, m_k2, st_k2, vol_k2, fs_k2, kr_now[0]),
            build_kr_asset_card("kq", "KODEX 코스닥150", "229200", aligned["kq"], px_kq, m_kq, st_kq, vol_kq, fs_kq, kr_now[1], sw_kq["live"]),
            build_us_asset_card("sp500", "TIGER 미국S&P500", "360750", nav_sp, r_sp_s, m_sp, sp_ma20, sp_ma200, sp_dma_on, vol_sp, sp_tr_h[-1], sp_sw_h[-1], us_now[0], sw_sp["live"]),
            build_us_asset_card("ndq", "TIGER 미국나스닥100", "133690", nav_ndq, r_ndq_s, m_ndq, ndq_ma20, ndq_ma200, ndq_dma_on, vol_ndq, ndq_tr_h[-1], ndq_sw_h[-1], us_now[1], sw_ndq["live"]),
        ],
        "tax_views": tax_views,
        "benchmarks": benchmarks,
        "recent_events": all_events[-40:][::-1],
    }


def build_a1_html(payload: dict) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>한·미 4대 지수 최적 전략 (A1) — 일간 시그널 대시보드</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {{ --bg:#f4f6fb; --card:#ffffff; --text:#111827; --muted:#6b7280; --border:#e5e7eb; --blue:#1d4ed8; --purple:#6d28d9; --green:#059669; --amber:#d97706; --red:#dc2626; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Malgun Gothic","Apple SD Gothic Neo",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    .wrap {{ max-width:1140px; margin:0 auto; padding:22px 16px 56px; }}
    .topbar {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:8px; margin-bottom:16px; }}
    .topbar h1 {{ margin:0; font-size:22px; font-weight:900; letter-spacing:-0.5px; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
    .badge-a1 {{ background:#111827; color:#fef08a; font-size:12px; font-weight:800; padding:3px 10px; border-radius:999px; letter-spacing:0; }}
    .topbar .meta {{ font-size:12.5px; color:var(--muted); }}

    .hero {{ border-radius:16px; padding:22px 24px; color:#fff; box-shadow:0 10px 26px rgba(15,23,42,0.14); margin-bottom:18px; }}
    .hero-hold {{ background:linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #0f766e 100%); }}
    .hero-action {{ background:linear-gradient(135deg, #991b1b 0%, #dc2626 55%, #d97706 100%); }}
    .hero-top {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
    .hero-tag {{ background:rgba(255,255,255,0.18); padding:4px 12px; border-radius:999px; font-size:12.5px; font-weight:700; }}
    .hero-badge {{ background:#fef08a; color:#854d0e; padding:5px 13px; border-radius:999px; font-size:12.5px; font-weight:800; }}
    .hero-main {{ font-size:26px; font-weight:900; margin:12px 0 6px; letter-spacing:-0.6px; }}
    .hero-sub {{ font-size:13.5px; opacity:0.94; display:flex; flex-wrap:wrap; gap:14px; margin-top:6px; }}
    .bar-stack {{ display:flex; height:12px; border-radius:999px; overflow:hidden; background:rgba(255,255,255,0.22); margin-top:14px; }}
    .bar-seg {{ height:100%; transition:width 0.3s; }}
    .bar-legend {{ display:flex; flex-wrap:wrap; gap:12px; font-size:12px; margin-top:7px; opacity:0.95; }}
    .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; vertical-align:middle; }}

    .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:18px 20px; box-shadow:0 1px 4px rgba(15,23,42,0.04); margin-bottom:18px; }}
    .action-card {{ border:2px solid #2563eb; box-shadow:0 4px 14px rgba(37,99,235,0.08); }}
    .action-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:14px; }}
    .cap-row {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
    .cap-box {{ display:flex; align-items:center; gap:6px; background:#f3f4f6; padding:6px 11px; border-radius:10px; }}
    .cap-box label {{ font-size:12px; font-weight:700; color:#374151; }}
    .cap-box input {{ width:96px; border:1px solid #d1d5db; border-radius:7px; padding:4px 7px; font-size:13.5px; font-weight:800; text-align:right; color:#111827; background:#fff; }}

    .acct-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(340px, 1fr)); gap:14px; }}
    .acct-panel {{ border:1px solid var(--border); border-radius:13px; padding:15px 16px; background:#fafbff; }}
    .acct-panel.kr {{ border-top:4px solid #2563eb; }}
    .acct-panel.us {{ border-top:4px solid #7c3aed; }}
    .acct-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:10px; }}
    .acct-title {{ font-size:16px; font-weight:900; }}
    .acct-sub {{ font-size:12px; color:var(--muted); margin-top:2px; }}
    .alloc-list {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(145px, 1fr)); gap:9px; margin-top:10px; }}
    .alloc-item {{ background:#fff; border:1px solid var(--border); border-radius:10px; padding:10px 11px; }}
    .alloc-item.active {{ background:#eff6ff; border-color:#93c5fd; }}
    .alloc-item.us-active {{ background:#f5f3ff; border-color:#c4b5fd; }}
    .alloc-item.inv-active {{ background:#fef2f2; border-color:#fca5a5; }}
    .alloc-name {{ font-size:12.5px; font-weight:800; color:#111827; }}
    .alloc-pct {{ font-size:22px; font-weight:900; margin:2px 0; }}
    .alloc-krw {{ font-size:12.5px; font-weight:800; color:#1d4ed8; }}
    .alloc-delta {{ font-size:11.5px; font-weight:700; margin-top:2px; }}

    .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:14px; margin-bottom:18px; }}
    .grid-3 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px; }}
    .asset-card {{ background:#fff; border:1px solid var(--border); border-radius:13px; padding:15px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.03); }}
    .card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:10px; }}
    .asset-title {{ font-size:16px; font-weight:800; }}
    .ticker {{ font-size:11.5px; font-weight:700; color:var(--muted); background:#f3f4f6; padding:2px 6px; border-radius:6px; margin-left:4px; }}
    .sub {{ font-size:12px; color:var(--muted); margin-top:2px; }}
    .badges {{ display:flex; gap:5px; flex-wrap:wrap; justify-content:flex-end; }}
    .pill {{ font-size:11px; font-weight:800; padding:3px 9px; border-radius:999px; white-space:nowrap; }}
    .pill-blue {{ background:#dbeafe; color:#1d4ed8; }}
    .pill-purple {{ background:#ede9fe; color:#6d28d9; }}
    .pill-green {{ background:#dcfce7; color:#15803d; }}
    .pill-red {{ background:#fee2e2; color:#b91c1c; }}
    .pill-amber {{ background:#fef3c7; color:#92400e; }}
    .pill-gray {{ background:#f3f4f6; color:#4b5563; }}

    .kpi-grid {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:7px; }}
    .kpi {{ background:#f9fafb; border-radius:9px; padding:8px 9px; }}
    .kpi-label {{ font-size:11px; color:var(--muted); }}
    .kpi-val {{ font-size:14.5px; font-weight:800; margin-top:2px; }}
    .pos {{ color:#dc2626; }}
    .neg {{ color:#2563eb; }}

    .monitor-box {{ background:linear-gradient(135deg, #faf5ff 0%, #ffffff 100%); border:1px solid #ddd6fe; border-radius:13px; padding:14px 16px; }}
    .rsi-bar-bg {{ height:8px; background:linear-gradient(90deg, #dc2626 0%, #f59e0b 20%, #e5e7eb 50%, #10b981 100%); border-radius:999px; position:relative; margin-top:8px; }}
    .rsi-marker {{ position:absolute; top:-4px; width:16px; height:16px; border-radius:50%; background:#111827; border:2.5px solid #fff; box-shadow:0 1px 4px rgba(0,0,0,0.4); transform:translateX(-50%); }}
    .rsi-scale {{ display:flex; justify-content:space-between; font-size:10.5px; color:var(--muted); margin-top:3px; }}

    .tax-bar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; background:#fff; border:1px solid var(--border); border-radius:13px; padding:12px 16px; margin-bottom:16px; }}
    .btn-row {{ display:flex; gap:6px; flex-wrap:wrap; }}
    .seg-btn {{ border:1px solid #d1d5db; background:#f9fafb; color:#374151; padding:6px 12px; border-radius:9px; font-size:12.5px; font-weight:700; cursor:pointer; transition:all 0.15s; }}
    .seg-btn:hover {{ background:#eff6ff; border-color:#93c5fd; }}
    .seg-btn.active {{ background:#1d4ed8; color:#fff; border-color:#1d4ed8; box-shadow:0 2px 6px rgba(29,78,216,0.25); }}

    .period-banner {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; padding-bottom:10px; margin-bottom:12px; border-bottom:2px solid #f3f4f6; }}
    .period-tag-14 {{ background:#fef3c7; color:#92400e; padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:800; }}
    .period-tag-15 {{ background:#d1fae5; color:#065f46; padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:800; }}
    .period-tag-16 {{ background:#dbeafe; color:#1e40af; padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:800; }}
    .kpi-strip {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:9px; margin-bottom:12px; }}
    .stat-card {{ background:#f9fafb; border:1px solid var(--border); border-radius:11px; padding:10px 12px; }}
    .stat-label {{ font-size:11.5px; color:var(--muted); font-weight:600; }}
    .stat-val {{ font-size:18px; font-weight:900; margin-top:2px; }}
    .stat-sub {{ font-size:11px; color:var(--muted); margin-top:2px; }}
    .chart-box {{ height:280px; position:relative; }}
    .chart-box-sm {{ height:155px; position:relative; margin-top:10px; }}

    h2 {{ font-size:16px; font-weight:800; margin:0 0 10px; }}
    .yr-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(112px, 1fr)); gap:8px; }}
    .yr-chip {{ border-radius:10px; padding:8px 7px; text-align:center; border:1px solid var(--border); background:#f9fafb; }}
    .yr-chip.boxpi-yr {{ border-color:#fcd34d; background:#fffbeb; }}
    .yr-chip.rally-yr {{ border-color:#93c5fd; background:#eff6ff; }}
    .yr-chip .y {{ font-size:11px; color:var(--muted); font-weight:700; }}
    .yr-chip .r {{ font-size:15.5px; font-weight:900; margin-top:2px; }}
    .yr-chip .bh-ref {{ font-size:10px; color:#6b7280; margin-top:4px; padding-top:4px; border-top:1px dashed #e5e7eb; line-height:1.35; }}

    table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
    th, td {{ padding:8px 7px; border-bottom:1px solid var(--border); text-align:left; }}
    th {{ font-size:11.5px; color:var(--muted); font-weight:700; background:#f9fafb; white-space:nowrap; }}
    .rules {{ font-size:13px; color:#374151; margin:0; padding-left:18px; }}
    .rules li {{ margin-bottom:6px; }}
    .foot {{ text-align:center; font-size:11.5px; color:var(--muted); margin-top:24px; }}
    @media (max-width:640px) {{ .hero-main {{ font-size:20px; }} .kpi-grid {{ grid-template-columns:repeat(2, 1fr); }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="topbar">
      <h1>🌏 한·미 4대 지수 최적 전략 <span class="badge-a1">A1 · 한 50 : 미 50</span></h1>
      <div class="meta">기준 거래일: <strong id="asOfDate">-</strong> (KOFIA 공식 종가) · 갱신: <span id="genAt">-</span></div>
    </div>

    <!-- Hero Signal Banner -->
    <div class="hero" id="heroBox">
      <div class="hero-top">
        <span class="hero-tag" id="heroTag">🇰🇷 한국 일반계좌 50% (페어60/40+신용) + 🇺🇸 미국 절세계좌 50% (S&amp;P·나스닥 반반)</span>
        <span class="hero-badge" id="heroBadge">-</span>
      </div>
      <div class="hero-main" id="heroMain">-</div>
      <div class="hero-sub" id="heroSub"></div>
      <div class="bar-stack" id="heroBar"></div>
      <div class="bar-legend" id="heroLegend"></div>
    </div>

    <!-- 오늘의 액션 & 두 계좌 투자금 계산기 -->
    <div class="card action-card">
      <div class="action-head">
        <div>
          <h2 style="margin:0;">⚡ 오늘의 액션 &amp; 두 계좌 매수 금액 계산기</h2>
          <div class="sub" id="actionDetailText">-</div>
        </div>
        <div class="cap-row">
          <div class="cap-box">
            <label for="krCapInput">🇰🇷 한국계좌 (만 원)</label>
            <input type="number" id="krCapInput" value="5000" min="0" step="100" />
          </div>
          <div class="cap-box">
            <label for="usCapInput">🇺🇸 미국계좌 (만 원)</label>
            <input type="number" id="usCapInput" value="5000" min="0" step="100" />
          </div>
        </div>
      </div>
      <div class="acct-grid" id="acctGrid"></div>
    </div>

    <!-- 4대 지수 실시간 추세·사이징 진단 -->
    <div class="grid-2" id="assetCards"></div>

    <!-- 코스닥 신용잔고 + 3종 단기 스윙 실시간 모니터 -->
    <div class="card">
      <div class="action-head" style="margin-bottom:10px;">
        <h2 style="margin:0;">📡 실시간 필터 모니터 — 코스닥 신용잔고 (FreeSIS lag=1) &amp; 3종 과매도 스윙</h2>
        <span class="pill pill-purple" id="creditStatusPill">-</span>
      </div>
      <div class="grid-3" id="monitorGrid"></div>
    </div>

    <!-- 세금 기준 토글 (전략은 A1 고정, 계좌 세금 기준만 비교) -->
    <div class="tax-bar">
      <div>
        <strong style="font-size:13.5px;">🧾 장기 백테스트 세금 기준 선택</strong>
        <div class="sub" id="taxDesc">-</div>
      </div>
      <div class="btn-row" id="taxBtns">
        <button class="seg-btn active" data-tax="hybrid">권장: 한국 일반 + 미국 절세</button>
        <button class="seg-btn" data-tax="general">전액 일반계좌 (15.4% 보수)</button>
        <button class="seg-btn" data-tax="taxfree">전액 절세계좌 (0%)</button>
      </div>
    </div>

    <!-- [검증 1] 2011 ~ 2024 -->
    <div class="card" style="border-top:4px solid #f59e0b;">
      <div class="period-banner">
        <h2 style="margin:0;">📊 [검증 1] 2011 ~ 2024 (14.0년 · 25~26 국내 폭등 제외)</h2>
        <span class="period-tag-14">박스피 6년 포함 스트레스 구간</span>
      </div>
      <div class="kpi-strip" id="kpi14"></div>
      <div class="chart-box"><canvas id="eqChart14"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart14"></canvas></div>
    </div>

    <!-- [검증 2] 2015 ~ 2024 -->
    <div class="card" style="border-top:4px solid #10b981;">
      <div class="period-banner">
        <h2 style="margin:0;">📊 [검증 2] 2015 ~ 2024 (10.0년 · 양 극단 제외)</h2>
        <span class="period-tag-15">정상 10년 검증 구간</span>
      </div>
      <div class="kpi-strip" id="kpi15"></div>
      <div class="chart-box"><canvas id="eqChart15"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart15"></canvas></div>
    </div>

    <!-- [검증 3] 2011 ~ 2026 -->
    <div class="card" style="border-top:4px solid #2563eb;">
      <div class="period-banner">
        <h2 style="margin:0;">📊 [검증 3] 2011 ~ 2026 (15.9년 · 전체 풀사이클)</h2>
        <span class="period-tag-16">2011.01 ~ 최신 거래일 전체</span>
      </div>
      <div class="kpi-strip" id="kpi16"></div>
      <div class="chart-box"><canvas id="eqChart16"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart16"></canvas></div>
    </div>

    <!-- 연도별 수익률 -->
    <div class="card">
      <h2>📅 A1 전략 연도별 세후 수익률 (2011 ~ 2026, 16년 전체) <span style="font-size:12px;color:#6b7280;font-weight:500;">하단 참고 = S&amp;P500 · 나스닥100 · 코스피200 B&amp;H · 노랑=박스피(11~16) · 파랑=최근(25~26)</span></h2>
      <div class="yr-grid" id="yrGrid"></div>
    </div>

    <!-- 최근 매매/리밸런싱 이력 -->
    <div class="card">
      <div class="action-head" style="margin-bottom:10px;">
        <h2 style="margin:0;">📜 최근 포지션 변경 이력 (최근 40건)</h2>
        <div class="btn-row" id="evBtns">
          <button class="seg-btn active" data-ev="ALL">전체</button>
          <button class="seg-btn" data-ev="KR">🇰🇷 한국 계좌</button>
          <button class="seg-btn" data-ev="US">🇺🇸 미국 계좌</button>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>날짜</th><th>계좌</th><th>이전 포지션</th><th>변경 포지션</th><th>변경 사유</th></tr>
          </thead>
          <tbody id="evTbody"></tbody>
        </table>
      </div>
    </div>

    <!-- 운용 규칙 요약 -->
    <div class="card">
      <h2>📘 A1 전략 핵심 운용 규칙</h2>
      <ul class="rules">
        <li><strong>계좌 50:50 독립 분리:</strong> 전체 자산을 <strong>한국 일반계좌 50%</strong>(국내주식 매매차익 비과세·종소세 제외)와 <strong>미국 절세계좌 50%</strong>(ISA·연금저축·IRP 과세이연)로 나눠 서로 간섭 없이 운용합니다.</li>
        <li><strong>🇰🇷 한국 계좌 (50%):</strong> 매월 말 6개월 모멘텀 &gt; 0% &amp; 일간 <code>MA100</code> ON인 지수 중 1위를 풀 켈리(1.0x) 비중으로 선정하고, 월중 <code>MA100</code> 이탈 시 즉시 <code>KOFR</code>로 대피합니다. 코스닥 신용잔고 과열(<code>Z252 &gt; +1.5</code>) 시 코스닥 진입을 우회하며, 차별화 장세(한쪽 ON·6M&gt;0% &amp; 반대쪽 OFF·6M&lt;0%)에는 <strong>60% 롱 + 40% 인버스 숏</strong> 페어를 가동합니다. 유휴현금은 신용 감소(<code>신용≤MA20</code>) &amp; <code>RSI(5)&lt;20</code> 시 최대 40% 단기 스윙합니다.</li>
        <li><strong>🇺🇸 미국 계좌 (50% = S&amp;P500 25% + 나스닥100 25%):</strong> <code>TIGER 미국S&amp;P500(360750)</code>과 <code>TIGER 미국나스닥100(133690)</code>을 각각 절반씩 독립 운용합니다. 각 지수 <code>듀얼MA(20/200)</code> ON일 때 변동성 타겟 <code>VT 22%</code> 비중(±10%p 밴드)을 유지하고, 유휴현금은 <code>RSI(2)&lt;15</code>(1차 50%) → <code>&lt;10</code>(2차 100%) 진입 후 <code>RSI(2)≥70</code> 또는 5영업일 만기 청산합니다.</li>
        <li><strong>자동 갱신 &amp; 알림:</strong> 매 평일 오전 08:40 KST 금융투자협회(KOFIA DIS · FreeSIS) 공식 종가 기준으로 자동 갱신되며, 한국 또는 미국 계좌의 포지션 변경이 발생한 날에만 <code>ntfy</code> 푸시 알림을 발송합니다.</li>
      </ul>
    </div>

    <div class="foot">데이터 출처: 금융투자협회 전자공시(KOFIA DIS) &amp; FreeSIS 공식 종가 · 편도 0.05% 거래비용 및 세법 반영 · 투자 판단의 최종 책임은 본인에게 있습니다.</div>
  </div>

  <script>
    const DATA = {payload_json};
    let selTax = "hybrid";
    let selEv = "ALL";
    let charts = {{}};

    const TAX_DESC = {{
      hybrid: "실전 권장: 한국 일반계좌(국내주식 차익 0%, 배당·인버스·KOFR 15.4%) + 미국 절세계좌(ISA·연금·IRP 0%) 적용",
      general: "가장 보수적 기준: 한국·미국 ETF 매도 실현차익 및 KOFR 이자 모두 일반계좌 15.4% 세금 원천징수 적용",
      taxfree: "전액 절세계좌 기준: 한국·미국·KOFR 모든 매매차익 및 배당 0% 과세이연 적용"
    }};

    function fmtSign(v, dec=1) {{ return (v >= 0 ? "+" : "") + v.toFixed(dec) + "%"; }}
    function fmtKrwMan(man) {{ return Math.round(man).toLocaleString("ko-KR") + "만 원"; }}
    function clsSign(v) {{ return v > 0 ? "pos" : (v < 0 ? "neg" : ""); }}

    function renderHero() {{
      document.getElementById("asOfDate").textContent = DATA.as_of_date;
      document.getElementById("genAt").textContent = DATA.generated_at_kst;
      const box = document.getElementById("heroBox");
      box.className = "hero " + (DATA.action_code === "HOLD" ? "hero-hold" : "hero-action");
      document.getElementById("heroBadge").textContent = DATA.action_code === "HOLD" ? "HOLD · 유지" : "⚡ 액션 발생";
      document.getElementById("heroMain").textContent = DATA.action_title;
      document.getElementById("heroSub").innerHTML = `
        <span>🇰🇷 한국(50%): <strong>${{DATA.kr_account.pos_summary}}</strong></span>
        <span>🇺🇸 미국(50%): <strong>${{DATA.us_account.pos_summary}}</strong></span>
        <span>📅 한국 월말 리밸런싱: <strong>${{DATA.next_rebal_date}} (D-${{DATA.bdays_to_rebal}})</strong></span>
      `;

      const ka = DATA.kr_account.alloc;
      const ua = DATA.us_account.alloc;
      const segs = [
        {{ label: "KODEX 200", pct: ka.k200 * 0.5, color: "#60a5fa" }},
        {{ label: "코스닥150", pct: ka.kq * 0.5, color: "#34d399" }},
        {{ label: "국내 인버스", pct: (ka.k200_inv + ka.kq_inv) * 0.5, color: "#f87171" }},
        {{ label: "S&P 500", pct: ua.sp500 * 0.5, color: "#c084fc" }},
        {{ label: "나스닥 100", pct: ua.ndq * 0.5, color: "#fbbf24" }},
        {{ label: "KOFR 현금", pct: (ka.kofr + ua.kofr) * 0.5, color: "rgba(255,255,255,0.45)" }},
      ].filter(x => x.pct >= 0.25);

      document.getElementById("heroBar").innerHTML = segs.map(x => `<div class="bar-seg" style="width:${{x.pct.toFixed(1)}}%;background:${{x.color}};" title="${{x.label}} ${{x.pct.toFixed(1)}}%"></div>`).join("");
      document.getElementById("heroLegend").innerHTML = segs.map(x => `<span><span class="dot" style="background:${{x.color}};"></span>${{x.label}} <strong>${{x.pct.toFixed(1)}}%</strong></span>`).join("");
    }}

    function renderCalculator() {{
      const krCap = Math.max(0, Number(document.getElementById("krCapInput").value) || 0);
      const usCap = Math.max(0, Number(document.getElementById("usCapInput").value) || 0);
      document.getElementById("actionDetailText").textContent = DATA.action_detail;

      const ka = DATA.kr_account.alloc, kp = DATA.kr_account.prev_alloc;
      const ua = DATA.us_account.alloc, up = DATA.us_account.prev_alloc;

      const krItems = [
        {{ name: "KODEX 200 (069500)", now: ka.k200, prev: kp.k200, cls: "active" }},
        {{ name: "KODEX 코스닥150 (229200)", now: ka.kq, prev: kp.kq, cls: "active" }},
        {{ name: "KODEX 인버스 (114800)", now: ka.k200_inv, prev: kp.k200_inv, cls: "inv-active", hideZero: true }},
        {{ name: "코스닥150인버스 (251340)", now: ka.kq_inv, prev: kp.kq_inv, cls: "inv-active", hideZero: true }},
        {{ name: "KODEX KOFR (423160)", now: ka.kofr, prev: kp.kofr, cls: "" }},
      ].filter(it => !it.hideZero || it.now > 0 || it.prev > 0);

      const usItems = [
        {{ name: "TIGER 미국S&P500 (360750)", now: ua.sp500, prev: up.sp500, cls: "us-active" }},
        {{ name: "TIGER 미국나스닥100 (133690)", now: ua.ndq, prev: up.ndq, cls: "us-active" }},
        {{ name: "KOFR / 계좌현금 (423160)", now: ua.kofr, prev: up.kofr, cls: "" }},
      ];

      function renderItems(items, cap) {{
        return items.map(it => {{
          const d = Math.round((it.now - it.prev) * 10) / 10;
          const dTxt = Math.abs(d) < 0.1 ? "전일 동일 유지" : (d > 0 ? `▲ +${{d.toFixed(1)}}%p 매수` : `▼ ${{d.toFixed(1)}}%p 매도`);
          const dCls = Math.abs(d) < 0.1 ? "sub" : (d > 0 ? "pos" : "neg");
          const activeCls = it.now > 0 ? it.cls : "";
          return `
            <div class="alloc-item ${{activeCls}}">
              <div class="alloc-name">${{it.name}}</div>
              <div class="alloc-pct">${{it.now.toFixed(1)}}%</div>
              <div class="alloc-krw">${{fmtKrwMan(cap * it.now / 100)}}</div>
              <div class="alloc-delta ${{dCls}}">${{dTxt}}</div>
            </div>
          `;
        }}).join("");
      }}

      document.getElementById("acctGrid").innerHTML = `
        <div class="acct-panel kr">
          <div class="acct-head">
            <div>
              <div class="acct-title">🇰🇷 한국 일반계좌 <span style="font-size:12px;color:#2563eb;">(국내주식 매매차익 비과세)</span></div>
              <div class="acct-sub">${{DATA.kr_account.reason}}</div>
            </div>
            <span class="pill ${{DATA.kr_account.changed ? 'pill-red' : 'pill-green'}}">${{DATA.kr_account.changed ? '변경 발생' : '유지'}}</span>
          </div>
          <div class="alloc-list">${{renderItems(krItems, krCap)}}</div>
        </div>
        <div class="acct-panel us">
          <div class="acct-head">
            <div>
              <div class="acct-title">🇺🇸 미국 절세계좌 <span style="font-size:12px;color:#7c3aed;">(ISA · 연금저축 · IRP 권장)</span></div>
              <div class="acct-sub">${{DATA.us_account.reason}}</div>
            </div>
            <span class="pill ${{DATA.us_account.changed ? 'pill-red' : 'pill-green'}}">${{DATA.us_account.changed ? '변경 발생' : '유지'}}</span>
          </div>
          <div class="alloc-list">${{renderItems(usItems, usCap)}}</div>
        </div>
      `;
    }}

    function renderAssetCards() {{
      document.getElementById("assetCards").innerHTML = DATA.assets.map(a => `
        <div class="asset-card">
          <div class="card-head">
            <div>
              <div class="asset-title">${{a.region === "KR" ? "🇰🇷" : "🇺🇸"}} ${{a.name}} <span class="ticker">${{a.ticker}}</span></div>
              <div class="sub">종가 ${{Math.round(a.nav_close).toLocaleString("ko-KR")}}원 (<span class="${{clsSign(a.day_ret_pct)}}">${{fmtSign(a.day_ret_pct, 2)}}</span>) · 전체 포트폴리오 내 <strong>${{a.total_weight_pct.toFixed(1)}}%</strong></div>
            </div>
            <div class="badges">
              <span class="pill ${{a.trend_on ? 'pill-green' : 'pill-red'}}">${{a.ma_label}} ${{a.trend_on ? 'ON' : 'OFF'}}</span>
              <span class="pill ${{a.acct_weight_pct > 0 ? (a.region === 'KR' ? 'pill-blue' : 'pill-purple') : 'pill-gray'}}">계좌내 ${{a.acct_weight_pct.toFixed(1)}}%</span>
            </div>
          </div>
          <div class="kpi-grid">
            <div class="kpi"><div class="kpi-label">6개월 모멘텀</div><div class="kpi-val ${{clsSign(a.mom_6m_pct)}}">${{fmtSign(a.mom_6m_pct)}}</div></div>
            <div class="kpi"><div class="kpi-label">${{a.ma_label}} 이격</div><div class="kpi-val ${{clsSign(a.disp_pct)}}">${{fmtSign(a.disp_pct)}}</div></div>
            <div class="kpi"><div class="kpi-label">보수 변동성</div><div class="kpi-val">${{a.vol_pct.toFixed(1)}}%</div></div>
            <div class="kpi" style="grid-column:span 3;"><div class="kpi-label">${{a.sizing_label}}</div><div class="kpi-val" style="font-size:13.5px;">${{a.sizing_val}}</div></div>
          </div>
        </div>
      `).join("");
    }}

    function renderMonitors() {{
      const c = DATA.live_credit;
      const pill = document.getElementById("creditStatusPill");
      pill.textContent = c.is_overheat ? "🔥 신용과열 우회" : (c.is_delev ? "청산 진행 (신용≤MA20)" : "신용 확장 (신용>MA20)");
      pill.className = "pill " + (c.is_overheat ? "pill-red" : (c.is_delev ? "pill-green" : "pill-amber"));

      const swKq = DATA.live_swings.kq;
      const swSp = DATA.live_swings.sp500;
      const swNq = DATA.live_swings.ndq;

      function swingCard(title, badge, sw, extraLine) {{
        const pos = Math.max(2, Math.min(98, sw.rsi));
        const stPill = sw.stage > 0 ? `<span class="pill pill-red">${{sw.stage}}차 보유 (${{sw.hold_days}}/${{sw.max_hold}}일)</span>` : `<span class="pill pill-gray">대기</span>`;
        return `
          <div class="monitor-box">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
              <strong style="font-size:13.5px;">${{title}}</strong>
              ${{stPill}}
            </div>
            <div class="sub" style="margin-top:4px;">${{badge}} · 현재 <strong>RSI(${{sw.rsi_len}}) = ${{sw.rsi.toFixed(1)}}</strong></div>
            <div class="rsi-bar-bg"><div class="rsi-marker" style="left:${{pos}}%;"></div></div>
            <div class="rsi-scale"><span>0</span><span>진입 &lt;${{sw.ent1}}</span><span>익절 ≥${{sw.exit}}</span><span>100</span></div>
            <div class="sub" style="margin-top:6px;color:#374151;">${{sw.status_text}}</div>
            ${{extraLine ? `<div class="sub" style="margin-top:4px;border-top:1px dashed #e5e7eb;padding-top:4px;">${{extraLine}}</div>` : ""}}
          </div>
        `;
      }}

      const crLine = `FreeSIS(${{c.ref_date}}): 신용 <strong>${{c.credit_jo.toFixed(2)}}조</strong> (시총대비 ${{c.ratio_pct.toFixed(2)}}%, Z252=<strong>${{c.z252 >= 0 ? '+' : ''}}${{c.z252.toFixed(2)}}</strong>, MA20대비 ${{fmtSign(c.cr_vs_ma20_pct, 2)}})`;
      document.getElementById("monitorGrid").innerHTML =
        swingCard("🇰🇷 코스닥150 청산 스윙 (최대 40%)", "신용≤MA20 조건부", swKq, crLine) +
        swingCard("🇺🇸 S&P 500 단기 스윙 (유휴 100%)", "1차 <15 · 2차 <10", swSp, "S&P500 슬리브 유휴현금 활용 (5영업일 만기)") +
        swingCard("🇺🇸 나스닥 100 단기 스윙 (유휴 100%)", "1차 <15 · 2차 <10", swNq, "나스닥100 슬리브 유휴현금 활용 (5영업일 만기)");
    }}

    function renderKpiStrip(elId, m, extraTitle, extraVal) {{
      document.getElementById(elId).innerHTML = `
        <div class="stat-card"><div class="stat-label">연평균 CAGR</div><div class="stat-val pos">${{fmtSign(m.cagr_pct, 2)}}</div><div class="stat-sub">${{m.years}}년 (${{m.final_equity_man.toLocaleString("ko-KR")}}만 원)</div></div>
        <div class="stat-card"><div class="stat-label">최대낙폭 MDD</div><div class="stat-val neg">${{m.mdd_pct.toFixed(1)}}%</div><div class="stat-sub">연 변동성 ${{m.vol_pct.toFixed(1)}}%</div></div>
        <div class="stat-card"><div class="stat-label">초과 샤프 / 칼마</div><div class="stat-val">${{m.ex_sharpe.toFixed(2)}} / ${{m.calmar.toFixed(2)}}</div><div class="stat-sub">KOFR 대비 위험조정수익</div></div>
        <div class="stat-card"><div class="stat-label">평균 주식비중</div><div class="stat-val">${{m.avg_weight_pct.toFixed(1)}}%</div><div class="stat-sub">연 회전율 ${{m.ann_turnover.toFixed(1)}}x</div></div>
        <div class="stat-card"><div class="stat-label">${{extraTitle}}</div><div class="stat-val" style="font-size:16px;">${{extraVal}}</div><div class="stat-sub">총 변경 ${{m.total_switches}}회</div></div>
      `;
    }}

    function rebase1000(arr) {{
      const b = arr[0] || 1000;
      return arr.map(v => Math.round((v / b) * 10000) / 10);
    }}
    function ddFromEq(arr) {{
      let pk = arr[0] || 1000;
      return arr.map(v => {{
        if (v > pk) pk = v;
        return Math.round(((v / pk) - 1) * 10000) / 100;
      }});
    }}

    function buildChartPair(eqId, ddId, dates, stEq, stDd, spEq, nqEq, k2Eq, m, spCagr, nqCagr, k2Cagr) {{
      if (charts[eqId]) charts[eqId].destroy();
      if (charts[ddId]) charts[ddId].destroy();
      charts[eqId] = new Chart(document.getElementById(eqId), {{
        type: "line",
        data: {{
          labels: dates,
          datasets: [
            {{ label: `★ A1 전략 (${{fmtSign(m.cagr_pct, 2)}} / MDD ${{m.mdd_pct.toFixed(1)}}%)`, data: stEq, borderColor: "#1d4ed8", backgroundColor: "rgba(29,78,216,0.08)", borderWidth: 2.8, pointRadius: 0, fill: true, tension: 0.08 }},
            {{ label: `S&P 500 B&H (${{fmtSign(spCagr, 2)}})`, data: spEq, borderColor: "#9333ea", borderWidth: 1.5, borderDash: [5, 4], pointRadius: 0 }},
            {{ label: `나스닥100 B&H (${{fmtSign(nqCagr, 2)}})`, data: nqEq, borderColor: "#f59e0b", borderWidth: 1.4, borderDash: [3, 3], pointRadius: 0 }},
            {{ label: `코스피200 B&H (${{fmtSign(k2Cagr, 2)}})`, data: k2Eq, borderColor: "#9ca3af", borderWidth: 1.3, borderDash: [2, 3], pointRadius: 0 }},
          ]
        }},
        options: {{
          responsive: true, maintainAspectRatio: false,
          interaction: {{ mode: "index", intersect: false }},
          plugins: {{ legend: {{ position: "top", labels: {{ boxWidth: 12, font: {{ size: 11.5 }} }} }} }},
          scales: {{
            x: {{ ticks: {{ maxTicksLimit: 9, font: {{ size: 11 }} }} }},
            y: {{ title: {{ display: true, text: "자산 추이 (1,000만 원 기준)", font: {{ size: 11 }} }}, ticks: {{ font: {{ size: 11 }} }} }}
          }}
        }}
      }});
      charts[ddId] = new Chart(document.getElementById(ddId), {{
        type: "line",
        data: {{
          labels: dates,
          datasets: [
            {{ label: `A1 낙폭 (MDD ${{m.mdd_pct.toFixed(1)}}%)`, data: stDd, borderColor: "#1d4ed8", backgroundColor: "rgba(29,78,216,0.16)", borderWidth: 1.8, pointRadius: 0, fill: true }},
            {{ label: "S&P 500 B&H 낙폭", data: ddFromEq(spEq), borderColor: "#9333ea", borderWidth: 1.1, borderDash: [4, 4], pointRadius: 0 }},
          ]
        }},
        options: {{
          responsive: true, maintainAspectRatio: false,
          interaction: {{ mode: "index", intersect: false }},
          plugins: {{ legend: {{ position: "top", labels: {{ boxWidth: 12, font: {{ size: 11 }} }} }} }},
          scales: {{
            x: {{ ticks: {{ maxTicksLimit: 9, font: {{ size: 10.5 }} }} }},
            y: {{ max: 0, ticks: {{ callback: v => v + "%", font: {{ size: 10.5 }} }} }}
          }}
        }}
      }});
    }}

    function renderBacktests() {{
      const tv = DATA.tax_views[selTax];
      const bm = DATA.benchmarks;
      document.getElementById("taxDesc").textContent = TAX_DESC[selTax];
      document.querySelectorAll("#taxBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.tax === selTax));

      renderKpiStrip("kpi14", tv.metrics_11_24, "박스피(11~16) / 17~24", `${{fmtSign(tv.metrics_11_24.boxpi_cagr_pct)}} / ${{fmtSign(tv.metrics_11_24.post_cagr_pct)}}`);
      renderKpiStrip("kpi15", tv.metrics_15_24, "전반(15~19) / 후반(20~24)", `${{fmtSign(tv.metrics_15_24.first5_cagr_pct)}} / ${{fmtSign(tv.metrics_15_24.last5_cagr_pct)}}`);
      renderKpiStrip("kpi16", tv.metrics_11_26, "최근 25~26 CAGR", `${{fmtSign(tv.metrics_11_26.rally_cagr_pct)}} (MDD ${{tv.metrics_11_26.rally_mdd_pct.toFixed(1)}}%)`);

      const s15 = bm.start_2015_pos;
      const cut = bm.end_2024_pos + 1;

      buildChartPair(
        "eqChart14", "ddChart14", bm.dates.slice(0, cut),
        tv.series.strategy.slice(0, cut), tv.series.dd_pct.slice(0, cut),
        bm.sp500.series.slice(0, cut), bm.ndq.series.slice(0, cut), bm.k200.series.slice(0, cut),
        tv.metrics_11_24, bm.sp500.cagr_11_24, bm.ndq.cagr_11_24, bm.k200.cagr_11_24
      );

      const st15 = rebase1000(tv.series.strategy.slice(s15, cut));
      buildChartPair(
        "eqChart15", "ddChart15", bm.dates.slice(s15, cut),
        st15, ddFromEq(st15),
        rebase1000(bm.sp500.series.slice(s15, cut)), rebase1000(bm.ndq.series.slice(s15, cut)), rebase1000(bm.k200.series.slice(s15, cut)),
        tv.metrics_15_24, bm.sp500.cagr_15_24, bm.ndq.cagr_15_24, bm.k200.cagr_15_24
      );

      buildChartPair(
        "eqChart16", "ddChart16", bm.dates,
        tv.series.strategy, tv.series.dd_pct,
        bm.sp500.series, bm.ndq.series, bm.k200.series,
        tv.metrics_11_26, bm.sp500.cagr_11_26, bm.ndq.cagr_11_26, bm.k200.cagr_11_26
      );

      const spMap = Object.fromEntries(bm.sp500.yearly.map(x => [x.year, x.ret_pct]));
      const nqMap = Object.fromEntries(bm.ndq.yearly.map(x => [x.year, x.ret_pct]));
      const k2Map = Object.fromEntries(bm.k200.yearly.map(x => [x.year, x.ret_pct]));
      document.getElementById("yrGrid").innerHTML = tv.yearly.map(y => {{
        const cls = y.year <= 2016 ? "boxpi-yr" : (y.year >= 2025 ? "rally-yr" : "");
        return `
          <div class="yr-chip ${{cls}}">
            <div class="y">${{y.year}}년</div>
            <div class="r ${{clsSign(y.ret_pct)}}">${{fmtSign(y.ret_pct)}}</div>
            <div class="bh-ref">
              S&amp;P ${{fmtSign(spMap[y.year] ?? 0)}}<br/>
              NDQ ${{fmtSign(nqMap[y.year] ?? 0)}}<br/>
              K200 ${{fmtSign(k2Map[y.year] ?? 0)}}
            </div>
          </div>
        `;
      }}).join("");
    }}

    function renderEvents() {{
      document.querySelectorAll("#evBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.ev === selEv));
      const rows = DATA.recent_events.filter(e => selEv === "ALL" || e.region === selEv);
      document.getElementById("evTbody").innerHTML = rows.map(e => `
        <tr>
          <td style="white-space:nowrap;font-weight:700;">${{e.date}}</td>
          <td><span class="pill ${{e.region === 'KR' ? 'pill-blue' : 'pill-purple'}}">${{e.region === 'KR' ? '🇰🇷 한국' : '🇺🇸 미국'}}</span></td>
          <td style="color:#6b7280;">${{e.from}}</td>
          <td style="font-weight:800;">${{e.to}}</td>
          <td>${{e.reason}}</td>
        </tr>
      `).join("");
    }}

    document.querySelectorAll("#taxBtns .seg-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{ selTax = btn.dataset.tax; renderBacktests(); }});
    }});
    document.querySelectorAll("#evBtns .seg-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{ selEv = btn.dataset.ev; renderEvents(); }});
    }});
    document.getElementById("krCapInput").addEventListener("input", renderCalculator);
    document.getElementById("usCapInput").addEventListener("input", renderCalculator);

    renderHero();
    renderCalculator();
    renderAssetCards();
    renderMonitors();
    renderBacktests();
    renderEvents();
  </script>
</body>
</html>
"""


def send_ntfy_notification(payload: dict):
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        print("[알림] NTFY_TOPIC 환경변수가 없어 푸시 발송을 건너뜁니다.")
        return

    force_send = os.environ.get("NTFY_FORCE_SEND", "false").lower() in ("1", "true", "yes")
    now_kst = dt.datetime.utcnow() + dt.timedelta(hours=9)
    is_monday = (now_kst.weekday() == 0)
    is_signal = (payload["action_code"] != "HOLD")
    is_rebal_eve = (payload["bdays_to_rebal"] == 1)

    if not (is_signal or is_rebal_eve or is_monday or force_send):
        print("[알림] 한·미 A1 오늘 매매 없음(HOLD) -> 푸시 생략")
        return

    dashboard_url = "https://bokseop.github.io/kr-index-momentum-signal/"
    if is_signal:
        priority = 4
        tags = ["rotating_light", "earth_asia"]
        title = f"[A1 매매 시그널] {payload['action_title']}"
    elif force_send:
        priority = 3
        tags = ["white_check_mark", "earth_asia"]
        title = "[A1 한·미 통합 대시보드] 정상 갱신 완료"
    elif is_rebal_eve:
        priority = 3
        tags = ["calendar", "earth_asia"]
        title = f"[월말 D-1] 내일({payload['next_rebal_date']}) 한국 계좌 정기 리밸런싱 예정"
    else:
        priority = 2
        tags = ["bar_chart"]
        title = "[주간 리포트] 한·미 A1 전략 정상 감시 중"

    amap = {a["key"]: a for a in payload["assets"]}
    c = payload["live_credit"]
    msg = (
        f"기준일: {payload['as_of_date']} (한·미 A1 50:50)\n"
        f"액션: {payload['action_title']}\n"
        f"🇰🇷 한국(50%): {payload['kr_account']['pos_summary']}\n"
        f"🇺🇸 미국(50%): {payload['us_account']['pos_summary']}\n"
        f"──────────────\n"
        f"KODEX 200: 6M {amap['k200']['mom_6m_pct']:+.1f}% | MA100 {'ON' if amap['k200']['trend_on'] else 'OFF'}\n"
        f"코스닥150: 6M {amap['kq']['mom_6m_pct']:+.1f}% | MA100 {'ON' if amap['kq']['trend_on'] else 'OFF'} | 신용 Z={c['z252']:+.2f}\n"
        f"S&P 500: 듀얼MA {'ON' if amap['sp500']['trend_on'] else 'OFF'} | RSI(2) {payload['live_swings']['sp500']['rsi']:.1f}\n"
        f"나스닥100: 듀얼MA {'ON' if amap['ndq']['trend_on'] else 'OFF'} | RSI(2) {payload['live_swings']['ndq']['rsi']:.1f}\n"
        f"다음 한국 월말 리밸런싱: {payload['next_rebal_date']} (D-{payload['bdays_to_rebal']})"
    )

    body = {
        "topic": topic,
        "title": title,
        "message": msg,
        "priority": priority,
        "tags": tags,
        "click": dashboard_url,
        "actions": [{"action": "view", "label": "대시보드 열기", "url": dashboard_url}],
    }
    try:
        r = requests.post(
            "https://ntfy.sh",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            timeout=15,
        )
        r.raise_for_status()
        print(f"[알림 발송 완료] ntfy 푸시 전송 성공 (HTTP {r.status_code}, priority={priority})")
    except Exception as e:
        print(f"[알림 경고] ntfy 발송 실패: {e}")


def main():
    print("[1/3] KOFIA DIS & FreeSIS 공식 데이터 갱신 중 (한국 2지수 + 미국 2지수 + KOFR + 신용잔고)...")
    s = get_session()
    aligned = {}
    for key, meta in ETF_META.items():
        raw = update_csv_data(s, meta)
        al = reconstruct_total_return_nav(raw)
        if key == "kq":
            al = splice_kosdaq_2009(al)
        aligned[key] = al
        print(f"  - {meta['name']} ({meta['ticker']}): {len(al)}영업일 ({al.index[0].strftime('%Y-%m-%d')} ~ {al.index[-1].strftime('%Y-%m-%d')})")

    cr_raw = update_freesis_credit_data(s)

    print("[2/3] 한·미 A1 통합 전략 (50:50) 백테스트 & 실시간 시그널 계산 중...")
    payload = run_a1_engine(aligned, cr_raw)

    print("[3/3] 단일 페이지 대시보드(docs/index.html) 및 JSON(docs/latest_signal.json) 발행 중...")
    slim = {k: v for k, v in payload.items() if k not in ("benchmarks", "tax_views")}
    slim["summary_metrics"] = {
        mode: {
            "11_24": tv["metrics_11_24"],
            "15_24": tv["metrics_15_24"],
            "11_26": tv["metrics_11_26"],
        }
        for mode, tv in payload["tax_views"].items()
    }
    with open(os.path.join(DOCS_DIR, "latest_signal.json"), "w", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False, indent=2)

    html = build_a1_html(payload)
    html_path = os.path.join(DOCS_DIR, "index.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    send_ntfy_notification(payload)

    print("\n" + "=" * 118)
    print(f" [한·미 4대 지수 최적 전략 A1] 기준일: {payload['as_of_date']} | {payload['action_title']}")
    print(f"  🇰🇷 한국(50%): {payload['kr_account']['pos_summary']}")
    print(f"  🇺🇸 미국(50%): {payload['us_account']['pos_summary']}")
    print("-" * 118)
    for mode, label in [("hybrid", "권장(한국일반+미국절세)"), ("general", "전액 일반(15.4%)"), ("taxfree", "전액 절세(0%)")]:
        tv = payload["tax_views"][mode]
        m14, m15, m16 = tv["metrics_11_24"], tv["metrics_15_24"], tv["metrics_11_26"]
        print(
            f"  {label:<22s} | "
            f"11~24: {m14['cagr_pct']:+5.2f}%/{m14['mdd_pct']:5.1f}%/S{m14['ex_sharpe']:.2f} | "
            f"15~24: {m15['cagr_pct']:+5.2f}%/{m15['mdd_pct']:5.1f}%/S{m15['ex_sharpe']:.2f} | "
            f"11~26: {m16['cagr_pct']:+5.2f}%/{m16['mdd_pct']:5.1f}%/S{m16['ex_sharpe']:.2f}/C{m16['calmar']:.2f}"
        )
    print("=" * 118)
    print(f"[완료] {html_path} ({os.path.getsize(html_path)//1024}KB) 발행 완료.")


if __name__ == "__main__":
    main()
