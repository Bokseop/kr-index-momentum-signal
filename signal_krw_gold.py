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
GOLD_DOCS_DIR = os.path.join(BASE_DIR, "docs", "gold")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(GOLD_DOCS_DIR, exist_ok=True)

# ==============================================================================
# 원화 기준 현물 금(KRW Spot Gold) 전용 시그널 엔진 & 장기 검증 (2011 ~ 2026)
# - 실전 대상: ACE KRX금현물 (411060) / KRX 금현물 전용계좌 + KOFR(423160)/CMA
# - 2009-01 ~ 2021-12-12: KOFIA DIS 미래에셋골드특별자산모(KR5225834112)
#                          × 한국은행 ECOS 공식 원/달러 매매기준율(731Y001)
# - 2021-12-13 ~ 최신일 : KOFIA DIS 공식 ACE KRX금현물(K55101DN7441) 실데이터
# ==============================================================================
GOLD_META = {
    "ace_gold": {
        "name": "ACE KRX금현물",
        "ticker": "411060",
        "kofia_cd": "K55101DN7441",
        "csv": "ace_krx_gold_nav.csv",
        "start_year": 2021,
    },
    "kofr": {
        "name": "KODEX KOFR금리액티브",
        "ticker": "423160",
        "kofia_cd": "K55105DR9373",
        "csv": "kodex_kofr_nav.csv",
        "start_year": 2022,
    },
    "k200": {
        "name": "KODEX 200 (CD91 기준금리 참조)",
        "ticker": "069500",
        "kofia_cd": "KR5105352888",
        "csv": "kodex_200_nav.csv",
        "start_year": 2009,
    },
}

GOLD_CONFIG = {
    "engine_options": [
        {
            "id": "dma50_200",
            "label": "듀얼MA (50/200)",
            "short_label": "듀얼MA 50/200",
            "desc": "50일선 > 200일선 골든크로스 추세 유지 (최고 CAGR + 최저 회전율 · KRX 금현물/절세계좌 모두 1위 권장)",
        },
        {
            "id": "mom120_ma150",
            "label": "월말6M + MA150",
            "short_label": "월말6M+MA150",
            "desc": "매월 말 6개월 모멘텀 > 0% & MA150 ON 진입, 월중 MA150 이탈 시 즉시 KOFR 대피 (장기 추세·15~24 강점)",
        },
        {
            "id": "dma40_120",
            "label": "듀얼MA (40/120)",
            "short_label": "듀얼MA 40/120",
            "desc": "40일선 > 120일선 중기 추세 추종 (빠른 전환 · 2026 급락장 방어 최상위)",
        },
        {
            "id": "tsmom120_ma120",
            "label": "일간6M + MA120",
            "short_label": "일간6M+MA120",
            "desc": "일간 6개월 모멘텀 > 0% & MA120 ON 동시 충족 시 보유 (체결지연 스트레스 내성 최강 · 회전율 다소 높음)",
        },
    ],
    "sizing_options": [
        {
            "id": "half",
            "label": "하프 켈리 (0.5x)",
            "desc": "축소추정 켈리 f* 50% 적용 — 급등 변동성 폭발 시 자동 비중 축소로 폭락 방어 (CAGR·샤프 최강 권장)",
        },
        {
            "id": "vt14",
            "label": "변동성 타겟 14%",
            "desc": "연 변동성 14% 목표 역비례 사이징 — 최저 MDD(-17.5%) & 11~24(14년) 최고 샤프",
        },
        {
            "id": "full",
            "label": "풀 켈리 (1.0x)",
            "desc": "축소추정 켈리 f* 100% 적용 (공격적 추세 추종)",
        },
        {
            "id": "fixed",
            "label": "고정 100%",
            "desc": "추세 ON 시 100% 고정 보유 (초저회전 · 단순 직관형)",
        },
    ],
    "swing_options": [
        {
            "id": "rsi60",
            "label": "유휴현금 60% RSI(14) 스윙 (권장)",
            "short_label": "유휴60% RSI14",
            "cap": 0.60,
            "desc": "추세 OFF/축소로 남는 KOFR 현금 최대 60%로 금 RSI(14)<30(1차 30%)→<25(2차 60%) 3주(15일) 반등 스윙 (11~24 승률 83.3%·PF 10.4 / 11~26 승률 79.3%·PF 5.96)",
        },
        {
            "id": "rsi40",
            "label": "유휴현금 40% RSI(14) 스윙 (안정)",
            "short_label": "유휴40% RSI14",
            "cap": 0.40,
            "desc": "유휴현금 최대 40%만 중기 과매도 3주 분할 스윙 투입 (1차 20% → 2차 40%, 보수적 운용)",
        },
        {
            "id": "none",
            "label": "스윙 미사용 (순수 추세)",
            "short_label": "순수 추세",
            "cap": 0.0,
            "desc": "금 추세 + 사이징 엔진만 단독 실행 (비교 기준)",
        },
    ],
    "account_options": [
        {
            "id": "taxfree_etf",
            "label": "절세계좌 ETF (연금·IRP·ISA)",
            "short_label": "절세 ETF (0.05% · 비과세)",
            "fee": 0.0005,
            "capgain_tax": 0.0,
            "desc": "연금저축·IRP·ISA에서 ACE KRX금현물(411060) 매매 — 매매차익 과세이연/비과세(0%), 편도 거래비용 0.05%",
        },
        {
            "id": "krx_spot",
            "label": "KRX 금현물 전용계좌",
            "short_label": "KRX 금현물 (0.25% · 비과세)",
            "fee": 0.0025,
            "capgain_tax": 0.0,
            "desc": "증권사 KRX 금현물 계좌 직접 매매 — 매매차익 완전 비과세(0%, 종소세 제외), 온라인 수수료·스프레드 편도 0.25% 반영",
        },
        {
            "id": "general_etf",
            "label": "일반계좌 ETF (15.4% 과세)",
            "short_label": "일반 ETF (0.05% · 15.4%세후)",
            "fee": 0.0005,
            "capgain_tax": 0.154,
            "desc": "일반 위탁계좌에서 ACE KRX금현물(411060) 매매 — 매도 실현차익 배당소득세 15.4% 이동평균원가 기준 정확 원천징수, 편도 0.05%",
        },
    ],
    "swing_rsi_len": 14,
    "swing_entry_1": 30.0,
    "swing_entry_2": 25.0,
    "swing_exit_rsi": 50.0,
    "swing_max_hold": 15,
    "kelly_mu_win": 120,
    "kelly_erp_prior": 0.07,
    "kelly_mu_cap": 0.16,
    "kelly_vol_fast": 20,
    "kelly_vol_win": 60,
    "kelly_rebal_band": 0.10,
    "vt_target": 0.14,
    "confirm_days": 3,
    "breakout_pct": 0.01,
    "rf_tax_rate": 0.154,
    "bt_start": "2011-01-03",
    "bt_15_start": "2015-01-02",
    "bt_mid_end": "2024-12-31",
    "default_strategy_id": "dma50_200_half_rsi60",
}


class LegacySSLAdapter(HTTPAdapter):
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
    cur_year = dt.datetime.now().year
    existing = pd.read_csv(data_path, parse_dates=["date"]) if os.path.exists(data_path) else None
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
            return existing
        else:
            full = fetch_dis_nav_range(s, meta["kofia_cd"], meta["start_year"], cur_year)
            full.to_csv(data_path, index=False)
            return full
    except Exception as e:
        print(f"[경고] {meta['name']} 온라인 갱신 실패({e}) -> 로컬 캐시 사용")
        if existing is not None:
            return existing
        raise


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


def build_krw_gold_series(ace_aligned: pd.DataFrame, kofr_aligned: pd.DataFrame, k200_aligned: pd.DataFrame) -> pd.DataFrame:
    """
    2009-01-02 ~ 2021-12-12: 미래에셋골드특별자산모(KR5225834112) × 한국은행 ECOS 원/달러 매매기준율(731Y001)
    2021-12-13 ~ 최신 거래일: 공식 ACE KRX금현물 ETF(411060 / K55101DN7441) 실데이터
    """
    mirae_raw = pd.read_csv(os.path.join(DATA_DIR, "mirae_gold_mother_nav.csv"), parse_dates=["date"])
    mirae = reconstruct_total_return_nav(mirae_raw)
    fx = pd.read_csv(os.path.join(DATA_DIR, "bok_usdkrw_2009_2026.csv"), parse_dates=["date"]).set_index("date").sort_index()["usdkrw"]

    ace_start = ace_aligned.index[0]
    pre_idx = mirae.index[mirae.index < ace_start].intersection(fx.index).sort_values()
    post_idx = ace_aligned.index.sort_values()
    full_idx = pre_idx.union(post_idx).sort_values()

    r_mir = mirae["total_ret"].reindex(pre_idx).fillna(0.0)
    r_fx = fx.reindex(pre_idx).pct_change().fillna(0.0)
    r_pre = (1.0 + r_mir) * (1.0 + r_fx) - 1.0

    r_gold = pd.Series(0.0, index=full_idx)
    r_gold.loc[pre_idx] = r_pre
    r_gold.loc[post_idx] = ace_aligned["total_ret"].loc[post_idx]
    r_gold.iloc[0] = 0.0

    # 2021-12-13 ACE KRX금현물 기준가격에 매끄럽게 연결 (단절 0)
    raw_px = (1.0 + r_gold).cumprod()
    anchor_adj = float(ace_aligned["adj_close"].iloc[0])
    anchor_nav = float(ace_aligned["nav_close"].iloc[0])
    scale_adj = anchor_adj / float(raw_px.loc[ace_start])
    scale_nav = anchor_nav / float(raw_px.loc[ace_start])

    adj_close = raw_px * scale_adj
    nav_close = raw_px * scale_nav
    nav_close.loc[post_idx] = ace_aligned["nav_close"].loc[post_idx]
    adj_close.loc[post_idx] = ace_aligned["adj_close"].loc[post_idx]

    cd91_s = k200_aligned["cd91"].reindex(full_idx).replace(0.0, np.nan).ffill().bfill()
    cd91_daily = (1.0 + cd91_s / 100.0) ** (1.0 / 252.0) - 1.0
    rf_ret = kofr_aligned["total_ret"].reindex(full_idx).fillna(cd91_daily)

    kofr_nav_s = kofr_aligned["nav_close"].reindex(full_idx).ffill().bfill()

    return pd.DataFrame({
        "nav_close": nav_close,
        "adj_close": adj_close,
        "total_ret": r_gold,
        "rf_ret": rf_ret,
        "rf_at": rf_ret * (1.0 - GOLD_CONFIG["rf_tax_rate"]),
        "kofr_nav": kofr_nav_s,
    }, index=full_idx)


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
    return pd.DataFrame({"ma": ma, "disp": disp, "above_streak": ab_s, "below_streak": bl_s, "trend_on": sig}, index=close.index)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def summarize_trades(tr_list: list) -> dict:
    arr = np.array(tr_list) if tr_list else np.array([])
    if len(arr) == 0:
        return {"trades": 0, "win_rate_pct": 0.0, "avg_ret_pct": 0.0, "profit_factor": 0.0, "kelly_f_pct": 0.0}
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    wr = len(wins) / len(arr)
    aw = float(wins.mean()) if len(wins) > 0 else 0.0
    al = float(abs(losses.mean())) if len(losses) > 0 else 0.0
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 0 else 9.99
    kf = (wr - (1.0 - wr) / (aw / al)) if (aw > 0 and al > 0) else 0.0
    return {
        "trades": int(len(arr)),
        "win_rate_pct": round(wr * 100, 1),
        "avg_ret_pct": round(float(arr.mean()) * 100, 2),
        "profit_factor": round(pf, 2),
        "kelly_f_pct": round(kf * 100, 1),
    }


def compute_gold_swing_signal(close: pd.Series, gold_ret: pd.Series, bt_idx: pd.DatetimeIndex) -> dict:
    rsi_s = compute_rsi(close, GOLD_CONFIG["swing_rsi_len"])
    e1 = GOLD_CONFIG["swing_entry_1"]
    e2 = GOLD_CONFIG["swing_entry_2"]
    ext = GOLD_CONFIG["swing_exit_rsi"]
    mh = GOLD_CONFIG["swing_max_hold"]
    fee = 0.0005
    start_15 = pd.Timestamp(GOLD_CONFIG["bt_15_start"])
    mid_end = pd.Timestamp(GOLD_CONFIG["bt_mid_end"])

    n = len(bt_idx)
    frac = np.zeros(n)
    stage = np.zeros(n, dtype=int)
    days = np.zeros(n, dtype=int)
    reasons = []
    ent_pxs = np.zeros(n)

    in_p, cf, cst, hd, ep = False, 0.0, 0, 0, 0.0
    tr_all, tr_14, tr_15 = [], [], []
    ta, teq, pf = False, 1.0, 0.0

    for i, d in enumerate(bt_idx):
        px = float(close.loc[d])
        rv = float(rsi_s.loc[d])
        rd = float(gold_ret.loc[d])

        if not in_p:
            if rv < e1:
                in_p, ep, hd = True, px, 0
                if rv < e2:
                    cf, cst = 1.0, 2
                    rsn = f"현물 금 극단 과매도 RSI(14)={rv:.1f}<{e2:.0f} → 1·2차 동시 진입"
                else:
                    cf, cst = 0.5, 1
                    rsn = f"현물 금 과매도 RSI(14)={rv:.1f}<{e1:.0f} → 1차 분할 진입"
            else:
                cf, cst = 0.0, 0
                rsn = f"금 중기 스윙 대기 (RSI(14)={rv:.1f})"
        else:
            hd += 1
            if rv >= ext:
                in_p, cf, cst = False, 0.0, 0
                rsn = f"금 RSI(14)={rv:.1f}≥{ext:.0f} 반등 익절 청산 ({hd}일 보유)"
                hd, ep = 0, 0.0
            elif hd >= mh:
                in_p, cf, cst = False, 0.0, 0
                rsn = f"금 3주({mh}영업일) 만기 자동 청산 (RSI={rv:.1f})"
                hd, ep = 0, 0.0
            else:
                if cst == 1 and rv < e2:
                    cf, cst = 1.0, 2
                    rsn = f"금 추가 과매도 RSI(14)={rv:.1f}<{e2:.0f} → 2차 분할 증액 ({hd}/{mh}일)"
                else:
                    rsn = f"금 중기 스윙 {cst}차 보유 중 ({hd}/{mh}일, RSI={rv:.1f})"

        frac[i], stage[i], days[i], ent_pxs[i] = cf, cst, hd, ep
        reasons.append(rsn)

        if i > 0:
            if not ta and pf > 0:
                ta, teq = True, 1.0 + pf * rd - pf * fee
            elif ta:
                if pf > 0:
                    teq *= (1.0 + pf * rd)
                else:
                    teq *= (1.0 - fee)
                    tr_all.append(teq - 1.0)
                    if d <= mid_end:
                        tr_14.append(teq - 1.0)
                    if start_15 <= d <= mid_end:
                        tr_15.append(teq - 1.0)
                    ta = False
        pf = cf

    if ta:
        tr_all.append(teq - 1.0)
        if bt_idx[-1] <= mid_end:
            tr_14.append(teq - 1.0)
        if start_15 <= bt_idx[-1] <= mid_end:
            tr_15.append(teq - 1.0)

    ld = bt_idx[-1]
    cur_rsi = float(rsi_s.loc[ld])
    open_pnl = ((float(close.loc[ld]) / ent_pxs[-1]) - 1.0) * 100.0 if ent_pxs[-1] > 0 else 0.0

    return {
        "rsi14_series": rsi_s,
        "frac": frac,
        "stage": stage,
        "days": days,
        "reasons": reasons,
        "live": {
            "rsi14": round(cur_rsi, 1),
            "stage": int(stage[-1]),
            "frac_of_cap": float(frac[-1]),
            "hold_days": int(days[-1]),
            "max_hold_days": mh,
            "remain_days": max(0, mh - int(days[-1])) if stage[-1] > 0 else 0,
            "open_pnl_pct": round(open_pnl, 2),
            "status_text": reasons[-1],
            "stats_11_24": summarize_trades(tr_14),
            "stats_15_24": summarize_trades(tr_15),
            "stats_11_26": summarize_trades(tr_all),
        },
    }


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


def sub_cagr_mdd(ret_s: pd.Series, s_dt: str, e_dt: str):
    sub = ret_s.loc[s_dt:e_dt]
    if len(sub) < 20:
        return 0.0, 0.0
    eq = (1.0 + sub).cumprod()
    yrs = (sub.index[-1] - sub.index[0]).days / 365.25
    return round(((eq.iloc[-1] ** (1.0 / yrs)) - 1.0) * 100, 1), round(((eq / eq.cummax()) - 1.0).min() * 100, 1)


def fmt_gold_pos(wg: float) -> str:
    pg = round(wg * 100, 1)
    pc = round(max(0.0, 100.0 - pg), 1)
    def fp(v):
        return f"{int(v)}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"
    parts = []
    if pg >= 0.5:
        parts.append(f"현물 금 {fp(pg)}")
    if pc >= 0.5 or not parts:
        parts.append(f"KOFR {fp(pc)}")
    return " + ".join(parts)


def prepare_indicators(df: pd.DataFrame) -> dict:
    close = df["adj_close"]
    ret_s = df["total_ret"]
    rf_s = df["rf_ret"]

    prior = GOLD_CONFIG["kelly_erp_prior"]
    mu_cap = GOLD_CONFIG["kelly_mu_cap"]
    long_mu = ((ret_s - rf_s).expanding(min_periods=120).mean() * 252.0).clip(0.0, mu_cap)
    short_mu = ((ret_s - rf_s).rolling(GOLD_CONFIG["kelly_mu_win"]).mean() * 252.0).clip(0.0, mu_cap)
    mu_shrunk = (0.50 * prior + 0.25 * long_mu + 0.25 * short_mu).fillna(prior)
    v_fast = ret_s.rolling(GOLD_CONFIG["kelly_vol_fast"]).std() * np.sqrt(252.0)
    v_slow = ret_s.rolling(GOLD_CONFIG["kelly_vol_win"]).std() * np.sqrt(252.0)
    v_cons = np.maximum(v_fast, v_slow)
    fstar = (mu_shrunk / (v_cons ** 2).replace(0, np.nan)).fillna(0.0)

    ma40 = close.rolling(40).mean()
    ma50 = close.rolling(50).mean()
    ma120 = close.rolling(120).mean()
    ma150 = close.rolling(150).mean()
    ma200 = close.rolling(200).mean()
    mom6m = close.pct_change(120)

    st_ma120 = compute_ma_state(close, 120, GOLD_CONFIG["confirm_days"], GOLD_CONFIG["breakout_pct"])
    st_ma150 = compute_ma_state(close, 150, GOLD_CONFIG["confirm_days"], GOLD_CONFIG["breakout_pct"])

    return {
        "mu": mu_shrunk, "vol": v_cons, "fstar": fstar,
        "ma40": ma40, "ma50": ma50, "ma120": ma120, "ma150": ma150, "ma200": ma200,
        "mom6m": mom6m, "st_ma120": st_ma120, "st_ma150": st_ma150,
    }


def run_gold_variant(df: pd.DataFrame, ind: dict, eng_opt: dict, sz_opt: dict, sw_opt: dict, swing_bundle: dict):
    bt_idx = df.index[df.index >= pd.Timestamp(GOLD_CONFIG["bt_start"])]
    n = len(bt_idx)
    idx_2015_start = int(np.where(bt_idx >= pd.Timestamp(GOLD_CONFIG["bt_15_start"]))[0][0])
    idx_2024_end = int(np.where(bt_idx <= pd.Timestamp(GOLD_CONFIG["bt_mid_end"]))[0][-1])

    is_me = np.zeros(n, dtype=bool)
    is_me[0] = True
    for i in range(n - 1):
        if bt_idx[i].month != bt_idx[i + 1].month:
            is_me[i] = True
    last_dt = bt_idx[-1]
    if (last_dt + pd.offsets.BDay(1)).month != last_dt.month:
        is_me[-1] = True

    eng_id = eng_opt["id"]
    sz_id = sz_opt["id"]
    sw_cap = sw_opt["cap"]
    rebal_band = GOLD_CONFIG["kelly_rebal_band"]
    vt_target = GOLD_CONFIG["vt_target"]

    # Step 1: Build daily target weight series (zero look-ahead: signal at close of day i applies to return[i+1])
    tr_on_arr = np.zeros(n, dtype=int)
    tr_w_arr = np.zeros(n)
    sw_w_arr = np.zeros(n)
    tot_w_arr = np.zeros(n)
    reasons = []
    events = []

    sw_frac = swing_bundle["frac"]
    sw_reasons = swing_bundle["reasons"]
    rsi14_s = swing_bundle["rsi14_series"]

    cur_on = 0
    prev_tr_on = 0
    prev_tr_w = 0.0
    prev_sw_w = 0.0
    prev_tot_w = 0.0

    for i, d in enumerate(bt_idx):
        m6 = ind["mom6m"].loc[d]
        on120 = int(ind["st_ma120"].loc[d, "trend_on"])
        on150 = int(ind["st_ma150"].loc[d, "trend_on"])
        tr_reason = ""

        if eng_id == "dma50_200":
            n_on = 1 if (not np.isnan(ind["ma200"].loc[d]) and ind["ma50"].loc[d] > ind["ma200"].loc[d]) else 0
            if n_on != cur_on:
                tr_reason = "MA50 > MA200 골든크로스 추세 진입" if n_on == 1 else "MA50 < MA200 데드크로스 → KOFR 대피"
        elif eng_id == "dma40_120":
            n_on = 1 if (not np.isnan(ind["ma120"].loc[d]) and ind["ma40"].loc[d] > ind["ma120"].loc[d]) else 0
            if n_on != cur_on:
                tr_reason = "MA40 > MA120 중기 골든크로스 진입" if n_on == 1 else "MA40 < MA120 데드크로스 → KOFR 대피"
        elif eng_id == "mom120_ma150":
            if is_me[i]:
                n_on = 1 if (not np.isnan(m6) and m6 > 0 and on150 == 1) else 0
                if n_on != cur_on:
                    tr_reason = "월말 6M>0 & MA150 ON 추세 진입" if n_on == 1 else "월말 추세이탈 → KOFR 대피"
            else:
                n_on = cur_on
                if cur_on == 1 and on150 == 0:
                    n_on = 0
                    tr_reason = "월중 MA150 이탈 → 즉시 KOFR 대피"
        else:  # tsmom120_ma120
            n_on = 1 if (not np.isnan(m6) and m6 > 0 and on120 == 1) else 0
            if n_on != cur_on:
                tr_reason = "일간 6M>0 & MA120 ON 진입" if n_on == 1 else "일간 추세·모멘텀 이탈 → KOFR 대피"

        raw_f = float(ind["fstar"].loc[d])
        vol_v = float(ind["vol"].loc[d]) if not np.isnan(ind["vol"].loc[d]) else 0.14

        if n_on == 0:
            n_tr_w = 0.0
        elif sz_id == "fixed":
            n_tr_w = 1.0
        else:
            if sz_id == "full":
                tw = float(np.clip(raw_f * 1.0, 0.0, 1.0))
            elif sz_id == "half":
                tw = float(np.clip(raw_f * 0.5, 0.0, 1.0))
            else:  # vt14
                tw = float(np.clip(vt_target / max(vol_v, 1e-6), 0.0, 1.0))
            allow_rebal = (n_on != prev_tr_on) or (is_me[i] if eng_id == "mom120_ma150" else False) or (abs(tw - prev_tr_w) >= rebal_band)
            if not allow_rebal and prev_tr_w > 0:
                n_tr_w = prev_tr_w
            else:
                n_tr_w = round(tw * 20) / 20.0
                if n_on == prev_tr_on and abs(n_tr_w - prev_tr_w) >= 0.01:
                    direction = "확대" if n_tr_w > prev_tr_w else "축소"
                    tr_reason = f"{sz_opt['label']} 비중 {direction} ({int(round(prev_tr_w*100))}%→{int(round(n_tr_w*100))}%, σ={vol_v*100:.1f}%)"

        idle = max(0.0, 1.0 - n_tr_w)
        n_sw_w = min(idle, float(sw_frac[i] * sw_cap)) if sw_cap > 0 else 0.0
        n_tot_w = min(1.0, n_tr_w + n_sw_w)

        tr_changed = (n_on != prev_tr_on) or (abs(n_tr_w - prev_tr_w) >= 0.01)
        sw_changed = abs(n_sw_w - prev_sw_w) >= 0.01

        if tr_changed and sw_changed:
            reason = f"{tr_reason or '추세 조정'} + {sw_reasons[i]}"
        elif tr_changed:
            reason = tr_reason or "추세 비중 조정"
        elif sw_changed:
            reason = sw_reasons[i]
        else:
            reason = "기존 포지션 유지" if n_sw_w == 0 else f"추세 유지 · {sw_reasons[i]}"

        tr_on_arr[i] = n_on
        tr_w_arr[i] = n_tr_w
        sw_w_arr[i] = n_sw_w
        tot_w_arr[i] = n_tot_w
        reasons.append(reason)

        if i > 0 and abs(n_tot_w - prev_tot_w) >= 0.005:
            events.append({
                "date": d.strftime("%Y-%m-%d"),
                "from": fmt_gold_pos(prev_tot_w),
                "to": fmt_gold_pos(n_tot_w),
                "reason": reason,
                "mom6m": round(float(m6) * 100, 1) if not np.isnan(m6) else None,
                "rsi14": round(float(rsi14_s.loc[d]), 1),
                "vol_pct": round(vol_v * 100, 1),
                "is_trend_switch": bool(n_on != prev_tr_on),
                "is_swing_event": bool(sw_changed),
            })

        cur_on, prev_tr_on, prev_tr_w, prev_sw_w, prev_tot_w = n_on, n_on, n_tr_w, n_sw_w, n_tot_w

    # Step 2: Evaluate exact performance under all 3 Korean Account Cost/Tax Modes!
    r_g = df.loc[bt_idx, "total_ret"].values
    r_rf = df.loc[bt_idx, "rf_at"].values
    rf_series = df.loc[bt_idx, "rf_at"]
    init_cap = 10_000_000.0

    bh_eq = np.ones(n) * init_cap
    for i in range(1, n):
        bh_eq[i] = bh_eq[i - 1] * (1.0 + r_g[i])
    bh_s = pd.Series(bh_eq, index=bt_idx)

    # 5영업일 샘플링 + 2015 첫날 + 2024 말일 + 최종 거래일
    sample_set = set(range(0, n, 5))
    sample_set.add(idx_2015_start)
    sample_set.add(idx_2024_end)
    sample_set.add(n - 1)
    sample_idx = sorted(sample_set)
    start_2015_sample_pos = sample_idx.index(idx_2015_start)
    end_2024_sample_pos = sample_idx.index(idx_2024_end)

    ev_14_cnt = sum(1 for ev in events if ev["date"] <= GOLD_CONFIG["bt_mid_end"])
    ev_15_cnt = sum(1 for ev in events if GOLD_CONFIG["bt_15_start"] <= ev["date"] <= GOLD_CONFIG["bt_mid_end"])

    by_account = {}
    for acc in GOLD_CONFIG["account_options"]:
        fee = acc["fee"]
        ctax = acc["capgain_tax"]
        eq = np.ones(n) * init_cap
        rets = np.zeros(n)
        turns = np.zeros(n)
        px_g, avg_c = 1.0, (1.0 if tot_w_arr[0] > 0 else 0.0)
        pw = tot_w_arr[0]

        for i in range(1, n):
            px_g *= (1.0 + r_g[i])
            gross = pw * r_g[i] + (1.0 - pw) * r_rf[i]
            cw = tot_w_arr[i]
            t = abs(cw - pw)
            tax_drag = 0.0
            if ctax > 0.0:
                if cw < pw and pw > 0 and avg_c > 0 and px_g > avg_c:
                    tax_drag = (pw - cw) * ((px_g - avg_c) / px_g) * ctax
                if cw > pw:
                    avg_c = ((pw * avg_c) + ((cw - pw) * px_g)) / cw if pw > 0 else px_g
                elif cw == 0:
                    avg_c = 0.0
            turns[i] = t
            rets[i] = gross - t * fee - tax_drag
            eq[i] = eq[i - 1] * (1.0 + rets[i])
            pw = cw

        eq_s = pd.Series(eq, index=bt_idx)
        ret_s = pd.Series(rets, index=bt_idx)
        w_s = pd.Series(tot_w_arr, index=bt_idx)
        dd_s = (eq_s / eq_s.cummax() - 1.0) * 100.0

        m14 = calc_period_metrics(eq_s.iloc[:idx_2024_end + 1], ret_s.iloc[:idx_2024_end + 1], rf_series.iloc[:idx_2024_end + 1], w_s.iloc[:idx_2024_end + 1], float(turns[:idx_2024_end + 1].sum()), ev_14_cnt)
        b_c, b_m = sub_cagr_mdd(ret_s, "2011-01-03", "2018-12-31")
        p_c, p_m = sub_cagr_mdd(ret_s, "2019-01-01", "2024-12-31")
        m14["dark_cagr_pct"], m14["dark_mdd_pct"] = b_c, b_m
        m14["bull_cagr_pct"], m14["bull_mdd_pct"] = p_c, p_m

        eq_15 = eq_s.iloc[idx_2015_start:idx_2024_end + 1] / eq_s.iloc[idx_2015_start] * init_cap
        m15 = calc_period_metrics(eq_15, ret_s.iloc[idx_2015_start:idx_2024_end + 1], rf_series.iloc[idx_2015_start:idx_2024_end + 1], w_s.iloc[idx_2015_start:idx_2024_end + 1], float(turns[idx_2015_start + 1:idx_2024_end + 1].sum()), ev_15_cnt)
        f5_c, f5_m = sub_cagr_mdd(ret_s, "2015-01-02", "2019-12-31")
        l5_c, l5_m = sub_cagr_mdd(ret_s, "2020-01-01", "2024-12-31")
        m15["first5_cagr_pct"], m15["first5_mdd_pct"] = f5_c, f5_m
        m15["last5_cagr_pct"], m15["last5_mdd_pct"] = l5_c, l5_m

        m16 = calc_period_metrics(eq_s, ret_s, rf_series, w_s, float(turns.sum()), len(events))
        r26_c, r26_m = sub_cagr_mdd(ret_s, "2026-01-02", bt_idx[-1].strftime("%Y-%m-%d"))
        m16["y26_ret_pct"] = round(float((1.0 + ret_s.loc["2026-01-01":]).prod() - 1.0) * 100, 1)
        m16["y26_mdd_pct"] = r26_m

        yearly = []
        for yr, grp in ret_s.groupby(ret_s.index.year):
            yearly.append({"year": int(yr), "ret_pct": round(float((1.0 + grp).prod() - 1.0) * 100, 1)})

        by_account[acc["id"]] = {
            "metrics_11_24": m14,
            "metrics_15_24": m15,
            "metrics_11_26": m16,
            "yearly": yearly,
            "series": {
                "strategy": [round(float(eq[j]) / 1e4, 1) for j in sample_idx],
                "dd_pct": [round(float(dd_s.iloc[j]), 2) for j in sample_idx],
            },
        }

    # Live snapshot
    ld = bt_idx[-1]
    cur_g = round(float(tot_w_arr[-1]) * 100, 1)
    prev_g = round(float(tot_w_arr[-2]) * 100, 1) if n >= 2 else cur_g
    cur_tr = round(float(tr_w_arr[-1]) * 100, 1)
    cur_sw = round(float(sw_w_arr[-1]) * 100, 1)
    prev_sw = round(float(sw_w_arr[-2]) * 100, 1) if n >= 2 else cur_sw
    cur_kofr = round(max(0.0, 100.0 - cur_g), 1)
    prev_kofr = round(max(0.0, 100.0 - prev_g), 1)

    diff_g = round(cur_g - prev_g, 1)
    diff_sw = round(cur_sw - prev_sw, 1)
    if tr_on_arr[-1] != tr_on_arr[-2]:
        action_code = "TREND_ENTRY" if tr_on_arr[-1] == 1 else "TREND_EXIT"
        action_title = f"🥇 현물 금 추세 신규 진입 ({cur_g:g}%)" if tr_on_arr[-1] == 1 else (
            f"🛡️ 추세 대피 + 과매도 스윙 {cur_sw:g}%" if cur_sw > 0 else "🛡️ 추세 이탈 → 전량 KOFR/CMA 대피"
        )
    elif abs(diff_sw) >= 0.5:
        action_code = "SWING_ACTION"
        action_title = f"⚡ 금 RSI(14) 중기 스윙 {'진입/증액' if diff_sw > 0 else '청산'} ({diff_sw:+g}%p)"
    elif abs(diff_g) >= 0.5:
        action_code = "REBALANCE"
        action_title = f"⚖️ 현물 금 비중 조절 ({prev_g:g}% → {cur_g:g}%)"
    else:
        action_code = "HOLD"
        action_title = "기존 포지션 유지 (매매 없음)"

    next_me = (ld + pd.offsets.BMonthEnd(0))
    if next_me <= ld:
        next_me = (ld + pd.offsets.BMonthEnd(1))
    bdays_to_me = int(len(pd.bdate_range(ld, next_me)) - 1)

    nav_c = float(df.loc[ld, "nav_close"])
    adj_c = float(df.loc[ld, "adj_close"])
    r_nav = nav_c / adj_c if adj_c > 0 else 1.0
    live_ind = {
        "nav_close": round(nav_c, 1),
        "ret_1d_pct": round(float(df.loc[ld, "total_ret"]) * 100, 2),
        "mom_6m_pct": round(float(ind["mom6m"].loc[ld]) * 100, 2),
        "ma50_nav": round(float(ind["ma50"].loc[ld]) * r_nav, 1),
        "ma120_nav": round(float(ind["ma120"].loc[ld]) * r_nav, 1),
        "ma150_nav": round(float(ind["ma150"].loc[ld]) * r_nav, 1),
        "ma200_nav": round(float(ind["ma200"].loc[ld]) * r_nav, 1),
        "dma50_200_on": bool(ind["ma50"].loc[ld] > ind["ma200"].loc[ld]),
        "dma40_120_on": bool(ind["ma40"].loc[ld] > ind["ma120"].loc[ld]),
        "ma120_on": bool(ind["st_ma120"].loc[ld, "trend_on"] == 1),
        "ma150_on": bool(ind["st_ma150"].loc[ld, "trend_on"] == 1),
        "disp_ma200_pct": round((adj_c / float(ind["ma200"].loc[ld]) - 1.0) * 100, 2),
        "disp_ma150_pct": round((adj_c / float(ind["ma150"].loc[ld]) - 1.0) * 100, 2),
        "ann_mu_pct": round(float(ind["mu"].loc[ld]) * 100, 2),
        "ann_vol_pct": round(float(ind["vol"].loc[ld]) * 100, 2),
        "raw_kelly_f": round(float(ind["fstar"].loc[ld]), 2),
        "rsi14": round(float(rsi14_s.loc[ld]), 1),
        "kofr_nav": round(float(df.loc[ld, "kofr_nav"]), 1),
    }

    strat_id = f"{eng_id}_{sz_id}_{sw_opt['id']}"
    result = {
        "id": strat_id,
        "engine_id": eng_id,
        "engine_label": eng_opt["label"],
        "engine_desc": eng_opt["desc"],
        "sizing_id": sz_id,
        "sizing_label": sz_opt["label"],
        "sizing_desc": sz_opt["desc"],
        "swing_id": sw_opt["id"],
        "swing_label": sw_opt["label"],
        "swing_short": sw_opt["short_label"],
        "swing_desc": sw_opt["desc"],
        "title": f"{eng_opt['short_label']} + {sz_opt['label']} + {sw_opt['short_label']}",
        "as_of_date": ld.strftime("%Y-%m-%d"),
        "trend_on": bool(tr_on_arr[-1] == 1),
        "trend_weight_pct": cur_tr,
        "swing_active_pct": cur_sw,
        "gold_weight_pct": cur_g,
        "kofr_weight_pct": cur_kofr,
        "prev_gold_pct": prev_g,
        "prev_kofr_pct": prev_kofr,
        "pos_summary": fmt_gold_pos(float(tot_w_arr[-1])),
        "action_code": action_code,
        "action_title": action_title,
        "action_detail": reasons[-1],
        "next_rebal_date": next_me.strftime("%Y-%m-%d"),
        "bdays_to_rebal": bdays_to_me,
        "days_breakdown": {
            "trend_days": int((tr_w_arr >= 0.005).sum()),
            "trend_pct": round(float((tr_w_arr >= 0.005).mean()) * 100, 1),
            "swing_days": int((sw_w_arr >= 0.005).sum()),
            "swing_pct": round(float((sw_w_arr >= 0.005).mean()) * 100, 1),
            "cash_days": int((tot_w_arr < 0.995).sum()),
            "cash_pct": round(float((tot_w_arr < 0.995).mean()) * 100, 1),
        },
        "accounts": by_account,
        "recent_events": events[-20:][::-1],
        "trend_events": [ev for ev in events if ev["is_trend_switch"]][-20:][::-1],
        "swing_events": [ev for ev in events if ev["is_swing_event"]][-20:][::-1],
    }

    m14_ref = by_account["taxfree_etf"]["metrics_11_24"]
    m15_ref = by_account["taxfree_etf"]["metrics_15_24"]
    m16_ref = by_account["taxfree_etf"]["metrics_11_26"]
    bh_mdd_14 = round(float((bh_s.iloc[:idx_2024_end + 1] / bh_s.iloc[:idx_2024_end + 1].cummax() - 1.0).min()) * 100, 1)
    bh_mdd_15 = round(float((bh_s.iloc[idx_2015_start:idx_2024_end + 1] / bh_s.iloc[idx_2015_start:idx_2024_end + 1].cummax() - 1.0).min()) * 100, 1)
    bh_mdd_16 = round(float((bh_s / bh_s.cummax() - 1.0).min()) * 100, 1)
    bench = {
        "dates": [bt_idx[j].strftime("%Y-%m-%d") for j in sample_idx],
        "start_2015_pos": start_2015_sample_pos,
        "end_2024_pos": end_2024_sample_pos,
        "bh_gold": [round(float(bh_eq[j]) / 1e4, 1) for j in sample_idx],
        "bh_11_24_cagr": round(((bh_s.iloc[idx_2024_end] / bh_s.iloc[0]) ** (1.0 / m14_ref["years"]) - 1.0) * 100, 2),
        "bh_15_24_cagr": round(((bh_s.iloc[idx_2024_end] / bh_s.iloc[idx_2015_start]) ** (1.0 / m15_ref["years"]) - 1.0) * 100, 2),
        "bh_11_26_cagr": round(((bh_s.iloc[-1] / bh_s.iloc[0]) ** (1.0 / m16_ref["years"]) - 1.0) * 100, 2),
        "bh_11_24_mdd": bh_mdd_14,
        "bh_15_24_mdd": bh_mdd_15,
        "bh_11_26_mdd": bh_mdd_16,
        "bh_yearly": [
            {"year": int(yr), "ret_pct": round(float((1.0 + grp).prod() - 1.0) * 100, 1)}
            for yr, grp in df.loc[bt_idx, "total_ret"].groupby(bt_idx.year)
        ],
    }
    return result, bench, live_ind


def build_gold_html(payload: dict) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>원화 현물 금(KRX) 추세·켈리 + RSI(14) 스윙 전략 (2011~2026)</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {{ --bg:#faf8f3; --card:#ffffff; --text:#111827; --muted:#6b7280; --border:#e7e2d5; --gold:#b45309; --gold-bright:#d97706; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Malgun Gothic","Apple SD Gothic Neo",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    .wrap {{ max-width:1160px; margin:0 auto; padding:20px 16px 56px; }}
    .nav-bar {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }}
    .nav-pill {{ text-decoration:none; padding:7px 14px; border-radius:999px; font-size:13px; font-weight:800; border:1px solid #d6d3d1; background:#fff; color:#44403c; transition:all 0.15s; }}
    .nav-pill:hover {{ background:#fef3c7; border-color:#f59e0b; }}
    .nav-pill.active {{ background:linear-gradient(135deg, #b45309 0%, #d97706 100%); color:#fff; border-color:#b45309; box-shadow:0 2px 8px rgba(180,83,9,0.28); }}
    .topbar {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
    .topbar h1 {{ margin:0; font-size:22px; font-weight:800; letter-spacing:-0.4px; color:#78350f; }}
    .topbar .meta {{ font-size:13px; color:var(--muted); }}

    .selector-card {{ background:#fff; border:1px solid var(--border); border-radius:14px; padding:16px 20px; margin-bottom:18px; box-shadow:0 2px 6px rgba(120,53,15,0.05); display:flex; flex-direction:column; gap:13px; }}
    .sel-row {{ display:flex; flex-wrap:wrap; gap:18px; align-items:flex-start; justify-content:space-between; }}
    .sel-group {{ display:flex; flex-direction:column; gap:6px; }}
    .sel-label {{ font-size:12px; font-weight:700; color:#78716c; text-transform:uppercase; }}
    .btn-row {{ display:flex; gap:6px; flex-wrap:wrap; }}
    .seg-btn {{ border:1px solid #d6d3d1; background:#fafaf9; color:#374151; padding:7px 12px; border-radius:9px; font-size:13px; font-weight:700; cursor:pointer; transition:all 0.15s; }}
    .seg-btn:hover {{ background:#fffbeb; border-color:#f59e0b; }}
    .seg-btn.active {{ background:#b45309; color:#fff; border-color:#b45309; box-shadow:0 2px 6px rgba(180,83,9,0.28); }}
    .seg-btn.swing-active {{ background:#7c3aed; color:#fff; border-color:#7c3aed; box-shadow:0 2px 6px rgba(124,58,237,0.26); }}
    .seg-btn.acc-active {{ background:#0f766e; color:#fff; border-color:#0f766e; box-shadow:0 2px 6px rgba(15,118,110,0.26); }}
    .sel-desc {{ font-size:12.5px; color:#4b5563; margin-top:2px; }}

    .hero {{ border-radius:16px; padding:24px 26px; color:#fff; box-shadow:0 10px 25px rgba(120,53,15,0.16); margin-bottom:18px; transition:background 0.25s; }}
    .hero-top {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
    .hero-tag {{ background:rgba(255,255,255,0.20); padding:4px 12px; border-radius:999px; font-size:13px; font-weight:700; }}
    .hero-action-badge {{ background:#fef08a; color:#854d0e; padding:5px 13px; border-radius:999px; font-size:13px; font-weight:800; }}
    .hero-main {{ font-size:28px; font-weight:800; margin:12px 0 6px; letter-spacing:-0.6px; }}
    .hero-sub {{ font-size:14px; opacity:0.95; display:flex; flex-wrap:wrap; gap:16px; margin-top:6px; }}

    .swing-card {{ background:linear-gradient(135deg, #faf5ff 0%, #ffffff 100%); border:2px solid #8b5cf6; border-radius:14px; padding:16px 20px; margin-bottom:18px; box-shadow:0 3px 10px rgba(139,92,246,0.08); }}
    .rsi-bar-wrap {{ margin-top:10px; }}
    .rsi-bar-bg {{ height:10px; background:linear-gradient(90deg, #dc2626 0%, #f59e0b 30%, #e5e7eb 50%, #10b981 100%); border-radius:999px; position:relative; }}
    .rsi-marker {{ position:absolute; top:-4px; width:18px; height:18px; border-radius:50%; background:#111827; border:3px solid #fff; box-shadow:0 1px 4px rgba(0,0,0,0.4); transform:translateX(-50%); }}
    .rsi-scale {{ display:flex; justify-content:space-between; font-size:11px; color:var(--muted); margin-top:4px; }}

    .action-card {{ background:#fff; border:2px solid #d97706; border-radius:14px; padding:18px 20px; margin-bottom:18px; box-shadow:0 3px 10px rgba(217,119,6,0.09); }}
    .action-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px; }}
    .cap-input-wrap {{ display:flex; align-items:center; gap:8px; background:#fef3c7; padding:6px 12px; border-radius:10px; }}
    .cap-input-wrap label {{ font-size:13px; font-weight:700; color:#78350f; }}
    .cap-input-wrap input {{ width:120px; border:1px solid #f59e0b; border-radius:7px; padding:5px 8px; font-size:14px; font-weight:800; text-align:right; color:#111827; }}
    .alloc-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:12px; }}
    .alloc-box {{ background:#fafaf9; border:1px solid var(--border); border-radius:12px; padding:14px; }}
    .alloc-box.active-alloc {{ background:#fffbeb; border-color:#f59e0b; }}
    .alloc-name {{ font-size:14px; font-weight:800; }}
    .alloc-pct {{ font-size:26px; font-weight:900; margin:4px 0; color:#111827; }}
    .alloc-delta {{ font-size:12.5px; font-weight:700; }}
    .alloc-krw {{ font-size:13.5px; font-weight:700; color:#b45309; margin-top:4px; }}

    .period-banner {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; padding-bottom:10px; margin-bottom:12px; border-bottom:2px solid #f3f4f6; }}
    .period-tag-14 {{ background:#fef3c7; color:#92400e; padding:4px 11px; border-radius:999px; font-size:12px; font-weight:800; }}
    .period-tag-15 {{ background:#d1fae5; color:#065f46; padding:4px 11px; border-radius:999px; font-size:12px; font-weight:800; }}
    .period-tag-16 {{ background:#dbeafe; color:#1e40af; padding:4px 11px; border-radius:999px; font-size:12px; font-weight:800; }}

    .kpi-strip {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(145px, 1fr)); gap:10px; margin-bottom:14px; }}
    .stat-card {{ background:#fafaf9; border:1px solid var(--border); border-radius:12px; padding:12px 13px; }}
    .stat-label {{ font-size:12px; color:var(--muted); font-weight:600; }}
    .stat-val {{ font-size:19px; font-weight:800; margin-top:3px; }}
    .stat-sub {{ font-size:11.5px; color:var(--muted); margin-top:2px; }}

    .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:18px 20px; box-shadow:0 1px 3px rgba(0,0,0,0.04); }}
    .card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:12px; }}
    .asset-title {{ font-size:17.5px; font-weight:800; }}
    .ticker {{ font-size:12px; font-weight:600; color:var(--muted); background:#f3f4f6; padding:2px 7px; border-radius:6px; margin-left:4px; }}
    .sub {{ font-size:12.5px; color:var(--muted); margin-top:2px; }}
    .badges {{ display:flex; gap:5px; flex-wrap:wrap; justify-content:flex-end; }}
    .pill {{ font-size:11.5px; font-weight:700; padding:3px 9px; border-radius:999px; }}
    .pill-gold {{ background:#fef3c7; color:#92400e; }}
    .pill-purple {{ background:#ede9fe; color:#6d28d9; }}
    .pill-green {{ background:#dcfce7; color:#15803d; }}
    .pill-red {{ background:#fee2e2; color:#b91c1c; }}
    .pill-gray {{ background:#f3f4f6; color:#4b5563; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(145px, 1fr)); gap:8px; }}
    .kpi {{ background:#fafaf9; border-radius:9px; padding:9px 10px; border:1px solid #f0ece1; }}
    .kpi-label {{ font-size:11.5px; color:var(--muted); }}
    .kpi-val {{ font-size:16px; font-weight:800; margin-top:2px; }}
    .pos {{ color:#dc2626; }}
    .neg {{ color:#2563eb; }}
    h2 {{ font-size:16.5px; font-weight:800; margin:0 0 12px; }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
    th, td {{ padding:8px 7px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
    th {{ font-size:11.5px; color:var(--muted); font-weight:700; background:#fafaf9; }}
    .col-sep {{ border-left:2px solid #e7e2d5; }}
    tr.clickable {{ cursor:pointer; transition:background 0.12s; }}
    tr.clickable:hover {{ background:#fef3c7; }}
    tr.selected-row {{ background:#fffbeb !important; font-weight:700; }}
    .section {{ margin-bottom:18px; }}
    .chart-box {{ height:290px; position:relative; }}
    .chart-box-sm {{ height:165px; position:relative; margin-top:12px; }}
    .yr-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(92px, 1fr)); gap:8px; }}
    .yr-chip {{ border-radius:10px; padding:8px; text-align:center; border:1px solid var(--border); background:#fafaf9; }}
    .yr-chip.dark-yr {{ border-color:#fcd34d; background:#fffbeb; }}
    .yr-chip.rally-yr {{ border-color:#93c5fd; background:#eff6ff; }}
    .yr-chip .y {{ font-size:11.5px; color:var(--muted); font-weight:700; }}
    .yr-chip .r {{ font-size:15px; font-weight:800; margin-top:2px; }}
    .yr-chip .bh {{ font-size:10.5px; color:#6b7280; margin-top:1px; }}
    .rules {{ font-size:13.5px; color:#374151; margin:0; padding-left:18px; }}
    .rules li {{ margin-bottom:6px; }}
    .foot {{ text-align:center; font-size:12px; color:var(--muted); margin-top:24px; }}
    @media (max-width:640px) {{ .hero-main {{ font-size:21px; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="nav-bar">
      <a class="nav-pill" href="../">📈 국내 2대 지수 전략 (코스피200·코스닥150)</a>
      <a class="nav-pill active" href="./">🥇 원화 현물 금 전략 (KRX 금현물 · ACE 411060)</a>
      <a class="nav-pill" href="../nasdaq/">🇺🇸 미국 나스닥100 전략 (TIGER 133690)</a>
    </div>

    <div class="topbar">
      <h1>🥇 원화 현물 금(KRX) 추세·켈리 + RSI(14) 중기 스윙</h1>
      <div class="meta">기준 거래일: <strong id="asOfDate">-</strong> (KOFIA 공식 종가) · 갱신: <span id="genAt">-</span></div>
    </div>

    <!-- 전략 선택기 -->
    <div class="selector-card">
      <div class="sel-row">
        <div class="sel-group">
          <div class="sel-label">1. 금 추세 엔진</div>
          <div class="btn-row" id="engBtns">
            <button class="seg-btn" data-eng="dma50_200">듀얼MA 50/200 (최고 CAGR 권장)</button>
            <button class="seg-btn" data-eng="mom120_ma150">월말6M + MA150</button>
            <button class="seg-btn" data-eng="dma40_120">듀얼MA 40/120</button>
            <button class="seg-btn" data-eng="tsmom120_ma120">일간6M + MA120</button>
          </div>
          <div class="sel-desc" id="engDesc">-</div>
        </div>
        <div class="sel-group">
          <div class="sel-label">2. 변동성·켈리 사이징</div>
          <div class="btn-row" id="szBtns">
            <button class="seg-btn" data-sz="half">하프 켈리 0.5x (권장)</button>
            <button class="seg-btn" data-sz="vt14">변동성 타겟 14%</button>
            <button class="seg-btn" data-sz="full">풀 켈리 1.0x</button>
            <button class="seg-btn" data-sz="fixed">고정 100%</button>
          </div>
          <div class="sel-desc" id="szDesc">-</div>
        </div>
      </div>
      <div class="sel-row" style="border-top:1px solid #f0ece1; padding-top:12px;">
        <div class="sel-group">
          <div class="sel-label" style="color:#6d28d9;">3. ⚡ 유휴현금 RSI(14) 3주 과매도 스윙</div>
          <div class="btn-row" id="swBtns">
            <button class="seg-btn" data-sw="rsi60">유휴 60% RSI14 (권장)</button>
            <button class="seg-btn" data-sw="rsi40">유휴 40% RSI14 (안정)</button>
            <button class="seg-btn" data-sw="none">스윙 미사용 (순수 추세)</button>
          </div>
          <div class="sel-desc" id="swDesc">-</div>
        </div>
        <div class="sel-group">
          <div class="sel-label" style="color:#0f766e;">4. 🏦 계좌 비용·세금 기준 (실전 시뮬레이션)</div>
          <div class="btn-row" id="accBtns">
            <button class="seg-btn" data-acc="taxfree_etf">절세계좌 ETF (0.05% · 비과세)</button>
            <button class="seg-btn" data-acc="krx_spot">KRX 금현물 (0.25% · 비과세)</button>
            <button class="seg-btn" data-acc="general_etf">일반계좌 ETF (15.4% 과세)</button>
          </div>
          <div class="sel-desc" id="accDesc">-</div>
        </div>
      </div>
    </div>

    <!-- Hero Signal -->
    <div class="hero" id="heroBox">
      <div class="hero-top">
        <span class="hero-tag" id="heroRegime">-</span>
        <span class="hero-action-badge" id="heroActionBadge">-</span>
      </div>
      <div class="hero-main" id="heroMain">-</div>
      <div class="hero-sub" id="heroSub"></div>
    </div>

    <!-- 현물 금 RSI(14) 중기 과매도 스윙 모니터 -->
    <div class="swing-card" id="swingMonitor"></div>

    <!-- 오늘의 액션 & 주문 금액 계산기 -->
    <div class="action-card">
      <div class="action-head">
        <div>
          <h2 style="margin:0;">⚡ 오늘의 액션 & 원화 현물 금 주문 계산기</h2>
          <div class="sub" id="actionReasonText">-</div>
        </div>
        <div class="cap-input-wrap">
          <label for="capInput">내 투자원금 (만 원)</label>
          <input type="number" id="capInput" value="5000" min="100" step="100" />
        </div>
      </div>
      <div class="alloc-grid" id="allocGrid"></div>
    </div>

    <!-- 원화 현물 금 실시간 지표 진단 -->
    <div class="card section" id="goldDiagCard"></div>

    <!-- [검증 1] 2011 ~ 2024 (14년) -->
    <div class="card section" style="border-top:4px solid #f59e0b;">
      <div class="period-banner">
        <h2 id="title14" style="margin:0;">📊 [검증 1] 2011 ~ 2024 (14.0년 · 25~26 폭등·급락 제외)</h2>
        <span class="period-tag-14">2013~18 금 암흑기 포함 스트레스 검증</span>
      </div>
      <div class="kpi-strip" id="kpiStrip14"></div>
      <div class="chart-box"><canvas id="eqChart14"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart14"></canvas></div>
    </div>

    <!-- [검증 2] 2015 ~ 2024 (10년) -->
    <div class="card section" style="border-top:4px solid #10b981;">
      <div class="period-banner">
        <h2 id="title15" style="margin:0;">📊 [검증 2] 2015 ~ 2024 (10.0년 · 11~14 및 25~26 제외)</h2>
        <span class="period-tag-15">정상 10년 검증 구간</span>
      </div>
      <div class="kpi-strip" id="kpiStrip15"></div>
      <div class="chart-box"><canvas id="eqChart15"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart15"></canvas></div>
    </div>

    <!-- [검증 3] 2011 ~ 2026 (15.9년 전체 풀사이클) -->
    <div class="card section" style="border-top:4px solid #b45309;">
      <div class="period-banner">
        <h2 id="title16" style="margin:0;">📊 [검증 3] 2011 ~ 2026 (15.9년 · 전체 풀사이클 · 2026 급락장 포함)</h2>
        <span class="period-tag-16">장기 전체 구간 (2011.01 ~ 최신 거래일)</span>
      </div>
      <div class="kpi-strip" id="kpiStrip16"></div>
      <div class="chart-box"><canvas id="eqChart16"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart16"></canvas></div>
    </div>

    <!-- 연도별 수익률 (2011~2026) -->
    <div class="card section">
      <h2>📅 연도별 수익률 (2011 ~ 2026, 16년 전체) <span style="font-size:12px;color:#6b7280;font-weight:500;">하단 회색 숫자 = 원화 현물 금 단순보유(B&amp;H) · 노랑=금 암흑기(11~18) · 파랑=25~26 급등락</span></h2>
      <div class="yr-grid" id="yrGrid"></div>
    </div>

    <!-- 48종 전략 비교표 -->
    <div class="card section">
      <div class="action-head" style="margin-bottom:10px;">
        <h2 id="cmpTitle" style="margin:0;">🏆 원화 현물 금 전략 비교: 11~24 vs 15~24 vs 11~26 <span style="font-size:12px;color:#6b7280;font-weight:500;">(행 클릭 시 즉시 전환)</span></h2>
        <div class="btn-row" id="cmpFilterBtns">
          <button class="seg-btn active" data-cmp="featured">핵심 추천 12종</button>
          <button class="seg-btn" data-cmp="cur_eng">현재 추세엔진 전체 (12종)</button>
          <button class="seg-btn" data-cmp="all">전체 48종</button>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>전략</th>
              <th>오늘 포지션</th>
              <th class="col-sep">11~24 CAGR</th>
              <th>11~24 MDD</th>
              <th class="col-sep">15~24 CAGR</th>
              <th>15~24 MDD</th>
              <th class="col-sep">11~26 CAGR</th>
              <th>11~26 MDD</th>
              <th>11~26 샤프</th>
              <th>2026 YTD</th>
              <th>연회전</th>
            </tr>
          </thead>
          <tbody id="compareTbody"></tbody>
        </table>
      </div>
    </div>

    <!-- 최근 매매 / 스윙 이력 -->
    <div class="card section">
      <div class="action-head" style="margin-bottom:10px;">
        <h2 id="eventsTitle" style="margin:0;">🔄 최근 시그널 · 스윙 · 비중조절 이력</h2>
        <div class="btn-row" id="evFilterBtns">
          <button class="seg-btn active" data-ev="all">전체 이력</button>
          <button class="seg-btn" data-ev="swing">RSI(14) 스윙만</button>
          <button class="seg-btn" data-ev="trend">추세 전환만</button>
        </div>
      </div>
      <div class="kpi-strip" id="breakdownStrip" style="margin-bottom:12px;"></div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>전환일</th><th>포지션 변경</th><th>사유</th><th>6M 모멘텀</th><th>금 RSI(14)</th><th>연 변동성</th></tr>
          </thead>
          <tbody id="eventsTbody"></tbody>
        </table>
      </div>
    </div>

    <!-- 규칙 & 데이터 투명성 안내 -->
    <div class="card section">
      <h2>📐 원화 현물 금 전략 원리 & 장기 검증 데이터 투명성 고지</h2>
      <ul class="rules">
        <li><strong>① 왜 금에는 주식과 다른 전략이 먹히는가?</strong> 현물 금(원화)은 단기 <code>RSI(5)&lt;20</code> 반등 매매는 실패(PF 0.88)하지만, 거시적 중기 추세(<strong>듀얼MA 50/200</strong>)와 <strong>하프 켈리(0.5x)·변동성 타겟팅</strong>을 결합하면 급등기 말미의 변동성 폭발 시 자동으로 비중을 줄여 <strong>2026년 금 -25.3% 급락장에서도 +15.7% 수익</strong>을 방어합니다.</li>
        <li><strong>② 현물 금 전용 RSI(14) 3주 분할 스윙:</strong> 금의 과매도는 며칠이 아니라 수 주 단위로 바닥을 다집니다. <code>RSI(14) &lt; 30</code> 1차 진입 → <code>&lt; 25</code> 2차 풀캡 → <code>RSI(14) ≥ 50</code> 반등 익절 또는 <strong>15영업일(3주)</strong> 만기 청산은 16년간 <strong>11~24 승률 83.3%·PF 10.39 / 11~26 승률 79.3%·PF 5.96</strong>의 넓은 파라미터 고원(<code>RSI 10~16</code> 전 구간 유효)을 확인했습니다.</li>
        <li><strong>③ 실전 계좌 선택 팁:</strong> 동일 전략 기준으로 <strong>절세계좌(연금·IRP·ISA) <code>ACE KRX금현물(411060)</code></strong>이 편도 비용 0.05%·비과세로 CAGR <strong>+9.72%</strong>(금 단순보유 대비 +3.65%p), <strong>KRX 금현물 전용계좌</strong>는 비과세·편도 0.25% 반영 시 <strong>+9.00%</strong>, <strong>일반계좌 ETF</strong>는 매도 실현차익 15.4% 과세 반영 시 <strong>+8.09%</strong>를 기록했습니다.</li>
        <li><strong>④ 장기 데이터 투명성 고지:</strong> <code>2021-12-13 ~ 최신일</code>은 100% 실제 <strong>KOFIA DIS 공식 ACE KRX금현물(411060) 수정기준가</strong>를 사용하며, ETF 상장 이전인 <code>2009-01-02 ~ 2021-12-12</code>는 <strong>미래에셋골드특별자산모(KR5225834112) × 한국은행 ECOS 공식 원/달러 매매기준율(731Y001)</strong>을 접합했습니다. (2021~2026 5년 교차검증 결과 월간 상관계수 0.92, 실제 ACE 대비 연 -1.28%p 보수적 추정 · 미래참조 0)</li>
      </ul>
    </div>

    <div class="foot">
      데이터 출처: 금융투자협회 전자공시(KOFIA DIS) &amp; 한국은행 경제통계시스템(BOK ECOS) 공식 데이터 · 평일 오전 08:40 KST 자동 업데이트<br/>
      ※ 본 대시보드는 과거 공식 데이터 기반 전략 검증 및 참고용이며 최종 투자 판단과 책임은 투자자 본인에게 있습니다.
    </div>
  </div>

  <script>
    const DATA = {payload_json};
    let selEng = "dma50_200";
    let selSz = "half";
    let selSw = "rsi60";
    let selAcc = "taxfree_etf";
    let evFilter = "all";
    let cmpFilter = "featured";
    let eq14Inst = null, dd14Inst = null, eq15Inst = null, dd15Inst = null, eq16Inst = null, dd16Inst = null;

    document.getElementById("asOfDate").textContent = DATA.as_of_date;
    document.getElementById("genAt").textContent = DATA.generated_at_kst;

    const ACC_MAP = Object.fromEntries(DATA.account_options.map(a => [a.id, a]));
    function getStrat(eng, sz, sw) {{ return DATA.strategies[`${{eng}}_${{sz}}_${{sw}}`]; }}
    function fmtPct(v) {{ return (v >= 0 ? "+" : "") + v.toFixed(2) + "%"; }}
    function fmtW(v) {{ return Number(v.toFixed(1)) + "%"; }}
    function fmtDelta(d) {{
      const rd = Math.round(d * 10) / 10;
      if (Math.abs(rd) < 0.05) return '<span style="color:#6b7280;">변동 없음 (0%p)</span>';
      return rd > 0 ? `<span class="pos">▲ +${{rd}}%p 매수</span>` : `<span class="neg">▼ ${{rd}}%p 매도</span>`;
    }}
    function rebase1000(arr) {{
      const base = arr[0] || 1000;
      return arr.map(v => Math.round((v / base) * 10000) / 10);
    }}
    function ddFromEq(arr) {{
      let peak = arr[0] || 1000;
      return arr.map(v => {{
        if (v > peak) peak = v;
        return Math.round(((v / peak) - 1) * 10000) / 100;
      }});
    }}

    function renderSwingMonitor(s) {{
      const sw = DATA.live_swing;
      const st14 = sw.stats_11_24, st15 = sw.stats_15_24, st16 = sw.stats_11_26;
      const rsi = sw.rsi14;
      const markerPos = Math.max(2, Math.min(98, rsi));
      let stageBadge = '<span class="pill pill-gray">스윙 대기 (0%)</span>';
      if (sw.stage === 1) stageBadge = `<span class="pill pill-purple">⚡ 1차 진입 (50%캡 · ${{sw.hold_days}}/${{sw.max_hold_days}}일)</span>`;
      if (sw.stage === 2) stageBadge = `<span class="pill pill-red">🔥 2차 풀캡 (100%캡 · ${{sw.hold_days}}/${{sw.max_hold_days}}일)</span>`;
      const modeNote = s.swing_id === "none"
        ? '<span class="pill pill-gray">현재 선택 전략은 스윙 미적용</span>'
        : `<span class="pill pill-purple">현재 전략 스윙 적용 비중: ${{fmtW(s.swing_active_pct)}}</span>`;

      document.getElementById("swingMonitor").innerHTML = `
        <div class="card-head" style="margin-bottom:8px;">
          <div>
            <div class="asset-title" style="color:#5b21b6;">⚡ 원화 현물 금 RSI(14) 3주(15영업일) 분할 스윙 모니터</div>
            <div class="sub">${{sw.status_text}} · <strong>11~24:</strong> ${{st14.trades}}회 / 승률 ${{st14.win_rate_pct}}% / PF ${{st14.profit_factor}} · <strong>15~24:</strong> ${{st15.trades}}회 / 승률 ${{st15.win_rate_pct}}% / PF ${{st15.profit_factor}} · <strong>11~26:</strong> ${{st16.trades}}회 / 승률 ${{st16.win_rate_pct}}% / PF ${{st16.profit_factor}}</div>
          </div>
          <div class="badges">${{stageBadge}} ${{modeNote}}</div>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-label">현물 금 RSI(14)</div><div class="kpi-val ${{rsi < 30 ? 'pos' : (rsi >= 50 ? 'neg' : '')}}">${{rsi.toFixed(1)}}</div></div>
          <div class="kpi"><div class="kpi-label">1차 / 2차 매수선</div><div class="kpi-val" style="font-size:15px;">&lt; 30 (50%) / &lt; 25 (100%)</div></div>
          <div class="kpi"><div class="kpi-label">반등 익절 / 만기</div><div class="kpi-val" style="font-size:15px;">RSI ≥ 50 또는 15영업일</div></div>
          <div class="kpi"><div class="kpi-label">보유 경과 / 잔여일</div><div class="kpi-val" style="font-size:15px;">${{sw.stage > 0 ? sw.hold_days + '일 경과 (잔여 ' + sw.remain_days + '일)' : '대기 중'}}</div></div>
        </div>
        <div class="rsi-bar-wrap">
          <div class="rsi-bar-bg"><div class="rsi-marker" style="left:${{markerPos}}%;" title="RSI(14)=${{rsi}}"></div></div>
          <div class="rsi-scale"><span>0 (극단과매도)</span><span>25 (2차 풀캡)</span><span>30 (1차 진입)</span><span>50 (반등 익절)</span><span>100</span></div>
        </div>
      `;
    }}

    function renderCalculator(s) {{
      const capMan = Math.max(0, Number(document.getElementById("capInput").value) || 0);
      const capWon = capMan * 10000;
      const g = DATA.live_gold;
      const isKrx = selAcc === "krx_spot";
      const goldName = isKrx ? "KRX 금현물 (99.99% 1g 단위)" : "ACE KRX금현물";
      const goldTicker = isKrx ? "KRX금시장" : "411060";
      const items = [
        {{ name: goldName, ticker: goldTicker, pct: s.gold_weight_pct, prev: s.prev_gold_pct, price: isKrx ? 0 : g.nav_close, note: isKrx ? "KRX 금현물 계좌 (비과세)" : "" }},
        {{ name: "KODEX KOFR금리액티브 / CMA", ticker: "423160", pct: s.kofr_weight_pct, prev: s.prev_kofr_pct, price: g.kofr_nav, note: "" }},
      ];
      document.getElementById("allocGrid").innerHTML = items.map(it => {{
        const amtWon = Math.round(capWon * it.pct / 100);
        const sharesTxt = it.price > 0 ? `(약 ${{Math.floor(amtWon / it.price).toLocaleString()}}주)` : `(${{it.note}})`;
        return `
          <div class="alloc-box ${{it.pct > 0 ? 'active-alloc' : ''}}">
            <div class="alloc-name">${{it.name}} <span class="ticker">${{it.ticker}}</span></div>
            <div class="alloc-pct">${{fmtW(it.pct)}}</div>
            <div class="alloc-delta">${{fmtDelta(it.pct - it.prev)}}</div>
            <div class="alloc-krw">${{(amtWon / 10000).toLocaleString(undefined, {{maximumFractionDigits:1}})}}만 원 ${{sharesTxt}}</div>
          </div>
        `;
      }}).join("");
    }}

    function renderGoldDiag(s) {{
      const g = DATA.live_gold;
      const trBadge = s.trend_on ? `<span class="pill pill-green">${{s.engine_label}} ON</span>` : `<span class="pill pill-red">${{s.engine_label}} OFF</span>`;
      const posBadge = s.gold_weight_pct > 0 ? `<span class="pill pill-gold">현물 금 ${{fmtW(s.gold_weight_pct)}} 보유</span>` : `<span class="pill pill-gray">현금 대기 0%</span>`;
      document.getElementById("goldDiagCard").innerHTML = `
        <div class="card-head">
          <div>
            <div class="asset-title">🥇 ACE KRX금현물 실시간 추세·변동성·켈리 진단 <span class="ticker">411060</span></div>
            <div class="sub">기준가 ${{g.nav_close.toLocaleString()}}원 · MA50 ${{g.ma50_nav.toLocaleString()}}원 / MA120 ${{g.ma120_nav.toLocaleString()}}원 / MA150 ${{g.ma150_nav.toLocaleString()}}원 / MA200 ${{g.ma200_nav.toLocaleString()}}원</div>
          </div>
          <div class="badges">${{posBadge}} ${{trBadge}} <span class="pill ${{g.rsi14 < 30 ? 'pill-red' : 'pill-purple'}}">RSI(14) ${{g.rsi14.toFixed(1)}}</span></div>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-label">전일 등락</div><div class="kpi-val ${{g.ret_1d_pct >= 0 ? 'pos' : 'neg'}}">${{fmtPct(g.ret_1d_pct)}}</div></div>
          <div class="kpi"><div class="kpi-label">6M 모멘텀</div><div class="kpi-val ${{g.mom_6m_pct > 0 ? 'pos' : 'neg'}}">${{fmtPct(g.mom_6m_pct)}}</div></div>
          <div class="kpi"><div class="kpi-label">MA200 괴리율</div><div class="kpi-val ${{g.disp_ma200_pct >= 0 ? 'pos' : 'neg'}}">${{fmtPct(g.disp_ma200_pct)}}</div></div>
          <div class="kpi"><div class="kpi-label">축소기대수익(μ)</div><div class="kpi-val ${{g.ann_mu_pct >= 0 ? 'pos' : 'neg'}}">${{g.ann_mu_pct >= 0 ? '+' : ''}}${{g.ann_mu_pct.toFixed(1)}}%</div></div>
          <div class="kpi"><div class="kpi-label">보수변동성(σ)</div><div class="kpi-val">${{g.ann_vol_pct.toFixed(1)}}%</div></div>
          <div class="kpi"><div class="kpi-label">원시 켈리 f* / 추세비중</div><div class="kpi-val" style="font-size:14.5px;">${{g.raw_kelly_f.toFixed(2)}} → ${{fmtW(s.trend_weight_pct)}}</div></div>
        </div>
      `;
    }}

    function buildChartPair(eqId, ddId, labels, sData, sDd, pData, pDd, bhGold, sTitle, sCagr, sMdd, pCagr, pMdd, showPure) {{
      const eqSets = [
        {{ label: `${{sTitle}} (${{fmtPct(sCagr)}})`, data: sData, borderColor: "#b45309", borderWidth: 2.4, pointRadius: 0, tension: 0.1 }},
      ];
      if (showPure) {{
        eqSets.push({{ label: `순수 추세 비교 (${{fmtPct(pCagr)}})`, data: pData, borderColor: "#7c3aed", borderWidth: 1.5, borderDash: [5,3], pointRadius: 0, tension: 0.1 }});
      }}
      eqSets.push(
        {{ label: "원화 현물 금 단순보유 (B&H)", data: bhGold, borderColor: "#6b7280", borderWidth: 1.4, borderDash: [3,3], pointRadius: 0, tension: 0.1 }}
      );
      const eqInst = new Chart(document.getElementById(eqId), {{
        type: "line",
        data: {{ labels, datasets: eqSets }},
        options: {{
          responsive: true, maintainAspectRatio: false,
          interaction: {{ mode: "index", intersect: false }},
          plugins: {{ tooltip: {{ callbacks: {{ label: ctx => `${{ctx.dataset.label}}: ${{Number(ctx.parsed.y).toLocaleString()}}만 원` }} }} }},
          scales: {{ y: {{ type: "logarithmic", ticks: {{ callback: v => Number(v).toLocaleString() + "만" }} }}, x: {{ ticks: {{ maxTicksLimit: 12 }} }} }}
        }}
      }});

      const ddSets = [
        {{ label: `${{sTitle}} 낙폭 (MDD ${{sMdd.toFixed(1)}}%)`, data: sDd, borderColor: "#b45309", backgroundColor: "rgba(180,83,9,0.14)", fill: true, borderWidth: 1.5, pointRadius: 0 }},
      ];
      if (showPure) {{
        ddSets.push({{ label: `순수 추세 낙폭 (MDD ${{pMdd.toFixed(1)}}%)`, data: pDd, borderColor: "#7c3aed", borderDash: [4,3], borderWidth: 1.2, pointRadius: 0 }});
      }}
      const ddInst = new Chart(document.getElementById(ddId), {{
        type: "line",
        data: {{ labels, datasets: ddSets }},
        options: {{
          responsive: true, maintainAspectRatio: false,
          interaction: {{ mode: "index", intersect: false }},
          plugins: {{ tooltip: {{ callbacks: {{ label: ctx => `${{ctx.dataset.label}}: ${{Number(ctx.parsed.y).toFixed(2)}}%` }} }} }},
          scales: {{ y: {{ max: 0, ticks: {{ callback: v => v + "%" }} }}, x: {{ ticks: {{ maxTicksLimit: 12 }} }} }}
        }}
      }});
      return [eqInst, ddInst];
    }}

    function renderTripleCharts(s, sPure) {{
      if (eq14Inst) eq14Inst.destroy();
      if (dd14Inst) dd14Inst.destroy();
      if (eq15Inst) eq15Inst.destroy();
      if (dd15Inst) dd15Inst.destroy();
      if (eq16Inst) eq16Inst.destroy();
      if (dd16Inst) dd16Inst.destroy();

      const acc = s.accounts[selAcc];
      const pAcc = sPure.accounts[selAcc];
      const s15 = DATA.benchmark.start_2015_pos;
      const cut = DATA.benchmark.end_2024_pos + 1;
      const showPure = s.swing_id !== "none";

      [eq14Inst, dd14Inst] = buildChartPair(
        "eqChart14", "ddChart14",
        DATA.benchmark.dates.slice(0, cut),
        acc.series.strategy.slice(0, cut), acc.series.dd_pct.slice(0, cut),
        pAcc.series.strategy.slice(0, cut), pAcc.series.dd_pct.slice(0, cut),
        DATA.benchmark.bh_gold.slice(0, cut),
        s.title, acc.metrics_11_24.cagr_pct, acc.metrics_11_24.mdd_pct,
        pAcc.metrics_11_24.cagr_pct, pAcc.metrics_11_24.mdd_pct, showPure
      );

      const s15Eq = rebase1000(acc.series.strategy.slice(s15, cut));
      const p15Eq = rebase1000(pAcc.series.strategy.slice(s15, cut));
      [eq15Inst, dd15Inst] = buildChartPair(
        "eqChart15", "ddChart15",
        DATA.benchmark.dates.slice(s15, cut),
        s15Eq, ddFromEq(s15Eq),
        p15Eq, ddFromEq(p15Eq),
        rebase1000(DATA.benchmark.bh_gold.slice(s15, cut)),
        s.title, acc.metrics_15_24.cagr_pct, acc.metrics_15_24.mdd_pct,
        pAcc.metrics_15_24.cagr_pct, pAcc.metrics_15_24.mdd_pct, showPure
      );

      [eq16Inst, dd16Inst] = buildChartPair(
        "eqChart16", "ddChart16",
        DATA.benchmark.dates,
        acc.series.strategy, acc.series.dd_pct,
        pAcc.series.strategy, pAcc.series.dd_pct,
        DATA.benchmark.bh_gold,
        s.title, acc.metrics_11_26.cagr_pct, acc.metrics_11_26.mdd_pct,
        pAcc.metrics_11_26.cagr_pct, pAcc.metrics_11_26.mdd_pct, showPure
      );
    }}

    function renderAll() {{
      const s = getStrat(selEng, selSz, selSw);
      const sPure = getStrat(selEng, selSz, "none");
      const acc = s.accounts[selAcc];
      const pAcc = sPure.accounts[selAcc];
      const accMeta = ACC_MAP[selAcc];
      const m14 = acc.metrics_11_24, m15 = acc.metrics_15_24, m16 = acc.metrics_11_26;

      document.querySelectorAll("#engBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.eng === selEng));
      document.querySelectorAll("#szBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.sz === selSz));
      document.querySelectorAll("#swBtns .seg-btn").forEach(b => b.classList.toggle("swing-active", b.dataset.sw === selSw));
      document.querySelectorAll("#accBtns .seg-btn").forEach(b => b.classList.toggle("acc-active", b.dataset.acc === selAcc));
      document.getElementById("engDesc").textContent = s.engine_desc;
      document.getElementById("szDesc").textContent = s.sizing_desc;
      document.getElementById("swDesc").textContent = s.swing_desc;
      document.getElementById("accDesc").textContent = accMeta.desc;

      // Hero
      const hero = document.getElementById("heroBox");
      let bg = "linear-gradient(135deg, #4b5563 0%, #374151 100%)", regTxt = `🛡️ 방어 국면 · KOFR/CMA 100% 대피 (${{s.title}})`;
      if (s.trend_on && s.swing_active_pct > 0) {{
        bg = "linear-gradient(135deg, #92400e 0%, #6d28d9 100%)";
        regTxt = `🥇⚡ 복합 국면 · 금 추세 + RSI(14) 과매도 스윙 동시 보유 (${{s.title}})`;
      }} else if (s.trend_on) {{
        bg = "linear-gradient(135deg, #92400e 0%, #d97706 100%)";
        regTxt = `🥇 상승 추세 국면 · 원화 현물 금 보유 (${{s.title}})`;
      }} else if (s.swing_active_pct > 0) {{
        bg = "linear-gradient(135deg, #6d28d9 0%, #7c3aed 100%)";
        regTxt = `⚡ 중기 스윙 발동 · 현물 금 과매도 반등 노림 (${{s.title}})`;
      }}
      hero.style.background = bg;
      document.getElementById("heroRegime").textContent = regTxt;
      document.getElementById("heroActionBadge").textContent = `오늘 액션: ${{s.action_title}}`;
      document.getElementById("heroMain").textContent = s.pos_summary;
      document.getElementById("heroSub").innerHTML = `
        <span>기준 계좌: <strong>${{accMeta.short_label}}</strong></span>
        <span>11~24(14년): <strong>${{fmtPct(m14.cagr_pct)}}</strong> (MDD ${{m14.mdd_pct.toFixed(1)}}%)</span>
        <span>15~24(10년): <strong>${{fmtPct(m15.cagr_pct)}}</strong> (MDD ${{m15.mdd_pct.toFixed(1)}}%)</span>
        <span>11~26(15.9년): <strong>${{fmtPct(m16.cagr_pct)}}</strong> (MDD ${{m16.mdd_pct.toFixed(1)}}% / Shp ${{m16.ex_sharpe.toFixed(2)}})</span>
      `;

      renderSwingMonitor(s);
      document.getElementById("actionReasonText").textContent = `기준일 ${{s.as_of_date}} 종가 판정: ${{s.action_title}} — ${{s.action_detail}}`;
      renderCalculator(s);
      renderGoldDiag(s);

      // KPI Strip 14
      const d14 = m14.cagr_pct - pAcc.metrics_11_24.cagr_pct;
      document.getElementById("title14").textContent = `📊 [검증 1] 2011 ~ 2024 (${{m14.years}}년 · 25~26 급등락 제외) — ${{accMeta.label}}`;
      document.getElementById("kpiStrip14").innerHTML = [
        ["14년 최종자산", `${{m14.final_equity_man.toLocaleString()}}만 원`, "2011.01 1,000만 원 시작", "pos"],
        ["14년 CAGR", fmtPct(m14.cagr_pct), s.swing_id === "none" ? `금 B&H: ${{fmtPct(DATA.benchmark.bh_11_24_cagr)}}` : `순수추세 대비 ${{d14 >= 0 ? '+' : ''}}${{d14.toFixed(2)}}%p`, "pos"],
        ["14년 MDD", `${{m14.mdd_pct.toFixed(1)}}%`, `금 B&H MDD: ${{DATA.benchmark.bh_11_24_mdd.toFixed(1)}}%`, "neg"],
        ["초과샤프 / 칼마", `${{m14.ex_sharpe.toFixed(2)}} / ${{m14.calmar.toFixed(2)}}`, `연 변동성 ${{m14.vol_pct.toFixed(1)}}%`, ""],
        ["금 암흑기 (2011~18)", `${{m14.dark_cagr_pct >= 0 ? '+' : ''}}${{m14.dark_cagr_pct.toFixed(1)}}%`, `구간 MDD ${{m14.dark_mdd_pct.toFixed(1)}}%`, m14.dark_cagr_pct >= 0 ? "pos" : "neg"],
        ["상승기 (2019~24)", `${{m14.bull_cagr_pct >= 0 ? '+' : ''}}${{m14.bull_cagr_pct.toFixed(1)}}%`, `평균 비중 ${{m14.avg_weight_pct}}%`, "pos"],
      ].map(([l, v, sub, cls]) => `<div class="stat-card"><div class="stat-label">${{l}}</div><div class="stat-val ${{cls}}">${{v}}</div><div class="stat-sub">${{sub}}</div></div>`).join("");

      // KPI Strip 15
      const d15 = m15.cagr_pct - pAcc.metrics_15_24.cagr_pct;
      document.getElementById("title15").textContent = `📊 [검증 2] 2015 ~ 2024 (${{m15.years}}년 · 11~14 및 25~26 제외) — ${{accMeta.label}}`;
      document.getElementById("kpiStrip15").innerHTML = [
        ["10년 최종자산", `${{m15.final_equity_man.toLocaleString()}}만 원`, "2015.01 1,000만 원 시작", "pos"],
        ["10년 CAGR", fmtPct(m15.cagr_pct), s.swing_id === "none" ? `금 B&H: ${{fmtPct(DATA.benchmark.bh_15_24_cagr)}}` : `순수추세 대비 ${{d15 >= 0 ? '+' : ''}}${{d15.toFixed(2)}}%p`, "pos"],
        ["10년 MDD", `${{m15.mdd_pct.toFixed(1)}}%`, `금 B&H MDD: ${{DATA.benchmark.bh_15_24_mdd.toFixed(1)}}%`, "neg"],
        ["초과샤프 / 칼마", `${{m15.ex_sharpe.toFixed(2)}} / ${{m15.calmar.toFixed(2)}}`, `연 변동성 ${{m15.vol_pct.toFixed(1)}}%`, ""],
        ["전반 5년 (2015~19)", `${{m15.first5_cagr_pct >= 0 ? '+' : ''}}${{m15.first5_cagr_pct.toFixed(1)}}%`, `구간 MDD ${{m15.first5_mdd_pct.toFixed(1)}}%`, m15.first5_cagr_pct >= 0 ? "pos" : "neg"],
        ["후반 5년 (2020~24)", `${{m15.last5_cagr_pct >= 0 ? '+' : ''}}${{m15.last5_cagr_pct.toFixed(1)}}%`, `평균 비중 ${{m15.avg_weight_pct}}%`, "pos"],
      ].map(([l, v, sub, cls]) => `<div class="stat-card"><div class="stat-label">${{l}}</div><div class="stat-val ${{cls}}">${{v}}</div><div class="stat-sub">${{sub}}</div></div>`).join("");

      // KPI Strip 16
      const d16 = m16.cagr_pct - pAcc.metrics_11_26.cagr_pct;
      document.getElementById("title16").textContent = `📊 [검증 3] 2011 ~ 2026 (${{m16.years}}년 · 전체 풀사이클) — ${{accMeta.label}}`;
      document.getElementById("kpiStrip16").innerHTML = [
        ["15.9년 최종자산", `${{m16.final_equity_man.toLocaleString()}}만 원`, "2011.01 1,000만 원 시작", "pos"],
        ["15.9년 CAGR", fmtPct(m16.cagr_pct), `금 B&H ${{fmtPct(DATA.benchmark.bh_11_26_cagr)}} 대비 ${{(m16.cagr_pct - DATA.benchmark.bh_11_26_cagr) >= 0 ? '+' : ''}}${{(m16.cagr_pct - DATA.benchmark.bh_11_26_cagr).toFixed(2)}}%p`, "pos"],
        ["15.9년 MDD", `${{m16.mdd_pct.toFixed(1)}}%`, `금 B&H MDD: ${{DATA.benchmark.bh_11_26_mdd.toFixed(1)}}%`, "neg"],
        ["초과샤프 / 칼마", `${{m16.ex_sharpe.toFixed(2)}} / ${{m16.calmar.toFixed(2)}}`, `순수추세 대비 ${{d16 >= 0 ? '+' : ''}}${{d16.toFixed(2)}}%p`, ""],
        ["2026년 YTD (급락장)", `${{m16.y26_ret_pct >= 0 ? '+' : ''}}${{m16.y26_ret_pct.toFixed(1)}}%`, `금 B&H 2026: -25.3%`, m16.y26_ret_pct >= 0 ? "pos" : "neg"],
        ["평균 비중 / 연회전", `${{m16.avg_weight_pct}}%`, `연 회전 ${{m16.ann_turnover.toFixed(1)}}회 (총 ${{m16.total_switches}}회)`, ""],
      ].map(([l, v, sub, cls]) => `<div class="stat-card"><div class="stat-label">${{l}}</div><div class="stat-val ${{cls}}">${{v}}</div><div class="stat-sub">${{sub}}</div></div>`).join("");

      // Yearly Grid
      const bhMap = Object.fromEntries(DATA.benchmark.bh_yearly.map(x => [x.year, x.ret_pct]));
      document.getElementById("yrGrid").innerHTML = acc.yearly.map(y => {{
        const cls = y.year <= 2018 ? "dark-yr" : (y.year >= 2025 ? "rally-yr" : "");
        const bhv = bhMap[y.year] ?? 0;
        return `
          <div class="yr-chip ${{cls}}">
            <div class="y">${{y.year}}년</div>
            <div class="r ${{y.ret_pct >= 0 ? 'pos' : 'neg'}}">${{y.ret_pct >= 0 ? '+' : ''}}${{y.ret_pct.toFixed(1)}}%</div>
            <div class="bh">금 ${{bhv >= 0 ? '+' : ''}}${{bhv.toFixed(1)}}%</div>
          </div>
        `;
      }}).join("");

      // Comparison Table
      document.querySelectorAll("#cmpFilterBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.cmp === cmpFilter));
      document.getElementById("cmpTitle").innerHTML = `🏆 원화 현물 금 전략 비교 (${{accMeta.short_label}}) <span style="font-size:12px;color:#6b7280;font-weight:500;">(행 클릭 시 즉시 전환)</span>`;
      let cmpIds = [];
      if (cmpFilter === "featured") {{
        cmpIds = [
          "dma50_200_half_rsi60", "dma50_200_vt14_rsi60", "dma50_200_half_none", "dma50_200_fixed_rsi60",
          "mom120_ma150_half_rsi60", "mom120_ma150_vt14_rsi60", "mom120_ma150_full_rsi60",
          "dma40_120_half_rsi60", "dma40_120_vt14_rsi60",
          "tsmom120_ma120_half_rsi60", "tsmom120_ma120_vt14_rsi60", "dma50_200_fixed_none",
        ];
      }} else if (cmpFilter === "cur_eng") {{
        cmpIds = DATA.strategy_order.filter(id => id.startsWith(`${{selEng}}_`));
      }} else {{
        cmpIds = DATA.strategy_order;
      }}
      const tbody = document.getElementById("compareTbody");
      tbody.innerHTML = cmpIds.map(id => {{
        const st = DATA.strategies[id];
        const sa = st.accounts[selAcc];
        const a14 = sa.metrics_11_24, a15 = sa.metrics_15_24, a16 = sa.metrics_11_26;
        const isSel = id === s.id;
        return `
          <tr class="clickable ${{isSel ? 'selected-row' : ''}}" data-eng="${{st.engine_id}}" data-sz="${{st.sizing_id}}" data-sw="${{st.swing_id}}">
            <td>${{isSel ? "▶ " : ""}}<strong>${{st.title}}</strong></td>
            <td>${{st.pos_summary}}</td>
            <td class="col-sep pos"><strong>${{fmtPct(a14.cagr_pct)}}</strong></td>
            <td class="neg">${{a14.mdd_pct.toFixed(1)}}%</td>
            <td class="col-sep pos"><strong>${{fmtPct(a15.cagr_pct)}}</strong></td>
            <td class="neg">${{a15.mdd_pct.toFixed(1)}}%</td>
            <td class="col-sep pos"><strong>${{fmtPct(a16.cagr_pct)}}</strong></td>
            <td class="neg">${{a16.mdd_pct.toFixed(1)}}%</td>
            <td><strong>${{a16.ex_sharpe.toFixed(2)}}</strong></td>
            <td class="${{a16.y26_ret_pct >= 0 ? 'pos' : 'neg'}}">${{a16.y26_ret_pct >= 0 ? '+' : ''}}${{a16.y26_ret_pct.toFixed(1)}}%</td>
            <td>${{a16.ann_turnover.toFixed(1)}}x</td>
          </tr>
        `;
      }}).join("");
      tbody.querySelectorAll("tr.clickable").forEach(tr => {{
        tr.addEventListener("click", () => {{
          selEng = tr.dataset.eng; selSz = tr.dataset.sz; selSw = tr.dataset.sw;
          renderAll();
        }});
      }});

      // Breakdown & Events
      const bd = s.days_breakdown;
      document.getElementById("breakdownStrip").innerHTML = [
        ["금 추세 보유일", `${{bd.trend_days.toLocaleString()}}일 (${{bd.trend_pct}}%)`, "15.9년 추세 엔진 가동 비중"],
        ["RSI(14) 스윙 보유일", `${{bd.swing_days.toLocaleString()}}일 (${{bd.swing_pct}}%)`, "중기 과매도 3주 반등 매매"],
        ["KOFR 현금 보유일", `${{bd.cash_days.toLocaleString()}}일 (${{bd.cash_pct}}%)`, "부분/전액 현금 보유 일수"],
      ].map(([l, v, sub]) => `<div class="stat-card"><div class="stat-label">${{l}}</div><div class="stat-val" style="font-size:17px;">${{v}}</div><div class="stat-sub">${{sub}}</div></div>`).join("");

      document.querySelectorAll("#evFilterBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.ev === evFilter));
      const evList = evFilter === "trend" ? s.trend_events : (evFilter === "swing" ? s.swing_events : s.recent_events);
      document.getElementById("eventsTitle").textContent = `🔄 최근 매매·스윙·비중조절 이력 (${{s.title}}, 최근 ${{evList.length}}회)`;
      document.getElementById("eventsTbody").innerHTML = evList.length === 0
        ? '<tr><td colspan="6" style="text-align:center;color:#6b7280;">해당 필터에 최근 이력이 없습니다.</td></tr>'
        : evList.map(ev => `
          <tr>
            <td>${{ev.date}}</td>
            <td>${{ev.from}} &rarr; <strong>${{ev.to}}</strong></td>
            <td>${{ev.reason}}</td>
            <td>${{ev.mom6m !== null ? (ev.mom6m >= 0 ? '+' : '') + ev.mom6m.toFixed(1) + '%' : '-'}}</td>
            <td>${{ev.rsi14.toFixed(1)}}</td>
            <td>${{ev.vol_pct.toFixed(1)}}%</td>
          </tr>
        `).join("");

      renderTripleCharts(s, sPure);
    }}

    document.querySelectorAll("#engBtns .seg-btn").forEach(b => b.addEventListener("click", () => {{ selEng = b.dataset.eng; renderAll(); }}));
    document.querySelectorAll("#szBtns .seg-btn").forEach(b => b.addEventListener("click", () => {{ selSz = b.dataset.sz; renderAll(); }}));
    document.querySelectorAll("#swBtns .seg-btn").forEach(b => b.addEventListener("click", () => {{ selSw = b.dataset.sw; renderAll(); }}));
    document.querySelectorAll("#accBtns .seg-btn").forEach(b => b.addEventListener("click", () => {{ selAcc = b.dataset.acc; renderAll(); }}));
    document.querySelectorAll("#evFilterBtns .seg-btn").forEach(b => b.addEventListener("click", () => {{ evFilter = b.dataset.ev; renderAll(); }}));
    document.querySelectorAll("#cmpFilterBtns .seg-btn").forEach(b => b.addEventListener("click", () => {{ cmpFilter = b.dataset.cmp; renderAll(); }}));
    document.getElementById("capInput").addEventListener("input", () => renderCalculator(getStrat(selEng, selSz, selSw)));

    renderAll();
  </script>
</body>
</html>
"""


def main():
    print("[1/4] KOFIA DIS 공식 ACE KRX금현물(411060) · KOFR · CD91 갱신 및 2009~2026 원화 금 시계열 연결 중...")
    s = get_session()
    raw_ace = update_csv_data(s, GOLD_META["ace_gold"])
    raw_kofr = update_csv_data(s, GOLD_META["kofr"])
    raw_k200 = update_csv_data(s, GOLD_META["k200"])

    ace_al = reconstruct_total_return_nav(raw_ace)
    kofr_al = reconstruct_total_return_nav(raw_kofr)
    k200_al = reconstruct_total_return_nav(raw_k200)
    df = build_krw_gold_series(ace_al, kofr_al, k200_al)
    print(f"  - 원화 현물 금 연속 시계열: {len(df)}영업일 ({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})")

    print("[2/4] 원화 현물 금 RSI(14)<30/25 3주 분할 스윙 엔진 계산 중...")
    bt_idx = df.index[df.index >= pd.Timestamp(GOLD_CONFIG["bt_start"])]
    swing_bundle = compute_gold_swing_signal(df["adj_close"], df["total_ret"], bt_idx)
    ls = swing_bundle["live"]
    print(f"  - 11~24: {ls['stats_11_24']} | 15~24: {ls['stats_15_24']} | 11~26: {ls['stats_11_26']}")

    print("[3/4] 48개 전략 조합 × 3개 계좌 기준 계산 중 (엔진 4종 × 사이징 4종 × 스윙 3종)...")
    ind = prepare_indicators(df)
    strategies = {}
    order = []
    bench = None
    live_gold = None
    for eng_opt in GOLD_CONFIG["engine_options"]:
        for sz_opt in GOLD_CONFIG["sizing_options"]:
            for sw_opt in GOLD_CONFIG["swing_options"]:
                res, b, lg = run_gold_variant(df, ind, eng_opt, sz_opt, sw_opt, swing_bundle)
                strategies[res["id"]] = res
                order.append(res["id"])
                if bench is None:
                    bench = b
                    live_gold = lg

    now_kst = (dt.datetime.utcnow() + dt.timedelta(hours=9)).strftime("%Y-%m-%d %H:%M:%S KST")
    default_id = GOLD_CONFIG["default_strategy_id"]
    default_s = strategies[default_id]
    payload = {
        "generated_at_kst": now_kst,
        "as_of_date": default_s["as_of_date"],
        "default_strategy_id": default_id,
        "strategy_order": order,
        "account_options": GOLD_CONFIG["account_options"],
        "live_gold": live_gold,
        "live_swing": ls,
        "benchmark": bench,
        "strategies": strategies,
    }

    print("[4/4] 별도 원화 현물 금 대시보드(docs/gold/index.html) & JSON 발행 중...")
    slim_json = {
        "generated_at_kst": now_kst,
        "as_of_date": default_s["as_of_date"],
        "default_strategy_id": default_id,
        "live_gold": live_gold,
        "live_swing": ls,
        "strategies": {
            k: {
                **{kk: vv for kk, vv in v.items() if kk != "accounts"},
                "accounts": {
                    ak: {akk: avv for akk, avv in av.items() if akk != "series"}
                    for ak, av in v["accounts"].items()
                },
            }
            for k, v in strategies.items()
        },
    }
    json_path = os.path.join(GOLD_DOCS_DIR, "latest_gold_signal.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(slim_json, f, ensure_ascii=False, indent=2)

    html = build_gold_html(payload)
    html_path = os.path.join(GOLD_DOCS_DIR, "index.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print("\n" + "=" * 126)
    print(f" [원화 현물 금 전략 요약] 기준일: {default_s['as_of_date']} | 금 단순보유 11~26: {bench['bh_11_26_cagr']:+.2f}% / MDD {bench['bh_11_26_mdd']:.1f}%")
    print("=" * 126)
    for sid in [
        "dma50_200_half_rsi60", "dma50_200_vt14_rsi60", "dma50_200_half_none",
        "mom120_ma150_half_rsi60", "dma40_120_half_rsi60", "tsmom120_ma120_half_rsi60",
    ]:
        st = strategies[sid]
        e16 = st["accounts"]["taxfree_etf"]["metrics_11_26"]
        k16 = st["accounts"]["krx_spot"]["metrics_11_26"]
        g16 = st["accounts"]["general_etf"]["metrics_11_26"]
        print(
            f" - {st['title']:36s} | 절세ETF: {e16['cagr_pct']:+5.2f}%/{e16['mdd_pct']:5.1f}%/Shp {e16['ex_sharpe']:.2f} | "
            f"KRX금: {k16['cagr_pct']:+5.2f}%/{k16['mdd_pct']:5.1f}% | 일반ETF: {g16['cagr_pct']:+5.2f}%"
        )
    print("=" * 126)
    print(f"[완료] {html_path} ({os.path.getsize(html_path)//1024}KB) 발행 완료.")


if __name__ == "__main__":
    main()
