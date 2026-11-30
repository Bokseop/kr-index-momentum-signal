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
NQ_DOCS_DIR = os.path.join(BASE_DIR, "docs", "nasdaq")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(NQ_DOCS_DIR, exist_ok=True)

# ==============================================================================
# 국내 상장 미국 나스닥100 ETF (TIGER 미국나스닥100, 133690) 전용 시그널 엔진 (2011~2026)
# - 2010-10-15 ~ 최신일: 100% 실제 KOFIA DIS 공식 TIGER 미국나스닥100 (KR5225652084)
# - 2009-01-02 ~ 2010-10-14: 상장 전 MA200 워밍업 전용 (미래에셋미국인덱스모 × BOK 환율)
# - 백테스트 구간(2011-01-03 ~ 최신일)은 100.0% 실제 ETF 수정기준가 실데이터!
# ==============================================================================
NQ_META = {
    "nq": {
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
    "k200": {
        "name": "KODEX 200 (CD91 기준금리 참조)",
        "ticker": "069500",
        "kofia_cd": "KR5105352888",
        "csv": "kodex_200_nav.csv",
        "start_year": 2009,
    },
}

NQ_CONFIG = {
    "engine_options": [
        {
            "id": "dma20_200",
            "label": "듀얼MA (20/200)",
            "short_label": "듀얼MA 20/200",
            "desc": "20일선 > 200일선 추세 유지 — 2022 폭락(-30.9%)을 -5~-8%로 방어 & 2026 +12~15% (샤프·칼마 최강 권장)",
        },
        {
            "id": "ma200_or_50",
            "label": "MA200 또는 MA50",
            "short_label": "MA200|MA50",
            "desc": "200일선 또는 50일선 중 하나라도 ON이면 보유 — 나스닥 특유의 V자 급반등 포착 (최고 CAGR +18.15%)",
        },
        {
            "id": "dma50_200",
            "label": "듀얼MA (50/200)",
            "short_label": "듀얼MA 50/200",
            "desc": "50일선 > 200일선 초저회전 장기 추세 (연회전 1~2회, 15~24 10년 CAGR +21.39%)",
        },
        {
            "id": "ma150",
            "label": "일간 MA150",
            "short_label": "일간 MA150",
            "desc": "일간 150일선(3일 확인 / ±1% 돌파) 기준 빠른 하락장 이탈 (최저 MDD 방어형)",
        },
    ],
    "sizing_options": [
        {
            "id": "vt22",
            "label": "변동성 타겟 22%",
            "desc": "연 변동성 22% 목표 역비례 사이징 — CAGR +17.80% · MDD -20.1% · 샤프 0.96 · 칼마 0.88 (밸런스 1위 권장)",
        },
        {
            "id": "fixed",
            "label": "고정 100%",
            "desc": "추세 ON 시 100% 고정 보유 — 최고 CAGR(+18.12~18.15%) 추구, 단순보유(+18.48%)에 가장 근접",
        },
        {
            "id": "vt20",
            "label": "변동성 타겟 20%",
            "desc": "연 변동성 20% 보수적 목표 — 2022년 -3.3%, 2026년 +16.6% 초방어형 (샤프 0.96~0.97)",
        },
        {
            "id": "full",
            "label": "풀 켈리 (1.0x)",
            "desc": "축소추정 켈리 f* 100% 자동 비중 조절 (고변동성 급락기 자동 감축)",
        },
    ],
    "swing_options": [
        {
            "id": "rsi2",
            "label": "유휴 100% RSI(2) 단기반등 (최고 CAGR·샤프)",
            "short_label": "유휴100% RSI2",
            "cap": 1.00,
            "rsi_key": "rsi2",
            "desc": "래리 코너스식 RSI(2)<10(1차 50%)→<5(2차 100%) 진입, RSI≥65 또는 7영업일 청산 (승률 80.1% · PF 2.76 · 단기 체결 민감)",
        },
        {
            "id": "rsi14",
            "label": "유휴 100% RSI(14) 중기스윙 (저회전·지연무적)",
            "short_label": "유휴100% RSI14",
            "cap": 1.00,
            "rsi_key": "rsi14",
            "desc": "중기 과매도 RSI(14)<35(1차 50%)→<28(2차 100%) 진입, RSI≥55 또는 20영업일 청산 (승률 75.7% · PF 3.49 · 연회전 2.4x · 체결지연 강함)",
        },
        {
            "id": "none",
            "label": "스윙 미사용 (순수 추세)",
            "short_label": "순수 추세",
            "cap": 0.0,
            "rsi_key": None,
            "desc": "나스닥100 추세 + 사이징 엔진만 단독 실행 (비교 기준)",
        },
    ],
    "account_options": [
        {
            "id": "taxfree_etf",
            "label": "절세계좌 (연금저축·IRP·ISA)",
            "short_label": "절세 ETF (0.05% · 비과세)",
            "fee": 0.0005,
            "capgain_tax": 0.0,
            "desc": "연금저축·IRP·ISA에서 TIGER 미국나스닥100(133690) 운용 — 매매차익 비과세/과세이연(0%), 편도 0.05% (적극 권장)",
        },
        {
            "id": "general_etf",
            "label": "일반 위탁계좌 (15.4% 과세)",
            "short_label": "일반 ETF (0.05% · 15.4%세후)",
            "fee": 0.0005,
            "capgain_tax": 0.154,
            "desc": "일반계좌 매도 시 실현차익·분배금 15.4% 배당소득세 정확 원천징수 — 잦은 매도 시 과세이연 효과가 사라져 세후 CAGR 약 -2.5%p 감소",
        },
        {
            "id": "stress_etf",
            "label": "절세계좌 보수적 비용 (0.15%)",
            "short_label": "보수 스트레스 (편도 0.15%)",
            "fee": 0.0015,
            "capgain_tax": 0.0,
            "desc": "슬리피지·호가 스프레드를 3배(편도 0.15% / 왕복 0.30%) 보수 적용한 절세계좌 스트레스 검증",
        },
    ],
    "kelly_mu_win": 120,
    "kelly_erp_prior": 0.12,
    "kelly_mu_cap": 0.22,
    "kelly_vol_fast": 20,
    "kelly_vol_win": 60,
    "kelly_rebal_band": 0.10,
    "confirm_days": 3,
    "breakout_pct": 0.01,
    "rf_tax_rate": 0.154,
    "bt_start": "2011-01-03",
    "bt_15_start": "2015-01-02",
    "bt_mid_end": "2024-12-31",
    "default_strategy_id": "dma20_200_vt22_rsi2",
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


def build_nasdaq_series(nq_al: pd.DataFrame, kofr_al: pd.DataFrame, k200_al: pd.DataFrame) -> pd.DataFrame:
    warm_raw = pd.read_csv(os.path.join(DATA_DIR, "mirae_us_idx_warmup_2009_2010.csv"), parse_dates=["date"])
    warm = reconstruct_total_return_nav(warm_raw)
    fx = pd.read_csv(os.path.join(DATA_DIR, "bok_usdkrw_2009_2026.csv"), parse_dates=["date"]).set_index("date").sort_index()["usdkrw"]

    nq_start = nq_al.index[0]
    pre_idx = warm.index[warm.index < nq_start].intersection(fx.index).sort_values()
    post_idx = nq_al.index.sort_values()
    full_idx = pre_idx.union(post_idx).sort_values()

    r_pre = (1.0 + warm["total_ret"].reindex(pre_idx).fillna(0.0)) * (1.0 + fx.reindex(pre_idx).pct_change().fillna(0.0)) - 1.0
    r_nq = pd.Series(0.0, index=full_idx)
    r_nq.loc[pre_idx] = r_pre
    r_nq.loc[post_idx] = nq_al["total_ret"].loc[post_idx]
    r_nq.iloc[0] = 0.0

    raw_px = (1.0 + r_nq).cumprod()
    scale_adj = float(nq_al["adj_close"].iloc[0]) / float(raw_px.loc[nq_start])
    scale_nav = float(nq_al["nav_close"].iloc[0]) / float(raw_px.loc[nq_start])

    adj_close = raw_px * scale_adj
    nav_close = raw_px * scale_nav
    adj_close.loc[post_idx] = nq_al["adj_close"].loc[post_idx]
    nav_close.loc[post_idx] = nq_al["nav_close"].loc[post_idx]

    div_ret = pd.Series(0.0, index=full_idx)
    div_ret.loc[post_idx] = nq_al["div_ret"].loc[post_idx]

    cd91_s = k200_al["cd91"].reindex(full_idx).replace(0.0, np.nan).ffill().bfill()
    cd91_daily = (1.0 + cd91_s / 100.0) ** (1.0 / 252.0) - 1.0
    rf_ret = kofr_al["total_ret"].reindex(full_idx).fillna(cd91_daily)
    kofr_nav_s = kofr_al["nav_close"].reindex(full_idx).ffill().bfill()

    return pd.DataFrame({
        "nav_close": nav_close,
        "adj_close": adj_close,
        "total_ret": r_nq,
        "div_ret": div_ret,
        "rf_ret": rf_ret,
        "rf_at": rf_ret * (1.0 - NQ_CONFIG["rf_tax_rate"]),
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


def compute_rsi(close: pd.Series, period: int) -> pd.Series:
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


def compute_swing_bundle(close: pd.Series, tot_ret: pd.Series, bt_idx: pd.DatetimeIndex,
                         rsi_len: int, e1: float, e2: float, ext: float, mh: int, label_prefix: str) -> dict:
    rsi_s = compute_rsi(close, rsi_len)
    fee = 0.0005
    start_15 = pd.Timestamp(NQ_CONFIG["bt_15_start"])
    mid_end = pd.Timestamp(NQ_CONFIG["bt_mid_end"])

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
        rd = float(tot_ret.loc[d])
        if not in_p:
            if rv < e1:
                in_p, ep, hd = True, px, 0
                if rv < e2:
                    cf, cst = 1.0, 2
                    rsn = f"{label_prefix} 극단 과매도 RSI({rsi_len})={rv:.1f}<{e2:.0f} → 1·2차 동시 진입"
                else:
                    cf, cst = 0.5, 1
                    rsn = f"{label_prefix} 과매도 RSI({rsi_len})={rv:.1f}<{e1:.0f} → 1차 분할 진입"
            else:
                cf, cst = 0.0, 0
                rsn = f"{label_prefix} 스윙 대기 (RSI({rsi_len})={rv:.1f})"
        else:
            hd += 1
            if rv >= ext:
                in_p, cf, cst = False, 0.0, 0
                rsn = f"{label_prefix} RSI({rsi_len})={rv:.1f}≥{ext:.0f} 반등 익절 ({hd}일 보유)"
                hd, ep = 0, 0.0
            elif hd >= mh:
                in_p, cf, cst = False, 0.0, 0
                rsn = f"{label_prefix} {mh}영업일 만기 청산 (RSI={rv:.1f})"
                hd, ep = 0, 0.0
            else:
                if cst == 1 and rv < e2:
                    cf, cst = 1.0, 2
                    rsn = f"{label_prefix} 추가 과매도 RSI({rsi_len})={rv:.1f}<{e2:.0f} → 2차 증액 ({hd}/{mh}일)"
                else:
                    rsn = f"{label_prefix} 스윙 {cst}차 보유 중 ({hd}/{mh}일, RSI={rv:.1f})"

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
    return {
        "rsi_series": rsi_s,
        "frac": frac,
        "stage": stage,
        "days": days,
        "reasons": reasons,
        "live": {
            "rsi_len": rsi_len,
            "entry_1": e1,
            "entry_2": e2,
            "exit_rsi": ext,
            "rsi": round(cur_rsi, 1),
            "stage": int(stage[-1]),
            "hold_days": int(days[-1]),
            "max_hold_days": mh,
            "remain_days": max(0, mh - int(days[-1])) if stage[-1] > 0 else 0,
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


def fmt_nq_pos(wn: float) -> str:
    pn = round(wn * 100, 1)
    pc = round(max(0.0, 100.0 - pn), 1)
    def fp(v):
        return f"{int(v)}%" if abs(v - round(v)) < 0.05 else f"{v:.1f}%"
    parts = []
    if pn >= 0.5:
        parts.append(f"나스닥100 {fp(pn)}")
    if pc >= 0.5 or not parts:
        parts.append(f"KOFR {fp(pc)}")
    return " + ".join(parts)


def prepare_indicators(df: pd.DataFrame) -> dict:
    close = df["adj_close"]
    ret_s = df["total_ret"]
    rf_s = df["rf_ret"]

    prior = NQ_CONFIG["kelly_erp_prior"]
    mu_cap = NQ_CONFIG["kelly_mu_cap"]
    long_mu = ((ret_s - rf_s).expanding(min_periods=120).mean() * 252.0).clip(0.0, mu_cap)
    short_mu = ((ret_s - rf_s).rolling(NQ_CONFIG["kelly_mu_win"]).mean() * 252.0).clip(0.0, mu_cap)
    mu_shrunk = (0.50 * prior + 0.25 * long_mu + 0.25 * short_mu).fillna(prior)
    v_fast = ret_s.rolling(NQ_CONFIG["kelly_vol_fast"]).std() * np.sqrt(252.0)
    v_slow = ret_s.rolling(NQ_CONFIG["kelly_vol_win"]).std() * np.sqrt(252.0)
    v_cons = np.maximum(v_fast, v_slow)
    fstar = (mu_shrunk / (v_cons ** 2).replace(0, np.nan)).fillna(0.0)

    return {
        "mu": mu_shrunk, "vol": v_cons, "fstar": fstar,
        "ma20": close.rolling(20).mean(),
        "ma50": close.rolling(50).mean(),
        "ma150": close.rolling(150).mean(),
        "ma200": close.rolling(200).mean(),
        "mom6m": close.pct_change(120),
        "st_ma50": compute_ma_state(close, 50, NQ_CONFIG["confirm_days"], NQ_CONFIG["breakout_pct"]),
        "st_ma150": compute_ma_state(close, 150, NQ_CONFIG["confirm_days"], NQ_CONFIG["breakout_pct"]),
        "st_ma200": compute_ma_state(close, 200, NQ_CONFIG["confirm_days"], NQ_CONFIG["breakout_pct"]),
    }


def run_nq_variant(df: pd.DataFrame, ind: dict, eng_opt: dict, sz_opt: dict, sw_opt: dict, swings: dict):
    bt_idx = df.index[df.index >= pd.Timestamp(NQ_CONFIG["bt_start"])]
    n = len(bt_idx)
    idx_2015_start = int(np.where(bt_idx >= pd.Timestamp(NQ_CONFIG["bt_15_start"]))[0][0])
    idx_2024_end = int(np.where(bt_idx <= pd.Timestamp(NQ_CONFIG["bt_mid_end"]))[0][-1])

    eng_id = eng_opt["id"]
    sz_id = sz_opt["id"]
    sw_cap = sw_opt["cap"]
    rsi_key = sw_opt["rsi_key"]
    rebal_band = NQ_CONFIG["kelly_rebal_band"]

    tr_on_arr = np.zeros(n, dtype=int)
    tr_w_arr = np.zeros(n)
    sw_w_arr = np.zeros(n)
    tot_w_arr = np.zeros(n)
    reasons = []
    events = []

    sw_bundle = swings[rsi_key] if rsi_key else None
    rsi2_s = swings["rsi2"]["rsi_series"]
    rsi14_s = swings["rsi14"]["rsi_series"]

    cur_on = 0
    prev_tr_on = 0
    prev_tr_w = 0.0
    prev_sw_w = 0.0
    prev_tot_w = 0.0

    for i, d in enumerate(bt_idx):
        m6 = ind["mom6m"].loc[d]
        tr_reason = ""

        if eng_id == "dma20_200":
            n_on = 1 if (not np.isnan(ind["ma200"].loc[d]) and ind["ma20"].loc[d] > ind["ma200"].loc[d]) else 0
            if n_on != cur_on:
                tr_reason = "MA20 > MA200 골든크로스 진입" if n_on == 1 else "MA20 < MA200 데드크로스 → KOFR 대피"
        elif eng_id == "dma50_200":
            n_on = 1 if (not np.isnan(ind["ma200"].loc[d]) and ind["ma50"].loc[d] > ind["ma200"].loc[d]) else 0
            if n_on != cur_on:
                tr_reason = "MA50 > MA200 골든크로스 진입" if n_on == 1 else "MA50 < MA200 데드크로스 → KOFR 대피"
        elif eng_id == "ma200_or_50":
            on200 = int(ind["st_ma200"].loc[d, "trend_on"])
            on50 = int(ind["st_ma50"].loc[d, "trend_on"])
            n_on = 1 if (on200 == 1 or on50 == 1) else 0
            if n_on != cur_on:
                tr_reason = "MA200 또는 MA50 추세 복귀 진입" if n_on == 1 else "MA200·MA50 동시 이탈 → KOFR 대피"
        else:  # ma150
            n_on = int(ind["st_ma150"].loc[d, "trend_on"])
            if n_on != cur_on:
                tr_reason = "일간 MA150 돌파 진입" if n_on == 1 else "일간 MA150 이탈 → KOFR 대피"

        raw_f = float(ind["fstar"].loc[d])
        vol_v = float(ind["vol"].loc[d]) if not np.isnan(ind["vol"].loc[d]) else 0.20

        if n_on == 0:
            n_tr_w = 0.0
        elif sz_id == "fixed":
            n_tr_w = 1.0
        else:
            if sz_id == "full":
                tw = float(np.clip(raw_f, 0.0, 1.0))
            elif sz_id == "vt22":
                tw = float(np.clip(0.22 / max(vol_v, 1e-6), 0.0, 1.0))
            else:  # vt20
                tw = float(np.clip(0.20 / max(vol_v, 1e-6), 0.0, 1.0))
            if n_on == prev_tr_on and prev_tr_w > 0 and abs(tw - prev_tr_w) < rebal_band:
                n_tr_w = prev_tr_w
            else:
                n_tr_w = round(tw * 20) / 20.0
                if n_on == prev_tr_on and abs(n_tr_w - prev_tr_w) >= 0.01:
                    direction = "확대" if n_tr_w > prev_tr_w else "축소"
                    tr_reason = f"{sz_opt['label']} 비중 {direction} ({int(round(prev_tr_w*100))}%→{int(round(n_tr_w*100))}%, σ={vol_v*100:.1f}%)"

        idle = max(0.0, 1.0 - n_tr_w)
        n_sw_w = min(idle, float(sw_bundle["frac"][i] * sw_cap)) if (sw_bundle is not None and sw_cap > 0) else 0.0
        n_tot_w = min(1.0, n_tr_w + n_sw_w)

        tr_changed = (n_on != prev_tr_on) or (abs(n_tr_w - prev_tr_w) >= 0.01)
        sw_changed = abs(n_sw_w - prev_sw_w) >= 0.01
        sw_rsn = sw_bundle["reasons"][i] if sw_bundle is not None else ""

        if tr_changed and sw_changed:
            reason = f"{tr_reason or '추세 조정'} + {sw_rsn}"
        elif tr_changed:
            reason = tr_reason or "추세 비중 조정"
        elif sw_changed:
            reason = sw_rsn
        else:
            reason = "기존 포지션 유지" if n_sw_w == 0 else f"추세 유지 · {sw_rsn}"

        tr_on_arr[i] = n_on
        tr_w_arr[i] = n_tr_w
        sw_w_arr[i] = n_sw_w
        tot_w_arr[i] = n_tot_w
        reasons.append(reason)

        if i > 0 and abs(n_tot_w - prev_tot_w) >= 0.005:
            events.append({
                "date": d.strftime("%Y-%m-%d"),
                "from": fmt_nq_pos(prev_tot_w),
                "to": fmt_nq_pos(n_tot_w),
                "reason": reason,
                "mom6m": round(float(m6) * 100, 1) if not np.isnan(m6) else None,
                "rsi2": round(float(rsi2_s.loc[d]), 1),
                "rsi14": round(float(rsi14_s.loc[d]), 1),
                "vol_pct": round(vol_v * 100, 1),
                "is_trend_switch": bool(n_on != prev_tr_on),
                "is_swing_event": bool(sw_changed),
            })

        cur_on, prev_tr_on, prev_tr_w, prev_sw_w, prev_tot_w = n_on, n_on, n_tr_w, n_sw_w, n_tot_w

    # Simulate across all 3 account cost/tax modes
    rn = df.loc[bt_idx, "total_ret"].values
    dn = df.loc[bt_idx, "div_ret"].values
    r_rf = df.loc[bt_idx, "rf_at"].values
    rf_series = df.loc[bt_idx, "rf_at"]
    init_cap = 10_000_000.0

    bh_eq = np.ones(n) * init_cap
    for i in range(1, n):
        bh_eq[i] = bh_eq[i - 1] * (1.0 + rn[i])
    bh_s = pd.Series(bh_eq, index=bt_idx)

    sample_set = set(range(0, n, 5))
    sample_set.add(idx_2015_start)
    sample_set.add(idx_2024_end)
    sample_set.add(n - 1)
    sample_idx = sorted(sample_set)
    start_2015_sample_pos = sample_idx.index(idx_2015_start)
    end_2024_sample_pos = sample_idx.index(idx_2024_end)

    ev_14_cnt = sum(1 for ev in events if ev["date"] <= NQ_CONFIG["bt_mid_end"])
    ev_15_cnt = sum(1 for ev in events if NQ_CONFIG["bt_15_start"] <= ev["date"] <= NQ_CONFIG["bt_mid_end"])

    by_account = {}
    for acc in NQ_CONFIG["account_options"]:
        fee = acc["fee"]
        ctax = acc["capgain_tax"]
        eq = np.ones(n) * init_cap
        rets = np.zeros(n)
        turns = np.zeros(n)
        px_n, avg_c = 1.0, (1.0 if tot_w_arr[0] > 0 else 0.0)
        pw = tot_w_arr[0]

        for i in range(1, n):
            rn_eff = rn[i] - (ctax * dn[i])
            px_n *= (1.0 + (rn[i] - dn[i]))
            gross = pw * rn_eff + (1.0 - pw) * r_rf[i]
            cw = tot_w_arr[i]
            t = abs(cw - pw)
            tax_drag = 0.0
            if ctax > 0.0:
                if cw < pw and pw > 0 and avg_c > 0 and px_n > avg_c:
                    tax_drag = (pw - cw) * ((px_n - avg_c) / px_n) * ctax
                if cw > pw:
                    avg_c = ((pw * avg_c) + ((cw - pw) * px_n)) / cw if pw > 0 else px_n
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
        m14["y22_ret_pct"] = round(float((1.0 + ret_s.loc["2022-01-01":"2022-12-31"]).prod() - 1.0) * 100, 1)
        m14["y20_ret_pct"] = round(float((1.0 + ret_s.loc["2020-01-01":"2020-12-31"]).prod() - 1.0) * 100, 1)

        eq_15 = eq_s.iloc[idx_2015_start:idx_2024_end + 1] / eq_s.iloc[idx_2015_start] * init_cap
        m15 = calc_period_metrics(eq_15, ret_s.iloc[idx_2015_start:idx_2024_end + 1], rf_series.iloc[idx_2015_start:idx_2024_end + 1], w_s.iloc[idx_2015_start:idx_2024_end + 1], float(turns[idx_2015_start + 1:idx_2024_end + 1].sum()), ev_15_cnt)
        f5_c, f5_m = sub_cagr_mdd(ret_s, "2015-01-02", "2019-12-31")
        l5_c, l5_m = sub_cagr_mdd(ret_s, "2020-01-01", "2024-12-31")
        m15["first5_cagr_pct"], m15["first5_mdd_pct"] = f5_c, f5_m
        m15["last5_cagr_pct"], m15["last5_mdd_pct"] = l5_c, l5_m

        m16 = calc_period_metrics(eq_s, ret_s, rf_series, w_s, float(turns.sum()), len(events))
        m16["y22_ret_pct"] = m14["y22_ret_pct"]
        m16["y26_ret_pct"] = round(float((1.0 + ret_s.loc["2026-01-01":]).prod() - 1.0) * 100, 1)

        yearly = [{"year": int(yr), "ret_pct": round(float((1.0 + grp).prod() - 1.0) * 100, 1)} for yr, grp in ret_s.groupby(ret_s.index.year)]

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
    cur_n = round(float(tot_w_arr[-1]) * 100, 1)
    prev_n = round(float(tot_w_arr[-2]) * 100, 1) if n >= 2 else cur_n
    cur_tr = round(float(tr_w_arr[-1]) * 100, 1)
    cur_sw = round(float(sw_w_arr[-1]) * 100, 1)
    prev_sw = round(float(sw_w_arr[-2]) * 100, 1) if n >= 2 else cur_sw
    cur_kofr = round(max(0.0, 100.0 - cur_n), 1)
    prev_kofr = round(max(0.0, 100.0 - prev_n), 1)

    diff_n = round(cur_n - prev_n, 1)
    diff_sw = round(cur_sw - prev_sw, 1)
    if tr_on_arr[-1] != tr_on_arr[-2]:
        action_code = "TREND_ENTRY" if tr_on_arr[-1] == 1 else "TREND_EXIT"
        action_title = f"🇺🇸 나스닥100 추세 신규 진입 ({cur_n:g}%)" if tr_on_arr[-1] == 1 else (
            f"🛡️ 추세 대피 + 과매도 스윙 {cur_sw:g}%" if cur_sw > 0 else "🛡️ 추세 이탈 → 전량 KOFR 대피"
        )
    elif abs(diff_sw) >= 0.5:
        action_code = "SWING_ACTION"
        action_title = f"⚡ 나스닥100 과매도 스윙 {'진입/증액' if diff_sw > 0 else '청산'} ({diff_sw:+g}%p)"
    elif abs(diff_n) >= 0.5:
        action_code = "REBALANCE"
        action_title = f"⚖️ 나스닥100 비중 조절 ({prev_n:g}% → {cur_n:g}%)"
    else:
        action_code = "HOLD"
        action_title = "기존 포지션 유지 (매매 없음)"

    nav_c = float(df.loc[ld, "nav_close"])
    adj_c = float(df.loc[ld, "adj_close"])
    r_nav = nav_c / adj_c if adj_c > 0 else 1.0
    live_nq = {
        "nav_close": round(nav_c, 1),
        "ret_1d_pct": round(float(df.loc[ld, "total_ret"]) * 100, 2),
        "mom_6m_pct": round(float(ind["mom6m"].loc[ld]) * 100, 2),
        "ma20_nav": round(float(ind["ma20"].loc[ld]) * r_nav, 1),
        "ma50_nav": round(float(ind["ma50"].loc[ld]) * r_nav, 1),
        "ma150_nav": round(float(ind["ma150"].loc[ld]) * r_nav, 1),
        "ma200_nav": round(float(ind["ma200"].loc[ld]) * r_nav, 1),
        "disp_ma200_pct": round((adj_c / float(ind["ma200"].loc[ld]) - 1.0) * 100, 2),
        "ann_mu_pct": round(float(ind["mu"].loc[ld]) * 100, 2),
        "ann_vol_pct": round(float(ind["vol"].loc[ld]) * 100, 2),
        "raw_kelly_f": round(float(ind["fstar"].loc[ld]), 2),
        "rsi2": round(float(rsi2_s.loc[ld]), 1),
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
        "nq_weight_pct": cur_n,
        "kofr_weight_pct": cur_kofr,
        "prev_nq_pct": prev_n,
        "prev_kofr_pct": prev_kofr,
        "pos_summary": fmt_nq_pos(float(tot_w_arr[-1])),
        "action_code": action_code,
        "action_title": action_title,
        "action_detail": reasons[-1],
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
    bench = {
        "dates": [bt_idx[j].strftime("%Y-%m-%d") for j in sample_idx],
        "start_2015_pos": start_2015_sample_pos,
        "end_2024_pos": end_2024_sample_pos,
        "bh_nq": [round(float(bh_eq[j]) / 1e4, 1) for j in sample_idx],
        "bh_11_24_cagr": round(((bh_s.iloc[idx_2024_end] / bh_s.iloc[0]) ** (1.0 / m14_ref["years"]) - 1.0) * 100, 2),
        "bh_15_24_cagr": round(((bh_s.iloc[idx_2024_end] / bh_s.iloc[idx_2015_start]) ** (1.0 / m15_ref["years"]) - 1.0) * 100, 2),
        "bh_11_26_cagr": round(((bh_s.iloc[-1] / bh_s.iloc[0]) ** (1.0 / m16_ref["years"]) - 1.0) * 100, 2),
        "bh_11_24_mdd": round(float((bh_s.iloc[:idx_2024_end + 1] / bh_s.iloc[:idx_2024_end + 1].cummax() - 1.0).min()) * 100, 1),
        "bh_15_24_mdd": round(float((bh_s.iloc[idx_2015_start:idx_2024_end + 1] / bh_s.iloc[idx_2015_start:idx_2024_end + 1].cummax() - 1.0).min()) * 100, 1),
        "bh_11_26_mdd": round(float((bh_s / bh_s.cummax() - 1.0).min()) * 100, 1),
        "bh_yearly": [
            {"year": int(yr), "ret_pct": round(float((1.0 + grp).prod() - 1.0) * 100, 1)}
            for yr, grp in df.loc[bt_idx, "total_ret"].groupby(bt_idx.year)
        ],
    }
    return result, bench, live_nq


def build_nasdaq_html(payload: dict) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>미국 나스닥100 ETF (TIGER 133690) 추세·변동성 + RSI 스윙 전략 (2011~2026)</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {{ --bg:#f3f6fb; --card:#ffffff; --text:#111827; --muted:#6b7280; --border:#e2e8f0; --accent:#0f766e; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Malgun Gothic","Apple SD Gothic Neo",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    .wrap {{ max-width:1160px; margin:0 auto; padding:20px 16px 56px; }}
    .nav-bar {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }}
    .nav-pill {{ text-decoration:none; padding:7px 14px; border-radius:999px; font-size:13px; font-weight:800; border:1px solid #cbd5e1; background:#fff; color:#334155; transition:all 0.15s; }}
    .nav-pill:hover {{ background:#ecfeff; border-color:#06b6d4; }}
    .nav-pill.active {{ background:linear-gradient(135deg, #0f766e 0%, #0284c7 100%); color:#fff; border-color:#0f766e; box-shadow:0 2px 8px rgba(15,118,110,0.28); }}
    .topbar {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
    .topbar h1 {{ margin:0; font-size:22px; font-weight:800; letter-spacing:-0.4px; color:#0f172a; }}
    .topbar .meta {{ font-size:13px; color:var(--muted); }}

    .selector-card {{ background:#fff; border:1px solid var(--border); border-radius:14px; padding:16px 20px; margin-bottom:18px; box-shadow:0 2px 6px rgba(15,23,42,0.04); display:flex; flex-direction:column; gap:13px; }}
    .sel-row {{ display:flex; flex-wrap:wrap; gap:18px; align-items:flex-start; justify-content:space-between; }}
    .sel-group {{ display:flex; flex-direction:column; gap:6px; }}
    .sel-label {{ font-size:12px; font-weight:700; color:#64748b; text-transform:uppercase; }}
    .btn-row {{ display:flex; gap:6px; flex-wrap:wrap; }}
    .seg-btn {{ border:1px solid #cbd5e1; background:#f8fafc; color:#334155; padding:7px 12px; border-radius:9px; font-size:13px; font-weight:700; cursor:pointer; transition:all 0.15s; }}
    .seg-btn:hover {{ background:#f0fdfa; border-color:#14b8a6; }}
    .seg-btn.active {{ background:#0f766e; color:#fff; border-color:#0f766e; box-shadow:0 2px 6px rgba(15,118,110,0.28); }}
    .seg-btn.swing-active {{ background:#7c3aed; color:#fff; border-color:#7c3aed; box-shadow:0 2px 6px rgba(124,58,237,0.26); }}
    .seg-btn.acc-active {{ background:#0284c7; color:#fff; border-color:#0284c7; box-shadow:0 2px 6px rgba(2,132,199,0.26); }}
    .sel-desc {{ font-size:12.5px; color:#475569; margin-top:2px; }}

    .hero {{ border-radius:16px; padding:24px 26px; color:#fff; box-shadow:0 10px 25px rgba(15,23,42,0.16); margin-bottom:18px; transition:background 0.25s; }}
    .hero-top {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
    .hero-tag {{ background:rgba(255,255,255,0.20); padding:4px 12px; border-radius:999px; font-size:13px; font-weight:700; }}
    .hero-action-badge {{ background:#fef08a; color:#854d0e; padding:5px 13px; border-radius:999px; font-size:13px; font-weight:800; }}
    .hero-main {{ font-size:28px; font-weight:800; margin:12px 0 6px; letter-spacing:-0.6px; }}
    .hero-sub {{ font-size:14px; opacity:0.95; display:flex; flex-wrap:wrap; gap:16px; margin-top:6px; }}

    .swing-card {{ background:linear-gradient(135deg, #faf5ff 0%, #ffffff 100%); border:2px solid #8b5cf6; border-radius:14px; padding:16px 20px; margin-bottom:18px; box-shadow:0 3px 10px rgba(139,92,246,0.08); }}
    .rsi-bar-wrap {{ margin-top:10px; }}
    .rsi-bar-bg {{ height:10px; background:linear-gradient(90deg, #dc2626 0%, #f59e0b 25%, #e5e7eb 55%, #10b981 100%); border-radius:999px; position:relative; }}
    .rsi-marker {{ position:absolute; top:-4px; width:18px; height:18px; border-radius:50%; background:#111827; border:3px solid #fff; box-shadow:0 1px 4px rgba(0,0,0,0.4); transform:translateX(-50%); }}
    .rsi-scale {{ display:flex; justify-content:space-between; font-size:11px; color:var(--muted); margin-top:4px; }}

    .action-card {{ background:#fff; border:2px solid #0284c7; border-radius:14px; padding:18px 20px; margin-bottom:18px; box-shadow:0 3px 10px rgba(2,132,199,0.08); }}
    .action-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px; }}
    .cap-input-wrap {{ display:flex; align-items:center; gap:8px; background:#e0f2fe; padding:6px 12px; border-radius:10px; }}
    .cap-input-wrap label {{ font-size:13px; font-weight:700; color:#0c4a6e; }}
    .cap-input-wrap input {{ width:120px; border:1px solid #38bdf8; border-radius:7px; padding:5px 8px; font-size:14px; font-weight:800; text-align:right; color:#111827; }}
    .alloc-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:12px; }}
    .alloc-box {{ background:#f8fafc; border:1px solid var(--border); border-radius:12px; padding:14px; }}
    .alloc-box.active-alloc {{ background:#f0fdfa; border-color:#2dd4bf; }}
    .alloc-name {{ font-size:14px; font-weight:800; }}
    .alloc-pct {{ font-size:26px; font-weight:900; margin:4px 0; color:#111827; }}
    .alloc-delta {{ font-size:12.5px; font-weight:700; }}
    .alloc-krw {{ font-size:13.5px; font-weight:700; color:#0f766e; margin-top:4px; }}

    .period-banner {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; padding-bottom:10px; margin-bottom:12px; border-bottom:2px solid #f1f5f9; }}
    .period-tag-14 {{ background:#fef3c7; color:#92400e; padding:4px 11px; border-radius:999px; font-size:12px; font-weight:800; }}
    .period-tag-15 {{ background:#d1fae5; color:#065f46; padding:4px 11px; border-radius:999px; font-size:12px; font-weight:800; }}
    .period-tag-16 {{ background:#e0f2fe; color:#075985; padding:4px 11px; border-radius:999px; font-size:12px; font-weight:800; }}

    .kpi-strip {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(145px, 1fr)); gap:10px; margin-bottom:14px; }}
    .stat-card {{ background:#f8fafc; border:1px solid var(--border); border-radius:12px; padding:12px 13px; }}
    .stat-label {{ font-size:12px; color:var(--muted); font-weight:600; }}
    .stat-val {{ font-size:19px; font-weight:800; margin-top:3px; }}
    .stat-sub {{ font-size:11.5px; color:var(--muted); margin-top:2px; }}

    .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:18px 20px; box-shadow:0 1px 3px rgba(0,0,0,0.04); }}
    .card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:12px; }}
    .asset-title {{ font-size:17.5px; font-weight:800; }}
    .ticker {{ font-size:12px; font-weight:600; color:var(--muted); background:#f1f5f9; padding:2px 7px; border-radius:6px; margin-left:4px; }}
    .sub {{ font-size:12.5px; color:var(--muted); margin-top:2px; }}
    .badges {{ display:flex; gap:5px; flex-wrap:wrap; justify-content:flex-end; }}
    .pill {{ font-size:11.5px; font-weight:700; padding:3px 9px; border-radius:999px; }}
    .pill-teal {{ background:#ccfbf1; color:#0f766e; }}
    .pill-purple {{ background:#ede9fe; color:#6d28d9; }}
    .pill-green {{ background:#dcfce7; color:#15803d; }}
    .pill-red {{ background:#fee2e2; color:#b91c1c; }}
    .pill-gray {{ background:#f1f5f9; color:#475569; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(145px, 1fr)); gap:8px; }}
    .kpi {{ background:#f8fafc; border-radius:9px; padding:9px 10px; border:1px solid #e2e8f0; }}
    .kpi-label {{ font-size:11.5px; color:var(--muted); }}
    .kpi-val {{ font-size:16px; font-weight:800; margin-top:2px; }}
    .pos {{ color:#dc2626; }}
    .neg {{ color:#2563eb; }}
    h2 {{ font-size:16.5px; font-weight:800; margin:0 0 12px; }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
    th, td {{ padding:8px 7px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
    th {{ font-size:11.5px; color:var(--muted); font-weight:700; background:#f8fafc; }}
    .col-sep {{ border-left:2px solid #cbd5e1; }}
    tr.clickable {{ cursor:pointer; transition:background 0.12s; }}
    tr.clickable:hover {{ background:#f0fdfa; }}
    tr.selected-row {{ background:#ecfeff !important; font-weight:700; }}
    .section {{ margin-bottom:18px; }}
    .chart-box {{ height:290px; position:relative; }}
    .chart-box-sm {{ height:165px; position:relative; margin-top:12px; }}
    .yr-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(92px, 1fr)); gap:8px; }}
    .yr-chip {{ border-radius:10px; padding:8px; text-align:center; border:1px solid var(--border); background:#f8fafc; }}
    .yr-chip.bear-yr {{ border-color:#fca5a5; background:#fef2f2; }}
    .yr-chip.rally-yr {{ border-color:#93c5fd; background:#eff6ff; }}
    .yr-chip .y {{ font-size:11.5px; color:var(--muted); font-weight:700; }}
    .yr-chip .r {{ font-size:15px; font-weight:800; margin-top:2px; }}
    .yr-chip .bh {{ font-size:10.5px; color:#6b7280; margin-top:1px; }}
    .rules {{ font-size:13.5px; color:#334155; margin:0; padding-left:18px; }}
    .rules li {{ margin-bottom:6px; }}
    .foot {{ text-align:center; font-size:12px; color:var(--muted); margin-top:24px; }}
    @media (max-width:640px) {{ .hero-main {{ font-size:21px; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="nav-bar">
      <a class="nav-pill" href="../">📈 국내 2대 지수 전략 (코스피200·코스닥150)</a>
      <a class="nav-pill" href="../gold/">🥇 원화 현물 금 전략 (KRX 금현물 · ACE 411060)</a>
      <a class="nav-pill active" href="./">🇺🇸 미국 나스닥100 전략 (TIGER 133690)</a>
    </div>

    <div class="topbar">
      <h1>🇺🇸 미국 나스닥100 ETF (TIGER 133690) 추세·변동성 + RSI 스윙</h1>
      <div class="meta">기준 거래일: <strong id="asOfDate">-</strong> (KOFIA 공식 종가) · 갱신: <span id="genAt">-</span></div>
    </div>

    <!-- 전략 선택기 -->
    <div class="selector-card">
      <div class="sel-row">
        <div class="sel-group">
          <div class="sel-label">1. 나스닥100 추세 엔진</div>
          <div class="btn-row" id="engBtns">
            <button class="seg-btn" data-eng="dma20_200">듀얼MA 20/200 (밸런스 권장)</button>
            <button class="seg-btn" data-eng="ma200_or_50">MA200 또는 MA50 (최고 CAGR)</button>
            <button class="seg-btn" data-eng="dma50_200">듀얼MA 50/200 (초저회전)</button>
            <button class="seg-btn" data-eng="ma150">일간 MA150 (방어형)</button>
          </div>
          <div class="sel-desc" id="engDesc">-</div>
        </div>
        <div class="sel-group">
          <div class="sel-label">2. 변동성·켈리 사이징</div>
          <div class="btn-row" id="szBtns">
            <button class="seg-btn" data-sz="vt22">변동성 타겟 22% (권장)</button>
            <button class="seg-btn" data-sz="fixed">고정 100% (최고 CAGR)</button>
            <button class="seg-btn" data-sz="vt20">변동성 타겟 20% (방어)</button>
            <button class="seg-btn" data-sz="full">풀 켈리 1.0x</button>
          </div>
          <div class="sel-desc" id="szDesc">-</div>
        </div>
      </div>
      <div class="sel-row" style="border-top:1px solid #f1f5f9; padding-top:12px;">
        <div class="sel-group">
          <div class="sel-label" style="color:#6d28d9;">3. ⚡ 유휴현금 과매도 반등 스윙</div>
          <div class="btn-row" id="swBtns">
            <button class="seg-btn" data-sw="rsi2">유휴 100% RSI(2) 단기반등 (권장)</button>
            <button class="seg-btn" data-sw="rsi14">유휴 100% RSI(14) 중기 (저회전·지연무적)</button>
            <button class="seg-btn" data-sw="none">스윙 미사용 (순수 추세)</button>
          </div>
          <div class="sel-desc" id="swDesc">-</div>
        </div>
        <div class="sel-group">
          <div class="sel-label" style="color:#0284c7;">4. 🏦 계좌 세금·비용 기준</div>
          <div class="btn-row" id="accBtns">
            <button class="seg-btn" data-acc="taxfree_etf">절세계좌 (연금·IRP·ISA · 0%)</button>
            <button class="seg-btn" data-acc="general_etf">일반계좌 (실현차익 15.4% 과세)</button>
            <button class="seg-btn" data-acc="stress_etf">절세 보수비용 (편도 0.15%)</button>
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

    <!-- 과매도 스윙 모니터 -->
    <div class="swing-card" id="swingMonitor"></div>

    <!-- 오늘의 액션 & 주문 금액 계산기 -->
    <div class="action-card">
      <div class="action-head">
        <div>
          <h2 style="margin:0;">⚡ 오늘의 액션 & TIGER 미국나스닥100 주문 계산기</h2>
          <div class="sub" id="actionReasonText">-</div>
        </div>
        <div class="cap-input-wrap">
          <label for="capInput">내 투자원금 (만 원)</label>
          <input type="number" id="capInput" value="5000" min="100" step="100" />
        </div>
      </div>
      <div class="alloc-grid" id="allocGrid"></div>
    </div>

    <!-- 실시간 지표 진단 -->
    <div class="card section" id="nqDiagCard"></div>

    <!-- [검증 1] 2011 ~ 2024 (14년) -->
    <div class="card section" style="border-top:4px solid #f59e0b;">
      <div class="period-banner">
        <h2 id="title14" style="margin:0;">📊 [검증 1] 2011 ~ 2024 (14.0년 · 25~26 제외)</h2>
        <span class="period-tag-14">2020 코로나·2022 -30.9% 폭락장 방어 검증</span>
      </div>
      <div class="kpi-strip" id="kpiStrip14"></div>
      <div class="chart-box"><canvas id="eqChart14"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart14"></canvas></div>
    </div>

    <!-- [검증 2] 2015 ~ 2024 (10년) -->
    <div class="card section" style="border-top:4px solid #10b981;">
      <div class="period-banner">
        <h2 id="title15" style="margin:0;">📊 [검증 2] 2015 ~ 2024 (10.0년)</h2>
        <span class="period-tag-15">최근 10년 (2015~2024)</span>
      </div>
      <div class="kpi-strip" id="kpiStrip15"></div>
      <div class="chart-box"><canvas id="eqChart15"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart15"></canvas></div>
    </div>

    <!-- [검증 3] 2011 ~ 2026 (15.9년 전체 풀사이클) -->
    <div class="card section" style="border-top:4px solid #0f766e;">
      <div class="period-banner">
        <h2 id="title16" style="margin:0;">📊 [검증 3] 2011 ~ 2026 (15.9년 · 전체 풀사이클)</h2>
        <span class="period-tag-16">100% 실제 TIGER 미국나스닥100 수정기준가</span>
      </div>
      <div class="kpi-strip" id="kpiStrip16"></div>
      <div class="chart-box"><canvas id="eqChart16"></canvas></div>
      <div class="chart-box-sm"><canvas id="ddChart16"></canvas></div>
    </div>

    <!-- 연도별 수익률 -->
    <div class="card section">
      <h2>📅 연도별 수익률 (2011 ~ 2026, 16년 전체) <span style="font-size:12px;color:#6b7280;font-weight:500;">하단 회색 숫자 = 나스닥100 단순보유(B&amp;H) · 빨강=하락장(2022·2026)</span></h2>
      <div class="yr-grid" id="yrGrid"></div>
    </div>

    <!-- 48종 전략 비교표 -->
    <div class="card section">
      <div class="action-head" style="margin-bottom:10px;">
        <h2 id="cmpTitle" style="margin:0;">🏆 미국 나스닥100 전략 비교 <span style="font-size:12px;color:#6b7280;font-weight:500;">(행 클릭 시 즉시 전환)</span></h2>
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
              <th class="col-sep">11~26 CAGR</th>
              <th>11~26 MDD</th>
              <th>11~26 샤프</th>
              <th>칼마</th>
              <th>2022</th>
              <th>2026</th>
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
          <button class="seg-btn" data-ev="swing">RSI 스윙만</button>
          <button class="seg-btn" data-ev="trend">추세 전환만</button>
        </div>
      </div>
      <div class="kpi-strip" id="breakdownStrip" style="margin-bottom:12px;"></div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>전환일</th><th>포지션 변경</th><th>사유</th><th>6M 모멘텀</th><th>RSI(2) / RSI(14)</th><th>연 변동성</th></tr>
          </thead>
          <tbody id="eventsTbody"></tbody>
        </table>
      </div>
    </div>

    <!-- 냉정한 핵심 해석 & 계좌별 주의사항 -->
    <div class="card section">
      <h2>📐 나스닥100 전략 핵심 해석 & 실전 계좌 주의사항</h2>
      <ul class="rules">
        <li><strong>① 냉정한 현실 인식 (단순보유 vs 추세 방어):</strong> 2011~2026년 <code>TIGER 미국나스닥100</code>은 16년 중 14년이 상승한 역사적 초강세장(단순보유 CAGR <strong>+18.48%</strong>, MDD <strong>-31.2%</strong>, 샤프 <strong>0.85</strong>)이었습니다. 따라서 1x 노레버리지 타이밍 전략의 목표는 단순보유 CAGR을 무리하게 넘기는 것이 아니라, <strong>수익률의 96~98%(+17.8~18.2%)를 유지하면서 MDD를 -31.2% → -20.1%로 대폭 낮추고 2022년(-30.9% → -5.0%)·2026년(-4.6% → +14.7%) 폭락장을 방어해 샤프 0.96·칼마 0.88</strong>을 달성하는 것입니다.</li>
        <li><strong>② RSI(2) vs RSI(14) 선택 기준:</strong> <code>RSI(2)&lt;10/5</code>는 시가 체결 기준 CAGR·샤프 최강(<strong>+17.80% / 샤프 0.96</strong>)이지만 단기 반등이 빨라 체결이 하루 늦어지면(t+1 종가) 약 -1.1~2.0%p 민감합니다. 반대로 <code>RSI(14)&lt;35/28</code> 중기 스윙은 <strong>연회전 2.4회</strong>로 초저회전이며 체결지연 스트레스에서도 <strong>+17.13% ~ +19.05%</strong>로 매우 강합니다.</li>
        <li><strong>③ 절세계좌(연금·IRP·ISA) 강력 권장:</strong> 국내 상장 해외 ETF는 <strong>일반계좌</strong>에서 매도할 때마다 실현차익에 <strong>15.4% 배당소득세</strong>가 즉시 원천징수되어 복리 과세이연이 깨집니다(일반계좌 전환 버튼으로 정확히 확인 가능). 따라서 이 전략은 매매차익 비과세/과세이연이 적용되는 <strong>연금저축·IRP·ISA 계좌</strong>에서 실행할 때 압도적으로 유리합니다.</li>
        <li><strong>④ 데이터 투명성:</strong> 백테스트 전 구간(<code>2011-01-03 ~ 최신 거래일</code>)은 <strong>100.0% 실제 KOFIA DIS 공식 <code>TIGER 미국나스닥100(133690)</code> 수정기준가(분배금 재투자)</strong>만 사용했습니다. (상장 직전 <code>2009-01 ~ 2010-10-14</code>만 MA200 워밍업용으로 미국인덱스 모펀드×한국은행 환율 연결 · 미래참조 0)</li>
      </ul>
    </div>

    <div class="foot">
      데이터 출처: 금융투자협회 전자공시(KOFIA DIS) 공식 데이터 · 평일 오전 08:40 KST GitHub Actions 자동 업데이트<br/>
      ※ 본 대시보드는 과거 공식 데이터 기반 전략 검증 및 참고용이며 최종 투자 판단과 책임은 투자자 본인에게 있습니다.
    </div>
  </div>

  <script>
    const DATA = {payload_json};
    let selEng = "dma20_200";
    let selSz = "vt22";
    let selSw = "rsi2";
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
      const key = s.swing_id === "rsi14" ? "rsi14" : "rsi2";
      const sw = DATA.live_swings[key];
      const st14 = sw.stats_11_24, st15 = sw.stats_15_24, st16 = sw.stats_11_26;
      const rsi = sw.rsi;
      const markerPos = Math.max(2, Math.min(98, rsi));
      let stageBadge = '<span class="pill pill-gray">스윙 대기 (0%)</span>';
      if (sw.stage === 1) stageBadge = `<span class="pill pill-purple">⚡ 1차 진입 (50% · ${{sw.hold_days}}/${{sw.max_hold_days}}일)</span>`;
      if (sw.stage === 2) stageBadge = `<span class="pill pill-red">🔥 2차 풀캡 (100% · ${{sw.hold_days}}/${{sw.max_hold_days}}일)</span>`;
      const modeNote = s.swing_id === "none"
        ? '<span class="pill pill-gray">현재 선택 전략은 스윙 미적용</span>'
        : `<span class="pill pill-purple">현재 전략 스윙 적용 비중: ${{fmtW(s.swing_active_pct)}}</span>`;

      document.getElementById("swingMonitor").innerHTML = `
        <div class="card-head" style="margin-bottom:8px;">
          <div>
            <div class="asset-title" style="color:#5b21b6;">⚡ 나스닥100 과매도 반등 스윙 모니터 (RSI(${{sw.rsi_len}}))</div>
            <div class="sub">${{sw.status_text}} · <strong>11~24:</strong> ${{st14.trades}}회 / 승률 ${{st14.win_rate_pct}}% / PF ${{st14.profit_factor}} · <strong>15~24:</strong> ${{st15.trades}}회 / 승률 ${{st15.win_rate_pct}}% / PF ${{st15.profit_factor}} · <strong>11~26:</strong> ${{st16.trades}}회 / 승률 ${{st16.win_rate_pct}}% / PF ${{st16.profit_factor}}</div>
          </div>
          <div class="badges">${{stageBadge}} ${{modeNote}}</div>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-label">나스닥100 RSI(${{sw.rsi_len}})</div><div class="kpi-val ${{rsi < sw.entry_1 ? 'pos' : (rsi >= sw.exit_rsi ? 'neg' : '')}}">${{rsi.toFixed(1)}}</div></div>
          <div class="kpi"><div class="kpi-label">1차 / 2차 매수선</div><div class="kpi-val" style="font-size:15px;">&lt; ${{sw.entry_1}} (50%) / &lt; ${{sw.entry_2}} (100%)</div></div>
          <div class="kpi"><div class="kpi-label">반등 익절 / 만기</div><div class="kpi-val" style="font-size:15px;">RSI ≥ ${{sw.exit_rsi}} 또는 ${{sw.max_hold_days}}영업일</div></div>
          <div class="kpi"><div class="kpi-label">보유 경과 / 잔여일</div><div class="kpi-val" style="font-size:15px;">${{sw.stage > 0 ? sw.hold_days + '일 경과 (잔여 ' + sw.remain_days + '일)' : '대기 중'}}</div></div>
        </div>
        <div class="rsi-bar-wrap">
          <div class="rsi-bar-bg"><div class="rsi-marker" style="left:${{markerPos}}%;" title="RSI(${{sw.rsi_len}})=${{rsi}}"></div></div>
          <div class="rsi-scale"><span>0 (극단과매도)</span><span>${{sw.entry_2}} (2차 100%)</span><span>${{sw.entry_1}} (1차 50%)</span><span>${{sw.exit_rsi}} (익절)</span><span>100</span></div>
        </div>
      `;
    }}

    function renderCalculator(s) {{
      const capMan = Math.max(0, Number(document.getElementById("capInput").value) || 0);
      const capWon = capMan * 10000;
      const g = DATA.live_nq;
      const items = [
        {{ name: "TIGER 미국나스닥100", ticker: "133690", pct: s.nq_weight_pct, prev: s.prev_nq_pct, price: g.nav_close }},
        {{ name: "KODEX KOFR금리액티브", ticker: "423160", pct: s.kofr_weight_pct, prev: s.prev_kofr_pct, price: g.kofr_nav }},
      ];
      document.getElementById("allocGrid").innerHTML = items.map(it => {{
        const amtWon = Math.round(capWon * it.pct / 100);
        const sharesTxt = `(약 ${{Math.floor(amtWon / it.price).toLocaleString()}}주)`;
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

    function renderNqDiag(s) {{
      const g = DATA.live_nq;
      const trBadge = s.trend_on ? `<span class="pill pill-green">${{s.engine_label}} ON</span>` : `<span class="pill pill-red">${{s.engine_label}} OFF</span>`;
      const posBadge = s.nq_weight_pct > 0 ? `<span class="pill pill-teal">나스닥100 ${{fmtW(s.nq_weight_pct)}} 보유</span>` : `<span class="pill pill-gray">현금 대기 0%</span>`;
      document.getElementById("nqDiagCard").innerHTML = `
        <div class="card-head">
          <div>
            <div class="asset-title">🇺🇸 TIGER 미국나스닥100 실시간 추세·변동성·켈리 진단 <span class="ticker">133690</span></div>
            <div class="sub">기준가 ${{g.nav_close.toLocaleString()}}원 · MA20 ${{g.ma20_nav.toLocaleString()}}원 / MA50 ${{g.ma50_nav.toLocaleString()}}원 / MA150 ${{g.ma150_nav.toLocaleString()}}원 / MA200 ${{g.ma200_nav.toLocaleString()}}원</div>
          </div>
          <div class="badges">${{posBadge}} ${{trBadge}} <span class="pill pill-purple">RSI(2) ${{g.rsi2.toFixed(1)}} / RSI(14) ${{g.rsi14.toFixed(1)}}</span></div>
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

    function buildChartPair(eqId, ddId, labels, sData, sDd, pData, pDd, bhNq, sTitle, sCagr, sMdd, pCagr, pMdd, showPure) {{
      const eqSets = [
        {{ label: `${{sTitle}} (${{fmtPct(sCagr)}})`, data: sData, borderColor: "#0f766e", borderWidth: 2.4, pointRadius: 0, tension: 0.1 }},
      ];
      if (showPure) {{
        eqSets.push({{ label: `순수 추세 비교 (${{fmtPct(pCagr)}})`, data: pData, borderColor: "#7c3aed", borderWidth: 1.5, borderDash: [5,3], pointRadius: 0, tension: 0.1 }});
      }}
      eqSets.push(
        {{ label: "TIGER 나스닥100 단순보유 (B&H)", data: bhNq, borderColor: "#64748b", borderWidth: 1.4, borderDash: [3,3], pointRadius: 0, tension: 0.1 }}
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
        {{ label: `${{sTitle}} 낙폭 (MDD ${{sMdd.toFixed(1)}}%)`, data: sDd, borderColor: "#0f766e", backgroundColor: "rgba(15,118,110,0.14)", fill: true, borderWidth: 1.5, pointRadius: 0 }},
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

      const acc = s.accounts[selAcc], pAcc = sPure.accounts[selAcc];
      const s15 = DATA.benchmark.start_2015_pos, cut = DATA.benchmark.end_2024_pos + 1;
      const showPure = s.swing_id !== "none";

      [eq14Inst, dd14Inst] = buildChartPair(
        "eqChart14", "ddChart14",
        DATA.benchmark.dates.slice(0, cut),
        acc.series.strategy.slice(0, cut), acc.series.dd_pct.slice(0, cut),
        pAcc.series.strategy.slice(0, cut), pAcc.series.dd_pct.slice(0, cut),
        DATA.benchmark.bh_nq.slice(0, cut),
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
        rebase1000(DATA.benchmark.bh_nq.slice(s15, cut)),
        s.title, acc.metrics_15_24.cagr_pct, acc.metrics_15_24.mdd_pct,
        pAcc.metrics_15_24.cagr_pct, pAcc.metrics_15_24.mdd_pct, showPure
      );

      [eq16Inst, dd16Inst] = buildChartPair(
        "eqChart16", "ddChart16",
        DATA.benchmark.dates,
        acc.series.strategy, acc.series.dd_pct,
        pAcc.series.strategy, pAcc.series.dd_pct,
        DATA.benchmark.bh_nq,
        s.title, acc.metrics_11_26.cagr_pct, acc.metrics_11_26.mdd_pct,
        pAcc.metrics_11_26.cagr_pct, pAcc.metrics_11_26.mdd_pct, showPure
      );
    }}

    function renderAll() {{
      const s = getStrat(selEng, selSz, selSw);
      const sPure = getStrat(selEng, selSz, "none");
      const acc = s.accounts[selAcc], pAcc = sPure.accounts[selAcc], accMeta = ACC_MAP[selAcc];
      const m14 = acc.metrics_11_24, m15 = acc.metrics_15_24, m16 = acc.metrics_11_26;

      document.querySelectorAll("#engBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.eng === selEng));
      document.querySelectorAll("#szBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.sz === selSz));
      document.querySelectorAll("#swBtns .seg-btn").forEach(b => b.classList.toggle("swing-active", b.dataset.sw === selSw));
      document.querySelectorAll("#accBtns .seg-btn").forEach(b => b.classList.toggle("acc-active", b.dataset.acc === selAcc));
      document.getElementById("engDesc").textContent = s.engine_desc;
      document.getElementById("szDesc").textContent = s.sizing_desc;
      document.getElementById("swDesc").textContent = s.swing_desc;
      document.getElementById("accDesc").textContent = accMeta.desc;

      const hero = document.getElementById("heroBox");
      let bg = "linear-gradient(135deg, #475569 0%, #334155 100%)", regTxt = `🛡️ 방어 국면 · KOFR 100% 대피 (${{s.title}})`;
      if (s.trend_on && s.swing_active_pct > 0) {{
        bg = "linear-gradient(135deg, #0f766e 0%, #6d28d9 100%)";
        regTxt = `🇺🇸⚡ 복합 국면 · 추세 + 과매도 스윙 동시 보유 (${{s.title}})`;
      }} else if (s.trend_on) {{
        bg = "linear-gradient(135deg, #0f766e 0%, #0284c7 100%)";
        regTxt = `🇺🇸 상승 추세 국면 · TIGER 미국나스닥100 보유 (${{s.title}})`;
      }} else if (s.swing_active_pct > 0) {{
        bg = "linear-gradient(135deg, #6d28d9 0%, #7c3aed 100%)";
        regTxt = `⚡ 과매도 스윙 발동 · 나스닥100 단기/중기 반등 노림 (${{s.title}})`;
      }}
      hero.style.background = bg;
      document.getElementById("heroRegime").textContent = regTxt;
      document.getElementById("heroActionBadge").textContent = `오늘 액션: ${{s.action_title}}`;
      document.getElementById("heroMain").textContent = s.pos_summary;
      document.getElementById("heroSub").innerHTML = `
        <span>기준 계좌: <strong>${{accMeta.short_label}}</strong></span>
        <span>11~24(14년): <strong>${{fmtPct(m14.cagr_pct)}}</strong> (MDD ${{m14.mdd_pct.toFixed(1)}}% / Shp ${{m14.ex_sharpe.toFixed(2)}})</span>
        <span>15~24(10년): <strong>${{fmtPct(m15.cagr_pct)}}</strong> (MDD ${{m15.mdd_pct.toFixed(1)}}%)</span>
        <span>11~26(15.9년): <strong>${{fmtPct(m16.cagr_pct)}}</strong> (MDD ${{m16.mdd_pct.toFixed(1)}}% / Shp ${{m16.ex_sharpe.toFixed(2)}})</span>
      `;

      renderSwingMonitor(s);
      document.getElementById("actionReasonText").textContent = `기준일 ${{s.as_of_date}} 종가 판정: ${{s.action_title}} — ${{s.action_detail}}`;
      renderCalculator(s);
      renderNqDiag(s);

      // KPI Strip 14
      const d14 = m14.cagr_pct - pAcc.metrics_11_24.cagr_pct;
      document.getElementById("title14").textContent = `📊 [검증 1] 2011 ~ 2024 (${{m14.years}}년 · 25~26 제외) — ${{accMeta.label}}`;
      document.getElementById("kpiStrip14").innerHTML = [
        ["14년 최종자산", `${{m14.final_equity_man.toLocaleString()}}만 원`, "2011.01 1,000만 원 시작", "pos"],
        ["14년 CAGR", fmtPct(m14.cagr_pct), s.swing_id === "none" ? `단순보유: ${{fmtPct(DATA.benchmark.bh_11_24_cagr)}}` : `순수추세 대비 ${{d14 >= 0 ? '+' : ''}}${{d14.toFixed(2)}}%p`, "pos"],
        ["14년 MDD", `${{m14.mdd_pct.toFixed(1)}}%`, `단순보유 MDD: ${{DATA.benchmark.bh_11_24_mdd.toFixed(1)}}%`, "neg"],
        ["초과샤프 / 칼마", `${{m14.ex_sharpe.toFixed(2)}} / ${{m14.calmar.toFixed(2)}}`, `연 변동성 ${{m14.vol_pct.toFixed(1)}}%`, ""],
        ["2022 폭락장 방어", `${{m14.y22_ret_pct >= 0 ? '+' : ''}}${{m14.y22_ret_pct.toFixed(1)}}%`, "나스닥100 B&H: -30.9%", m14.y22_ret_pct >= -10 ? "pos" : "neg"],
        ["2020 코로나 해", `${{m14.y20_ret_pct >= 0 ? '+' : ''}}${{m14.y20_ret_pct.toFixed(1)}}%`, `평균 비중 ${{m14.avg_weight_pct}}%`, "pos"],
      ].map(([l, v, sub, cls]) => `<div class="stat-card"><div class="stat-label">${{l}}</div><div class="stat-val ${{cls}}">${{v}}</div><div class="stat-sub">${{sub}}</div></div>`).join("");

      // KPI Strip 15
      const d15 = m15.cagr_pct - pAcc.metrics_15_24.cagr_pct;
      document.getElementById("title15").textContent = `📊 [검증 2] 2015 ~ 2024 (${{m15.years}}년) — ${{accMeta.label}}`;
      document.getElementById("kpiStrip15").innerHTML = [
        ["10년 최종자산", `${{m15.final_equity_man.toLocaleString()}}만 원`, "2015.01 1,000만 원 시작", "pos"],
        ["10년 CAGR", fmtPct(m15.cagr_pct), s.swing_id === "none" ? `단순보유: ${{fmtPct(DATA.benchmark.bh_15_24_cagr)}}` : `순수추세 대비 ${{d15 >= 0 ? '+' : ''}}${{d15.toFixed(2)}}%p`, "pos"],
        ["10년 MDD", `${{m15.mdd_pct.toFixed(1)}}%`, `단순보유 MDD: ${{DATA.benchmark.bh_15_24_mdd.toFixed(1)}}%`, "neg"],
        ["초과샤프 / 칼마", `${{m15.ex_sharpe.toFixed(2)}} / ${{m15.calmar.toFixed(2)}}`, `연 변동성 ${{m15.vol_pct.toFixed(1)}}%`, ""],
        ["전반 5년 (2015~19)", `${{m15.first5_cagr_pct >= 0 ? '+' : ''}}${{m15.first5_cagr_pct.toFixed(1)}}%`, `구간 MDD ${{m15.first5_mdd_pct.toFixed(1)}}%`, "pos"],
        ["후반 5년 (2020~24)", `${{m15.last5_cagr_pct >= 0 ? '+' : ''}}${{m15.last5_cagr_pct.toFixed(1)}}%`, `평균 비중 ${{m15.avg_weight_pct}}%`, "pos"],
      ].map(([l, v, sub, cls]) => `<div class="stat-card"><div class="stat-label">${{l}}</div><div class="stat-val ${{cls}}">${{v}}</div><div class="stat-sub">${{sub}}</div></div>`).join("");

      // KPI Strip 16
      const d16 = m16.cagr_pct - pAcc.metrics_11_26.cagr_pct;
      document.getElementById("title16").textContent = `📊 [검증 3] 2011 ~ 2026 (${{m16.years}}년 · 전체 풀사이클) — ${{accMeta.label}}`;
      document.getElementById("kpiStrip16").innerHTML = [
        ["15.9년 최종자산", `${{m16.final_equity_man.toLocaleString()}}만 원`, "2011.01 1,000만 원 시작", "pos"],
        ["15.9년 CAGR", fmtPct(m16.cagr_pct), `B&H ${{fmtPct(DATA.benchmark.bh_11_26_cagr)}} 대비 ${{(m16.cagr_pct - DATA.benchmark.bh_11_26_cagr) >= 0 ? '+' : ''}}${{(m16.cagr_pct - DATA.benchmark.bh_11_26_cagr).toFixed(2)}}%p`, "pos"],
        ["15.9년 MDD", `${{m16.mdd_pct.toFixed(1)}}%`, `단순보유 MDD: ${{DATA.benchmark.bh_11_26_mdd.toFixed(1)}}%`, "neg"],
        ["초과샤프 / 칼마", `${{m16.ex_sharpe.toFixed(2)}} / ${{m16.calmar.toFixed(2)}}`, `순수추세 대비 ${{d16 >= 0 ? '+' : ''}}${{d16.toFixed(2)}}%p`, ""],
        ["2022 / 2026 하락방어", `${{m16.y22_ret_pct >= 0 ? '+' : ''}}${{m16.y22_ret_pct.toFixed(1)}}% / ${{m16.y26_ret_pct >= 0 ? '+' : ''}}${{m16.y26_ret_pct.toFixed(1)}}%`, "B&H: -30.9% / -4.6%", "pos"],
        ["평균 비중 / 연회전", `${{m16.avg_weight_pct}}%`, `연 회전 ${{m16.ann_turnover.toFixed(1)}}회 (총 ${{m16.total_switches}}회)`, ""],
      ].map(([l, v, sub, cls]) => `<div class="stat-card"><div class="stat-label">${{l}}</div><div class="stat-val ${{cls}}">${{v}}</div><div class="stat-sub">${{sub}}</div></div>`).join("");

      const bhMap = Object.fromEntries(DATA.benchmark.bh_yearly.map(x => [x.year, x.ret_pct]));
      document.getElementById("yrGrid").innerHTML = acc.yearly.map(y => {{
        const cls = (y.year === 2022 || y.year === 2026) ? "bear-yr" : (y.year >= 2023 && y.year <= 2025 ? "rally-yr" : "");
        const bhv = bhMap[y.year] ?? 0;
        return `
          <div class="yr-chip ${{cls}}">
            <div class="y">${{y.year}}년</div>
            <div class="r ${{y.ret_pct >= 0 ? 'pos' : 'neg'}}">${{y.ret_pct >= 0 ? '+' : ''}}${{y.ret_pct.toFixed(1)}}%</div>
            <div class="bh">B&H ${{bhv >= 0 ? '+' : ''}}${{bhv.toFixed(1)}}%</div>
          </div>
        `;
      }}).join("");

      document.querySelectorAll("#cmpFilterBtns .seg-btn").forEach(b => b.classList.toggle("active", b.dataset.cmp === cmpFilter));
      document.getElementById("cmpTitle").innerHTML = `🏆 미국 나스닥100 전략 비교 (${{accMeta.short_label}}) <span style="font-size:12px;color:#6b7280;font-weight:500;">(행 클릭 시 즉시 전환)</span>`;
      let cmpIds = [];
      if (cmpFilter === "featured") {{
        cmpIds = [
          "dma20_200_vt22_rsi2", "dma20_200_fixed_rsi2", "dma20_200_fixed_rsi14", "dma20_200_vt20_rsi2",
          "ma200_or_50_fixed_rsi14", "ma200_or_50_fixed_rsi2", "ma200_or_50_vt22_rsi2", "ma200_or_50_vt20_rsi2",
          "dma50_200_fixed_rsi2", "dma50_200_fixed_rsi14", "dma50_200_vt22_rsi2", "ma150_fixed_rsi14",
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
            <td class="col-sep pos"><strong>${{fmtPct(a16.cagr_pct)}}</strong></td>
            <td class="neg">${{a16.mdd_pct.toFixed(1)}}%</td>
            <td><strong>${{a16.ex_sharpe.toFixed(2)}}</strong></td>
            <td>${{a16.calmar.toFixed(2)}}</td>
            <td class="${{a16.y22_ret_pct >= -10 ? 'pos' : 'neg'}}">${{a16.y22_ret_pct >= 0 ? '+' : ''}}${{a16.y22_ret_pct.toFixed(1)}}%</td>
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

      const bd = s.days_breakdown;
      document.getElementById("breakdownStrip").innerHTML = [
        ["나스닥 추세 보유일", `${{bd.trend_days.toLocaleString()}}일 (${{bd.trend_pct}}%)`, "15.9년 추세 엔진 가동 비중"],
        ["RSI 스윙 보유일", `${{bd.swing_days.toLocaleString()}}일 (${{bd.swing_pct}}%)`, "유휴현금 과매도 반등 매매"],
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
            <td>${{ev.rsi2.toFixed(1)}} / ${{ev.rsi14.toFixed(1)}}</td>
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
    print("[1/4] KOFIA DIS 공식 TIGER 미국나스닥100(133690) · KOFR · CD91 갱신 및 시계열 연결 중...")
    s = get_session()
    raw_nq = update_csv_data(s, NQ_META["nq"])
    raw_kofr = update_csv_data(s, NQ_META["kofr"])
    raw_k200 = update_csv_data(s, NQ_META["k200"])

    nq_al = reconstruct_total_return_nav(raw_nq)
    kofr_al = reconstruct_total_return_nav(raw_kofr)
    k200_al = reconstruct_total_return_nav(raw_k200)
    df = build_nasdaq_series(nq_al, kofr_al, k200_al)
    print(f"  - TIGER 미국나스닥100 연속 시계열: {len(df)}영업일 ({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})")

    print("[2/4] 나스닥100 과매도 스윙 엔진 계산 중 (RSI(2) 단기반등 & RSI(14) 중기스윙)...")
    bt_idx = df.index[df.index >= pd.Timestamp(NQ_CONFIG["bt_start"])]
    swings = {
        "rsi2": compute_swing_bundle(df["adj_close"], df["total_ret"], bt_idx, 2, 10.0, 5.0, 65.0, 7, "나스닥100 단기"),
        "rsi14": compute_swing_bundle(df["adj_close"], df["total_ret"], bt_idx, 14, 35.0, 28.0, 55.0, 20, "나스닥100 중기"),
    }
    print(f"  - RSI(2)  11~26: {swings['rsi2']['live']['stats_11_26']}")
    print(f"  - RSI(14) 11~26: {swings['rsi14']['live']['stats_11_26']}")

    print("[3/4] 48개 전략 조합 × 3개 계좌 기준 계산 중 (엔진 4종 × 사이징 4종 × 스윙 3종)...")
    ind = prepare_indicators(df)
    strategies = {}
    order = []
    bench = None
    live_nq = None
    for eng_opt in NQ_CONFIG["engine_options"]:
        for sz_opt in NQ_CONFIG["sizing_options"]:
            for sw_opt in NQ_CONFIG["swing_options"]:
                res, b, ln = run_nq_variant(df, ind, eng_opt, sz_opt, sw_opt, swings)
                strategies[res["id"]] = res
                order.append(res["id"])
                if bench is None:
                    bench = b
                    live_nq = ln

    now_kst = (dt.datetime.utcnow() + dt.timedelta(hours=9)).strftime("%Y-%m-%d %H:%M:%S KST")
    default_id = NQ_CONFIG["default_strategy_id"]
    default_s = strategies[default_id]
    payload = {
        "generated_at_kst": now_kst,
        "as_of_date": default_s["as_of_date"],
        "default_strategy_id": default_id,
        "strategy_order": order,
        "account_options": NQ_CONFIG["account_options"],
        "live_nq": live_nq,
        "live_swings": {"rsi2": swings["rsi2"]["live"], "rsi14": swings["rsi14"]["live"]},
        "benchmark": bench,
        "strategies": strategies,
    }

    print("[4/4] 별도 나스닥100 대시보드(docs/nasdaq/index.html) & JSON 발행 중...")
    slim_json = {
        "generated_at_kst": now_kst,
        "as_of_date": default_s["as_of_date"],
        "default_strategy_id": default_id,
        "live_nq": live_nq,
        "live_swings": payload["live_swings"],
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
    with open(os.path.join(NQ_DOCS_DIR, "latest_nasdaq_signal.json"), "w", encoding="utf-8") as f:
        json.dump(slim_json, f, ensure_ascii=False, indent=2)

    html = build_nasdaq_html(payload)
    html_path = os.path.join(NQ_DOCS_DIR, "index.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print("\n" + "=" * 128)
    print(f" [미국 나스닥100 전략 요약] 기준일: {default_s['as_of_date']} | 단순보유 11~26: {bench['bh_11_26_cagr']:+.2f}% / MDD {bench['bh_11_26_mdd']:.1f}%")
    print("=" * 128)
    for sid in [
        "dma20_200_vt22_rsi2", "dma20_200_fixed_rsi2", "dma20_200_fixed_rsi14",
        "ma200_or_50_fixed_rsi14", "dma20_200_vt20_rsi2", "dma50_200_fixed_rsi14",
    ]:
        st = strategies[sid]
        e16 = st["accounts"]["taxfree_etf"]["metrics_11_26"]
        g16 = st["accounts"]["general_etf"]["metrics_11_26"]
        print(
            f" - {st['title']:38s} | 절세: {e16['cagr_pct']:+6.2f}%/{e16['mdd_pct']:5.1f}%/Shp {e16['ex_sharpe']:.2f}/Cal {e16['calmar']:.2f} "
            f"(22:{e16['y22_ret_pct']:+5.1f}% 26:{e16['y26_ret_pct']:+5.1f}%) | 일반15.4%: {g16['cagr_pct']:+5.2f}%"
        )
    print("=" * 128)
    print(f"[완료] {html_path} ({os.path.getsize(html_path)//1024}KB) 발행 완료.")


if __name__ == "__main__":
    main()
