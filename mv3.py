#!/usr/bin/env python3
"""MV3 independent paper trader v3.0. A from-scratch trader: it scans the whole market itself every
60 seconds and opens its own trades, AND receives MV1 alerts over HTTP as a second, higher-weighted
signal source. PAPER ONLY by default (no exchange keys, no real orders, no real money).

Design (Dec 8, backtested on 508 real MV1 alerts + 1,165 self-scan events, Nov 25 - Dec 7, with fees,
slippage, limit-fill modeling and a train/test week split; forward paper run is the real validation):

ENTRY SOURCES
1. MV1 alerts (source "mv1"): strength >= 5, RSI < 90, room >= 3% below 24h high or breaking it,
   active coin. NO late-entry (chg2h) gate: that gate blocked a PF 2.66 class (EDEN-type runners).
   Exits: stop -4%, trail activates +3% (+6% on moves >= 5%), give-back 25%, time stop 180 min.
   (11 exit architectures tested; this tight trail beat every wider variant out-of-sample.)
2. Own scanner (source "scan"): every 60s over the top-volume USDT pairs. Trend-pullback rule:
   coin up >= +10% over 6h, pulled back 2-6% below its 1h high, and the current minute turns up,
   with >= $100k quote volume in the last hour. Validated: train PF 1.63 / test PF 1.51, 74% win.
   Exits: stop -6%, trail activates +3%, give-back 20%, time stop 120 min.
   Rejected with data (kept out): self-scan first-legs (train PF 1.70 -> test 0.73; live radar
   agrees: 41% win), 24h-high breakouts (PF ~1.0 both weeks).

SHARED FRAMEWORK
- Crash guard: BTC 24h <= -3% blocks all new entries unless a real recovery (+2.5% off the low AND
  a +1% hour). Consecutive-stop pause: 3 stops -> 12h. Daily loss -5% -> entries pause till tomorrow.
- Sizing: MV1 entries risk 1.2% of equity (1.6% at strength >= 8); scan entries risk 0.6%
  (MV1 alerts are the stronger signal, weighted double). Wide-spread entries halve the risk again.
  notional = equity * risk / stop_distance. Max 3 positions, 90% deployed cap, one position per coin.
- Spread gate is tick-aware: allowed up to max(0.15%, 2 ticks), hard skip above 3 ticks
  (the old flat 0.15% made low-priced coins like BB/APE permanently untradeable - that blocked class
  was the best in the data, PF 3.08 - but only if slippage is controlled).
- Paper LIMIT entry model: entry posted at the bid; filled only if price trades at/below it within
  2 minutes, else skipped as unfilled. (Market-order slippage kills the wide-spread edge.)
- Skips are pushed as one-line Telegram notices: every decision is visible live.

PAPER -> LIVE SWITCH (prepared, OFF): TRADE_MODE=live only arms if LIVE_CONFIRM=I_UNDERSTAND_REAL_MONEY
AND BINANCE_API_KEY/SECRET are set; otherwise it refuses and stays paper with a loud warning.
Live orders are capped by LIVE_MAX_NOTIONAL (default $50) and the same daily -5% kill switch.
The LiveBroker code path is UNTESTED: it has never placed a real order. Treat first live use as a test.

Env: TELEGRAM_BOT_TOKEN (MV3's OWN bot token, a separate bot), TELEGRAM_CHAT_ID,
     MV3_SECRET (shared secret in the webhook path), PORT (Railway), PAPER_EQUITY (default 100),
     STATE_FILE, TRADE_MODE (paper|live), LIVE_CONFIRM, BINANCE_API_KEY, BINANCE_API_SECRET,
     LIVE_MAX_NOTIONAL (default 50), REPORT_HOUR (default 21 Khartoum).
"""
import os, json, time, threading, statistics, hmac, hashlib
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo
import requests

BASE = "https://data-api.binance.vision"
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
SECRET = os.environ.get("MV3_SECRET", "")
PORT = int(os.environ.get("PORT", "8080"))
STATE_FILE = os.environ.get("STATE_FILE", "mv3_state.json")
TZ = ZoneInfo("Africa/Khartoum")
REPORT_HOUR = int(os.environ.get("REPORT_HOUR", "21"))

TRADE_MODE = os.environ.get("TRADE_MODE", "paper").lower()
LIVE_CONFIRM = os.environ.get("LIVE_CONFIRM", "")
API_KEY = os.environ.get("BINANCE_API_KEY", "")
API_SECRET = os.environ.get("BINANCE_API_SECRET", "")
LIVE_MAX_NOTIONAL = float(os.environ.get("LIVE_MAX_NOTIONAL", "50"))

CFG = dict(
    # MV1-alert entries (v3.0 design)
    min_strength=5, rsi_max=90.0,
    gate_room=3.0, gate_active=45,
    mv1_sl=-0.04, mv1_act=3.0, mv1_act_big=6.0, big_move=5.0, mv1_give=0.25, mv1_time=180,
    risk_frac=0.012, risk_frac_hi=0.016, hi_strength=8,
    # own-scanner entries (E3 trend-pullback)
    scan_every=60, scan_top=80, scan_min_qvol=2e6, scan_chg24_min=2.0,
    e3_up6h=10.0, e3_off_lo=2.0, e3_off_hi=6.0, e3_vol60=1e5, e3_cooldown_h=4,
    scan_sl=-0.06, scan_act=3.0, scan_give=0.20, scan_time=120, scan_risk=0.006,
    # shared
    max_pos=3, daily_loss=-0.05, max_deploy=0.90,
    spread_max_pct=0.0015, spread_max_ticks=3, fill_timeout=120,
    guard_btc24=-3.0, guard_rec_bounce=2.5, guard_rec_1h=1.0,
    consec_sl_pause=3, pause_hours=12, fee=0.001,
    # extra scan families (measured, rejected for live entries; available for experiments):
    e2_enabled=False, e2_move30=3.0, e2_vol=5e4, e2_surge=3.0, e2_cooldown_h=2,
    e4_enabled=False, e4_vol=1e5, e4_cooldown_h=24,
)
# Flexibility: every CFG value above can be overridden WITHOUT a code change via one env var,
# e.g. MV3_CFG='{"rsi_max": 85, "scan_risk": 0.008}'. Parsed once at boot; unknown keys are ignored.
try:
    for k, v in json.loads(os.environ.get("MV3_CFG", "{}")).items():
        if k in CFG: CFG[k] = v
except Exception as e:
    print("MV3_CFG ignored (bad JSON):", repr(e))
FEES = 2 * CFG["fee"]

START_EQUITY = float(os.environ.get("PAPER_EQUITY", "100"))
S = {"equity": START_EQUITY, "positions": [], "closed": [], "skips": [], "pending": [],
     "day": "", "day_start_equity": 0.0, "consec_sl": 0, "pause_until": 0.0, "last_report": "",
     "start_ts": 0.0, "start_equity": START_EQUITY, "legacy": None, "tg_offset": 0, "paused": False,
     "scan_cooldown": {}, "day_stats": {}}
health = {"started": time.time(), "alerts_in": 0, "entries": 0, "scan_entries": 0, "last_error": ""}
REGIME = {"score": 0, "state": "trade", "detail": {}, "ts": 0.0, "note": "لم يُقرأ بعد"}
REG_AR = {"trade": "تداول عادي", "reduced": "سوق ضعيف", "no_trade": "سوق منهار"}

def get(path, **params):
    r = requests.get(BASE + path, params=params, timeout=10); r.raise_for_status(); return r.json()

def save():
    try:
        tmp = STATE_FILE + ".tmp"
        json.dump(S, open(tmp, "w")); os.replace(tmp, STATE_FILE)   # atomic: a crash mid-write never corrupts state
    except Exception as e: health["last_error"] = repr(e)
def load():
    global S
    try:
        d = json.load(open(STATE_FILE)); S.update({k: v for k, v in d.items() if k in S})
    except Exception: pass

def send(text, menu=False):
    if not TOKEN or not CHAT_ID: print("[MV3]", text); return
    p = {"chat_id": CHAT_ID, "text": text, "disable_web_page_preview": True}
    if menu: p["reply_markup"] = MENU
    try:
        requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage", json=p, timeout=15)
    except Exception as e: health["last_error"] = repr(e)

def fmt_price(p): return f"{p:.8g}"
def today(): return datetime.now(TZ).strftime("%Y-%m-%d")
def roll_day():
    t = today()
    if S["day"] != t:
        S["day"] = t; S["day_start_equity"] = S["equity"]
        save()

def live_price(sym):
    return float(get("/api/v3/ticker/price", symbol=sym)["price"])

def book(sym):
    b = get("/api/v3/ticker/bookTicker", symbol=sym)
    return float(b["bidPrice"]), float(b["askPrice"])

def tick_size(sym):
    """Approximate tick from price decimals via exchangeInfo, cached."""
    if not hasattr(tick_size, "cache"): tick_size.cache = {}
    if sym in tick_size.cache: return tick_size.cache[sym]
    try:
        info = get("/api/v3/exchangeInfo", symbol=sym)
        f = [x for x in info["symbols"][0]["filters"] if x["filterType"] == "PRICE_FILTER"][0]
        tick_size.cache[sym] = float(f["tickSize"])
    except Exception:
        tick_size.cache[sym] = 0.0
    return tick_size.cache[sym]

def spread_state(sym):
    """(bid, ask, spread_pct, tick_pct, wide: bool, blocked: bool). Tick-aware gate:
    allowed while spread <= max(spread_max_pct, 2 ticks); blocked above spread_max_ticks ticks."""
    try:
        bid, ask = book(sym)
    except Exception:
        return 0, 0, 9, 9, False, True
    if bid <= 0: return bid, ask, 9, 9, False, True
    sp = ask / bid - 1
    tk = tick_size(sym)
    tick_pct = tk / bid if tk else 0.0
    allowed = max(CFG["spread_max_pct"], 2 * tick_pct)
    blocked = tick_pct > 0 and sp > CFG["spread_max_ticks"] * tick_pct + 1e-9
    wide = sp > CFG["spread_max_pct"]
    return bid, ask, sp, tick_pct, wide, (blocked or sp > allowed + 1e-9)

# ---------- crash guard ----------
def refresh_regime():
    try:
        tick = get("/api/v3/ticker/24hr")
        usdt = [t for t in tick if t["symbol"].endswith("USDT")]
        d = {}
        for t in usdt:
            if t["symbol"] == "BTCUSDT":
                d["btc24"] = float(t["priceChangePercent"])
                d["btc_low24"] = float(t["lowPrice"]); d["btc_last"] = float(t["lastPrice"])
        d["btc_bounce"] = (d["btc_last"] / d["btc_low24"] - 1) * 100 if d.get("btc_low24") else 0.0
        try:
            t1 = get("/api/v3/ticker", windowSize="1h")
            d["btc1h"] = next((float(x["priceChangePercent"]) for x in t1 if x["symbol"] == "BTCUSDT"), None)
        except Exception:
            d["btc1h"] = None
        btc24 = d.get("btc24", 0.0)
        blocked = btc24 <= CFG["guard_btc24"] and not (
            (d.get("btc_bounce") or 0) >= CFG["guard_rec_bounce"] and (d.get("btc1h") or -99) >= CFG["guard_rec_1h"])
        state = "no_trade" if blocked else "trade"
        note = (f"BTC {btc24:+.1f}% خلال 24 ساعة — الدخول مقفول" if blocked
                else f"BTC {btc24:+.1f}% خلال 24 ساعة")
        REGIME.update(state=state, detail=d, ts=time.time(), note=note)
    except Exception as e:
        health["last_error"] = repr(e)
def regime_loop():
    while True:
        refresh_regime(); time.sleep(300)
def regime_blocked():
    return REGIME.get("state") == "no_trade"

# ---------- skips ----------
def skip(sym, reason, src, push=True):
    S["skips"].append({"ts": time.time(), "sym": sym, "reason": reason, "src": src})
    S["skips"] = S["skips"][-300:]; save()
    if push: send(f"⏭ تخطّيت {sym[:-4]} ({'تنبيه MV1' if src == 'mv1' else 'مسح ذاتي'}): {reason}")
    return False, reason

# ---------- entry machinery ----------
def common_entry_block(sym, src):
    """Shared gates before any entry. Returns None if clear, else the skip reason."""
    if time.time() < S["pause_until"]: return "إيقاف مؤقت بعد وقفات خسارة متتالية"
    if S.get("paused"): return "موقوف يدوي (/pause)"
    if S["day_start_equity"] and S["equity"] / S["day_start_equity"] - 1 <= CFG["daily_loss"]:
        return "حد الخسارة اليومية"
    if len(S["positions"]) + len(S["pending"]) >= CFG["max_pos"]: return "أقصى عدد صفقات مفتوحة"
    if any(p["sym"] == sym for p in S["positions"]) or any(p["sym"] == sym for p in S["pending"]):
        return "العملة عندها صفقة"
    if time.time() - REGIME.get("ts", 0) > 600: refresh_regime()
    if regime_blocked(): return f"حارس الانهيار: BTC {REGIME['detail'].get('btc24', 0):+.1f}% خلال 24 ساعة"
    return None

def stage_entry(sym, src, risk, sl_pct, act, give, time_min, meta):
    """Shared tail of every entry: spread gate, sizing, limit-fill staging. Returns (ok, reason)."""
    bid, ask, sp, tick_pct, wide, blocked = spread_state(sym)
    if blocked: return skip(sym, f"السبريد واسع ({sp*100:.2f}%)", src)
    rf = risk * (0.5 if wide else 1.0)
    notional = S["equity"] * rf / abs(sl_pct)
    deployed = sum(p["notional"] for p in S["positions"]) + sum(p["notional"] for p in S["pending"])
    if deployed + notional > S["equity"] * CFG["max_deploy"]:
        return skip(sym, "رأس المال مشغول بالكامل", src)
    if notional > LIVE_MAX_NOTIONAL and TRADE_MODE == "live":
        notional = LIVE_MAX_NOTIONAL
    S["pending"].append({"sym": sym, "src": src, "limit": bid, "ts": time.time(),
                         "deadline": time.time() + CFG["fill_timeout"], "notional": notional,
                         "risk": rf, "sl_pct": sl_pct, "act": act, "give": give,
                         "time_min": time_min, "meta": meta})
    save()
    return True, "أمر دخول معلّق عند " + fmt_price(bid)

def filler_loop():
    """Paper limit-fill model: a staged entry fills only if price trades at/below its limit
    within fill_timeout seconds; otherwise it expires and is logged as an unfilled skip."""
    while True:
        try:
            now = time.time()
            for pe in list(S["pending"]):
                try: lp = live_price(pe["sym"])
                except Exception: continue
                if lp <= pe["limit"]:
                    S["pending"] = [p for p in S["pending"] if p is not pe]
                    open_position(pe, pe["limit"])
                elif now > pe["deadline"]:
                    S["pending"] = [p for p in S["pending"] if p is not pe]; save()
                    skip(pe["sym"], "أمر الدخول ما اتنفذش في دقيقتين", pe["src"])
        except Exception as e: health["last_error"] = repr(e)
        time.sleep(5)

def open_position(pe, entry):
    pos = {"sym": pe["sym"], "src": pe["src"], "entry": entry, "notional": pe["notional"],
           "ts": time.time(), "peak": entry, "sl": entry * (1 + pe["sl_pct"]),
           "sl_pct": pe["sl_pct"], "act": pe["act"], "give": pe["give"], "time_min": pe["time_min"],
           "meta": pe["meta"]}
    S["positions"].append(pos); health["entries"] += 1
    if pe["src"] == "scan": health["scan_entries"] += 1
    save()
    BROKER.on_open(pos)
    if pe["src"] == "mv1":
        tier = (f"🚀 حركة قوية ({pe['meta'].get('move', 0):.1f}%): الوقف المتحرك بيتفعل بعد +{pe['act']:.0f}%"
                if pe["meta"].get("big") else f"الوقف المتحرك بيتفعل بعد +{pe['act']:.0f}%")
        send(f"📥 صفقة (تنبيه MV1): {pe['sym'][:-4]}/USDT عند {fmt_price(entry)}\n"
             f"⭐ قوة {pe['meta'].get('strength')}/10 | وقف {fmt_price(pos['sl'])} ({pe['sl_pct']*100:.0f}%)، {tier}"
             f" | حجم ${pe['notional']:.0f} (مخاطرة {pe['risk']*100:.1f}%)")
    else:
        fam = pe["meta"].get("fam", "e3")
        if fam == "e3":
            why = f"↗️ ترند +{pe['meta'].get('up6h', 0):.1f}% في 6 ساعات، تراجع {pe['meta'].get('off', 0):.1f}% ورجوع صعود"
        elif fam == "e2":
            why = f"⚡ رجل أولى +{pe['meta'].get('mv30', 0):.1f}% في 30 دقيقة (تجريبي)"
        else:
            why = "🔓 اختراق قمة الفترة (تجريبي)"
        send(f"📥 صفقة (مسح ذاتي): {pe['sym'][:-4]}/USDT عند {fmt_price(entry)}\n"
             f"{why} | وقف {fmt_price(pos['sl'])} ({pe['sl_pct']*100:.0f}%) | حجم ${pe['notional']:.0f} (مخاطرة {pe['risk']*100:.1f}%)")

# ---------- MV1 alert entries ----------
def chart_gate(sym, price):
    """Room/active checks (the late-entry chg2h gate was REMOVED in v3.0: it blocked a PF 2.66 class)."""
    try:
        k5 = get("/api/v3/klines", symbol=sym, interval="5m", limit=290)
        k1 = get("/api/v3/klines", symbol=sym, interval="1m", limit=62)
    except Exception: return "تعذر جلب الشارت"
    if len(k5) < 285 or len(k1) < 61: return "بيانات الشارت غير كافية"
    hi24 = max(float(x[2]) for x in k5[-288:])
    room = (hi24 / price - 1) * 100
    if room < CFG["gate_room"] and price < hi24 * 0.995:
        return f"تحت مقاومة قمة 24 ساعة مباشرة (مساحة {room:.1f}% بس)"
    active = sum(1 for x in k1[-60:] if float(x[7]) > 0)
    if active < CFG["gate_active"]: return f"عملة ميتة: {active}/60 دقيقة فيها تداول"
    return None

ENTRY_LOCK = threading.Lock()
def try_alert(a):
    with ENTRY_LOCK: return _try_alert(a)
def _try_alert(a):
    roll_day()
    if a.get("type") != "pump_first" or a.get("dir") != "up": return False, "ليست إشارة دخول"
    sym = a.get("sym", "")
    if (a.get("strength") or 0) < CFG["min_strength"]:
        return skip(sym, f"القوة {a.get('strength')}/10 أقل من {CFG['min_strength']}", "mv1")
    r = a.get("rsi")
    if r is not None and r >= CFG["rsi_max"]: return skip(sym, f"RSI {r:.0f} مرتفع", "mv1")
    blocked = common_entry_block(sym, "mv1")
    if blocked: return skip(sym, blocked, "mv1")
    try: bid = book(sym)[0]
    except Exception: bid = 0
    why_not = chart_gate(sym, bid or a.get("price") or 0)
    if why_not: return skip(sym, why_not, "mv1")
    move = a.get("move") or 0
    act = CFG["mv1_act_big"] if move >= CFG["big_move"] else CFG["mv1_act"]
    risk = CFG["risk_frac_hi"] if (a.get("strength") or 0) >= CFG["hi_strength"] else CFG["risk_frac"]
    return stage_entry(sym, "mv1", risk, CFG["mv1_sl"], act, CFG["mv1_give"], CFG["mv1_time"],
                       {"strength": a.get("strength"), "move": move, "big": move >= CFG["big_move"]})

# ---------- own scanner: E3 trend-pullback ----------
SCAN_STABLES = ("USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "GBP", "AEUR", "USD1", "BFUSD")

def scan_pass():
    """One market-wide pass. Returns number of staged entries. The pullback rule, measured:
    +10% over 6h, 2-6% below the 1h high, current minute turning up, real hourly volume."""
    if S.get("paused") or regime_blocked(): return 0
    tick = get("/api/v3/ticker/24hr")
    cands = [t for t in tick if t["symbol"].endswith("USDT")
             and not t["symbol"].startswith(SCAN_STABLES)
             and float(t.get("quoteVolume", 0)) >= CFG["scan_min_qvol"]
             and float(t.get("priceChangePercent", 0)) >= CFG["scan_chg24_min"]]
    cands.sort(key=lambda t: -float(t["quoteVolume"]))
    staged = 0
    now = time.time()
    for t in cands[:CFG["scan_top"]]:
        sym = t["symbol"]
        if sym == "BTCUSDT": continue
        cd = S["scan_cooldown"].get(sym, 0)
        if now < cd: continue
        if any(p["sym"] == sym for p in S["positions"]) or any(p["sym"] == sym for p in S["pending"]): continue
        if len(S["positions"]) + len(S["pending"]) >= CFG["max_pos"]: break
        try: k = get("/api/v3/klines", symbol=sym, interval="1m", limit=362)
        except Exception: continue
        if len(k) < 362: continue
        if now - int(k[-1][6]) / 1000.0 > 300: continue   # stale
        o = [float(x[1]) for x in k]; h = [float(x[2]) for x in k]
        c = [float(x[4]) for x in k]; q = [float(x[7]) for x in k]
        meta = None
        # --- family E2: fresh first leg (env-enabled experiment; measured dead: train PF 1.70 -> test 0.73) ---
        if CFG["e2_enabled"] and meta is None:
            mv30 = (c[-1] / c[-31] - 1) * 100
            med = statistics.median(q[-61:-1]) or 1
            if mv30 >= CFG["e2_move30"] and q[-1] >= CFG["e2_vol"] and q[-1] / med >= CFG["e2_surge"]:
                meta = {"fam": "e2", "up6h": round((c[-1] / c[-361] - 1) * 100, 1), "off": 0.0, "mv30": round(mv30, 1)}
        # --- family E4: 24h-high breakout (env-enabled experiment; measured flat ~PF 1.0). Note: only the
        #     fetched window is available, so this approximates the 24h high from the last ~6h. ---
        if CFG["e4_enabled"] and meta is None:
            hh = max(h[:-1])
            if c[-1] > hh * 1.001 and q[-1] >= CFG["e4_vol"]:
                meta = {"fam": "e4", "up6h": round((c[-1] / c[-361] - 1) * 100, 1), "off": 0.0}
        # --- family E3: trend-pullback (the validated one, ON by default) ---
        if meta is None:
            up6h = (c[-1] / c[-361] - 1) * 100
            if up6h < CFG["e3_up6h"]: continue
            hh = max(h[-61:])
            off = (hh / c[-1] - 1) * 100
            if not (CFG["e3_off_lo"] <= off <= CFG["e3_off_hi"]): continue
            if not (c[-1] > o[-1] and c[-1] > c[-2]): continue
            if sum(q[-61:]) < CFG["e3_vol60"]: continue
            meta = {"fam": "e3", "up6h": round(up6h, 1), "off": round(off, 1)}
        S["scan_cooldown"][sym] = now + CFG["e3_cooldown_h"] * 3600
        blocked = common_entry_block(sym, "scan")
        if blocked:
            skip(sym, blocked, "scan", push=False); continue
        ok, _ = stage_entry(sym, "scan", CFG["scan_risk"], CFG["scan_sl"], CFG["scan_act"],
                            CFG["scan_give"], CFG["scan_time"], meta)
        if ok: staged += 1
    if staged or S["scan_cooldown"]:
        S["scan_cooldown"] = {k: v for k, v in S["scan_cooldown"].items() if v > now - 86400}
        save()
    return staged

def scan_loop():
    time.sleep(20)   # let the regime read once first
    while True:
        try: scan_pass()
        except Exception as e: health["last_error"] = f"scan: {e!r}"
        time.sleep(CFG["scan_every"])

# ---------- exits ----------
def close(pos, price, why):
    price = BROKER.on_close(pos, price)
    pnl_frac = price / pos["entry"] - 1 - FEES
    pnl = pos["notional"] * pnl_frac
    S["equity"] += pnl
    S["consec_sl"] = S["consec_sl"] + 1 if why == "sl" else 0
    if S["consec_sl"] >= CFG["consec_sl_pause"]:
        S["pause_until"] = time.time() + CFG["pause_hours"] * 3600; S["consec_sl"] = 0
    rec = dict(pos); rec.update(exit=price, pnl=round(pnl, 2), pnl_pct=round(pnl_frac * 100, 2),
                                why=why, ts_exit=time.time())
    S["closed"].append(rec); S["positions"] = [p for p in S["positions"] if p is not pos]
    d = datetime.fromtimestamp(rec["ts_exit"], TZ).strftime("%Y-%m-%d")
    ds = S["day_stats"].setdefault(d, {"pnl": 0.0, "n": 0, "w": 0, "mv1": 0, "scan": 0, "eq": 0.0})
    ds["pnl"] = round(ds["pnl"] + pnl, 2); ds["n"] += 1; ds["w"] += 1 if pnl > 0 else 0
    ds["mv1"] += 1 if pos["src"] == "mv1" else 0; ds["scan"] += 1 if pos["src"] == "scan" else 0
    ds["eq"] = round(S["equity"], 2)
    save()
    ar = {"sl": "🔴 وقف خسارة", "trail": "🟢 وقف متحرك (الربح اتحمى)", "time": "⏱ خروج بانتهاء الوقت"}[why]
    src_ar = "تنبيه MV1" if pos["src"] == "mv1" else "مسح ذاتي"
    send(f"{ar}: {pos['sym'][:-4]}/USDT ({src_ar}) خرجت عند {fmt_price(price)} | {pnl:+.2f}$ ({pnl_frac*100:+.1f}%)\n"
         f"رأس المال الورقي: ${S['equity']:.2f}")

def check_exits():
    """Per-position exit stack (each source carries its own validated params)."""
    for pos in list(S["positions"]):
        try: price = live_price(pos["sym"])
        except Exception: continue
        pos["peak"] = max(pos.get("peak") or pos["entry"], price)
        if price <= pos["sl"]:
            close(pos, price, "sl"); continue
        pk = (pos["peak"] / pos["entry"] - 1) * 100
        if pk >= pos["act"]:
            stop = pos["entry"] * (1 + (pk - pos["give"] * pk) / 100)
            if price <= stop: close(pos, price, "trail"); continue
        if time.time() - pos["ts"] >= pos["time_min"] * 60:
            close(pos, price, "time")

def manage():
    while True:
        try: check_exits()
        except Exception as e: health["last_error"] = repr(e)
        time.sleep(10)

# ---------- broker adapter (paper now; live prepared, OFF, UNTESTED) ----------
class PaperBroker:
    def on_open(self, pos): pass
    def on_close(self, pos, price): return price
class LiveBroker:
    """UNTESTED real-order path. Never placed a real order yet. Arms ONLY with TRADE_MODE=live
    AND LIVE_CONFIRM=I_UNDERSTAND_REAL_MONEY AND API keys. Every order capped by LIVE_MAX_NOTIONAL."""
    BASE_LIVE = "https://api.binance.com"
    def _sign(self, params):
        q = "&".join(f"{k}={v}" for k, v in params.items())
        sig = hmac.new(API_SECRET.encode(), q.encode(), hashlib.sha256).hexdigest()
        return q + "&signature=" + sig
    def _post(self, path, params):
        params["timestamp"] = int(time.time() * 1000); params["recvWindow"] = 5000
        r = requests.post(self.BASE_LIVE + path + "?" + self._sign(params),
                          headers={"X-MBX-APIKEY": API_KEY}, timeout=10)
        r.raise_for_status(); return r.json()
    def on_open(self, pos):
        qty = pos["notional"] / pos["entry"]
        r = self._post("/api/v3/order", {"symbol": pos["sym"], "side": "BUY", "type": "MARKET",
                                         "quoteOrderQty": f"{pos['notional']:.2f}"})
        fills = r.get("fills") or [{"price": pos["entry"]}]
        pos["entry"] = sum(float(f["price"]) * float(f["qty"]) for f in fills) / max(1e-12, sum(float(f["qty"]) for f in fills))
        pos["live_qty"] = qty
    def on_close(self, pos, price):
        if not pos.get("live_qty"): return price
        r = self._post("/api/v3/order", {"symbol": pos["sym"], "side": "SELL", "type": "MARKET",
                                         "quantity": f"{pos['live_qty']:.8f}"})
        fills = r.get("fills") or [{"price": price}]
        return sum(float(f["price"]) * float(f["qty"]) for f in fills) / max(1e-12, sum(float(f["qty"]) for f in fills))

def pick_broker():
    if TRADE_MODE == "live":
        if LIVE_CONFIRM == "I_UNDERSTAND_REAL_MONEY" and API_KEY and API_SECRET:
            send(f"⚠️ MV3 في وضع LIVE بفلوس حقيقية! سقف الصفقة ${LIVE_MAX_NOTIONAL:.0f} والحد اليومي {CFG['daily_loss']*100:.0f}%.")
            return LiveBroker()
        send("⛔ طلبت TRADE_MODE=live بدون LIVE_CONFIRM الصحيح أو بدون مفاتيح Binance. شغال ورقي. لايف مش ح يشتغل غير بالتأكيد الصريح.")
    return PaperBroker()
BROKER = None   # set in main()

# ---------- reports ----------
def positions_lines():
    lines = []
    for p in S["positions"]:
        src = "MV1" if p["src"] == "mv1" else "مسح"
        line = f"  · {p['sym'][:-4]} ({src}) من {fmt_price(p['entry'])}"
        try:
            lp = live_price(p["sym"]); line += f" → الآن {fmt_price(lp)} ({100*(lp/p['entry']-1):+.1f}%)"
        except Exception: pass
        lines.append(line)
    for p in S["pending"]:
        lines.append(f"  · {p['sym'][:-4]} أمر معلّق عند {fmt_price(p['limit'])}")
    return lines

def summary():
    roll_day()
    todays = [c for c in S["closed"] if datetime.fromtimestamp(c["ts_exit"], TZ).strftime("%Y-%m-%d") == S["day"]]
    wins = sum(1 for c in todays if c["pnl"] > 0)
    pnl = sum(c["pnl"] for c in todays)
    mv1_n = sum(1 for c in todays if c["src"] == "mv1"); scan_n = len(todays) - mv1_n
    allw = sum(1 for c in S["closed"] if c["pnl"] > 0)
    started = datetime.fromtimestamp(S["start_ts"], TZ).strftime("%Y-%m-%d %H:%M") if S.get("start_ts") else "؟"
    chg = S["equity"] - S.get("start_equity", START_EQUITY)
    pct = 100 * chg / max(1e-9, S.get("start_equity", START_EQUITY))
    mode = "LIVE ⚠️" if isinstance(BROKER, LiveBroker) else "ورقي"
    lines = [f"📊 ملخص MV3 اليومي ({mode})",
             f"💰 تجربة الـ${S.get('start_equity', START_EQUITY):.0f}: بدأت {started} | الميزان الآن ${S['equity']:.2f} ({chg:+.2f}$، {pct:+.1f}% بعد الرسوم)",
             f"قراءة السوق: {REG_AR[REGIME['state']]} ({REGIME['note']})",
             f"صفقات اليوم: {len(todays)} (MV1: {mv1_n}، مسح ذاتي: {scan_n}) | رابحة: {wins} | نتيجة اليوم: {pnl:+.2f}$",
             f"من البداية: {len(S['closed'])} صفقة | رابحة: {allw} ({100*allw/max(1,len(S['closed'])):.0f}%)" ]
    if S["positions"] or S["pending"]:
        lines.append("مفتوحة/معلّقة الآن:"); lines += positions_lines()
    todays_skips = [s for s in S["skips"] if datetime.fromtimestamp(s["ts"], TZ).strftime("%Y-%m-%d") == S["day"]]
    if todays_skips:
        lines.append(f"اتخطّت اليوم: {len(todays_skips)} (كلها اتبعتت كرسائل لحظتها)")
    return "\n".join(lines)

def week_text():
    """Week-evaluation screen: per-day PnL, win rate, drawdown, MV1-vs-scan split."""
    if not S["closed"]: return "لسه ما قفلت صفقات."
    days = sorted(S["day_stats"].items())
    lines = ["📅 تقرير التقييم الأسبوعي (ورقي):"]
    for d, ds in days[-10:]:
        wr = 100 * ds["w"] / max(1, ds["n"])
        lines.append(f"  · {d}: {ds['pnl']:+.2f}$ | {ds['n']} صفقة (MV1 {ds['mv1']}، مسح {ds['scan']}) | رابحة {wr:.0f}% | رصيد {ds['eq']:.2f}$")
    cl = S["closed"]
    wins = [c for c in cl if c["pnl"] > 0]
    peak = S.get("start_equity", START_EQUITY); mdd = 0.0
    eq = S.get("start_equity", START_EQUITY)
    for c in sorted(cl, key=lambda x: x["ts_exit"]):
        eq += c["pnl"]; peak = max(peak, eq); mdd = max(mdd, 100 * (peak - eq) / peak)
    mv1 = [c for c in cl if c["src"] == "mv1"]; scan = [c for c in cl if c["src"] == "scan"]
    mv1_p = sum(c["pnl"] for c in mv1); scan_p = sum(c["pnl"] for c in scan)
    lines.append(f"الإجمالي: {len(cl)} صفقة | رابحة {100*len(wins)/len(cl):.0f}% | أقصى هبوط مؤقت {mdd:.1f}%")
    lines.append(f"من تنبيهات MV1: {len(mv1)} صفقة ({mv1_p:+.2f}$) | من المسح الذاتي: {len(scan)} صفقة ({scan_p:+.2f}$)")
    return "\n".join(lines)

# ---------- telegram ----------
MENU = {"keyboard": [["💰 الرصيد", "📊 الحالة"], ["📈 الصفقات", "📅 الأسبوع", "💵 الأرباح"], ["⏸ إيقاف", "▶️ تشغيل", "❓ الأوامر"]],
        "resize_keyboard": True, "is_persistent": True}
BTN = {"💰 الرصيد": "/balance", "📊 الحالة": "/status", "📈 الصفقات": "/positions", "📅 الأسبوع": "/week",
       "💵 الأرباح": "/pnl", "⏸ إيقاف": "/pause", "▶️ تشغيل": "/resume", "❓ الأوامر": "/help"}
HELP = ("أنا MV3: تاجر ورقي مستقل — بمسح السوق بنفسي كل دقيقة وبيدخل من عندي، وتنبيهات MV1 بتساعدني. الأوامر:\n"
        "/balance الرصيد والمفتوح /status الحالة الكاملة /positions الصفقات المفتوحة والمعلّقة\n"
        "/week تقرير التقييم الأسبوعي (ربح كل يوم، نسبة الفوز، أقصى هبوط، MV1 مقابل المسح الذاتي)\n"
        "/history آخر الصفقات /pnl أرباح اليوم /skips تخطّيات اليوم وأسبابها /settings الإعدادات\n"
        "/pause إيقاف الدخول /resume رجوع /reset بداية جديدة من $100 (بيطلب تأكيد)")

def tg(method, **params):
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/{method}", json=params, timeout=40)
    return r.json(), r.status_code

def settings_text():
    c = CFG
    mode = "LIVE بفلوس حقيقية ⚠️" if isinstance(BROKER, LiveBroker) else "ورقي فقط، بدون فلوس حقيقية"
    return ("\n".join([
        "⚙️ إعدادات MV3:",
        f"الوضع: {mode} (تغييره: TRADE_MODE=live + LIVE_CONFIRM + مفاتيح، وسقف ${LIVE_MAX_NOTIONAL:.0f}/صفقة)",
        f"صفقات تنبيه MV1: قوة>={c['min_strength']}، RSI<{c['rsi_max']:.0f}، وقف {c['mv1_sl']*100:.0f}%، تتبع بعد +{c['mv1_act']:.0f}%/+{c['mv1_act_big']:.0f}% بحماية {(1-c['mv1_give'])*100:.0f}% من القمة، وقت {c['mv1_time']}د",
        f"صفقات المسح الذاتي (تراجعات الترند): ترند +{c['e3_up6h']:.0f}%/6س، تراجع {c['e3_off_lo']:.0f}-{c['e3_off_hi']:.0f}%، وقف {c['scan_sl']*100:.0f}%، تتبع بعد +{c['scan_act']:.0f}% بحماية {(1-c['scan_give'])*100:.0f}%، وقت {c['scan_time']}د",
        f"مخاطرة: MV1 {c['risk_frac']*100:.1f}% ({c['risk_frac_hi']*100:.1f}% للقوة {c['hi_strength']}+) | مسح ذاتي {c['scan_risk']*100:.1f}% | السبريد العريض نص المخاطرة",
        f"أقصى صفقات: {c['max_pos']} | حد يومي {c['daily_loss']*100:.0f}% | حارس انهيار BTC {c['guard_btc24']:.0f}%",
        "الدخول بأوامر limit عند سعر المشتري: ما اتنفذش في دقيقتين = تخطّي.",
        "كل الإعدادات دي بتتغير من غير كود بمتغير MV3_CFG (JSON) في Railway — مثال: {\"rsi_max\": 85}.",
        "عائلات إضافية مطفية افتراضياً (اتقاست وما نجحتش): e2_enabled / e4_enabled عبر MV3_CFG للتجربة بس."]))

def history_text():
    if not S["closed"]: return "لسه ما قفلت أي صفقة."
    ar = {"sl": "🔴 وقف", "trail": "🟢 تتبع", "time": "⏱ وقت"}
    lines = [f"📜 آخر {min(10, len(S['closed']))} صفقات:"]
    for c in S["closed"][-10:]:
        src = "MV1" if c["src"] == "mv1" else "مسح"
        lines.append(f"  · {c['sym'][:-4]} ({src}): {fmt_price(c['entry'])} → {fmt_price(c['exit'])} | {c['pnl']:+.2f}$ ({c['pnl_pct']:+.1f}%) | {ar.get(c['why'], c['why'])}")
    return "\n".join(lines)

def skips_text():
    todays = [s for s in S["skips"] if datetime.fromtimestamp(s["ts"], TZ).strftime("%Y-%m-%d") == today()]
    if not todays: return "ما في تخطّيات اليوم."
    lines = [f"⏭ تخطّيات اليوم ({len(todays)}):"]
    for s in todays[-15:]:
        t = datetime.fromtimestamp(s["ts"], TZ).strftime("%H:%M")
        src = "MV1" if s.get("src") == "mv1" else "مسح"
        lines.append(f"  · {t} {s['sym'][:-4]} ({src}): {s['reason']}")
    return "\n".join(lines)

def pnl_text():
    roll_day()
    todays = [c for c in S["closed"] if datetime.fromtimestamp(c["ts_exit"], TZ).strftime("%Y-%m-%d") == S["day"]]
    today_pnl = sum(c["pnl"] for c in todays)
    start_eq = S.get("start_equity", START_EQUITY)
    total = S["equity"] - start_eq; pct = 100 * total / max(1e-9, start_eq)
    lines = [f"💵 نتيجة اليوم: {today_pnl:+.2f}$ ({len(todays)} صفقة)",
             f"من بداية التجربة: {total:+.2f}$ ({pct:+.1f}% بعد الرسوم)"]
    if S["positions"]:
        up = 0.0; ok = False
        for p in S["positions"]:
            try:
                lp = live_price(p["sym"]); up += p["notional"] * (lp / p["entry"] - 1 - FEES); ok = True
            except Exception: pass
        if ok: lines.append(f"المفتوحة الآن (تقريبي): {up:+.2f}$")
    return "\n".join(lines)

def balance_text():
    roll_day()
    start_eq = S.get("start_equity", START_EQUITY)
    chg = S["equity"] - start_eq; pct = 100 * chg / max(1e-9, start_eq)
    started = datetime.fromtimestamp(S["start_ts"], TZ).strftime("%Y-%m-%d %H:%M") if S.get("start_ts") else "؟"
    lines = [f"💰 رصيد MV3: ${S['equity']:.2f} ({chg:+.2f}$، {pct:+.1f}% بعد الرسوم) | بدأت {started}",
             f"قراءة السوق: {REG_AR[REGIME['state']]} ({REGIME['note']})"]
    if S["positions"] or S["pending"]:
        lines.append("مفتوحة/معلّقة:"); lines += positions_lines()
    else:
        lines.append("مفتوحة الآن: لا شيء")
    return "\n".join(lines)

RESET_REQ = {"ts": 0.0}
def do_reset():
    old_closed = len(S.get("closed", [])); old_pnl = sum(c.get("pnl", 0) for c in S.get("closed", []))
    if old_closed or S.get("positions") or S.get("skips"):
        S["legacy"] = {"closed": old_closed, "pnl": round(old_pnl, 2), "note": "سجل التجربة السابقة"}
    S["equity"] = START_EQUITY; S["positions"] = []; S["closed"] = []; S["skips"] = []; S["pending"] = []
    S["start_ts"] = time.time(); S["start_equity"] = START_EQUITY; S["day_stats"] = {}
    S["consec_sl"] = 0; S["pause_until"] = 0.0; S["paused"] = False; S["day"] = ""; S["day_start_equity"] = 0.0
    save()

def handle_tg_message(msg):
    txt = (msg.get("text") or "").strip()
    if not txt or str(msg.get("chat", {}).get("id")) != str(CHAT_ID): return None
    txt = BTN.get(txt, txt)
    parts = txt.split(); cmd = parts[0].split("@")[0].lower()
    if cmd in ("/start", "/help"): return HELP, True
    if cmd in ("/balance", "/mv3"): return balance_text(), True
    if cmd == "/status": return summary() + f"\n⚙️ تشغيل: {int((time.time()-health['started'])/60)} دقيقة | تنبيهات MV1 وصلت: {health['alerts_in']} | دخلت: {health['entries']} (مسح ذاتي: {health['scan_entries']})", True
    if cmd in ("/positions", "/pos"): return ("📈 الصفقات المفتوحة والمعلّقة:\n" + "\n".join(positions_lines())) if (S["positions"] or S["pending"]) else "📈 ما في صفقات مفتوحة دلوقتي.", True
    if cmd == "/history": return history_text(), True
    if cmd == "/week": return week_text(), True
    if cmd == "/pnl": return pnl_text(), True
    if cmd == "/skips": return skips_text(), True
    if cmd == "/settings": return settings_text(), True
    if cmd == "/pause":
        S["paused"] = True; save()
        return "⏸ اتوقف الدخول في صفقات جديدة. المفتوحة بتتدبر نفسها عادي.", True
    if cmd == "/resume":
        S["paused"] = False; save()
        return "▶️ رجع يدخل صفقات جديدة.", True
    if cmd == "/reset":
        if len(parts) > 1 and parts[1] == "تأكيد":
            if time.time() - RESET_REQ["ts"] < 120:
                RESET_REQ["ts"] = 0.0; do_reset()
                return f"🔄 تجربة جديدة من ${START_EQUITY:.0f}. السجل القديم في الأرشيف.", True
            return "انتهت مهلة التأكيد. ابعت /reset من جديد.", True
        RESET_REQ["ts"] = time.time()
        return (f"⚠️ إعادة البداية بتمسح التجربة الحالية وتبدأ من ${START_EQUITY:.0f}. السجل القديم بينحفظ.\n"
                "لو متأكدة ابعت خلال دقيقتين:\n/reset تأكيد"), True
    return HELP, True

def tg_poll():
    if not TOKEN or not CHAT_ID: return
    offset = S.get("tg_offset", 0)
    if not offset:
        try:
            r, _ = tg("getUpdates", offset=-1, timeout=0)
            if r.get("result"): offset = r["result"][-1]["update_id"]
        except Exception: pass
    while True:
        try:
            r, code = tg("getUpdates", offset=offset + 1, timeout=30)
            if code == 409:
                time.sleep(10); continue
            for u in r.get("result", []):
                offset = u["update_id"]
                if "message" in u:
                    out = handle_tg_message(u["message"])
                    if out: send(out[0], menu=out[1])
            S["tg_offset"] = offset; save()
        except Exception as e:
            health["last_error"] = f"tg poll: {e!r}"; time.sleep(5)

def reporter():
    while True:
        try:
            now = datetime.now(TZ)
            if now.hour == REPORT_HOUR and S["last_report"] != today():
                S["last_report"] = today(); save()
                send(summary()); send(week_text())
        except Exception as e: health["last_error"] = repr(e)
        time.sleep(60)

# ---------- HTTP ----------
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/healthz":
            self._json(200, {"ok": True, "mode": "live" if isinstance(BROKER, LiveBroker) else "paper",
                             "equity": S["equity"], "open": len(S["positions"]), "pending": len(S["pending"]),
                             "closed": len(S["closed"]), "entries": health["entries"],
                             "scan_entries": health["scan_entries"], "skips": len(S["skips"]),
                             "regime": {"state": REGIME["state"], "note": REGIME["note"], "ts": REGIME["ts"]}})
        elif self.path == "/summary":
            self._json(200, {"text": summary()})
        else:
            self._json(200, {"ok": True, "name": "MV3 independent paper trader v3.0", "docs": "POST /alert/<secret>"})
    def do_POST(self):
        if self.path != f"/alert/{SECRET}" or not SECRET:
            self._json(404, {"ok": False}); return
        try:
            n = int(self.headers.get("Content-Length", "0")); a = json.loads(self.rfile.read(n) or b"{}")
            health["alerts_in"] += 1
            entered, reason = try_alert(a)
            self._json(200, {"ok": True, "entered": entered, "reason": reason})
        except Exception as e:
            health["last_error"] = repr(e); self._json(400, {"ok": False, "err": repr(e)})

def main():
    global BROKER
    load(); roll_day(); refresh_regime()
    BROKER = pick_broker()
    threading.Thread(target=manage, daemon=True).start()
    threading.Thread(target=filler_loop, daemon=True).start()
    threading.Thread(target=reporter, daemon=True).start()
    threading.Thread(target=regime_loop, daemon=True).start()
    threading.Thread(target=scan_loop, daemon=True).start()
    threading.Thread(target=tg_poll, daemon=True).start()
    print(f"MV3 independent trader v3.0 on :{PORT}, equity ${S['equity']:.2f}, mode {'LIVE' if isinstance(BROKER, LiveBroker) else 'paper'}, regime {REGIME['state']}")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()

if __name__ == "__main__": main()
