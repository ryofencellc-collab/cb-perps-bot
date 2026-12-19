"""Public data sources: GeckoTerminal (discovery, prices), RugCheck (safety), Jupiter (executable quotes)."""
import os
import time

import requests

GT = "https://api.geckoterminal.com/api/v2"
RUG = "https://api.rugcheck.xyz/v1"
JUP_ENDPOINTS = ["https://lite-api.jup.ag/swap/v1/quote", "https://api.jup.ag/swap/v1/quote"]

_session = requests.Session()
_session.headers["User-Agent"] = "cb-perps-bot-meme-paper/1.0"
_last = {}


def _get(url, params=None, headers=None, min_gap=0.0, tries=4):
    host = url.split("/")[2]
    wait = _last.get(host, 0) + min_gap - time.time()
    if wait > 0:
        time.sleep(wait)
    for i in range(tries):
        _last[host] = time.time()
        r = _session.get(url, params=params, headers=headers, timeout=20)
        if r.status_code == 429:
            time.sleep(2 + 3 * i)
            continue
        return r
    return r


# ---------------------------------------------------------------- GeckoTerminal

def _pool_row(p):
    a = p["attributes"]
    rel = p.get("relationships", {})
    base = rel.get("base_token", {}).get("data", {}).get("id", "")
    quote = rel.get("quote_token", {}).get("data", {}).get("id", "")
    pc = a.get("price_change_percentage") or {}
    tx = (a.get("transactions") or {}).get("h1") or {}
    vol = a.get("volume_usd") or {}
    f = lambda x: float(x) if x not in (None, "") else None  # noqa: E731
    return {
        "pool": a.get("address"), "name": a.get("name"),
        "base_mint": base.replace("solana_", ""), "quote_mint": quote.replace("solana_", ""),
        "price_usd": f(a.get("base_token_price_usd")), "liquidity_usd": f(a.get("reserve_in_usd")),
        "fdv_usd": f(a.get("fdv_usd")), "created": a.get("pool_created_at"),
        "chg_m5": f(pc.get("m5")), "chg_h1": f(pc.get("h1")), "chg_h6": f(pc.get("h6")), "chg_h24": f(pc.get("h24")),
        "buys_h1": tx.get("buys"), "sells_h1": tx.get("sells"),
        "vol_h1": f(vol.get("h1")), "vol_h24": f(vol.get("h24")),
    }


def gt_pools(kind="trending_pools", pages=(1, 2, 3)):
    out = []
    for pg in pages:
        r = _get(f"{GT}/networks/solana/{kind}", params={"page": pg, "include": "base_token,quote_token"}, min_gap=2.2)
        if r.status_code != 200:
            break
        out += [_pool_row(p) for p in r.json().get("data", [])]
    return out


def gt_pools_multi(addresses):
    out = {}
    for i in range(0, len(addresses), 30):
        chunk = addresses[i:i + 30]
        r = _get(f"{GT}/networks/solana/pools/multi/{','.join(chunk)}", min_gap=2.2)
        if r.status_code == 200:
            for p in r.json().get("data", []):
                row = _pool_row(p)
                out[row["pool"]] = row
    return out


# ---------------------------------------------------------------- RugCheck

def rugcheck(mint):
    r = _get(f"{RUG}/tokens/{mint}/report/summary", min_gap=1.0)
    if r.status_code != 200:
        return None
    j = r.json()
    return {"score": j.get("score_normalised"), "rugged": bool(j.get("rugged", False)),
            "risks": [{"name": x.get("name"), "level": x.get("level")} for x in (j.get("risks") or [])]}


# ---------------------------------------------------------------- Jupiter

def jup_quote(input_mint, output_mint, amount_raw, slippage_bps=300):
    """Executable route quote. Returns dict with in/out raw amounts and price impact, or None."""
    params = {"inputMint": input_mint, "outputMint": output_mint, "amount": str(int(amount_raw)),
              "slippageBps": slippage_bps, "restrictIntermediateTokens": "true"}
    key = os.environ.get("JUP_API_KEY")
    for url in JUP_ENDPOINTS:
        headers = {"x-api-key": key} if (key and "api.jup.ag" in url and "lite" not in url) else None
        if "lite" not in url and not key:
            continue
        r = _get(url, params=params, headers=headers, min_gap=1.1)
        if r.status_code == 200:
            j = r.json()
            if "outAmount" in j:
                return {"in": int(j["inAmount"]), "out": int(j["outAmount"]),
                        "impact": float(j.get("priceImpactPct") or 0), "source": url.split("/")[2]}
    return None
