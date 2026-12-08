# -*- coding: utf-8 -*-
"""Tencent direct daily K-line fetcher for A-share fallback routing."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

try:
    import exchange_calendars as xcals
except ImportError:  # pragma: no cover - dependency is present in supported installs
    xcals = None

from .base import BaseFetcher, DataFetchError, STANDARD_COLUMNS, normalize_stock_code, is_bse_code

logger = logging.getLogger(__name__)

_MAX_KLINE_BARS = 800
_MARKET_STATS_CACHE_TTL_SECONDS = 60.0

_CN_MAIN_INDICES: Tuple[Tuple[str, str], ...] = (
    ("sh000001", "上证指数"),
    ("sz399001", "深证成指"),
    ("sz399006", "创业板指"),
    ("sh000688", "科创50"),
    ("sh000016", "上证50"),
    ("sh000300", "沪深300"),
)


class TencentFetcher(BaseFetcher):
    """Fetch A-share daily K-line, indices, market breadth and sector rankings via Tencent & Sina direct endpoints."""

    name = "TencentFetcher"
    # This direct endpoint is the last-resort A-share daily fallback. Keeping
    # it at priority 0 made a single Efinance failure skip the richer built-in
    # fallback chain and try Tencent before AkShare/PyTDX/Baostock/YFinance.
    priority = 5
    allow_empty_daily_data = True

    _KLINE_ENDPOINT = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get"
    _KLINE_ENDPOINTS: Tuple[str, ...] = (
        "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get",
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
    )
    _SINA_KLINE_ENDPOINT = "https://quotes.sina.cn/cn/api/jsonp_v2.php/x/CN_MarketDataService.getKLineData"
    _QUOTE_ENDPOINT = "https://qt.gtimg.cn/q"
    _RANK_LIST_ENDPOINT = "https://proxy.finance.qq.com/cgi/cgi-bin/rank/hs/getBoardRankList"
    _SINA_BOARD_ENDPOINT = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_bkzj_bk"
    _HTTP_TIMEOUT_SECONDS = 8

    _market_stats_cache_lock = threading.Lock()
    _market_stats_cache: Optional[Tuple[float, Dict[str, Any]]] = None

    def __init__(self) -> None:
        self.priority = _read_tencent_priority()

    def _fetch_raw_data(self, stock_code: str, start_date: str, end_date: str) -> pd.DataFrame:
        symbol = _to_tencent_symbol(stock_code)
        if not symbol:
            raise DataFetchError(f"TencentFetcher unsupported stock code: {stock_code}")

        lookback = _estimate_lookback_days(start_date=start_date, end_date=end_date)
        explicit_start = _format_tencent_date(start_date)
        explicit_end = _format_tencent_date(end_date)
        explicit_window = (
            f"{explicit_start},{explicit_end}"
            if explicit_start and explicit_end
            else ","
        )
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json,text/plain,*/*",
            "Referer": "https://gu.qq.com/",
        }
        params = {"param": f"{symbol},day,{explicit_window},{lookback},qfq"}

        payload: Optional[dict[str, Any]] = None
        last_exc: Optional[Exception] = None
        for endpoint in self._KLINE_ENDPOINTS:
            try:
                response = requests.get(
                    endpoint,
                    params=params,
                    headers=headers,
                    timeout=self._HTTP_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                payload = response.json()
                break
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "TencentFetcher daily K-line failed on %s for %s: %s",
                    endpoint,
                    stock_code,
                    exc,
                )

        rows: list[dict[str, Any]] = []
        if payload is not None:
            rows = _extract_kline_rows(payload, symbol=symbol)
            # 腾讯接口对北交所经常仅返回 1 根 K 线，此时自动用新浪日 K 兜底
            if symbol.startswith("bj") and len(rows) <= 1:
                sina_rows = self._fetch_sina_kline_rows(symbol, lookback)
                if len(sina_rows) > len(rows):
                    rows = sina_rows
        else:
            # 腾讯主备通道均异常（如 WAF 501 / 超时），用新浪日 K 兜底
            rows = self._fetch_sina_kline_rows(symbol, lookback)
            if not rows and last_exc is not None:
                raise last_exc

        if not rows:
            logger.info("TencentFetcher empty daily history for %s", stock_code)
            return _empty_daily_frame()

        df = pd.DataFrame(rows)
        first_returned_date = _first_returned_date(df)
        if first_returned_date and _is_capped_history_incomplete(
            first_returned_date=first_returned_date,
            start_date=start_date,
            lookback=lookback,
            returned_rows=len(rows),
        ):
            logger.info(
                "TencentFetcher incomplete capped daily history for %s: first_date=%s requested_start=%s",
                stock_code,
                first_returned_date,
                start_date,
            )
            return _empty_daily_frame()

        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        if df.empty:
            logger.info(
                "TencentFetcher daily history outside requested range for %s: %s~%s",
                stock_code,
                start_date,
                end_date,
            )
            return _empty_daily_frame()
        return df

    def _fetch_sina_kline_rows(self, symbol: str, lookback: int) -> list[dict[str, Any]]:
        """新浪财经日 K 兜底（覆盖腾讯 WAF 失败与北交所短 K 线缺陷）。"""
        try:
            response = requests.get(
                self._SINA_KLINE_ENDPOINT,
                params={
                    "symbol": symbol,
                    "scale": "240",
                    "ma": "no",
                    "datalen": str(min(max(lookback, 30), _MAX_KLINE_BARS)),
                },
                headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"},
                timeout=self._HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            text = response.text or ""
            if "[" not in text or "]" not in text:
                return []
            raw_json = text[text.index("["):text.rindex("]") + 1]
            arr = json.loads(raw_json)
            if not isinstance(arr, list):
                return []
            rows: list[dict[str, Any]] = []
            for item in arr:
                if not isinstance(item, dict):
                    continue
                day = str(item.get("day") or "")[:10]
                if not day:
                    continue
                vol = _safe_float(item.get("volume"))
                close = _safe_float(item.get("close"))
                amount = round(vol * close, 2) if (vol is not None and close is not None and vol > 0 and close > 0) else None
                rows.append(
                    {
                        "date": day,
                        "open": item.get("open"),
                        "close": item.get("close"),
                        "high": item.get("high"),
                        "low": item.get("low"),
                        "volume": vol,
                        "amount": amount,
                    }
                )
            return rows
        except Exception as exc:
            logger.warning("TencentFetcher Sina K-line fallback failed for %s: %s", symbol, exc)
            return []

    def get_main_indices(self, region: str = "cn") -> Optional[List[Dict[str, Any]]]:
        """获取 A 股主要指数实时/盘后快照（腾讯 qt.gtimg.cn 直连，含成交额与涨跌幅）。"""
        if region != "cn":
            return None

        codes = [code for code, _ in _CN_MAIN_INDICES]
        name_map = dict(_CN_MAIN_INDICES)
        try:
            response = requests.get(
                f"{self._QUOTE_ENDPOINT}={','.join(codes)}",
                headers={"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"},
                timeout=self._HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            response.encoding = "gbk"
            parsed: Dict[str, Dict[str, Any]] = {}
            for line in response.text.splitlines():
                if "=" not in line or "~" not in line:
                    continue
                lhs, rhs = line.split("=", 1)
                code = lhs.replace("v_", "").strip().lower()
                if code not in name_map:
                    continue
                parts = rhs.strip().strip('";').split("~")
                if len(parts) < 38:
                    continue
                current = _safe_float(parts[3], 0.0) or 0.0
                if current <= 0:
                    continue
                prev_close = _safe_float(parts[4], 0.0) or 0.0
                open_price = _safe_float(parts[5], 0.0) or 0.0
                volume = _safe_float(parts[6], 0.0) or 0.0
                change = _safe_float(parts[31], 0.0) or 0.0
                change_pct = _safe_float(parts[32], 0.0) or 0.0
                high = _safe_float(parts[33], 0.0) or 0.0
                low = _safe_float(parts[34], 0.0) or 0.0
                # 腾讯 qt.gtimg.cn parts[37] 为成交额（万元），转换为元供 MarketAnalyzer 统一格式化
                amount_wan = _safe_float(parts[37], 0.0) or 0.0
                amount = round(amount_wan * 10000.0, 2)
                amplitude = round((high - low) / prev_close * 100.0, 2) if prev_close > 0 else 0.0
                parsed[code] = {
                    "code": code,
                    "name": name_map[code],
                    "current": current,
                    "change": change,
                    "change_pct": change_pct,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "prev_close": prev_close,
                    "volume": volume,
                    "amount": amount,
                    "amplitude": amplitude,
                }

            results = [parsed[code] for code in codes if code in parsed]
            if len(results) >= 4:
                return results
            logger.warning("TencentFetcher get_main_indices returned insufficient rows: %d", len(results))
            return None
        except Exception as exc:
            logger.warning("TencentFetcher get_main_indices failed: %s", exc)
            return None

    def get_market_stats(self, *, allow_cache: bool = True) -> Optional[Dict[str, Any]]:
        """并发拉取腾讯自选股全市场 5500+ A 股快照，计算涨跌家数、涨跌停与两市总成交额（亿元）。"""
        now = time.monotonic()
        if allow_cache:
            with self._market_stats_cache_lock:
                cached = self._market_stats_cache
                if cached and now - cached[0] < _MARKET_STATS_CACHE_TTL_SECONDS:
                    return dict(cached[1])

        page_size = 200
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://gu.qq.com/",
        }

        def _fetch_page(offset: int) -> Tuple[int, List[Dict[str, Any]]]:
            resp = requests.get(
                self._RANK_LIST_ENDPOINT,
                params={
                    "_appver": "11.17.0",
                    "board_code": "aStock",
                    "sort_type": "priceRatio",
                    "direct": "down",
                    "offset": offset,
                    "count": page_size,
                },
                headers=headers,
                timeout=10,
            )
            resp.raise_for_status()
            data = (resp.json() or {}).get("data") or {}
            return int(data.get("total") or 0), list(data.get("rank_list") or [])

        try:
            total, first_rows = _fetch_page(0)
            if not first_rows:
                return None

            raw_all: List[Dict[str, Any]] = list(first_rows)
            if total > page_size:
                offsets = list(range(page_size, total, page_size))
                with ThreadPoolExecutor(max_workers=10) as executor:
                    futures = [executor.submit(_fetch_page, off) for off in offsets]
                    for fut in as_completed(futures):
                        try:
                            _, batch = fut.result()
                            if batch:
                                raw_all.extend(batch)
                        except Exception as page_exc:
                            logger.debug("TencentFetcher market stats page failed: %s", page_exc)

            seen: Dict[str, Dict[str, Any]] = {}
            for item in raw_all:
                code = str(item.get("code") or "").strip().lower()
                if code:
                    seen[code] = item

            if len(seen) < 1000:
                logger.warning("TencentFetcher get_market_stats sample too small: %d", len(seen))
                return None

            up_count = 0
            down_count = 0
            flat_count = 0
            limit_up_count = 0
            limit_down_count = 0
            shsz_amount_wan = 0.0
            all_amount_wan = 0.0

            for code, item in seen.items():
                price = _safe_float(item.get("zxj"), 0.0) or 0.0
                turn_wan = _safe_float(item.get("turnover"), 0.0) or 0.0
                if price <= 0 and turn_wan <= 0:
                    continue

                all_amount_wan += turn_wan
                if code.startswith(("sh", "sz")):
                    shsz_amount_wan += turn_wan

                pct = _safe_float(item.get("zdf"), 0.0) or 0.0
                if pct > 0:
                    up_count += 1
                elif pct < 0:
                    down_count += 1
                else:
                    flat_count += 1

                name = str(item.get("name") or "").strip()
                code6 = code[-6:]
                if "ST" in name.upper():
                    limit_threshold = 4.9
                elif code.startswith("bj") or code6.startswith(("4", "8", "92")):
                    limit_threshold = 29.5
                elif code6.startswith(("30", "68")):
                    limit_threshold = 19.5
                else:
                    limit_threshold = 9.8

                if pct >= limit_threshold and not name.startswith(("N", "C")):
                    limit_up_count += 1
                elif pct <= -limit_threshold:
                    limit_down_count += 1

            total_amount = round((shsz_amount_wan if shsz_amount_wan > 0 else all_amount_wan) / 1e4, 2)
            if total_amount <= 0:
                return None

            stats = {
                "up_count": up_count,
                "down_count": down_count,
                "flat_count": flat_count,
                "limit_up_count": limit_up_count,
                "limit_down_count": limit_down_count,
                "total_amount": total_amount,
            }
            with self._market_stats_cache_lock:
                self.__class__._market_stats_cache = (time.monotonic(), dict(stats))
            return stats
        except Exception as exc:
            logger.warning("TencentFetcher get_market_stats failed: %s", exc)
            return None

    def _fetch_sina_board_rankings(
        self, fenlei: int, n: int = 5
    ) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
        """拉取新浪财经官方行业（fenlei=0）或概念（fenlei=1）JSON 涨跌榜。"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://finance.sina.com.cn/",
        }
        try:
            all_rows: List[Dict[str, Any]] = []
            for page in range(1, 5):
                resp = requests.get(
                    self._SINA_BOARD_ENDPOINT,
                    params={
                        "page": page,
                        "num": 100,
                        "sort": "avg_changeratio",
                        "asc": 0,
                        "fenlei": fenlei,
                    },
                    headers=headers,
                    timeout=self._HTTP_TIMEOUT_SECONDS,
                )
                resp.raise_for_status()
                arr = resp.json()
                if not isinstance(arr, list) or not arr:
                    break
                all_rows.extend(arr)
                if len(arr) < 100:
                    break

            parsed: List[Dict[str, Any]] = []
            seen_names: set[str] = set()
            for item in all_rows:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                ratio = _safe_float(item.get("avg_changeratio"))
                if not name or ratio is None or name in seen_names:
                    continue
                seen_names.add(name)
                parsed.append({"name": name, "change_pct": round(ratio * 100.0, 2)})

            if len(parsed) < max(2, n):
                return None

            parsed.sort(key=lambda row: row["change_pct"], reverse=True)
            top = parsed[:n]
            bottom = sorted(parsed, key=lambda row: row["change_pct"])[:n]
            return top, bottom
        except Exception as exc:
            logger.warning("TencentFetcher Sina board rankings (fenlei=%d) failed: %s", fenlei, exc)
            return None

    def get_sector_rankings(self, n: int = 5) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
        """获取行业板块领涨/领跌榜（新浪财经官方 JSON）。"""
        return self._fetch_sina_board_rankings(fenlei=0, n=n)

    def get_concept_rankings(self, n: int = 5) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
        """获取概念/题材领涨/领跌榜（新浪财经官方 JSON）。"""
        return self._fetch_sina_board_rankings(fenlei=1, n=n)

    def _normalize_data(self, df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
        normalized = df.copy()
        for column in ("open", "high", "low", "close", "volume", "amount"):
            if column in normalized.columns:
                normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
        if "pct_chg" not in normalized.columns:
            normalized["pct_chg"] = normalized["close"].pct_change().fillna(0.0) * 100
        normalized = normalized[["date", "open", "high", "low", "close", "volume", "amount", "pct_chg"]]
        return normalized

    def get_stock_name(self, stock_code: str) -> Optional[str]:
        symbol = _to_tencent_symbol(stock_code)
        if not symbol:
            return None
        try:
            response = requests.get(
                f"{self._QUOTE_ENDPOINT}={symbol}",
                headers={"Referer": "https://finance.qq.com", "User-Agent": "Mozilla/5.0"},
                timeout=self._HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            response.encoding = "gbk"
            content = response.text.strip()
            data_start = content.find('"')
            data_end = content.rfind('"')
            if data_start == -1 or data_end <= data_start:
                return None
            fields = content[data_start + 1:data_end].split("~")
            if len(fields) <= 2 or fields[2].strip() != symbol[2:]:
                return None
            name = fields[1].strip()
            return name or None
        except Exception:
            logger.debug(
                "TencentFetcher stock name lookup failed for %s",
                stock_code,
                exc_info=True,
            )
            return None


def _to_tencent_symbol(stock_code: str) -> str:
    raw_code = (stock_code or "").strip().upper()
    code = normalize_stock_code(stock_code)
    if not code or not code.isdigit() or len(code) != 6:
        return ""
    if raw_code.startswith(("SH", "SS")) or raw_code.endswith((".SH", ".SS")):
        return f"sh{code}"
    if raw_code.startswith("SZ") or raw_code.endswith(".SZ"):
        return f"sz{code}"
    if raw_code.startswith("BJ") or raw_code.endswith(".BJ"):
        return f"bj{code}"
    if is_bse_code(code):
        return f"bj{code}"
    if code.startswith(("6", "5", "9")):
        return f"sh{code}"
    return f"sz{code}"


def _read_tencent_priority() -> int:
    raw_value = os.getenv("TENCENT_PRIORITY", "5")
    try:
        return int(str(raw_value).strip())
    except (TypeError, ValueError):
        logger.warning(
            "TENCENT_PRIORITY=%r is not a valid integer; falling back to 5",
            raw_value,
        )
        return 5


def _estimate_lookback_days(*, start_date: str, end_date: str) -> int:
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        calendar_days = max(1, (end - start).days + 1)
    except ValueError:
        calendar_days = 90
    # Trading days are sparse over calendar days; add margin for holidays/suspensions.
    return max(30, min(_MAX_KLINE_BARS, int(calendar_days * 1.8) + 20))


def _empty_daily_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=STANDARD_COLUMNS)


def _first_returned_date(df: pd.DataFrame) -> Optional[str]:
    if "date" not in df.columns or df.empty:
        return None
    dates = pd.to_datetime(df["date"], errors="coerce").dropna()
    if dates.empty:
        return None
    return dates.min().strftime("%Y-%m-%d")


def _is_capped_history_incomplete(
    *,
    first_returned_date: str,
    start_date: str,
    lookback: int,
    returned_rows: int,
) -> bool:
    hit_cap = lookback >= _MAX_KLINE_BARS and returned_rows >= _MAX_KLINE_BARS
    if not hit_cap:
        return False
    try:
        first = datetime.strptime(first_returned_date, "%Y-%m-%d")
        requested_start = datetime.strptime(start_date, "%Y-%m-%d")
    except ValueError:
        return False
    return first > _first_trading_date_on_or_after(requested_start)


def _first_trading_date_on_or_after(start_date: datetime) -> datetime:
    if xcals is not None:
        try:
            cal = xcals.get_calendar("XSHG")
            session = cal.date_to_session(start_date.date(), direction="next")
            return datetime.combine(session.date(), datetime.min.time())
        except Exception:
            pass

    current = start_date
    while current.weekday() >= 5:
        current += timedelta(days=1)
    return current


def _format_tencent_date(date_text: str) -> Optional[str]:
    try:
        return datetime.strptime(date_text, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        return None


def _is_star_market(symbol: str) -> bool:
    """Return True for STAR Market codes (688xxx, and 689xxx CDRs).

    Accepts Tencent symbols (``sh688111``), bare codes (``688111``) and
    suffixed codes (``688111.SH``).
    """
    code = (symbol or "").strip().lower()
    if code[:2] in ("sh", "sz", "bj"):
        code = code[2:]
    return code.startswith(("688", "689"))


def _lots_to_shares(volume: Any, symbol: str = "") -> Any:
    """Convert Tencent daily K-line volume to shares.

    Tencent reports volume in lots (手, 100 shares) for most A-shares, but in
    shares (股) for STAR Market stocks (688/689). Multiplying STAR Market volume
    by 100 inflates it 100x (Refs #2350).
    """
    try:
        value = float(volume)
    except (TypeError, ValueError):
        return volume
    return value if _is_star_market(symbol) else value * 100


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None or value == "":
            return default
        s = str(value).strip().replace("%", "").replace(",", "")
        if not s or s in ("-", "--", "nan", "None"):
            return default
        num = float(s)
        return default if (math.isnan(num) or math.isinf(num)) else num
    except (TypeError, ValueError):
        return default


def _extract_kline_rows(payload: dict[str, Any], *, symbol: str) -> list[dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    item = data.get(symbol) if isinstance(data, dict) else None
    if not isinstance(item, dict):
        return []
    rows = item.get("qfqday") or item.get("day") or []
    result: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) < 6:
            continue
        amount: Optional[Any] = row[6] if len(row) > 6 else None
        result.append(
            {
                "date": str(row[0]),
                "open": row[1],
                "close": row[2],
                "high": row[3],
                "low": row[4],
                "volume": _lots_to_shares(row[5], symbol),
                "amount": amount,
            }
        )
    return result
