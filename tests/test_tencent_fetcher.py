# -*- coding: utf-8 -*-
"""Tests for Tencent direct daily K-line fetcher."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
from requests import Response

from data_provider.tencent_fetcher import (
    TencentFetcher,
    _is_star_market,
    _lots_to_shares,
    _to_tencent_symbol,
)


def _read_priority_from_fresh_process(value: str | None) -> int:
    env = os.environ.copy()
    if value is None:
        env.pop("TENCENT_PRIORITY", None)
    else:
        env["TENCENT_PRIORITY"] = value
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from data_provider.tencent_fetcher import TencentFetcher; "
                "print(TencentFetcher().priority)"
            ),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return int(result.stdout.strip().splitlines()[-1])


def test_tencent_priority_defaults_to_last_resort_and_allows_override() -> None:
    assert _read_priority_from_fresh_process(None) == 5
    assert _read_priority_from_fresh_process("2") == 2


def test_tencent_priority_honors_env_set_after_package_import() -> None:
    env = os.environ.copy()
    env.pop("TENCENT_PRIORITY", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import data_provider; "
                "import os; "
                "os.environ['TENCENT_PRIORITY'] = '0'; "
                "from data_provider import DataFetcherManager; "
                "manager = DataFetcherManager(); "
                "print([(f.name, f.priority) for f in manager._get_fetchers_snapshot() if f.name == 'TencentFetcher'][0][1])"
            ),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert int(result.stdout.strip().splitlines()[-1]) == 0


def test_tencent_priority_honors_dotenv_when_manager_loads_config_after_package_import(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TENCENT_PRIORITY=0\n", encoding="utf-8")

    env = os.environ.copy()
    env.pop("TENCENT_PRIORITY", None)
    env["ENV_FILE"] = str(env_file)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import data_provider; "
                "from data_provider import DataFetcherManager; "
                "manager = DataFetcherManager(); "
                "print([(f.name, f.priority) for f in manager._get_fetchers_snapshot() if f.name == 'TencentFetcher'][0][1])"
            ),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert int(result.stdout.strip().splitlines()[-1]) == 0


def test_tencent_symbol_conversion_supports_a_share_markets() -> None:
    assert _to_tencent_symbol("600519") == "sh600519"
    assert _to_tencent_symbol("000001") == "sz000001"
    assert _to_tencent_symbol("920748") == "bj920748"
    assert _to_tencent_symbol("sh000016") == "sh000016"
    assert _to_tencent_symbol("000016.SH") == "sh000016"
    assert _to_tencent_symbol("sz399001") == "sz399001"


def test_tencent_fetcher_preserves_explicit_index_market_for_daily_request() -> None:
    payload = {
        "data": {
            "sh000016": {
                "qfqday": [
                    ["2026-08-21", "100", "101", "102", "99", "1000", "101000"]
                ]
            }
        }
    }
    response = MagicMock()
    response.json.return_value = payload

    with patch("data_provider.tencent_fetcher.requests.get", return_value=response) as request:
        df = TencentFetcher().get_daily_data(
            "sh000016", start_date="2026-08-01", end_date="2026-08-21"
        )

    assert not df.empty
    assert request.call_args.kwargs["params"]["param"].startswith("sh000016,day,")


def test_tencent_fetcher_get_stock_name_uses_lightweight_quote_request() -> None:
    response = MagicMock()
    response.text = 'v_sh000016="1~上证50~000016~0";'

    with patch("data_provider.tencent_fetcher.requests.get", return_value=response) as request:
        name = TencentFetcher().get_stock_name("sh000016")

    assert name == "上证50"
    assert request.call_args.args[0] == "https://qt.gtimg.cn/q=sh000016"
    response.raise_for_status.assert_called_once_with()


def test_tencent_fetcher_get_stock_name_rejects_mismatched_response_code() -> None:
    response = MagicMock()
    response.text = 'v_sh000016="1~沪深300~000300~0";'

    with patch("data_provider.tencent_fetcher.requests.get", return_value=response):
        name = TencentFetcher().get_stock_name("sh000016")

    assert name is None


def test_tencent_fetcher_get_stock_name_decodes_real_gbk_response() -> None:
    response = Response()
    response.status_code = 200
    response.url = "https://qt.gtimg.cn/q=sh000016"
    response.encoding = "ISO-8859-1"
    response._content = 'v_sh000016="1~上证50~000016~0";'.encode("gbk")

    with patch("data_provider.tencent_fetcher.requests.get", return_value=response):
        name = TencentFetcher().get_stock_name("sh000016")

    assert name == "上证50"


def test_tencent_fetcher_parses_qfq_daily_response() -> None:
    payload = {
        "data": {
            "sz000001": {
                "qfqday": [
                    ["2026-05-06", "10.00", "10.50", "10.80", "9.90", "12345", "67890"],
                    ["2026-05-07", "10.50", "10.70", "10.90", "10.30", "22345", "77890"],
                ]
            }
        }
    }

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse()

    fetcher = TencentFetcher()
    with patch("data_provider.tencent_fetcher.requests.get", fake_get):
        df = fetcher.get_daily_data("000001", start_date="2026-05-01", end_date="2026-05-10")

    assert captured["url"] == "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get"
    assert captured["params"]["param"].startswith("sz000001,day,2026-05-01,2026-05-10,")
    assert captured["params"]["param"].endswith(",qfq")
    assert list(df.columns) == [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "pct_chg",
        "ma5",
        "ma10",
        "ma20",
        "volume_ratio",
    ]
    assert len(df) == 2
    assert float(df.iloc[0]["close"]) == 10.5
    assert float(df.iloc[0]["volume"]) == 1234500.0
    assert float(df.iloc[1]["amount"]) == 77890.0


def test_tencent_fetcher_requests_explicit_historical_date_window() -> None:
    payload = {
        "data": {
            "sz000001": {
                "qfqday": [
                    ["2020-05-04", "8.00", "8.20", "8.40", "7.80", "5000", "20000"],
                ]
            }
        }
    }

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse()

    fetcher = TencentFetcher()
    with patch("data_provider.tencent_fetcher.requests.get", fake_get):
        df = fetcher.get_daily_data("000001", start_date="2020-05-01", end_date="2020-05-31")

    assert captured["url"] == "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/fqkline/get"
    assert ",day,2020-05-01,2020-05-31," in captured["params"]["param"]
    assert captured["params"]["param"].endswith(",qfq")
    assert len(df) == 1
    assert float(df.iloc[0]["close"]) == 8.2
    assert float(df.iloc[0]["volume"]) == 500000.0


def test_tencent_fetcher_preserves_amount_column_when_missing() -> None:
    payload = {
        "data": {
            "sh600519": {
                "qfqday": [
                    ["2026-05-06", "100.00", "101.00", "102.00", "99.00", "1000"],
                ]
            }
        }
    }

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    with patch("data_provider.tencent_fetcher.requests.get", return_value=FakeResponse()):
        df = TencentFetcher().get_daily_data("600519", start_date="2026-05-01", end_date="2026-05-10")

    assert "amount" in df.columns
    assert pd.isna(df.iloc[0]["amount"])
    assert float(df.iloc[0]["volume"]) == 100000.0


def test_tencent_fetcher_returns_empty_frame_for_empty_history() -> None:
    payload = {"data": {"sz000001": {"qfqday": []}}}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    with patch("data_provider.tencent_fetcher.requests.get", return_value=FakeResponse()):
        df = TencentFetcher().get_daily_data("000001", start_date="2026-05-01", end_date="2026-05-10")

    assert df.empty


def test_tencent_fetcher_keeps_short_history_when_cap_not_hit() -> None:
    payload = {
        "data": {
            "sz000001": {
                "qfqday": [
                    ["2023-01-03", "10.00", "10.50", "10.80", "9.90", "12345", "67890"],
                    ["2023-01-04", "10.50", "10.70", "10.90", "10.30", "22345", "77890"],
                ]
            }
        }
    }

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    captured = {}

    def fake_get(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    with patch("data_provider.tencent_fetcher.requests.get", fake_get):
        df = TencentFetcher().get_daily_data("000001", start_date="2020-01-01", end_date="2026-05-10")

    assert ",day,2020-01-01,2026-05-10,800,qfq" in captured["params"]["param"]
    assert len(df) == 2
    assert float(df.iloc[0]["close"]) == 10.5


def test_tencent_fetcher_keeps_near_cap_short_history_for_new_listing() -> None:
    rows = [
        [
            day.strftime("%Y-%m-%d"),
            "10.00",
            "10.50",
            "10.80",
            "9.90",
            str(10000 + index),
            str(20000 + index),
        ]
        for index, day in enumerate(pd.date_range("2024-01-03", periods=799, freq="D"))
    ]
    payload = {"data": {"sz000001": {"qfqday": rows}}}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    captured = {}

    def fake_get(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    with patch("data_provider.tencent_fetcher.requests.get", fake_get):
        df = TencentFetcher().get_daily_data("000001", start_date="2020-01-01", end_date="2026-05-10")

    assert ",day,2020-01-01,2026-05-10,800,qfq" in captured["params"]["param"]
    assert len(df) == 799
    assert float(df.iloc[0]["close"]) == 10.5


def test_tencent_fetcher_keeps_capped_history_when_start_is_weekend() -> None:
    rows = [
        [
            day.strftime("%Y-%m-%d"),
            "10.00",
            "10.50",
            "10.80",
            "9.90",
            str(10000 + index),
            str(20000 + index),
        ]
        for index, day in enumerate(pd.bdate_range("2024-03-04", periods=800))
    ]
    payload = {"data": {"sz000001": {"qfqday": rows}}}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    captured = {}

    def fake_get(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    with patch("data_provider.tencent_fetcher.requests.get", fake_get):
        df = TencentFetcher().get_daily_data("000001", start_date="2024-03-02", end_date="2027-05-10")

    assert ",day,2024-03-02,2027-05-10,800,qfq" in captured["params"]["param"]
    assert len(df) == 800
    assert pd.Timestamp(df.iloc[0]["date"]).strftime("%Y-%m-%d") == "2024-03-04"


def test_tencent_fetcher_rejects_capped_incomplete_history() -> None:
    rows = [
        [
            day.strftime("%Y-%m-%d"),
            "10.00",
            "10.50",
            "10.80",
            "9.90",
            str(10000 + index),
            str(20000 + index),
        ]
        for index, day in enumerate(pd.date_range("2023-01-03", periods=800, freq="D"))
    ]
    payload = {"data": {"sz000001": {"qfqday": rows}}}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    captured = {}

    def fake_get(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    with patch("data_provider.tencent_fetcher.requests.get", fake_get):
        df = TencentFetcher().get_daily_data("000001", start_date="2020-01-01", end_date="2026-05-10")

    assert ",day,2020-01-01,2026-05-10,800,qfq" in captured["params"]["param"]
    assert df.empty


def test_star_market_detection_accepts_prefixed_bare_and_suffixed_codes() -> None:
    for code in ("sh688111", "SH688111", "688111", "688111.SH", "sh689009", "689009.SH"):
        assert _is_star_market(code), code
    for code in ("sh600000", "600000", "sz000001", "sz300750", "bj920199", "000688", ""):
        assert not _is_star_market(code), code


def test_lots_to_shares_keeps_star_market_volume_in_shares() -> None:
    # Tencent reports STAR Market (688/689) volume in shares already.
    assert _lots_to_shares("4421640", "sh688111") == 4421640.0
    assert _lots_to_shares("1000", "689009.SH") == 1000.0
    # Other A-shares are reported in lots (100 shares).
    assert _lots_to_shares("107450", "sh603501") == 10745000.0
    assert _lots_to_shares("147895", "sz002230") == 14789500.0
    assert _lots_to_shares("15073", "bj920199") == 1507300.0
    # Legacy call without symbol keeps the lot conversion.
    assert _lots_to_shares("12345") == 1234500.0


def test_lots_to_shares_passes_through_invalid_volume() -> None:
    assert _lots_to_shares(None, "sh688111") is None
    assert _lots_to_shares("n/a", "sh600000") == "n/a"


def test_tencent_fetcher_does_not_multiply_star_market_volume() -> None:
    payload = {
        "data": {
            "sh688111": {
                "qfqday": [
                    ["2026-09-18", "220.00", "223.61", "225.00", "219.00", "5100511", "1139410078"],
                    ["2026-09-21", "223.00", "223.59", "226.00", "221.00", "4421640", "989524266"],
                ]
            }
        }
    }

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return payload

    fetcher = TencentFetcher()
    with patch("data_provider.tencent_fetcher.requests.get", lambda url, **kw: FakeResponse()):
        df = fetcher.get_daily_data("688111", start_date="2026-09-15", end_date="2026-09-22")

    assert float(df.iloc[0]["volume"]) == 5100511.0
    assert float(df.iloc[1]["volume"]) == 4421640.0
    # volume * close / amount should be ~1 when units are consistent.
    ratio = float(df.iloc[1]["volume"]) * float(df.iloc[1]["close"]) / float(df.iloc[1]["amount"])
    assert 0.99 < ratio < 1.01


def test_tencent_fetcher_falls_back_to_secondary_endpoint_and_sina_kline() -> None:
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if "proxy.finance.qq.com" in url:
            raise RuntimeError("HTTP 501 WAF")
        if "web.ifzq.gtimg.cn" in url:
            raise RuntimeError("HTTP 501 WAF")
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.text = (
            'x([{"day":"2026-05-06","open":"10.0","high":"10.8","low":"9.9","close":"10.5","volume":"1234500"}]);'
        )
        return resp

    with patch("data_provider.tencent_fetcher.requests.get", fake_get):
        df = TencentFetcher().get_daily_data("000001", start_date="2026-05-01", end_date="2026-05-10")

    assert len(calls) == 3
    assert "proxy.finance.qq.com" in calls[0]
    assert "web.ifzq.gtimg.cn" in calls[1]
    assert "quotes.sina.cn" in calls[2]
    assert len(df) == 1
    assert float(df.iloc[0]["close"]) == 10.5
    assert float(df.iloc[0]["volume"]) == 1234500.0


def test_tencent_fetcher_get_main_indices_parses_cn_indices_with_amount() -> None:
    def _line(code: str, name: str, cur: str, prev: str, pct: str, amt_wan: str) -> str:
        fields = ["0"] * 40
        fields[1] = name
        fields[2] = code[2:]
        fields[3] = cur
        fields[4] = prev
        fields[5] = prev
        fields[6] = "100000"
        fields[31] = "10.0"
        fields[32] = pct
        fields[33] = cur
        fields[34] = prev
        fields[37] = amt_wan
        return f'v_{code}="{"~".join(fields)}";'

    body = "\n".join(
        [
            _line("sh000001", "上证指数", "3639.59", "3600.62", "1.08", "74314196"),
            _line("sz399001", "深证成指", "10768.18", "10599.24", "1.59", "81459876"),
            _line("sz399006", "创业板指", "2335.84", "2301.07", "1.51", "36131923"),
            _line("sh000688", "科创50", "1366.16", "1328.37", "2.84", "10178675"),
            _line("sh000016", "上证50", "2820.38", "2822.08", "-0.06", "12047598"),
            _line("sh000300", "沪深300", "4013.84", "3994.11", "0.49", "39734868"),
        ]
    )
    resp = Response()
    resp.status_code = 200
    resp._content = body.encode("gbk")

    with patch("data_provider.tencent_fetcher.requests.get", return_value=resp):
        indices = TencentFetcher().get_main_indices(region="cn")
        us_indices = TencentFetcher().get_main_indices(region="us")

    assert us_indices is None
    assert indices is not None and len(indices) == 6
    assert indices[0]["code"] == "sh000001"
    assert indices[0]["amount"] == 743141960000.0
    assert indices[3]["name"] == "科创50"
    assert indices[3]["change_pct"] == 2.84


def test_tencent_fetcher_get_market_stats_aggregates_breadth_and_turnover() -> None:
    TencentFetcher._market_stats_cache = None
    rank_list = []
    for i in range(600):
        rank_list.append({"code": f"sh600{i:03d}", "name": f"沪股{i}", "zxj": "10.0", "zdf": "1.5", "turnover": "10000"})
    for i in range(400):
        rank_list.append({"code": f"sz000{i:03d}", "name": f"深股{i}", "zxj": "10.0", "zdf": "-1.2", "turnover": "10000"})
    rank_list.append({"code": "sh603001", "name": "涨停股", "zxj": "11.0", "zdf": "10.01", "turnover": "20000"})
    rank_list.append({"code": "sz002001", "name": "跌停股", "zxj": "9.0", "zdf": "-10.00", "turnover": "20000"})

    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"data": {"total": len(rank_list), "rank_list": rank_list}}

    with patch("data_provider.tencent_fetcher.requests.get", return_value=resp):
        stats = TencentFetcher().get_market_stats(allow_cache=False)

    assert stats is not None
    assert stats["up_count"] == 601
    assert stats["down_count"] == 401
    assert stats["limit_up_count"] == 1
    assert stats["limit_down_count"] == 1
    assert stats["total_amount"] == 1004.0


def test_tencent_fetcher_get_sector_and_concept_rankings() -> None:
    sample_boards = [
        {"name": "半导体", "avg_changeratio": "0.045"},
        {"name": "算力", "avg_changeratio": "0.032"},
        {"name": "电力", "avg_changeratio": "0.005"},
        {"name": "银行", "avg_changeratio": "-0.008"},
        {"name": "白酒", "avg_changeratio": "-0.021"},
    ]
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = sample_boards

    with patch("data_provider.tencent_fetcher.requests.get", return_value=resp):
        top_s, bot_s = TencentFetcher().get_sector_rankings(2)
        top_c, bot_c = TencentFetcher().get_concept_rankings(2)

    assert [x["name"] for x in top_s] == ["半导体", "算力"]
    assert [x["name"] for x in bot_s] == ["白酒", "银行"]
    assert top_s[0]["change_pct"] == 4.5
    assert [x["name"] for x in top_c] == ["半导体", "算力"]
