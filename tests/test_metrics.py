"""Unit-тесты расчёта метрик на фикстуре tests/fixtures/mini_tickets.csv (10 обращений, ответ посчитан вручную).

Ручной расчёт (см. комментарии рядом с проверками) повторяется в METRICS.md, раздел 6."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import metrics as M  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "mini_tickets.csv"


@pytest.fixture(autouse=True)
def pinned_params(monkeypatch):
    monkeypatch.setitem(M.PARAMS, "OPERATOR_SHIFTS_PER_DAY", 5)
    monkeypatch.setitem(M.PARAMS, "PRICE_IN_RUB_1M", 240.0)
    monkeypatch.setitem(M.PARAMS, "PRICE_OUT_RUB_1M", 950.0)


@pytest.fixture()
def data():
    df, q = M.load_tickets(str(FIX))
    d = M.detect_failures(df, M.reference_time(df))
    return d, q


def test_load_and_timezones(data):
    d, q = data
    assert len(d) == 10 and q["rows"] == 10
    # t2 создан в 08:00Z = 11:00 МСК
    assert d.loc[d.ticket_id == "t2", "created_at"].iat[0] == pd.Timestamp("2026-12-01 11:00:00")
    # t10 с явным смещением +03:00 остаётся 15:00 МСК
    assert d.loc[d.ticket_id == "t10", "created_at"].iat[0] == pd.Timestamp("2026-12-02 15:00:00")
    assert not q["has_error_columns"]


def test_kpis(data):
    d, _ = data
    k = M.compute_kpis(d)
    assert k["n"] == 10
    assert k["auto"] == pytest.approx(50.0)          # 5 из 10
    assert k["esc"] == pytest.approx(20.0)           # 2 из 10
    assert k["frt"] == pytest.approx(20.0)           # медиана 9 значений: 10,12,15,20,20,25,30,300,600
    assert k["frt_p90"] == pytest.approx(360.0)      # позиция 0.9*8=7.2: 300 + 0.2*(600-300)
    assert k["csat"] == pytest.approx(23 / 6)        # 5,4,4,3,2,5
    assert k["csat_n"] == 6
    assert k["csat_cov"] == pytest.approx(75.0)      # 6 оценок из 8 решённых
    assert k["edit"] == pytest.approx(100 / 3)       # 1 исправлен из 3 проверенных оператором
    assert k["ttr"] == pytest.approx(12.5)           # 5,5,10,10,15,20,40,480 -> (10+15)/2
    assert k["human_per_day"] == pytest.approx(2.5)  # 5 обращений без auto за 2 дня
    assert k["load"] == pytest.approx(0.5)           # 2,5 / 5 операторо-смен
    assert k["cost"] == pytest.approx(7.2025 / 9)    # t9 без токенов исключён
    assert k["lat_med"] == pytest.approx(4000.0)


def test_failures(data):
    d, _ = data
    got = d[d.is_failed].set_index("ticket_id")["fail_stage"].to_dict()
    assert got == {"t7": "retrieval", "t8": "self_check", "t9": "generation"}
    k = M.compute_kpis(d)
    assert k["failed_n"] == 3 and k["fail"] == pytest.approx(30.0)
    # согласованность: сумма по причинам равна числу сбоев
    assert M.recurring_errors(d)["Число"].sum() == 3
    q = M.attention_queue(d)
    assert set(q.ticket_id) == {"t7", "t8", "t9"}
    assert (q["action"].str.len() > 0).all()


def test_stage_checks_pinpoint_failure(data):
    d, _ = data
    row = d[d.ticket_id == "t7"].iloc[0]
    bad = [c["stage"] for c in M.stage_checks(row) if not c["ok"]]
    assert bad == ["retrieval"]
    row9 = d[d.ticket_id == "t9"].iloc[0]
    assert "generation" in [c["stage"] for c in M.stage_checks(row9) if not c["ok"]]


def test_explicit_error_columns_take_priority():
    raw = pd.read_csv(FIX, dtype=str, keep_default_na=False, na_values=[""])
    raw["error_stage"] = None
    raw["error_message"] = None
    raw.loc[raw.ticket_id == "t1", ["error_stage", "error_message"]] = ["delivery", "Telegram API 429"]
    df, q = M.clean(raw)
    d = M.detect_failures(df, M.reference_time(df))
    assert q["has_error_columns"]
    r = d[d.ticket_id == "t1"].iloc[0]
    assert r.is_failed and r.fail_stage == "delivery" and r.fail_reason == "Telegram API 429"
    assert r.fail_source.startswith("журнал")
    assert d.is_failed.sum() == 4


def test_period_split(data):
    d, _ = data
    cur, prev, (ps, pe) = M.split_periods(d, pd.Timestamp("2026-12-02"), pd.Timestamp("2026-12-02"))
    assert len(cur) == 6 and len(prev) == 4
    assert (ps, pe) == (pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-01"))
    assert M.compute_kpis(prev)["auto"] == pytest.approx(75.0)  # t1,t2,t3 из 4


def test_status_and_direction():
    frt, auto, csat = M.SPEC["frt"], M.SPEC["auto"], M.SPEC["csat"]
    assert M.status_of(frt, 60) == "ok" and M.status_of(frt, 100) == "warn" and M.status_of(frt, 500) == "bad"
    assert M.status_of(auto, 55) == "ok" and M.status_of(auto, 45) == "warn" and M.status_of(auto, 10) == "bad"
    assert M.status_of(csat, 4.3) == "ok" and M.status_of(csat, 3.9) == "bad"
    assert M.status_of(csat, float("nan")) == "na"
    assert M.trend_good(frt, -5) is True and M.trend_good(auto, -5) is False and M.trend_good(auto, 0) is None


def test_clean_handles_dirty_data():
    csv = ("ticket_id,created_at,first_response_at,frt_seconds,csat,intent_confidence,resolution\n"
           "a,2026-12-01T10:00:00,2026-12-01T10:01:00,,6,1.7,auto\n"          # frt восстановим (60), csat и conf вне диапазона
           "a,2026-12-01T10:00:00,2026-12-01T10:02:00,,4,0.9,auto\n"          # дубль ticket_id, остаётся последняя
           "b,2026-12-01T11:00:00,2026-12-01T10:59:00,,,,weird\n"             # отрицательный frt, неизвестный resolution
           "c,не дата,,,,,auto\n")                                            # строка без валидного created_at
    df, q = M.clean(pd.read_csv(io.StringIO(csv), dtype=str, keep_default_na=False, na_values=[""]))
    assert q["duplicates_dropped"] == 1 and q["bad_created_at"] == 1 and q["negative_frt"] == 1
    assert q["unknown_resolution"] == 1 and q["frt_restored_from_timestamps"] == 1
    a = df[df.ticket_id == "a"].iloc[0]
    assert a.frt == 120 and a.csat == 4
    b = df[df.ticket_id == "b"].iloc[0]
    assert np.isnan(b.frt) and pd.isna(b.resolution)
    assert len(df) == 2


def test_formatting():
    assert M.fmt_value("frt", 45) == "45 с"
    assert M.fmt_value("frt", 2280) == "38,0 мин"
    assert M.fmt_value("auto", 54.37) == "54,4 %"
    assert M.fmt_value("csat", float("nan")) == "н/д"
    assert M.fmt_delta("auto", 0.01) == "без изменений"
    assert M.fmt_delta("auto", -3.25).startswith("−3,")


def test_oms_answer_and_pending_draft_are_not_failures():
    """Ответ о заказе из OMS без статьи БЗ и черновик, ожидающий оператора, не считаются сбоем и автоответом."""
    head = ",".join(M.CONTRACT_COLS) if hasattr(M, "CONTRACT_COLS") else open(FIX, encoding="utf-8").readline().strip()
    cols = head.split(",")
    base = {c: "" for c in cols}
    rows = []
    for tid, cat, kb, conf, status in [("t-oms", "order_status", "", "0.99", "open"),
                                       ("t-draft", "other", "", "0.6", "open"),
                                       ("t-auto", "delivery", "delivery_terms", "0.95", "resolved")]:
        r = dict(base, ticket_id=tid, created_at="2026-12-08T10:00:00+03:00", channel="web", customer_id="c",
                 message="m", category=cat, intent_confidence="0.95", kb_sources=kb, answer_confidence=conf,
                 resolution="auto", first_response_at="2026-12-08T10:00:03+03:00", frt_seconds="3",
                 resolved_at="2026-12-08T10:01:00+03:00" if status == "resolved" else "", status=status,
                 llm_model="qwen3:1.7b", llm_latency_ms="1000", tokens_in="10", tokens_out="10")
        rows.append(",".join(str(r[c]) for c in cols))
    csv = io.StringIO(head + "\n" + "\n".join(rows) + "\n")
    df, q = M.load_tickets(csv)
    d = M.detect_failures(df, M.reference_time(df) + pd.Timedelta(minutes=30))
    by = d.set_index("ticket_id")
    assert not by.loc["t-oms", "is_failed"] and not by.loc["t-draft", "is_failed"]
    assert by.loc["t-draft", "pending_review"] and not by.loc["t-draft", "auto_eff"]
    k = M.compute_kpis(d)
    assert k["auto"] == pytest.approx(200 / 3)  # OMS-ответ и обычный автоответ, черновик не считается
