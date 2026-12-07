#!/usr/bin/env python
"""Синтетический журнал строго по контракту ../shared/EVENTS_CONTRACT.md.

Запуск:  python scripts/generate_sample.py            -> data/sample_tickets.csv (только колонки контракта)
         python scripts/generate_sample.py --with-errors -> data/sample_tickets_ext.csv (+error_stage, error_message)

Модель данных: 4 недели с 2026-11-09, ~600 обращений в день (в выходные меньше). Агент запущен в первый день,
доля auto растёт с 12 до 55 % за две недели. Заложены три инцидента (см. INCIDENTS) и фоновые сбои.
Данные вымышленные, детерминированные (seed=3).
"""
from __future__ import annotations

import argparse
import io
import math
import random
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import metrics as M  # noqa: E402

MSK = timezone(timedelta(hours=3))
START = datetime(2026, 11, 9, tzinfo=MSK)
DAYS = 28
PER_DAY = 600
CUTOFF = datetime(2026, 12, 7, 8, 0, tzinfo=MSK)   # момент выгрузки журнала
MODEL = "gpt-4o"

CAT_P = {"order_status": .30, "delivery": .22, "return_refund": .14, "payment": .08,
         "product_question": .14, "complaint": .07, "other": .05}
ESC_P = {"order_status": .03, "delivery": .08, "return_refund": .45, "payment": .10,
         "product_question": .05, "complaint": .45, "other": .15}
ESC_REASONS = {
    "return_refund": (["refund", "defect", "customer_request"], [.7, .2, .1]),
    "complaint": (["compensation_over_500", "legal", "defect", "customer_request"], [.4, .15, .3, .15]),
    "delivery": (["compensation_over_500", "low_confidence"], [.4, .6]),
    "payment": (["refund", "low_confidence"], [.6, .4]),
}
CHANNEL_P = {"telegram": .45, "web": .20, "whatsapp": .25, "vk": .10}
HOUR_W = [1, 1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 6, 5, 3, 2]
CSAT_MEAN = {"auto": 4.3, "operator_approved": 4.45, "operator_edited": 4.2, "escalated": 3.85}
MSG = {
    "order_status": ["Где мой заказ {o}?", "Подскажите статус заказа {o}", "Заказ {o} до сих пор не собран, почему?"],
    "delivery": ["Когда привезут заказ {o}? Курьер не звонил", "Можно изменить адрес доставки для {o}?", "Курьер опаздывает по заказу {o}"],
    "return_refund": ["Хочу вернуть товар из заказа {o}", "Верните деньги за заказ {o}, он не подошёл", "Как оформить возврат по {o}?"],
    "payment": ["Деньги списались дважды за заказ {o}", "Не проходит оплата картой, заказ {o}", "Где чек по заказу {o}?"],
    "product_question": ["Есть ли полка в белом цвете?", "Какая максимальная нагрузка на полку «Лофт»?", "Подойдёт ли комплект крепежа к стене из гипсокартона?"],
    "complaint": ["Привезли полку со сколом, это безобразие, заказ {o}", "Третий раз пишу, никто не отвечает! Заказ {o}", "Недокомплект в заказе {o}, требую компенсацию"],
    "other": ["Работаете ли вы в праздники?", "Хочу сотрудничать как поставщик", "Как вас найти в Санкт-Петербурге?"],
}
# (день, начало, конец, код): окна инцидентов
INCIDENTS = {
    "kb": (12, 14.0, 16.5),    # 21.11, сбой поиска по базе знаний: автоответы без источника
    "llm": (22, 10.0, 11.75),  # 01.12, отказ LLM-провайдера: нет ответа клиентам
}


def pick(rng: random.Random, probs: dict) -> str:
    return rng.choices(list(probs), weights=list(probs.values()))[0]


def lognorm(rng: random.Random, median: float, sigma: float) -> float:
    return median * math.exp(rng.gauss(0, sigma))


def iso(dt: datetime | None) -> str | None:
    if dt is None or dt > CUTOFF:
        return None
    return dt.isoformat(timespec="seconds")


def build() -> pd.DataFrame:
    rng = random.Random(3)
    customers = [f"c_{rng.getrandbits(32):08x}" for _ in range(4200)]
    rows = []
    for day in range(DAYS):
        d0 = START + timedelta(days=day)
        n = int(PER_DAY * (0.78 if d0.weekday() >= 5 else 1.0) * rng.uniform(0.94, 1.06))
        ramp = min(1.0, day / 14)
        p_auto = (0.12 + 0.43 * ramp) * rng.uniform(0.96, 1.04)
        esc_k = 1.5 - 0.5 * ramp
        edit_p = 0.30 - 0.09 * ramp
        for _ in range(n):
            hour = rng.choices(range(24), weights=HOUR_W)[0]
            t0 = d0 + timedelta(hours=hour, minutes=rng.randrange(60), seconds=rng.randrange(60))
            hf = t0.hour + t0.minute / 60
            in_kb = day == INCIDENTS["kb"][0] and INCIDENTS["kb"][1] <= hf < INCIDENTS["kb"][2]
            in_llm = day == INCIDENTS["llm"][0] and INCIDENTS["llm"][1] <= hf < INCIDENTS["llm"][2]
            ch = pick(rng, CHANNEL_P)
            cat = pick(rng, CAT_P)
            msg = rng.choice(MSG[cat]).format(o=f"PM-{rng.randrange(100000, 999999)}")
            voice = ch == "whatsapp" and day >= 5 and rng.random() < 0.045
            if voice:
                msg, cat = "[голосовое сообщение]", None
            esc_p = min(.95, (ESC_P.get(cat, .15)) * esc_k) if cat else .6
            resolution, reason = None, None
            if rng.random() < esc_p:
                resolution = "escalated"
                if cat in ESC_REASONS:
                    reason = rng.choices(*ESC_REASONS[cat])[0]
                else:
                    reason = rng.choices(["low_confidence", "customer_request", "defect"], [.6, .2, .2])[0]
                if voice:
                    reason = "low_confidence"
            else:
                q = min(1.0, p_auto / (1 - 0.14))
                if rng.random() < q:
                    resolution = "auto"
                else:
                    resolution = "operator_edited" if rng.random() < edit_p else "operator_approved"
            intent_c = None if voice else round(min(.999, rng.betavariate(8, 1.6)), 3)
            kb = None if resolution == "escalated" and rng.random() < .35 else \
                ";".join(f"KB-{rng.randrange(1, 90):03d}" for _ in range(rng.choice([1, 1, 2, 3])))
            ans_c = None if resolution == "escalated" else (
                round(.70 + .29 * rng.betavariate(3, 1.5), 3) if resolution == "auto"
                else round(rng.uniform(.38, .72), 3))
            if resolution == "auto" and rng.random() < .003:       # фон: автоответ при низкой уверенности
                ans_c = round(rng.uniform(.5, .69), 3)
            lat = lognorm(rng, 4200 if resolution != "escalated" else 5200, .35)
            tin = max(300, int(rng.gauss(2800, 600)))
            tout = max(40, int(rng.gauss(250, 80)))
            model = MODEL
            # время первого ответа
            if resolution in ("auto", "escalated"):
                frt = lognorm(rng, 14 if resolution == "auto" else 18, .45) + lat / 1000
            else:
                med = 360 - 150 * ramp
                frt = lognorm(rng, med, .8)
            # инциденты
            if in_kb and resolution == "auto":
                kb = None
            if in_llm:
                if rng.random() < .75:
                    lat, tin, tout = None, None, None
                    ans_c = None
                    if rng.random() < .55:                          # подхватили вручную через 1 до 3 часов
                        resolution = rng.choice(["operator_approved", "operator_edited"])
                        frt = rng.uniform(3600, 10800)
                    else:                                           # остались без ответа
                        resolution, frt = None, None
                    reason = None if resolution != "escalated" else reason
            fr_at = t0 + timedelta(seconds=frt) if frt is not None else None
            # закрытие
            res_at = None
            if fr_at is not None:
                if resolution == "auto":
                    res_at = fr_at + timedelta(minutes=lognorm(rng, 8, .8)) if rng.random() < .75 \
                        else fr_at + timedelta(hours=24, minutes=rng.randrange(60))
                elif resolution == "escalated":
                    res_at = fr_at + timedelta(hours=lognorm(rng, 8, .9)) if rng.random() > .004 else None
                else:
                    res_at = fr_at + timedelta(minutes=lognorm(rng, 10, .7))
            status = "resolved" if res_at is not None and res_at <= CUTOFF else "open"
            csat = None
            if status == "resolved" and resolution and rng.random() < .35:
                m = CSAT_MEAN[resolution] - (0.9 if cat == "complaint" else 0) - 0.35 * (1 - ramp)
                if in_kb and resolution == "auto":
                    m -= .8
                csat = int(min(5, max(1, round(rng.gauss(m, .9)))))
            rows.append({
                "ticket_id": str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                "created_at": t0.isoformat(timespec="seconds"), "channel": ch,
                "customer_id": rng.choice(customers), "message": msg, "category": cat,
                "intent_confidence": intent_c, "kb_sources": kb, "answer_confidence": ans_c,
                "resolution": resolution, "escalation_reason": reason if resolution == "escalated" else None,
                "first_response_at": iso(fr_at), "frt_seconds": round(frt, 1) if (frt is not None and fr_at <= CUTOFF) else None,
                "resolved_at": iso(res_at) if status == "resolved" else None, "status": status, "csat": csat,
                "llm_model": model, "llm_latency_ms": None if lat is None else round(lat),
                "tokens_in": tin, "tokens_out": tout,
            })
    df = pd.DataFrame(rows, columns=M.CONTRACT_COLS)
    for c in ["csat", "tokens_in", "tokens_out"]:
        df[c] = df[c].astype("Int64")
    return df.sort_values("created_at").reset_index(drop=True)


ERR_MSG = {
    "classification": "Классификация не выполнена: голосовое сообщение не расшифровано (нет текста для LLM)",
    "retrieval": "Поиск по базе знаний вернул 0 фрагментов (таймаут векторного индекса), ответ отправлен без источника",
    "generation": "LLM API: HTTP 503 / таймаут 30 с, ответ не сформирован",
    "self_check": "Самопроверка вернула уверенность ниже порога, ответ отправлен без подтверждения оператором",
    "delivery": "Ответ не доставлен в канал или отправлен с задержкой",
    "closing": "Обращение не закрыто в срок, нет события resolved",
}


def add_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Расширенный вариант журнала: error_stage/error_message заполняет «агент» при сбое."""
    buf = io.StringIO(df.to_csv(index=False))
    clean, _ = M.clean(pd.read_csv(buf, dtype=str, keep_default_na=False, na_values=[""]))
    d = M.detect_failures(clean, M.reference_time(clean))
    out = df.copy()
    idx = d.set_index("ticket_id")
    out["error_stage"] = out["ticket_id"].map(idx["fail_stage"])
    out["error_message"] = out["error_stage"].map(ERR_MSG)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-errors", action="store_true", help="добавить колонки error_stage, error_message")
    ap.add_argument("--out", help="путь выходного CSV")
    a = ap.parse_args()
    df = build()
    if a.with_errors:
        df = add_errors(df)
    out = Path(a.out) if a.out else ROOT / "data" / ("sample_tickets_ext.csv" if a.with_errors else "sample_tickets.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"{out}: {len(df)} строк, {df['created_at'].min()} .. {df['created_at'].max()}")


if __name__ == "__main__":
    main()
