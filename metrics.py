"""Расчёт бизнес-метрик ДЗ3 по журналу tickets.csv (контракт: ../shared/EVENTS_CONTRACT.md).

Все функции чистые (pandas), без Streamlit, поэтому покрыты unit-тестами.
Описание формул: METRICS.md. Порядок разделов в этом файле совпадает с METRICS.md.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- контракт
CONTRACT_COLS = [
    "ticket_id", "created_at", "channel", "customer_id", "message", "category",
    "intent_confidence", "kb_sources", "answer_confidence", "resolution",
    "escalation_reason", "first_response_at", "frt_seconds", "resolved_at",
    "status", "csat", "llm_model", "llm_latency_ms", "tokens_in", "tokens_out",
]
OPTIONAL_COLS = ["error_stage", "error_message"]  # предлагаемое расширение контракта
CATEGORIES = ["order_status", "delivery", "return_refund", "payment",
              "product_question", "complaint", "other"]
CHANNELS = ["telegram", "web", "whatsapp", "vk"]
RESOLUTIONS = ["auto", "operator_approved", "operator_edited", "escalated"]
RESOLUTION_RU = {"auto": "Ответил агент (auto)", "operator_approved": "Черновик подтверждён",
                 "operator_edited": "Черновик исправлен", "escalated": "Эскалация на 2-ю линию"}
CATEGORY_RU = {"order_status": "Статус заказа", "delivery": "Доставка", "return_refund": "Возврат",
               "payment": "Оплата", "product_question": "Вопрос о товаре", "complaint": "Жалоба",
               "other": "Прочее"}
CHANNEL_RU = {"telegram": "Telegram", "web": "Сайт", "whatsapp": "WhatsApp", "vk": "VK"}
REASON_RU = {"refund": "Возврат денег", "defect": "Брак", "compensation_over_500": "Компенсация свыше 500 руб.",
             "legal": "Юридическая претензия", "low_confidence": "Низкая уверенность агента",
             "customer_request": "Просьба клиента"}

# ---------------------------------------------------------------- параметры (env переопределяет)
def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default

PARAMS = {
    "OPERATOR_SHIFTS_PER_DAY": _env_float("OPERATOR_SHIFTS_PER_DAY", 7),   # операторо-смен в сутки
    "CONF_THRESHOLD": _env_float("CONF_THRESHOLD", 0.70),                  # порог автоответа
    "LLM_LATENCY_LIMIT_MS": _env_float("LLM_LATENCY_LIMIT_MS", 30000),     # таймаут LLM
    "NO_RESPONSE_MIN": _env_float("NO_RESPONSE_MIN", 15),                  # SLA первого ответа, мин
    "AUTO_DELAY_S": _env_float("AUTO_DELAY_S", 300),                       # автоответ позже = сбой доставки
    "OPEN_LIMIT_H": _env_float("OPEN_LIMIT_H", 48),                        # открыто дольше = сбой закрытия
    "OPEN_ESC_LIMIT_H": _env_float("OPEN_ESC_LIMIT_H", 72),                # то же для эскалаций
    "PRICE_IN_RUB_1M": _env_float("LLM_PRICE_IN_RUB", 240.0),              # руб за 1 млн входных токенов
    "PRICE_OUT_RUB_1M": _env_float("LLM_PRICE_OUT_RUB", 950.0),            # руб за 1 млн выходных токенов
    "RECURRING_MIN": _env_float("RECURRING_MIN", 3),                       # порог повторяющейся ошибки
}

# ---------------------------------------------------------------- спецификации метрик
@dataclass(frozen=True)
class Spec:
    key: str
    name: str
    group: str            # результативность / качество / эффективность
    unit: str
    direction: str        # lower | higher
    target: float         # цель (зелёная граница)
    limit: float          # допустимая граница (жёлтая), дальше красная
    asis: Optional[float]
    asis_note: str
    target_text: str
    meaning: str          # что значит рост


SPECS = [
    Spec("frt", "FRT, медиана", "эффективность", "с", "lower", 60, 120, 2280,
         "38 мин (рабочие часы)", "не более 1 мин (допуск до 2 мин)", "рост = клиенты ждут дольше"),
    Spec("auto", "Решено без человека", "результативность", "%", "higher", 50, 40, 0,
         "0 %", "50 до 60 % (допуск от 40 %)", "рост = больше обращений закрывает агент"),
    Spec("esc", "Доля эскалаций", "результативность", "%", "lower", 15, 20, 26,
         "26 %", "не более 15 % (допуск до 20 %)", "рост = агент чаще не справляется"),
    Spec("csat", "CSAT", "качество", "балл", "higher", 4.3, 4.0, 3.9,
         "3,9", "не менее 4,3 (допуск от 4,0)", "рост = клиенты довольнее"),
    Spec("load", "Нагрузка на оператора", "эффективность", "обр./смена", "lower", 41, 55, 82.5,
         "75 до 90 (среднее 82,5)", "минус 50 % (до 41, допуск до 55)", "рост = операторы перегружены"),
    Spec("edit", "Доля правок черновиков", "качество", "%", "lower", 20, 30, None,
         "нет данных (ошибки в ответах 7 %)", "не более 20 % (допуск до 30 %)", "рост = черновики агента хуже"),
    Spec("ttr", "Время решения, медиана", "результативность", "мин", "lower", 60, 120, 260,
         "4 ч 20 мин (260 мин)", "не более 60 мин (допуск до 120)", "рост = дольше до решения"),
    Spec("fail", "Доля сбоев агента", "качество", "%", "lower", 2, 5, 7,
         "7 % (ошибки в ответах, аналог)", "не более 2 % (допуск до 5 %)", "рост = агент чаще ломается"),
    Spec("cost", "Стоимость LLM на обращение", "эффективность", "руб.", "lower", 2.0, 3.0, None,
         "нет данных (LLM не использовался)", "не более 2 руб. (допуск до 3)", "рост = дороже обработка"),
]
SPEC = {s.key: s for s in SPECS}

STAGE_RU = {"classification": "Классификация", "retrieval": "Поиск по базе знаний",
            "generation": "Генерация ответа (LLM)", "self_check": "Самопроверка",
            "delivery": "Отправка ответа", "closing": "Закрытие обращения"}
STAGE_ORDER = list(STAGE_RU)
STAGE_ACTION = {
    "classification": "Проверить классификатор, определить категорию вручную",
    "retrieval": "Проверить автоответ на отсутствие источника, дополнить базу знаний",
    "generation": "Проверить доступность и квоты LLM, повторить обработку или ответить вручную",
    "self_check": "Проверить автоответ с низкой уверенностью, при ошибке связаться с клиентом",
    "delivery": "Срочно ответить клиенту вручную, проверить доставку в канал",
    "closing": "Проверить зависшее обращение, закрыть или довести до решения",
}


# ---------------------------------------------------------------- загрузка и очистка
def _to_dt(s: pd.Series) -> pd.Series:
    """ISO8601 в наивное московское время (tz-aware значения приводятся к МСК)."""
    dt = pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601")
    naive_mask = ~s.astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", regex=True, na=False)
    msk = dt.dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    # значения без смещения по контракту уже в МСК: разбираем их напрямую
    raw = pd.to_datetime(s.where(naive_mask), errors="coerce", format="ISO8601")
    return msk.where(~naive_mask, raw)


def load_tickets(path: str) -> tuple[pd.DataFrame, dict]:
    """Читает журнал, возвращает (очищенный df, отчёт о качестве данных)."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    return clean(raw)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    q: dict = {"rows_raw": len(raw)}
    df = raw.copy()
    missing = [c for c in CONTRACT_COLS if c not in df.columns]
    q["missing_columns"] = missing
    for c in missing + [c for c in OPTIONAL_COLS if c not in df.columns]:
        df[c] = np.nan
    q["has_error_columns"] = bool(df["error_stage"].notna().any() or df["error_message"].notna().any())
    # дубликаты ticket_id: оставляем последнюю запись
    dup = df["ticket_id"].duplicated(keep="last")
    q["duplicates_dropped"] = int(dup.sum())
    df = df[~dup].copy()
    for c in ["created_at", "first_response_at", "resolved_at"]:
        df[c] = _to_dt(df[c])
    q["bad_created_at"] = int(df["created_at"].isna().sum())
    df = df[df["created_at"].notna()].copy()           # без времени создания строка бесполезна
    for c in ["intent_confidence", "answer_confidence", "frt_seconds", "llm_latency_ms",
              "tokens_in", "tokens_out", "csat"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # диапазоны
    for c in ["intent_confidence", "answer_confidence"]:
        bad = df[c].notna() & ((df[c] < 0) | (df[c] > 1))
        q[f"out_of_range_{c}"] = int(bad.sum())
        df.loc[bad, c] = np.nan
    bad = df["csat"].notna() & ~df["csat"].isin([1, 2, 3, 4, 5])
    q["bad_csat"] = int(bad.sum())
    df.loc[bad, "csat"] = np.nan
    # FRT: берём frt_seconds, при пропуске считаем по меткам времени, отрицательные отбрасываем
    calc = (df["first_response_at"] - df["created_at"]).dt.total_seconds()
    frt = df["frt_seconds"].where(df["frt_seconds"].notna(), calc)
    neg = frt < 0
    q["negative_frt"] = int(neg.sum())
    frt = frt.where(~neg)
    q["frt_restored_from_timestamps"] = int((df["frt_seconds"].isna() & calc.notna() & ~neg).sum())
    df["frt"] = frt
    ttr = (df["resolved_at"] - df["created_at"]).dt.total_seconds() / 60
    bad_ttr = ttr < 0
    q["negative_ttr"] = int(bad_ttr.sum())
    df["ttr_min"] = ttr.where(~bad_ttr)
    df["resolution"] = df["resolution"].where(df["resolution"].isin(RESOLUTIONS))
    q["unknown_resolution"] = int(df["resolution"].isna().sum())
    # Ответы о статусе заказа строятся из API OMS, а не из базы знаний: пустой kb_sources для них норма.
    df["oms_answer"] = df["category"].eq("order_status")
    # Агент ДЗ2 пишет resolution=auto и для первичного уведомления «передал оператору», пока черновик
    # не обработан (status=open, уверенность ниже порога). Это работа человека, а не автоответ и не сбой.
    df["pending_review"] = (df["resolution"].eq("auto") & df["status"].eq("open") & ~df["oms_answer"]
                            & (df["answer_confidence"].isna() | (df["answer_confidence"] < PARAMS["CONF_THRESHOLD"])))
    q["pending_review"] = int(df["pending_review"].sum())
    df["auto_eff"] = df["resolution"].eq("auto") & ~df["pending_review"]
    for c in ["channel", "category", "status", "kb_sources", "escalation_reason", "llm_model",
              "error_stage", "error_message"]:
        df[c] = df[c].astype("object").where(df[c].notna(), None)
    df["date"] = df["created_at"].dt.normalize()
    df["cost_rub"] = (df["tokens_in"].fillna(0) * PARAMS["PRICE_IN_RUB_1M"]
                      + df["tokens_out"].fillna(0) * PARAMS["PRICE_OUT_RUB_1M"]) / 1e6
    df.loc[df["tokens_in"].isna() & df["tokens_out"].isna(), "cost_rub"] = np.nan
    q["rows"] = len(df)
    df = df.sort_values("created_at").reset_index(drop=True)
    return df, q


def reference_time(df: pd.DataFrame) -> pd.Timestamp:
    """Момент, на который считается «возраст» обращений: последнее событие в журнале."""
    cols = [df[c].max() for c in ["created_at", "first_response_at", "resolved_at"] if c in df]
    cols = [c for c in cols if pd.notna(c)]
    return max(cols) if cols else pd.Timestamp.now()


# ---------------------------------------------------------------- сбои агента
def detect_failures(df: pd.DataFrame, ref: pd.Timestamp) -> pd.DataFrame:
    """Добавляет fail_stage, fail_reason, fail_source, is_failed, age_h.

    Источник истины: колонки error_stage/error_message, если журнал их содержит.
    Иначе (и в дополнение) сбой выводится из контракта по правилам R1..R6 (METRICS.md, раздел 5).
    Этап сбоя = первое сработавшее правило в порядке конвейера.
    """
    d = df.copy()
    p = PARAMS
    age_h = (ref - d["created_at"]).dt.total_seconds() / 3600
    d["age_h"] = age_h
    auto = d["auto_eff"] if "auto_eff" in d else d["resolution"].eq("auto")
    kb_auto = auto & ~d["oms_answer"] if "oms_answer" in d else auto
    rules = {
        "classification": (d["category"].isna() | d["intent_confidence"].isna(),
                           "Категория или уверенность классификации не записаны"),
        "retrieval": (kb_auto & d["kb_sources"].isna(),
                      "Автоответ отправлен без источника из базы знаний"),
        "generation": (d["llm_model"].isna() | d["llm_latency_ms"].isna()
                       | (d["llm_latency_ms"] > p["LLM_LATENCY_LIMIT_MS"]),
                       "LLM не вернул ответ или превышен таймаут"),
        "self_check": (kb_auto & (d["answer_confidence"].isna() | (d["answer_confidence"] < p["CONF_THRESHOLD"])),
                       "Автоответ отправлен при уверенности ниже порога"),
        "delivery": ((d["first_response_at"].isna() & (age_h * 60 > p["NO_RESPONSE_MIN"]))
                     | (auto & (d["frt"] > p["AUTO_DELAY_S"])),
                     "Ответ клиенту не отправлен или сильно задержан"),
        "closing": ((d["status"].eq("open") & ~d["resolution"].eq("escalated") & (age_h > p["OPEN_LIMIT_H"]))
                    | (d["status"].eq("open") & d["resolution"].eq("escalated") & (age_h > p["OPEN_ESC_LIMIT_H"])),
                    "Обращение не закрыто дольше допустимого срока"),
    }
    stage = pd.Series([None] * len(d), index=d.index, dtype="object")
    reason = stage.copy()
    source = stage.copy()
    for st in reversed(STAGE_ORDER):          # раннее правило перезаписывает позднее
        mask, text = rules[st]
        mask = mask.fillna(False)
        stage[mask], reason[mask], source[mask] = st, text, "правило по журналу"
    explicit = d["error_stage"].notna() | d["error_message"].notna()
    if explicit.any():
        stage[explicit] = d.loc[explicit, "error_stage"].where(d.loc[explicit, "error_stage"].notna(), "unknown")
        reason[explicit] = d.loc[explicit, "error_message"].where(d.loc[explicit, "error_message"].notna(),
                                                                   "Причина не записана")
        source[explicit] = "журнал (error_stage)"
    d["fail_stage"], d["fail_reason"], d["fail_source"] = stage, reason, source
    d["is_failed"] = d["fail_stage"].notna()
    d["fail_stage_ru"] = d["fail_stage"].map(STAGE_RU).fillna(d["fail_stage"])
    return d


def attention_queue(d: pd.DataFrame) -> pd.DataFrame:
    """Задачи для человека: сбойные обращения, где клиент не получил надёжного решения."""
    f = d[d["is_failed"]].copy()
    unresolved = f["status"].eq("open") | f["first_response_at"].isna()
    unreviewed_auto = f["auto_eff"] & f["fail_stage"].isin(["retrieval", "self_check", "generation"])
    f = f[unresolved | unreviewed_auto].copy()
    f["action"] = f["fail_stage"].map(STAGE_ACTION).fillna("Разобрать сбой вручную по журналу")
    f["why"] = np.where(f["status"].eq("open"), "обращение открыто",
                        np.where(f["first_response_at"].isna(), "нет ответа клиенту", "автоответ без проверки человеком"))
    return f.sort_values(["status", "created_at"], ascending=[False, False])


def recurring_errors(d: pd.DataFrame) -> pd.DataFrame:
    f = d[d["is_failed"]]
    if f.empty:
        return pd.DataFrame(columns=["Этап", "Причина", "Число", "Дней с ошибкой", "Первая", "Последняя",
                                     "Основная категория", "Повторяется"])
    g = f.groupby(["fail_stage_ru", "fail_reason"])
    out = g.agg(Число=("ticket_id", "count"), дней=("date", "nunique"), Первая=("created_at", "min"),
                Последняя=("created_at", "max"),
                категория=("category", lambda s: CATEGORY_RU.get(s.mode().iat[0], s.mode().iat[0]) if s.notna().any() else "н/д")
                ).reset_index()
    out.columns = ["Этап", "Причина", "Число", "Дней с ошибкой", "Первая", "Последняя", "Основная категория"]
    out["Повторяется"] = np.where(out["Число"] >= PARAMS["RECURRING_MIN"], "да", "нет")
    return out.sort_values("Число", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- KPI
def _pct(n: float, d: float) -> float:
    return float("nan") if not d else 100.0 * n / d


def compute_kpis(d: pd.DataFrame) -> dict:
    """KPI по подготовленному df (после detect_failures). Пустой df даёт NaN."""
    n = len(d)
    k: dict = {"n": n}
    k["frt"] = d["frt"].median() if d["frt"].notna().any() else np.nan
    k["frt_p90"] = d["frt"].quantile(0.9) if d["frt"].notna().any() else np.nan
    auto_eff = d["auto_eff"] if "auto_eff" in d else d["resolution"].eq("auto")
    k["auto"] = _pct(auto_eff.sum(), d["resolution"].notna().sum())
    k["pending_review"] = int(d["pending_review"].sum()) if "pending_review" in d else 0
    k["esc"] = _pct((d["resolution"] == "escalated").sum(), d["resolution"].notna().sum())
    k["csat"] = d["csat"].mean() if d["csat"].notna().any() else np.nan
    k["csat_n"] = int(d["csat"].notna().sum())
    k["csat_cov"] = _pct(d["csat"].notna().sum(), (d["status"] == "resolved").sum())
    days = d["date"].nunique()
    human = (d["resolution"].notna() & ~auto_eff).sum()
    k["load"] = human / days / PARAMS["OPERATOR_SHIFTS_PER_DAY"] if days else np.nan
    k["human_per_day"] = human / days if days else np.nan
    reviewed = d["resolution"].isin(["operator_approved", "operator_edited"]).sum()
    k["edit"] = _pct((d["resolution"] == "operator_edited").sum(), reviewed)
    k["ttr"] = d["ttr_min"].median() if d["ttr_min"].notna().any() else np.nan
    k["ttr_p90"] = d["ttr_min"].quantile(0.9) if d["ttr_min"].notna().any() else np.nan
    k["fail"] = _pct(d["is_failed"].sum(), n) if "is_failed" in d else np.nan
    k["failed_n"] = int(d["is_failed"].sum()) if "is_failed" in d else 0
    k["cost"] = d["cost_rub"].mean() if d["cost_rub"].notna().any() else np.nan
    k["lat_med"] = d["llm_latency_ms"].median() if d["llm_latency_ms"].notna().any() else np.nan
    k["lat_p95"] = d["llm_latency_ms"].quantile(0.95) if d["llm_latency_ms"].notna().any() else np.nan
    return k


def status_of(spec: Spec, v: float) -> str:
    """ok | warn | bad | na."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "na"
    if spec.direction == "lower":
        return "ok" if v <= spec.target else "warn" if v <= spec.limit else "bad"
    return "ok" if v >= spec.target else "warn" if v >= spec.limit else "bad"


def trend_good(spec: Spec, delta: float) -> Optional[bool]:
    if delta is None or np.isnan(delta) or abs(delta) < 1e-12:
        return None
    return (delta < 0) if spec.direction == "lower" else (delta > 0)


def split_periods(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp):
    """Текущий период [start, end] (включительно по дням) и равный по длине предыдущий."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    length = (end - start).days + 1
    pstart, pend = start - pd.Timedelta(days=length), start - pd.Timedelta(days=1)
    cur = df[(df["date"] >= start) & (df["date"] <= end)]
    prev = df[(df["date"] >= pstart) & (df["date"] <= pend)]
    return cur, prev, (pstart, pend)


def daily(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day, g in d.groupby("date"):
        k = compute_kpis(g)
        k["date"] = day
        rows.append(k)
    return pd.DataFrame(rows)


def segments(d: pd.DataFrame, by: str, min_n: int = 1) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(by):
        k = compute_kpis(g)
        if k["n"] < min_n:
            continue
        rows.append({by: key, "n": k["n"], "auto": k["auto"], "esc": k["esc"], "frt": k["frt"],
                     "csat": k["csat"], "fail": k["fail"], "edit": k["edit"], "ttr": k["ttr"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- форматирование (русская локаль)
def fmt_num(v: float, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "н/д"
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",")


def fmt_value(key: str, v: float) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "н/д"
    if key in ("frt", "frt_p90"):
        if v < 120:
            return f"{fmt_num(v, 0)} с"
        if v < 3600:
            return f"{fmt_num(v / 60, 1)} мин"
        return f"{fmt_num(v / 3600, 1)} ч"
    if key in ("ttr", "ttr_p90"):
        return f"{fmt_num(v, 0)} мин" if v < 180 else f"{fmt_num(v / 60, 1)} ч"
    if key in ("auto", "esc", "edit", "fail", "csat_cov"):
        return f"{fmt_num(v, 1)} %"
    if key == "csat":
        return fmt_num(v, 2)
    if key == "load":
        return fmt_num(v, 1)
    if key == "cost":
        return f"{fmt_num(v, 2)} руб."
    if key in ("lat_med", "lat_p95"):
        return f"{fmt_num(v / 1000, 1)} с"
    return fmt_num(v, 1)


def fmt_delta(key: str, delta: float) -> str:
    if delta is None or np.isnan(delta):
        return "нет данных за прошлый период"
    a = abs(delta)
    digits = {"auto": 1, "esc": 1, "edit": 1, "fail": 1, "frt": 0, "ttr": 0, "csat": 2, "cost": 2}.get(key, 1)
    if round(a, digits) == 0:
        return "без изменений"
    sign = "+" if delta > 0 else "−"
    if key in ("auto", "esc", "edit", "fail"):
        return f"{sign}{fmt_num(a, 1)} п.п."
    if key == "frt":
        return f"{sign}{fmt_num(a, 0)} с"
    if key == "ttr":
        return f"{sign}{fmt_num(a, 0)} мин"
    if key == "csat":
        return f"{sign}{fmt_num(a, 2)}"
    if key == "cost":
        return f"{sign}{fmt_num(a, 2)} руб."
    return f"{sign}{fmt_num(a, 1)}"


# ---------------------------------------------------------------- разбор конкретного сбоя
def stage_checks(row: pd.Series) -> list[dict]:
    """Проверки конвейера для одного обращения: что именно на каждом этапе в журнале в порядке/нет."""
    p = PARAMS
    auto = bool(row.get("auto_eff", row["resolution"] == "auto"))
    kb_auto = auto and not bool(row.get("oms_answer", False))
    age_min = row.get("age_h", 0) * 60
    out = []

    def add(stage, ok, ok_txt, bad_txt):
        out.append({"stage": stage, "Этап": STAGE_RU[stage], "ok": bool(ok),
                    "Проверка": ok_txt if ok else bad_txt})

    add("classification", pd.notna(row["category"]) and pd.notna(row["intent_confidence"]),
        f"категория {row['category']}, уверенность {row['intent_confidence']}",
        f"category={row['category']}, intent_confidence={row['intent_confidence']}: классификация не записана")
    add("retrieval", not (kb_auto and pd.isna(row["kb_sources"])),
        f"источники БЗ: {row['kb_sources'] if pd.notna(row['kb_sources']) else ('ответ из API OMS' if row.get('oms_answer') else 'не требуются (не авто)')}",
        "resolution=auto, но kb_sources пусто: автоответ без источника")
    lat = row["llm_latency_ms"]
    add("generation", pd.notna(row["llm_model"]) and pd.notna(lat) and lat <= p["LLM_LATENCY_LIMIT_MS"],
        f"модель {row['llm_model']}, задержка {fmt_num(lat, 0)} мс",
        f"llm_model={row['llm_model']}, llm_latency_ms={'пусто' if pd.isna(lat) else fmt_num(lat, 0)}: нет ответа LLM или таймаут")
    ac = row["answer_confidence"]
    add("self_check", not (kb_auto and (pd.isna(ac) or ac < p["CONF_THRESHOLD"])),
        f"answer_confidence={ac if pd.notna(ac) else 'н/д (не авто)'}, порог {p['CONF_THRESHOLD']}",
        f"resolution=auto при answer_confidence={ac if pd.notna(ac) else 'пусто'} ниже порога {p['CONF_THRESHOLD']}")
    late = pd.isna(row["first_response_at"]) and age_min > p["NO_RESPONSE_MIN"]
    slow = auto and pd.notna(row["frt"]) and row["frt"] > p["AUTO_DELAY_S"]
    add("delivery", not (late or slow),
        f"первый ответ через {fmt_value('frt', row['frt'])}",
        "first_response_at пусто, клиент без ответа" if late else f"автоответ через {fmt_value('frt', row['frt'])}, SLA {fmt_num(p['AUTO_DELAY_S'], 0)} с")
    lim = p["OPEN_ESC_LIMIT_H"] if row["resolution"] == "escalated" else p["OPEN_LIMIT_H"]
    stuck = row["status"] == "open" and row.get("age_h", 0) > lim
    add("closing", not stuck, f"status={row['status']}",
        f"status=open уже {fmt_num(row.get('age_h', 0), 0)} ч при допустимых {fmt_num(lim, 0)} ч")
    return out
