"""Дашборд ИИ-агента поддержки «ПолкаМаркет» (ДЗ3). Источник данных: журнал tickets.csv.

Запуск:   streamlit run app.py
Данные:   переменная окружения DATA_PATH (по умолчанию ./data/tickets.csv,
          если файла нет, показываются демо-данные data/sample_tickets.csv).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import metrics as M

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="ПолкаМаркет, дашборд агента поддержки", page_icon="📊", layout="wide")

COL = {"ok": "#1a7f37", "warn": "#b7791f", "bad": "#c62828", "na": "#6b7280",
       "line": "#1f5fbf", "prev": "#9ca3af", "target": "#1a7f37", "limit": "#c62828"}
STATUS_RU = {"ok": "в норме", "warn": "внимание", "bad": "проблема", "na": "нет данных"}
STAGE_COLORS = ["#1f5fbf", "#c2410c", "#7c3aed", "#0f766e", "#b91c1c", "#6b7280"]

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1500px;}
.kpi {border:1px solid #e5e7eb; border-left:6px solid var(--c); border-radius:8px; padding:10px 14px; background:#fff; min-height:178px; margin-bottom:8px;}
.kpi .n {font-size:0.85rem; color:#374151; font-weight:600;}
.kpi .v {font-size:1.9rem; font-weight:700; color:#111827; line-height:1.25;}
.kpi .s {display:inline-block; font-size:0.72rem; font-weight:700; color:#fff; background:var(--c); border-radius:10px; padding:1px 8px; margin-left:8px; vertical-align:middle;}
.kpi .d {font-size:0.82rem; font-weight:600;}
.kpi .t {font-size:0.76rem; color:#4b5563; margin-top:4px;}
.grp {font-size:0.8rem; font-weight:700; letter-spacing:.04em; text-transform:uppercase; color:#1f5fbf; margin:10px 0 4px;}
.banner {border-radius:8px; padding:8px 14px; margin:6px 0; font-size:0.92rem;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- данные
SOURCES = {
    "Журнал агента ДЗ2 (реальный прогон n8n)": HERE / "data" / "tickets_agent.csv",
    "Демо-журнал за 28 дней (синтетика)": HERE / "data" / "sample_tickets.csv",
}


def resolve_path() -> tuple[Path, bool]:
    env = os.environ.get("DATA_PATH")
    if env:
        p = Path(env)
        return p, p.name.startswith("sample")
    with st.sidebar:
        label = st.radio("Источник данных", list(SOURCES), index=0,
                         help="Реальный журнал выгружен из Postgres агента ДЗ2 (scripts/export_tickets.py). "
                              "Демо-журнал нужен, чтобы показать динамику за 4 недели.")
    p = SOURCES[label]
    if p.exists():
        return p, p.name.startswith("sample")
    return HERE / "data" / "sample_tickets.csv", True


@st.cache_data(show_spinner="Читаю журнал...")
def load(path: str, mtime: float):
    df, q = M.load_tickets(path)
    ref = M.reference_time(df)
    df = M.detect_failures(df, ref)
    df["cat_label"] = df["category"].map(M.CATEGORY_RU).fillna("Не определена")
    df["ch_label"] = df["channel"].map(M.CHANNEL_RU).fillna(df["channel"]).fillna("н/д")
    return df, q, ref


path, is_demo = resolve_path()
if not path.exists():
    st.error(f"Файл журнала не найден: {path}. Задайте DATA_PATH или выполните scripts/generate_sample.py.")
    st.stop()
full, dq, ref_time = load(str(path), path.stat().st_mtime)
if full.empty:
    st.error("Журнал пуст или не содержит валидных строк.")
    st.stop()

# ---------------------------------------------------------------- фильтры
with st.sidebar:
    st.header("Фильтры")
    dmin, dmax = full["date"].min().date(), full["date"].max().date()
    preset = st.radio("Период", ["7 дней", "14 дней", "28 дней", "Весь журнал", "Свой диапазон"], index=0)
    if preset == "Свой диапазон":
        rng = st.date_input("Диапазон дат", (max(dmin, dmax - pd.Timedelta(days=6)), dmax), min_value=dmin, max_value=dmax)
        start, end = (rng if len(rng) == 2 else (rng[0], rng[0]))
    else:
        n = {"7 дней": 7, "14 дней": 14, "28 дней": 28}.get(preset)
        start = dmin if n is None else max(dmin, dmax - pd.Timedelta(days=n - 1))
        end = dmax
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    chans = st.multiselect("Канал", sorted(full["ch_label"].unique()), default=[])
    cats = st.multiselect("Категория", sorted(full["cat_label"].unique()), default=[])
    st.caption("Пустой выбор означает «все».")
    st.divider()
    st.subheader("Параметры расчёта")
    M.PARAMS["OPERATOR_SHIFTS_PER_DAY"] = st.number_input(
        "Операторо-смен в сутки (для нагрузки)", 1.0, 100.0, float(M.PARAMS["OPERATOR_SHIFTS_PER_DAY"]), 1.0,
        help="Нагрузка = обращения без auto в сутки / число операторо-смен. AS-IS: 75 до 90 обр. на оператора в смену.")
    st.caption(f"Источник: {path.name}")
    st.caption("Формулы и допуски: METRICS.md")

flt = full
if chans:
    flt = flt[flt["ch_label"].isin(chans)]
if cats:
    flt = flt[flt["cat_label"].isin(cats)]
cur, prev, (pstart, pend) = M.split_periods(flt, start, end)
if cur.empty:
    st.warning("В выбранном периоде и фильтрах нет обращений.")
    st.stop()
kc, kp = M.compute_kpis(cur), (M.compute_kpis(prev) if len(prev) else None)


def nfmt(x: int) -> str:
    return f"{x:,}".replace(",", " ")


# ---------------------------------------------------------------- шапка
st.title("ПолкаМаркет, поддержка в мессенджерах: дашборд ИИ-агента")
age_h = (pd.Timestamp.now() - ref_time).total_seconds() / 3600
fresh = "ok" if age_h <= 24 else "warn" if age_h <= 72 else "bad"
c1, c2, c3 = st.columns([1.3, 1.1, 1.8])
c1.markdown(f"**Период:** {start:%d.%m.%Y} — {end:%d.%m.%Y} ({(end - start).days + 1} дн.)  \n"
            f"**Прошлый период:** {pstart:%d.%m} — {pend:%d.%m.%Y}" + ("" if len(prev) else " (в журнале нет данных)"))
c2.markdown(f"**Обращений в периоде:** {nfmt(len(cur))}  \n**В прошлом периоде:** {nfmt(len(prev))}")
c3.markdown(f"**Данные актуальны на:** {ref_time:%d.%m.%Y %H:%M} (МСК), последнее событие журнала  \n"
            + (f"<span style='color:{COL[fresh]};font-weight:600'>Возраст журнала {M.fmt_num(age_h, 0)} ч: "
               f"{'свежий' if fresh == 'ok' else 'не обновлялся, проверьте выгрузку'}</span>"
               if os.environ.get("LIVE_FEED") else
               "<span style='color:#666'>Снимок журнала агента: выгрузка из Postgres ДЗ2, автоматически не обновляется. "
               "В рабочем режиме (LIVE_FEED=1) здесь контролируется свежесть данных.</span>"), unsafe_allow_html=True)
if is_demo:
    st.markdown("<div class='banner' style='background:#fff7ed;border:1px solid #fdba74'>"
                "<b>Демо-данные.</b> Синтетический журнал (scripts/generate_sample.py), не реальные обращения. "
                "Для реального журнала задайте DATA_PATH на tickets.csv от агента ДЗ2.</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- KPI-карточки
def kpi_card(spec: M.Spec):
    v = kc[spec.key]
    stt = M.status_of(spec, v)
    delta = None if kp is None else v - kp[spec.key]
    good = M.trend_good(spec, delta) if delta is not None else None
    arrow = "" if delta is None or np.isnan(delta) or M.fmt_delta(spec.key, delta) == "без изменений" else ("▲" if delta > 0 else "▼")
    dcol = COL["ok"] if good else COL["bad"] if good is False else COL["na"]
    extra = {
        "frt": f"p90: {M.fmt_value('frt_p90', kc['frt_p90'])} (цель до 5 мин)",
        "csat": f"оценок: {kc['csat_n']}, охват {M.fmt_value('csat_cov', kc['csat_cov'])} решённых",
        "load": f"без auto: {M.fmt_num(kc['human_per_day'], 0)} обр. в сутки",
        "ttr": f"p90: {M.fmt_value('ttr_p90', kc['ttr_p90'])}",
        "fail": f"сбоев: {kc['failed_n']} из {kc['n']}",
        "cost": f"задержка LLM: медиана {M.fmt_value('lat_med', kc['lat_med'])}, p95 {M.fmt_value('lat_p95', kc['lat_p95'])}",
        "edit": "исправленные из проверенных оператором",
        "auto": "обращения, закрытые агентом без человека",
        "esc": "передано на 2-ю линию",
    }[spec.key]
    st.markdown(
        f"<div class='kpi' style='--c:{COL[stt]}'><div class='n'>{spec.name}, {spec.unit}</div>"
        f"<div class='v'>{M.fmt_value(spec.key, v)}<span class='s'>{STATUS_RU[stt]}</span></div>"
        f"<div class='d' style='color:{dcol}'>{arrow} {M.fmt_delta(spec.key, delta)}{'' if delta is None or np.isnan(delta) or M.fmt_delta(spec.key, delta) == 'без изменений' else ' к прошлому периоду'}</div>"
        f"<div class='t'>Цель: {spec.target_text}<br>AS-IS: {spec.asis_note}<br><i>{extra}</i></div></div>",
        unsafe_allow_html=True)


stat_all = {s.key: M.status_of(s, kc[s.key]) for s in M.SPECS}
bad = [M.SPEC[k].name for k, v in stat_all.items() if v == "bad"]
warn = [M.SPEC[k].name for k, v in stat_all.items() if v == "warn"]
queue = M.attention_queue(cur)
if bad:
    msg, col, bg = f"Проблемная зона: {', '.join(bad)}." + (f" Внимание: {', '.join(warn)}." if warn else ""), COL["bad"], "#fef2f2"
elif warn:
    msg, col, bg = f"Требуют внимания: {', '.join(warn)}.", COL["warn"], "#fffbeb"
else:
    msg, col, bg = "Все метрики в норме.", COL["ok"], "#f0fdf4"
st.markdown(f"<div class='banner' style='background:{bg};border:1px solid {col};color:#111'>"
            f"<b style='color:{col}'>Общее состояние процесса.</b> {msg} "
            f"Задач для человека по сбоям: <b>{len(queue)}</b> (вкладка «Сбои агента»).</div>", unsafe_allow_html=True)

for grp in ["результативность", "качество", "эффективность"]:
    st.markdown(f"<div class='grp'>{grp}</div>", unsafe_allow_html=True)
    for col_, s in zip(st.columns(3), [s for s in M.SPECS if s.group == grp]):
        with col_:
            kpi_card(s)

st.write("")
tabs = st.tabs(["Динамика", "Разрезы", "Воронка и эскалации", "Сбои агента", "AS-IS и качество данных"])

dc = M.daily(cur).set_index("date")
dp = M.daily(prev).set_index("date") if len(prev) else pd.DataFrame()
shift = pd.Timedelta(days=(end - start).days + 1)
shifts = M.PARAMS["OPERATOR_SHIFTS_PER_DAY"]
dc["load_day"] = dc["human_per_day"] / shifts
if len(dp):
    dp["load_day"] = dp["human_per_day"] / shifts


def trend_fig(key: str, ycol: str, ytitle: str) -> go.Figure:
    s = M.SPEC[key]
    fig = go.Figure()
    if len(dp):
        fig.add_scatter(x=dp.index + shift, y=dp[ycol], name="прошлый период", mode="lines",
                        line=dict(color=COL["prev"], dash="dot", width=2))
    fig.add_scatter(x=dc.index, y=dc[ycol], name="текущий период", mode="lines+markers",
                    line=dict(color=COL["line"], width=2.5), marker=dict(size=5))
    if key == "auto":
        fig.add_hrect(y0=50, y1=60, fillcolor="#1a7f37", opacity=0.10, line_width=0,
                      annotation_text="целевой коридор 50 до 60 %", annotation_position="top left")
        fig.add_hline(y=s.limit, line=dict(color=COL["limit"], dash="dot"), annotation_text=f"допуск {s.limit:g}",
                      annotation_position="bottom left")
    else:
        fig.add_hline(y=s.target, line=dict(color=COL["target"], dash="dash"),
                      annotation_text=f"цель {M.fmt_num(s.target, 1)}", annotation_position="top left")
        fig.add_hline(y=s.limit, line=dict(color=COL["limit"], dash="dot"),
                      annotation_text=f"допуск {M.fmt_num(s.limit, 1)}", annotation_position="bottom left")
    fig.update_layout(title=dict(text=f"{s.name}, {ytitle}", font_size=14), height=300,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2),
                      xaxis_title=None, plot_bgcolor="#fff")
    fig.update_xaxes(tickformat="%d.%m", showgrid=False)
    fig.update_yaxes(gridcolor="#eef0f3", rangemode="normal" if key == "csat" else "tozero")
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key)


# ---------------------------------------------------------------- вкладка 1: динамика
with tabs[0]:
    st.caption(f"Показатели по дням создания обращения, {start:%d.%m} — {end:%d.%m.%Y}. Зелёная пунктирная линия: цель, "
               "красная точечная: допустимая граница, серая точечная кривая: прошлый период (сдвинут на длину периода).")
    plan = [("frt", "frt", "секунды"), ("auto", "auto", "% обращений"), ("esc", "esc", "% обращений"),
            ("csat", "csat", "балл 1 до 5"), ("load", "load_day", "обр. на оператора в смену"),
            ("edit", "edit", "% проверенных"), ("ttr", "ttr", "минуты"), ("fail", "fail", "% обращений"),
            ("cost", "cost", "руб. на обращение")]
    for i in range(0, 9, 3):
        for col_, (k, y, ut) in zip(st.columns(3), plan[i:i + 3]):
            with col_:
                show(trend_fig(k, y, ut), f"trend_{k}")
    vol = go.Figure(go.Bar(x=dc.index, y=dc["n"], marker_color=COL["line"], name="обращений"))
    vol.update_layout(title="Объём обращений по дням, шт.", height=260, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#fff")
    vol.update_xaxes(tickformat="%d.%m")
    show(vol, "vol")

# ---------------------------------------------------------------- вкладка 2: разрезы
with tabs[1]:
    st.caption("Разрезы за выбранный период. Цели те же, что на карточках. Сегменты меньше 30 обращений в проблемные зоны не попадают.")
    problems = []
    for by, label in [("cat_label", "Категория"), ("ch_label", "Канал")]:
        seg = M.segments(cur, by).sort_values("n", ascending=False)
        st.subheader(f"Разрез: {label.lower()}")
        a, b = st.columns(2)
        for col_, key, ttl, tgt in [(a, "auto", "Решено без человека, %", 50), (b, "esc", "Доля эскалаций, %", 15)]:
            f = go.Figure(go.Bar(x=seg[by], y=seg[key], marker_color=[COL[M.status_of(M.SPEC[key], v)] for v in seg[key]],
                                 text=[M.fmt_num(v, 1) for v in seg[key]], textposition="outside"))
            f.add_hline(y=tgt, line=dict(color=COL["target"], dash="dash"), annotation_text=f"цель {tgt} %")
            f.update_layout(title=ttl, height=300, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#fff",
                            yaxis_title="%", xaxis_title=None)
            f.update_yaxes(rangemode="tozero", gridcolor="#eef0f3")
            with col_:
                show(f, f"seg_{by}_{key}")
        for _, r in seg[seg["n"] >= 30].iterrows():
            for k in ["frt", "esc", "csat", "fail", "auto"]:
                if M.status_of(M.SPEC[k], r[k]) == "bad":
                    problems.append((label, r[by], M.SPEC[k].name, M.fmt_value(k, r[k]), M.SPEC[k].target_text))
        st.dataframe(pd.DataFrame({
            label: seg[by], "Обращений": seg["n"], "Auto, %": seg["auto"].round(1), "Эскалации, %": seg["esc"].round(1),
            "FRT медиана, с": seg["frt"].round(0), "CSAT": seg["csat"].round(2), "Сбои, %": seg["fail"].round(2),
            "Правки, %": seg["edit"].round(1), "Время решения, мин": seg["ttr"].round(0)}), width="stretch", hide_index=True)
    st.subheader("Проблемные зоны (красный статус, не менее 30 обращений)")
    if problems:
        st.dataframe(pd.DataFrame(problems, columns=["Разрез", "Сегмент", "Метрика", "Значение", "Цель"]),
                     width="stretch", hide_index=True)
        st.caption("Высокая доля эскалаций у возвратов и жалоб структурна (деньги и компенсации вне полномочий 1-й линии), "
                   "её нужно оценивать отдельно от общей цели 15 %.")
    else:
        st.success("Сегментов в красной зоне нет.")

# ---------------------------------------------------------------- вкладка 3: воронка и эскалации
with tabs[2]:
    a, b = st.columns(2)
    cnt = cur["resolution"].value_counts().reindex(M.RESOLUTIONS).fillna(0)
    nres = int(cnt.sum())
    unk = len(cur) - nres
    fun = go.Figure(go.Funnel(y=[M.RESOLUTION_RU[r] for r in M.RESOLUTIONS], x=cnt.values,
                              textinfo="value+percent total",
                              marker=dict(color=["#1a7f37", "#1f5fbf", "#b7791f", "#c62828"])))
    fun.update_layout(title="Как закрыты обращения, шт. и доля от обработанных", height=360, margin=dict(l=10, r=10, t=40, b=10))
    with a:
        show(fun, "funnel")
        if unk:
            st.caption(f"Ещё {unk} обращений без resolution (не обработаны, сбой): в воронку не входят, см. «Сбои агента».")
    share = cur.groupby(["date", "resolution"]).size().unstack(fill_value=0).reindex(columns=M.RESOLUTIONS, fill_value=0)
    share = share.div(share.sum(axis=1), axis=0) * 100
    st2 = go.Figure()
    for r, c in zip(M.RESOLUTIONS, ["#1a7f37", "#1f5fbf", "#b7791f", "#c62828"]):
        st2.add_bar(x=share.index, y=share[r], name=M.RESOLUTION_RU[r], marker_color=c)
    st2.update_layout(barmode="stack", title="Структура решений по дням, %", height=360, yaxis_title="%",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="#fff")
    st2.update_xaxes(tickformat="%d.%m")
    with b:
        show(st2, "res_daily")
    byres = cur.groupby("resolution").agg(n=("ticket_id", "count"), frt=("frt", "median"), csat=("csat", "mean"),
                                          cn=("csat", "count"), ttr=("ttr_min", "median")).reindex(M.RESOLUTIONS)
    byres.index = [M.RESOLUTION_RU[r] for r in byres.index]
    byres.columns = ["Обращений", "FRT медиана, с", "CSAT", "Оценок CSAT", "Время решения, мин"]
    st.markdown("**Качество по типу решения.** CSAT автоответов помогает заметить скрытые ошибки агента, которые не видит оператор.")
    st.dataframe(byres.round(2), width="stretch")
    st.subheader("Причины эскалаций")
    er = cur[cur["resolution"] == "escalated"]["escalation_reason"].fillna("не указана").value_counts()
    erp = prev[prev["resolution"] == "escalated"]["escalation_reason"].fillna("не указана").value_counts() if len(prev) else pd.Series(dtype=int)
    names = sorted(set(er.index) | set(erp.index), key=lambda x: -er.get(x, 0))
    ef = go.Figure()
    ef.add_bar(y=[M.REASON_RU.get(n, n) for n in names], x=[er.get(n, 0) for n in names], orientation="h",
               name="текущий период", marker_color=COL["line"], text=[er.get(n, 0) for n in names])
    if len(erp):
        ef.add_bar(y=[M.REASON_RU.get(n, n) for n in names], x=[erp.get(n, 0) for n in names], orientation="h",
                   name="прошлый период", marker_color=COL["prev"])
    ef.update_layout(title="Эскалации по причинам, шт.", height=340, barmode="group", margin=dict(l=10, r=10, t=40, b=10),
                     yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.2), plot_bgcolor="#fff")
    show(ef, "esc_reasons")
    lowc = er.get("low_confidence", 0) / max(er.sum(), 1) * 100
    st.caption(f"Эскалаций за период: {int(er.sum())}. Доля причины «низкая уверенность»: {M.fmt_num(lowc, 0)} %. "
               "Это резерв роста auto за счёт базы знаний, остальные причины определены полномочиями 1-й линии.")

# ---------------------------------------------------------------- вкладка 4: сбои агента
with tabs[3]:
    f_cur = cur[cur["is_failed"]]
    src = "журнал (колонки error_stage, error_message)" if dq["has_error_columns"] else \
        "правила R1 до R6 по колонкам контракта (в журнале нет error_stage и error_message, см. METRICS.md, раздел 5)"
    st.caption(f"Сбой: обращение, где агент не выполнил этап штатно. Источник определения: {src}.")
    rec = M.recurring_errors(cur)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Сбоев за период, шт.", kc["failed_n"], None if kp is None else int(kc["failed_n"] - kp["failed_n"]), delta_color="inverse")
    k2.metric("Доля сбоев, %", M.fmt_num(kc["fail"], 2), None if kp is None else f"{M.fmt_num(kc['fail'] - kp['fail'], 2)} п.п.", delta_color="inverse")
    k3.metric("Требуют внимания человека, шт.", len(queue))
    k4.metric("Повторяющихся типов ошибок", int((rec["Повторяется"] == "да").sum()) if len(rec) else 0)
    a, b = st.columns(2)
    by_stage = f_cur["fail_stage_ru"].value_counts()
    sf = go.Figure(go.Bar(x=by_stage.values, y=by_stage.index, orientation="h", marker_color=COL["bad"], text=by_stage.values))
    sf.update_layout(title="Сбои по этапам конвейера, шт.", height=320, yaxis=dict(autorange="reversed"),
                     margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#fff")
    with a:
        show(sf, "fail_stage")
    dfs = f_cur.groupby(["date", "fail_stage_ru"]).size().unstack(fill_value=0)
    df_f = go.Figure()
    for i, c in enumerate(dfs.columns):
        df_f.add_bar(x=dfs.index, y=dfs[c], name=c, marker_color=STAGE_COLORS[i % len(STAGE_COLORS)])
    df_f.update_layout(barmode="stack", title="Сбои по дням и этапам, шт.", height=320, margin=dict(l=10, r=10, t=40, b=10),
                       legend=dict(orientation="h", y=-0.25), plot_bgcolor="#fff")
    df_f.update_xaxes(tickformat="%d.%m")
    with b:
        show(df_f, "fail_daily")
    st.subheader("Причины и повторяющиеся ошибки")
    st.caption(f"Ошибка повторяющаяся, если этап и причина встретились не менее {int(M.PARAMS['RECURRING_MIN'])} раз за период.")
    st.dataframe(rec, width="stretch", hide_index=True)
    cust = f_cur.groupby("customer_id").size()
    cust = cust[cust >= 2]
    if len(cust):
        st.caption(f"Клиенты с двумя и более сбойными обращениями: {len(cust)} (например, {', '.join(cust.index[:3])}).")

    st.subheader("Что требует внимания человека")
    if queue.empty:
        st.success("Задач для человека нет.")
    else:
        qv = pd.DataFrame({"ticket_id": queue["ticket_id"], "Создано": queue["created_at"].dt.strftime("%d.%m %H:%M"),
                           "Канал": queue["ch_label"], "Категория": queue["cat_label"], "Этап": queue["fail_stage_ru"],
                           "Причина": queue["fail_reason"], "Почему в очереди": queue["why"],
                           "Возраст, ч": queue["age_h"].round(0), "Что сделать": queue["action"]})
        st.dataframe(qv, width="stretch", hide_index=True, height=300)
        st.download_button("Скачать очередь (CSV)", qv.to_csv(index=False).encode("utf-8"), "attention_queue.csv", "text/csv")

    st.subheader("Последние сбои")
    last = f_cur.sort_values("created_at", ascending=False).head(30)
    st.dataframe(pd.DataFrame({
        "ticket_id": last["ticket_id"], "Создано": last["created_at"].dt.strftime("%d.%m %H:%M"), "Канал": last["ch_label"],
        "Категория": last["cat_label"], "Этап": last["fail_stage_ru"], "Причина": last["fail_reason"],
        "resolution": last["resolution"], "status": last["status"], "latency, мс": last["llm_latency_ms"],
        "answer_confidence": last["answer_confidence"], "Источник": last["fail_source"]}),
        width="stretch", hide_index=True, height=300)

    st.subheader("Разбор конкретного сбоя")
    if f_cur.empty:
        st.info("Сбоев в периоде нет.")
    else:
        opts = (queue if len(queue) else f_cur.sort_values("created_at", ascending=False))["ticket_id"].tolist()
        tid = st.selectbox("Обращение (по умолчанию первое из очереди внимания)", opts, index=0)
        row = flt.loc[flt["ticket_id"] == tid].iloc[0]
        x1, x2 = st.columns([1, 1.3])
        with x1:
            same = cur[(cur["fail_stage"] == row["fail_stage"]) & cur["is_failed"]]
            st.markdown(f"**Сбой:** {row['fail_stage_ru']}  \n**Причина:** {row['fail_reason']}  \n"
                        f"**Как обнаружен:** {row['fail_source']}  \n"
                        f"**Что сделать:** {M.STAGE_ACTION.get(row['fail_stage'], 'Разобрать вручную по журналу')}  \n"
                        f"**Повторяется:** {len(same)} обращений с этим этапом в периоде, "
                        f"с {same['created_at'].min():%d.%m %H:%M} по {same['created_at'].max():%d.%m %H:%M}.")
            st.code(f"SELECT * FROM tickets WHERE ticket_id = '{tid}';", language="sql")
            show_cols = ["created_at", "channel", "category", "message", "intent_confidence", "kb_sources",
                         "answer_confidence", "resolution", "first_response_at", "frt_seconds", "resolved_at", "status",
                         "csat", "llm_model", "llm_latency_ms", "tokens_in", "tokens_out"]
            st.dataframe(row[show_cols].astype(str).rename("значение в журнале").to_frame(), width="stretch")
        with x2:
            chk = pd.DataFrame(M.stage_checks(row))
            chk["Результат"] = np.where(chk["ok"], "норма", "СБОЙ")
            st.markdown("**Проверка этапов конвейера по записи журнала**")
            st.dataframe(chk[["Этап", "Результат", "Проверка"]], width="stretch", hide_index=True)
            tl = [("created_at", "создано"), ("first_response_at", "первый ответ"), ("resolved_at", "закрыто")]
            st.markdown("**Хронология:** " + ";  ".join(
                f"{t} {row[c]:%d.%m %H:%M}" if pd.notna(row[c]) else f"{t}: нет" for c, t in tl))

    with st.expander("Сверка дашборда с журналом (согласованность)", expanded=True):
        n_fail_tbl = int(rec["Число"].sum()) if len(rec) else 0
        chk_rows = [
            ("Строк после очистки = строки файла минус дубли и строки без created_at", dq["rows"],
             dq["rows"] == dq["rows_raw"] - dq["duplicates_dropped"] - dq["bad_created_at"]),
            ("Обращений в периоде (KPI) = строк журнала с created_at в периоде", kc["n"], kc["n"] == len(cur)),
            ("Сбоев на карточке = сумма в таблице причин", kc["failed_n"], kc["failed_n"] == n_fail_tbl),
            ("Сбоев по этапам, сумма = общее число сбоев", int(by_stage.sum()), int(by_stage.sum()) == kc["failed_n"]),
            ("Воронка resolution + без resolution = число обращений", nres + unk, nres + unk == kc["n"]),
        ]
        st.dataframe(pd.DataFrame({"Проверка": [r[0] for r in chk_rows], "Значение": [r[1] for r in chk_rows],
                                   "Сходится": ["да" if r[2] else "НЕТ" for r in chk_rows]}), width="stretch", hide_index=True)
        st.caption("Любое сбойное обращение находится в журнале по ticket_id (запрос в блоке разбора сбоя).")

# ---------------------------------------------------------------- вкладка 5: AS-IS и качество данных
with tabs[4]:
    st.subheader("Сравнение с AS-IS и целями TO-BE")
    rows = []
    for s in M.SPECS:
        v = kc[s.key]
        if s.asis is None or np.isnan(v):
            chg = "н/д"
        elif s.asis == 0:
            chg = f"+{M.fmt_num(v, 1)} п.п."
        else:
            chg = f"{'+' if v >= s.asis else '−'}{M.fmt_num(abs(v - s.asis) / s.asis * 100, 0)} %"
        rows.append({"Метрика": f"{s.name}, {s.unit}", "Группа": s.group, "AS-IS (ДЗ1)": s.asis_note,
                     "Цель TO-BE": s.target_text, "Сейчас": M.fmt_value(s.key, v), "Изменение к AS-IS": chg,
                     "Статус": STATUS_RU[M.status_of(s, v)], "Рост означает": s.meaning})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Базовые значения взяты из интервью и AS-IS (ДЗ1). Для метрик без базового значения (правки черновиков, стоимость LLM) "
               "сравнение начнётся с накопления собственной истории журнала.")
    st.subheader("Качество и охват данных")
    q1, q2 = st.columns(2)
    with q1:
        st.markdown(f"- Файл: `{path.name}`, строк после очистки: **{dq['rows']}**\n"
                    f"- Первое обращение: {full['created_at'].min():%d.%m.%Y %H:%M}, последнее: {full['created_at'].max():%d.%m.%Y %H:%M}\n"
                    f"- Дублей ticket_id удалено: {dq['duplicates_dropped']}; строк без created_at: {dq['bad_created_at']}\n"
                    f"- Отрицательный FRT: {dq['negative_frt']}; отрицательное время решения: {dq['negative_ttr']}\n"
                    f"- CSAT вне 1..5: {dq['bad_csat']}; уверенность вне 0..1: {dq['out_of_range_intent_confidence'] + dq['out_of_range_answer_confidence']}\n"
                    f"- Строк без resolution: {dq['unknown_resolution']}\n"
                    f"- Отсутствующие колонки контракта: {', '.join(dq['missing_columns']) or 'нет'}\n"
                    f"- Колонки error_stage и error_message: {'есть' if dq['has_error_columns'] else 'нет (сбои выводятся по правилам)'}")
    with q2:
        miss = full[["csat", "resolution", "frt", "resolved_at", "kb_sources", "answer_confidence", "llm_latency_ms"]].isna().mean() * 100
        st.markdown("**Доля пропусков в журнале, %**")
        st.dataframe(miss.round(1).rename("пропусков, %").to_frame(), width="stretch")
    st.caption("Ограничения: CSAT отвечает около трети клиентов (смещение к крайним оценкам); FRT и время решения считаются "
               "только по обращениям с ответом и закрытием; доли считаются по дню создания обращения; нагрузка на оператора "
               "рассчитывается с допущением о числе операторо-смен.")
