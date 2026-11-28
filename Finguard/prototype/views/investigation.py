import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cases as C
import core
import inference as inf
import investigation as I
import ui

ui.header("Investigation Workspace",
          "Mở một cảnh báo, một mạng lưới, một tài khoản hoặc một hồ sơ: xem lý do phát hiện, dòng thời gian, truy vết "
          "dòng tiền, mạng lưới, giải thích AI và ghi nhận kết quả điều tra — mọi bằng chứng gắn với giao dịch cụ thể.",
          kicker="Anti-Money Laundering Operations")

if not I.available():
    st.error("Thiếu gói mạng lưới `prototype/bundle/network/`. Dựng: `python -X utf8 Finguard/scripts/build_network_bundle.py`")
    st.stop()

svc = C.service()
user = C.current_user()
role = svc.role(user)
can_work = role in ("investigator", "reviewer", "approver")
df = core.sample()
net = I.network()
focus = st.session_state.get("inv_focus", {})
LEVEL_COLOR = {"critical": ui.RED, "medium": ui.AMBER, "low": "#2B4763"}
TYPE_COLOR = {"FAN_IN": ui.CYAN, "FAN_OUT": ui.AMBER, "RELAY": "#A78BFA", "CHAIN": "#F472B6", "GATHER_SCATTER": ui.GREEN,
              "": "#2B4763"}
ROLE_COLOR = {"source": "#60A5FA", "intermediary": "#F472B6", "destination": ui.AMBER, "collector": ui.CYAN,
              "disperser": ui.AMBER, "lân cận": "#64748B"}

# ---------------------------------------------------------------- chọn chủ thể
kinds = {"alert": "🚨 Cảnh báo", "subgraph": "🕸️ Mạng lưới", "account": "👤 Tài khoản", "case": "📁 Hồ sơ"}
kind = st.segmented_control("Chủ thể điều tra", list(kinds), format_func=kinds.get,
                            default=focus.get("kind", "alert"), key="inv_kind") or "alert"
alerts = df[df["level"] != "low"].sort_values("score_he_thong", ascending=False)
subject = {"accounts": [], "keys": [], "focus_tx": None, "subgraphs": [], "case": None, "title": ""}

if kind == "alert":
    opts = alerts["tx_id"].astype(int).tolist()
    default = focus.get("tx_id") if focus.get("kind") == "alert" else core.default_alert()
    tx = st.selectbox("Cảnh báo (khung 13/09/2022 09:00–12:00)", opts, index=opts.index(default) if default in opts else 0,
                      format_func=lambda i: f"TX-{i:06d} · {core.LEVELS[df.iloc[i]['level']][0]} "
                                            f"{core.dec(100 * df.iloc[i]['score_he_thong'], 3)} · "
                                            f"{df.iloc[i]['account_id']} → {df.iloc[i]['counterparty_id']}")
    r = df.iloc[tx]
    key = I.tx_key(r["account_id"], r["counterparty_id"], r["timestamp"], r["amount"])
    subject.update(accounts=[str(r["account_id"]), str(r["counterparty_id"])], keys=[key],
                   focus_tx={**r.to_dict(), "key": key, "tx_id": tx}, title=f"Cảnh báo TX-{tx:06d}")
elif kind == "subgraph":
    subs = net["subgraphs"]
    c1, c2 = st.columns([1, 3])
    types = c1.multiselect("Loại mẫu", list(I.TYPE_LABELS), default=list(I.TYPE_LABELS), format_func=I.TYPE_LABELS.get)
    pool = subs[subs["type"].isin(types)].head(500)
    ids = pool["id"].tolist()
    default = focus.get("id") if focus.get("kind") == "subgraph" else (ids[0] if ids else None)
    if default not in ids and default in subs.index:
        ids = [default] + ids
    if not ids:
        st.info("Không có mạng con nào khớp bộ lọc.")
        st.stop()
    sid = c2.selectbox("Mạng con (xếp theo chỉ báo rủi ro mạng lưới)", ids, index=ids.index(default) if default in ids else 0,
                       format_func=lambda s: f"{s} · {I.TYPE_LABELS[subs.loc[s, 'type']]} · {subs.loc[s, 'n_accounts']} TK · "
                                             f"{subs.loc[s, 'n_tx']} GD · chỉ báo {core.dec(subs.loc[s, 'nri'], 3)}")
    sg = I.subgraph(sid)
    subject.update(accounts=[sg["row"]["hub"]] + [a for a in sg["roles"] if a != sg["row"]["hub"]],
                   keys=sg["edges"]["key"].tolist(), subgraphs=[sid], title=f"Mạng con {sid}")
elif kind == "account":
    acc = st.text_input("Tài khoản (dạng B<ngân hàng>_<số tài khoản>)",
                        value=focus.get("id", "") if focus.get("kind") == "account" else str(alerts.iloc[0]["account_id"]))
    subject.update(accounts=[acc.strip()], title=f"Tài khoản {acc.strip()}")
else:
    visible = svc.list_cases(user, include_closed=True)
    titles = {c["case_id"]: c["title"] for c in visible}
    ids = list(titles)
    if not ids:
        st.info("Bạn chưa có hồ sơ nào được xem.")
        st.stop()
    default = focus.get("id") if focus.get("kind") == "case" else ids[0]
    cid = st.selectbox("Hồ sơ", ids, index=ids.index(default) if default in ids else 0,
                       format_func=lambda i: f"{i} · {titles[i]}")
    case = svc.get_case(cid, user=user)
    wk = C.window_keys()
    keys = list(case["tx_keys"])
    focus_tx = None
    in_window = [k for k in keys if k in wk]
    if in_window:
        t0 = wk[in_window[0]]
        focus_tx = {**df.iloc[t0].to_dict(), "key": in_window[0], "tx_id": t0}
    subject.update(accounts=list(case["accounts"]), keys=keys, focus_tx=focus_tx,
                   subgraphs=list(case["subgraph_ids"]), case=case, title=f"Hồ sơ {cid}")

if not subject["accounts"]:
    st.stop()
st.session_state["inv_focus"] = {"kind": kind, **({"tx_id": subject["focus_tx"]["tx_id"]} if kind == "alert" else {}),
                                 **({"id": subject["subgraphs"][0]} if kind == "subgraph" else {}),
                                 **({"id": subject["accounts"][0]} if kind == "account" else {}),
                                 **({"id": subject["case"]["case_id"]} if kind == "case" else {})}
related = I.subgraphs_for(subject["accounts"][:30], subject["keys"])
if subject["subgraphs"]:
    related = pd.concat([net["subgraphs"].loc[subject["subgraphs"]], related]).drop_duplicates("id")

# ---------------------------------------------------------------- đầu trang
m = st.columns(3) + st.columns(3)
ft = subject["focus_tx"]
if ft is not None:
    m[0].metric("Mức", f"{core.LEVELS[ft['level']][0]} {core.LEVELS[ft['level']][1]}")
    m[1].metric("Điểm hệ thống", core.dec(100 * float(ft["score_he_thong"]), 3))
    m[2].metric("Xác suất ước tính", I.prob_text(float(core.probability(np.array([ft["score_he_thong"]]))[0])),
                help="Hiệu chỉnh đẳng trương trên val; chạm trần ở đuôi trên nên không ghi 100%.")
else:
    m[0].metric("Chủ thể", kinds[kind])
    m[1].metric("Tài khoản", len(subject["accounts"]))
    m[2].metric("Giao dịch gắn", len(subject["keys"]))
m[3].metric("Mạng con liên quan", len(related))
m[4].metric("Chỉ báo mạng cao nhất", core.dec(float(related["nri"].max()), 3) if len(related) else "—",
            help="Chỉ báo xếp hạng (noisy-OR top-5 giao dịch) — KHÔNG phải xác suất rửa tiền của mạng lưới.")
m[5].metric("Tài khoản / giao dịch gắn", f"{len(subject['accounts'])} / {len(subject['keys'])}")
if len(related):
    st.caption("Kiểu mẫu phát hiện: " + " · ".join(f"{I.TYPE_LABELS[t]} ×{n}" for t, n in related["type"].value_counts().items()))

if subject["case"] is None:
    if st.button("📁 Mở hồ sơ điều tra từ chủ thể này", disabled=not svc.can(user, "create_case")):
        try:
            alert_ids = [C.register_window_alert(svc, user, int(ft["tx_id"]))] if ft is not None else []
            new = svc.create_case(
                user, "INTERNAL_DETECTION" if (ft is not None or subject["subgraphs"]) else "MANUAL_REFERRAL",
                subject["title"], priority="Khẩn" if (ft is not None and ft["level"] == "critical") else "Cao",
                accounts=subject["accounts"][:30], tx_keys=subject["keys"][:50], alert_ids=alert_ids,
                source_ref=alert_ids[0] if alert_ids else (subject["subgraphs"][0] if subject["subgraphs"] else None),
                subgraph_ids=related["id"].head(10).tolist(),
                source_detail={"Nguồn": "Investigation Workspace", "Chủ thể": subject["title"],
                               "Mạng con": ", ".join(related["id"].head(5))})
            C.focus(new)
            st.session_state["inv_focus"] = {"kind": "case", "id": new}
            st.rerun()
        except (C.PermissionDenied, C.WorkflowError) as exc:
            st.error(str(exc))
else:
    st.caption(f"Đang làm việc trên hồ sơ **{subject['case']['case_id']}** · {subject['case']['status_label']}")

tabs = st.tabs(["Tóm tắt bằng chứng", "Dòng thời gian", "Truy vết dòng tiền", "Mạng lưới", "Giải thích AI",
                "Ghi chú điều tra"])

# ---------------------------------------------------------------- 1. tóm tắt bằng chứng
with tabs[0]:
    ev = I.evidence_summary(subject["accounts"][:30], subject["keys"], ft)
    md = I.evidence_markdown(ev, subject["title"])

    def keys_box(keys, label="Giao dịch căn cứ"):
        if keys:
            with st.expander(f"{label} ({len(keys)})"):
                st.code("\n".join(keys), language=None)

    st.markdown("##### 1 · Lý do phát hiện")
    for item in ev["detection_reason"] or [{"text": "Không có cảnh báo mô hình hay mạng con nào chạm tới chủ thể.", "keys": []}]:
        st.markdown(f"- {item['text']}")
        keys_box(item.get("keys", []))
    st.markdown("##### 2 · Giao dịch liên quan (điểm cao nhất)")
    rel = ev["relevant_transactions"]
    st.dataframe(pd.DataFrame({
        "Thời điểm": rel["timestamp"].dt.strftime("%d/%m %H:%M"), "Từ": rel["account_id"], "Đến": rel["counterparty_id"],
        "Số tiền": rel["amount"].round(2), "Tiền tệ": rel["currency"].astype(str), "USD": rel["usd"],
        "Mức": [f"{core.LEVELS[v][0]} {core.LEVELS[v][1]}" for v in rel["level"]],
        "Mạng con": rel["patterns"].replace("", "—"), "Khóa": rel["key"]}), hide_index=True, use_container_width=True)
    a, b = st.columns(2)
    for col, title, f in ((a, "3 · Dòng tiền vào", ev["inflow_evidence"]), (b, "5 · Dòng tiền ra", ev["outflow_evidence"])):
        with col:
            st.markdown(f"##### {title} — {subject['accounts'][0]}")
            if f.get("n_tx"):
                st.markdown(f"{f['n_tx']} giao dịch · {f['n_partners']} đối tác · {core.fmt_num(f['usd'])} USD · "
                            f"HHI theo đối tác {core.dec(f['hhi'], 2)}  \n{f['from'][:16]} → {f['to'][:16]}")
                keys_box(f["keys"])
            else:
                st.caption("Không có giao dịch trong dữ liệu đã nạp.")
    st.markdown("##### 4 · Chuyển tiếp nhanh")
    for item in ev["rapid_transfer_evidence"] or [{"text": "Không có mẫu trung gian / chuỗi nhiều tầng."}]:
        st.markdown(f"- {item['text']}")
    st.markdown("##### 6 · Mạng lưới")
    if ev["network_evidence"]:
        st.dataframe(pd.DataFrame(ev["network_evidence"]).rename(columns={
            "id": "Mạng con", "type": "Loại", "nri": "Chỉ báo", "n_accounts": "Tài khoản", "n_tx": "GD",
            "n_alert_tx": "GD cảnh báo", "from": "Từ", "to": "Đến"}), hide_index=True, use_container_width=True)
    else:
        st.caption("Không có mạng con.")
    st.markdown("##### 7 · Giải thích mô hình")
    st.markdown(f"- {ev['model_explanation']['text']}" if ev["model_explanation"] else "- Không có (xem tab Giải thích AI).")
    st.markdown("##### 8 · Giới hạn & thông tin còn thiếu")
    st.markdown("\n".join(f"- {x}" for x in ev["limitations"]))
    c1, c2 = st.columns(2)
    c1.download_button("Tải tóm tắt bằng chứng (.md)", md, file_name=f"bang_chung_{subject['title'].replace(' ', '_')}.md")
    if subject["case"] is not None and c2.button("Đính kèm vào hồ sơ", disabled=not can_work):
        try:
            cid_ = subject["case"]["case_id"]
            nid = svc.add_note(user, cid_, f"Tóm tắt bằng chứng: {subject['title']}", kind="Bằng chứng đính kèm",
                               refs=related["id"].head(5).tolist())
            svc.add_evidence(user, cid_, "tom_tat_bang_chung.md", md.encode("utf-8"), note_id=nid)
            st.success("Đã đính kèm vào hồ sơ.")
        except (C.PermissionDenied, C.WorkflowError) as exc:
            st.error(str(exc))

# ---------------------------------------------------------------- 2. dòng thời gian
with tabs[1]:
    base = I.timeline(subject["accounts"][:30])
    if base.empty:
        st.info("Không có giao dịch của các tài khoản này trong dữ liệu đã nạp.")
    else:
        c1, c2, c3 = st.columns([2, 2, 1.2])
        accs = c1.multiselect("Tài khoản", subject["accounts"][:30], default=subject["accounts"][:min(5, len(subject["accounts"]))])
        lo, hi = base["timestamp"].min().to_pydatetime(), base["timestamp"].max().to_pydatetime()
        rng = c2.slider("Khoảng thời gian", min_value=lo, max_value=hi, value=(lo, hi), format="DD/MM HH:mm") if lo < hi else (lo, hi)
        lvl = c3.selectbox("Mức tối thiểu", ["low", "medium", "critical"], format_func=lambda v: core.LEVELS[v][1])
        t = I.timeline(accs or subject["accounts"][:1], rng[0], rng[1], lvl)
        if t.empty:
            st.info("Không có giao dịch khớp bộ lọc.")
        else:
            focal = set(accs or subject["accounts"][:1])
            t["Tài khoản"] = np.where(t["account_id"].isin(focal), t["account_id"], t["counterparty_id"])
            fig = go.Figure()
            for direction, symbol in (("chuyển đi", "triangle-right"), ("nhận vào", "triangle-left"), ("nội bộ nhóm", "diamond")):
                part = t[t["direction"] == direction]
                if part.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=part["timestamp"], y=part["Tài khoản"], mode="markers", name=direction,
                    marker=dict(symbol=symbol, size=np.clip(np.log10(part["usd"].fillna(1).clip(lower=1)) * 3.5, 6, 22),
                                color=[LEVEL_COLOR[v] for v in part["level"]], line=dict(width=0.5, color="#0B1828")),
                    text=[f"{r.timestamp:%d/%m %H:%M} · {r.account_id} → {r.counterparty_id}<br>{r.amount:,.2f} {r.currency} "
                          f"(≈ {r.usd:,.0f} USD) · {core.LEVELS[r.level][1]} · mạng con: {r.patterns or '—'}"
                          for r in part.itertuples()], hoverinfo="text"))
            fig.update_layout(xaxis_title="Thời điểm", yaxis_title="")
            st.plotly_chart(ui.style(fig, 360), use_container_width=True)
            st.caption("Màu = mức rủi ro (đỏ 🔴, vàng 🟡, xám bình thường) · kích thước = số tiền USD · hình = chiều so với "
                       "tài khoản đang xem.")
            st.dataframe(pd.DataFrame({
                "Thời điểm": t["timestamp"].dt.strftime("%d/%m/%Y %H:%M"), "Chiều": t["direction"], "Từ": t["account_id"],
                "Đến": t["counterparty_id"], "Số tiền": t["amount"].round(2), "Tiền tệ": t["currency"].astype(str),
                "USD": t["usd"], "Điểm": (100 * t["score_he_thong"]).round(3),
                "Mức": [f"{core.LEVELS[v][0]} {core.LEVELS[v][1]}" for v in t["level"]],
                "Mạng con": t["patterns"].replace("", "—"), "Nguồn dữ liệu": t["source"]}),
                hide_index=True, use_container_width=True, height=300)

# ---------------------------------------------------------------- 3. truy vết dòng tiền
with tabs[2]:
    c1, c2, c3, c4 = st.columns([2, 1.4, 1, 1.2])
    start_acc = c1.selectbox("Bắt đầu từ tài khoản", subject["accounts"][:30],
                             index=subject["accounts"].index(st.session_state["trace_from"])
                             if st.session_state.get("trace_from") in subject["accounts"][:30] else 0)
    direction = c2.radio("Hướng", ["forward", "backward"], horizontal=True,
                         format_func=lambda d: "→ tiền đi đâu" if d == "forward" else "← tiền từ đâu")
    depth = c3.slider("Số tầng", 1, 4, 3)
    hold = c4.slider("Giữ tiền tối đa (giờ)", 6, 168, 72, step=6)
    tr = I.trace(start_acc, direction, depth, hold)
    if tr.empty:
        st.info("Không có đường đi quan sát được từ tài khoản này trong dữ liệu đã nạp.")
    else:
        inferred = I.inferred_links(tr["key"].tolist())
        layer_of = {start_acc: 0}
        for r in tr.sort_values("hop").itertuples():
            nxt = r.counterparty_id if direction == "forward" else r.account_id
            layer_of.setdefault(nxt, r.hop if direction == "forward" else -r.hop)
        by_layer = {}
        for a, lyr in layer_of.items():
            by_layer.setdefault(lyr, []).append(a)
        pos = {a: (lyr, i - (len(v) - 1) / 2) for lyr, v in by_layer.items() for i, a in enumerate(sorted(v))}
        fig = go.Figure()
        xs, ys = [], []
        for r in tr.itertuples():
            if r.account_id in pos and r.counterparty_id in pos:
                xs += [pos[r.account_id][0], pos[r.counterparty_id][0], None]
                ys += [pos[r.account_id][1], pos[r.counterparty_id][1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=ui.CYAN, width=1.6),
                                 name="Giao dịch quan sát được", hoverinfo="skip"))
        if not inferred.empty:
            parse = lambda k: k.split("|")  # noqa: E731
            xs, ys = [], []
            for r in inferred.itertuples():
                s_in, d_out = parse(r[1])[0], parse(r[2])[1]
                if s_in in pos and d_out in pos:
                    xs += [pos[s_in][0], pos[d_out][0], None]
                    ys += [pos[s_in][1] + 0.08, pos[d_out][1] + 0.08, None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#F472B6", width=1.2, dash="dot"),
                                     name="Dòng tiền SUY LUẬN (thuật toán)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=[p[0] for p in pos.values()], y=[p[1] for p in pos.values()], mode="markers+text", name="Tài khoản",
            text=[a.split("_")[-1][-6:] for a in pos], textposition="top center", textfont=dict(size=9, color="#C5D3E1"),
            marker=dict(size=[18 if a == start_acc else 10 for a in pos],
                        color=[ui.RED if a == start_acc else "#94A3B8" for a in pos]),
            hovertext=list(pos), hoverinfo="text"))
        fig.update_layout(xaxis=dict(title="Tầng (0 = tài khoản bắt đầu)", dtick=1), yaxis=dict(visible=False))
        st.plotly_chart(ui.style(fig, 420), use_container_width=True)
        s1, s2, s3 = st.columns(3)
        s1.metric("Giao dịch trên đường đi", len(tr))
        s2.metric("Tài khoản chạm tới", len(pos) - 1)
        s3.metric("Tổng USD tầng 1", core.fmt_num(tr.loc[tr["hop"] == 1, "usd"].sum()))
        st.markdown("**Đường đi QUAN SÁT ĐƯỢC** — giao dịch có thật, nối qua tài khoản chung, đúng thứ tự thời gian")
        st.dataframe(pd.DataFrame({
            "Tầng": tr["hop"], "Thời điểm": pd.to_datetime(tr["timestamp"]).dt.strftime("%d/%m %H:%M"), "Từ": tr["account_id"],
            "Đến": tr["counterparty_id"], "USD": tr["usd"], "Mức": [core.LEVELS[v][0] for v in tr["level"]],
            "Mạng con": tr["patterns"].replace("", "—")}), hide_index=True, use_container_width=True, height=260)
        st.markdown("**Dòng tiền SUY LUẬN** — thuật toán ghép mỗi khoản ra với khoản vào gần nhất trước nó (≤ 72 giờ). "
                    "Không có số dư nên **không khẳng định** tiền ra chính là tiền vào.")
        if inferred.empty:
            st.caption("Không có liên kết suy luận giữa các giao dịch này (chỉ có cho giao dịch thuộc mạng con).")
        else:
            st.dataframe(inferred, hide_index=True, use_container_width=True, height=220)

# ---------------------------------------------------------------- 4. mạng lưới
with tabs[3]:
    if related.empty:
        st.info("Không có mạng con nào của Rapid Fund Dispersion Engine chạm tới chủ thể này.")
    else:
        c1, c2, c3 = st.columns([2.4, 1.2, 1])
        pick = c1.multiselect("Mạng con hiển thị", related["id"].tolist(), default=related["id"].head(2).tolist(),
                              format_func=lambda s: f"{s} · {I.TYPE_LABELS[related.set_index('id').loc[s, 'type']]}")
        alerts_only = c2.toggle("Chỉ cạnh bị cảnh báo", value=False)
        min_usd = c3.number_input("USD tối thiểu", 0.0, value=0.0, step=100.0)
        expand_key = f"inv_expand_{st.session_state['inv_focus']}"
        expanded = st.session_state.setdefault(expand_key, [])
        parts, roles = [], {}
        for sid in pick:
            sg = I.subgraph(sid)
            parts.append(sg["edges"].assign(sg_type=sg["row"]["type"]))
            for a, r_ in sg["roles"].items():
                roles.setdefault(a, r_)
        e = pd.concat(parts) if parts else net["edges"].iloc[0:0].assign(sg_type="")
        if expanded:
            allx = I.all_edges()
            lo, hi = e["timestamp"].min() - pd.Timedelta(hours=24), e["timestamp"].max() + pd.Timedelta(hours=24)
            near = allx[(allx["account_id"].isin(expanded) | allx["counterparty_id"].isin(expanded))
                        & (allx["timestamp"] >= lo) & (allx["timestamp"] <= hi)].head(200)
            e = pd.concat([e, near.assign(sg_type="")])
        e = e.drop_duplicates("key")
        e = e[(e["usd"].fillna(0) >= min_usd) & ((e["level"] != "low") | (not alerts_only))]
        if e.empty:
            st.info("Không còn cạnh nào sau khi lọc.")
        else:
            g = nx.MultiDiGraph()
            g.add_edges_from(zip(e["account_id"], e["counterparty_id"]))
            pos = nx.spring_layout(nx.Graph(g), seed=7, k=1.5 / max(g.number_of_nodes(), 1) ** 0.5, iterations=120)
            fig = go.Figure()
            for t_, color in TYPE_COLOR.items():
                part = e[e["sg_type"] == t_]
                xs, ys = [], []
                for r in part.itertuples():
                    xs += [pos[r.account_id][0], pos[r.counterparty_id][0], None]
                    ys += [pos[r.account_id][1], pos[r.counterparty_id][1], None]
                if xs:
                    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=1.6),
                                             name=I.TYPE_LABELS.get(t_, "Giao dịch lân cận (mở rộng)"), hoverinfo="skip"))
            mid = e.assign(mx=[(pos[a][0] + pos[b][0]) / 2 for a, b in zip(e["account_id"], e["counterparty_id"])],
                           my=[(pos[a][1] + pos[b][1]) / 2 for a, b in zip(e["account_id"], e["counterparty_id"])])
            fig.add_trace(go.Scatter(
                x=mid["mx"], y=mid["my"], mode="markers", name="Giao dịch (chọn được)",
                marker=dict(size=7, symbol="diamond", color=[LEVEL_COLOR[v] for v in mid["level"]], opacity=0.85),
                customdata=[["edge", k] for k in mid["key"]],
                text=[f"{r.timestamp:%d/%m %H:%M} · {r.account_id} → {r.counterparty_id}<br>{r.usd:,.0f} USD · "
                      f"{core.LEVELS[r.level][1]}" for r in mid.itertuples()], hoverinfo="text"))
            deg = dict(nx.Graph(g).degree())
            nodes = list(g.nodes)
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers", name="Tài khoản (chọn được)",
                marker=dict(size=[10 + 2.5 * min(deg[n], 8) for n in nodes],
                            color=[ROLE_COLOR.get(roles.get(n, "lân cận"), "#64748B") for n in nodes],
                            line=dict(width=[3 if n in subject["accounts"][:2] else 0.5 for n in nodes], color="#F4FAFF")),
                customdata=[["node", n] for n in nodes],
                text=[f"{n}<br>Vai trò: {I.ROLE_LABELS.get(roles.get(n), 'lân cận')}<br>Số kết nối: {deg[n]}" for n in nodes],
                hoverinfo="text"))
            fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False), clickmode="event+select")
            event = st.plotly_chart(ui.style(fig, 540), use_container_width=True, on_select="rerun",
                                    selection_mode=("points", "box", "lasso"), key=f"netplot_{len(expanded)}_{'-'.join(pick)}")
            st.caption("Phóng to: kéo chọn vùng hoặc cuộn chuột · di chuyển: nút ✥ trên thanh công cụ · bấm một tài khoản (chấm tròn) "
                       "hoặc giao dịch (hình thoi) để xem chi tiết. Màu cạnh = loại mẫu; màu tài khoản = vai trò (xanh nguồn, "
                       "hồng trung gian, vàng đích/phân tán, xanh ngọc tài khoản gom).")
            points = event.selection.points if event and hasattr(event, "selection") else []
            chosen = [p.get("customdata") for p in points if p.get("customdata")]
            pick_opts = [("node", n) for n in sorted(nodes, key=lambda n: -deg[n])]
            pick_opts += [("edge", k) for k in e.sort_values("score_he_thong", ascending=False)["key"].head(200)]
            manual = st.selectbox("…hoặc chọn tài khoản / giao dịch để xem chi tiết", [None] + pick_opts,
                                  format_func=lambda o: "—" if o is None else (
                                      f"👤 {o[1]} · {I.ROLE_LABELS.get(roles.get(o[1]), 'lân cận')} · {deg[o[1]]} kết nối"
                                      if o[0] == "node" else f"↔ {o[1]}"), key=f"pick_{'-'.join(pick)}")
            if manual is not None:
                chosen = [list(manual)] + chosen
            for kind_, val_ in chosen[:3]:
                with st.container(border=True):
                    if kind_ == "node":
                        inn = e[e["counterparty_id"] == val_]
                        out = e[e["account_id"] == val_]
                        st.markdown(f"**{val_}** · {I.ROLE_LABELS.get(roles.get(val_), 'lân cận')} · nhận {len(inn)} GD "
                                    f"({core.fmt_num(inn['usd'].sum())} USD) · chuyển {len(out)} GD ({core.fmt_num(out['usd'].sum())} USD)")
                        b1, b2 = st.columns(2)
                        if b1.button("➕ Mở rộng mạng lưới quanh tài khoản này", key=f"exp_{val_}"):
                            expanded.append(val_)
                            st.rerun()
                        if b2.button("🧭 Truy vết từ tài khoản này", key=f"tr_{val_}"):
                            st.session_state["trace_from"] = val_
                            st.info("Đã chọn — mở tab Truy vết dòng tiền.")
                    else:
                        r = e[e["key"] == val_].iloc[0]
                        st.markdown(f"**Giao dịch** {r['timestamp']:%d/%m/%Y %H:%M} · {r['account_id']} → {r['counterparty_id']} · "
                                    f"{r['amount']:,.2f} {r['currency']} (≈ {r['usd']:,.0f} USD) · {core.LEVELS[r['level']][1]} · "
                                    f"mạng con: {r['patterns'] or '—'}")
                        lk = I.inferred_links([val_] + e["key"].tolist())
                        lk = lk[(lk["khoản vào"] == val_) | (lk["khoản ra"] == val_)]
                        if len(lk):
                            st.caption("Liên kết suy luận chứa giao dịch này:")
                            st.dataframe(lk, hide_index=True, use_container_width=True)
            if expanded:
                st.caption("Đã mở rộng: " + ", ".join(expanded))
                if st.button("Bỏ mở rộng"):
                    expanded.clear()
                    st.rerun()

# ---------------------------------------------------------------- 5. giải thích AI
with tabs[4]:
    window_keys = {I.tx_key(r.account_id, r.counterparty_id, r.timestamp, r.amount): int(r.tx_id)
                   for r in df[df["account_id"].astype(str).isin(subject["accounts"][:30])
                               | df["counterparty_id"].astype(str).isin(subject["accounts"][:30])].itertuples()}
    candidates = sorted(window_keys.values(), key=lambda i: -float(df.iloc[i]["score_he_thong"]))[:100]
    if ft is not None and ft.get("tx_id") is not None and int(ft["tx_id"]) not in candidates:
        candidates = [int(ft["tx_id"])] + candidates
    if not inf.shap_available() or not candidates:
        st.info("Không có giao dịch của chủ thể trong khung 3 giờ của web nên không có đặc trưng để giải thích bằng SHAP.")
    else:
        tx = st.selectbox("Giao dịch cần giải thích", candidates,
                          format_func=lambda i: f"TX-{i:06d} · {core.LEVELS[df.iloc[i]['level']][0]} "
                                                f"{core.dec(100 * df.iloc[i]['score_he_thong'], 3)} · "
                                                f"{df.iloc[i]['account_id']} → {df.iloc[i]['counterparty_id']}")
        row = df.iloc[[tx]]
        r = row.iloc[0]
        base, sv = inf.shap_values(row)
        sv = sv[0]
        feats = core.features()
        logit = base + sv.sum()
        k = st.columns(4)
        k[0].metric("Dự đoán (mức)", f"{core.LEVELS[r['level']][0]} {core.LEVELS[r['level']][1]}")
        k[1].metric("Xác suất GBDT (thô)", f"{1 / (1 + np.exp(-logit)):.4f}".replace(".", ","))
        k[2].metric("Điểm hệ thống", core.dec(100 * r["score_he_thong"], 3))
        k[3].metric("Xác suất ước tính (đã hiệu chỉnh)", I.prob_text(float(core.probability(np.array([r["score_he_thong"]]))[0])))
        order = np.argsort(-np.abs(sv))[:10][::-1]
        fig = go.Figure(go.Bar(
            x=sv[order], orientation="h", marker_color=[ui.RED if v > 0 else ui.GREEN for v in sv[order]],
            y=[f"{core.FEATURE_LABELS[feats[j]].split('] ')[-1]} = {inf.value_text(feats[j], float(r[feats[j]]))}  ·  {feats[j]}"
               for j in order]))
        fig.update_layout(xaxis_title="Đóng góp SHAP (log-odds)")
        st.plotly_chart(ui.style(fig, 400, legend=False), use_container_width=True)
        st.caption(f"Nền {base:+.3f} + tổng SHAP {sv.sum():+.3f} = {logit:+.3f} (đầu ra GBDT). Đỏ: đẩy rủi ro lên; xanh: kéo xuống. "
                   "Tên tiếng Việt kèm tên biến kỹ thuật. SHAP giải thích mô hình, không phải bằng chứng pháp lý.")
        st.markdown("**Yếu tố đẩy rủi ro lên nhiều nhất:** " + inf.key_factors(np.array([sv]), row, k=4)[0])
        with st.expander("Tầm quan trọng toàn cục (top 10)"):
            gsh = inf.global_shap().head(10)
            st.dataframe(pd.DataFrame({"Đặc trưng": gsh["Đặc trưng"], "Biến": gsh["feature"],
                                       "TB |SHAP|": gsh["mean_abs_shap"].round(3),
                                       "TB ở cảnh báo": gsh["mean_shap_alerts"].round(3),
                                       "TB ở GD thường": gsh["mean_shap_normal"].round(3)}),
                         hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- 6. ghi chú điều tra
with tabs[5]:
    case = subject["case"]
    if case is None:
        st.info("Ghi chú được lưu trong hồ sơ. Bấm **Mở hồ sơ điều tra từ chủ thể này** ở trên, hoặc chọn chủ thể *Hồ sơ*.")
    else:
        cid_ = case["case_id"]
        with st.form(f"note_{cid_}", clear_on_submit=True):
            c1, c2 = st.columns([1.2, 2])
            kind_n = c1.selectbox("Loại", I.NOTE_KINDS)
            outcome = c2.selectbox("Kết quả rà soát (chỉ dùng cho loại 'Kết quả rà soát')", ["—"] + I.REVIEW_OUTCOMES)
            text = st.text_area("Nội dung", height=90)
            c1, c2 = st.columns([1, 2])
            verify = c1.checkbox("Đánh dấu cần xác minh")
            refs = c2.multiselect("Căn cứ (mạng con / giao dịch)", related["id"].head(10).tolist() + subject["keys"][:10])
            upload = st.file_uploader("Đính kèm bằng chứng (tối đa 5 MB)", type=None)
            ok = st.form_submit_button("Lưu ghi chú", type="primary", disabled=not can_work)
        if ok:
            try:
                data = upload.getvalue() if upload is not None else None
                if data is not None and len(data) > 5 * 1024 * 1024:
                    raise C.WorkflowError("Tệp vượt 5 MB.")
                nid = svc.add_note(user, cid_, text, kind=kind_n, needs_verification=verify,
                                   outcome=outcome if kind_n == "Kết quả rà soát" and outcome != "—" else None, refs=refs)
                if data is not None:
                    svc.add_evidence(user, cid_, upload.name, data, note_id=nid)
                st.success("Đã lưu vào hồ sơ và nhật ký kiểm toán.")
            except (C.PermissionDenied, C.WorkflowError) as exc:
                st.error(str(exc))
        if not can_work:
            st.caption("Vai trò hiện tại chỉ được xem ghi chú.")
        case = svc.get_case(cid_, user=user)
        notes = case["notes"]
        pending = [n for n in notes if n["needs_verification"] and not n["verified_by"]]
        st.markdown(f"**{len(notes)} ghi chú** · **{len(pending)} mục chờ xác minh** · **{len(case['evidence'])} tệp**")
        if notes:
            st.dataframe(pd.DataFrame([{
                "#": n["note_id"], "Lúc": n["created_at"][:16].replace("T", " "), "Người ghi": C.user_label(svc, n["author_id"]),
                "Loại": n["kind"], "Nội dung": n["text"], "Kết quả": n["outcome"] or "", "Căn cứ": ", ".join(n["refs"]),
                "Xác minh": ("✅ " + C.user_label(svc, n["verified_by"])) if n["verified_by"]
                else ("⏳ chờ" if n["needs_verification"] else "")} for n in notes]), hide_index=True, use_container_width=True)
        for e_ in case["evidence"]:
            st.download_button(f"📎 {e_['name']} ({e_['size']:,} B · sha256 {e_['sha256'][:12]}…)",
                               svc.evidence_content(user, cid_, e_["evidence_id"]), file_name=e_["name"],
                               key=f"dl_{cid_}_{e_['evidence_id']}")
        if pending and can_work:
            with st.form(f"verify_{cid_}"):
                nid = st.selectbox("Mục cần xác minh", [n["note_id"] for n in pending],
                                   format_func=lambda i: f"#{i} · {next(n['text'] for n in pending if n['note_id'] == i)[:80]}")
                res = st.text_input("Kết quả xác minh")
                if st.form_submit_button("Đánh dấu đã xác minh"):
                    try:
                        svc.verify_note(user, cid_, nid, res)
                        st.rerun()
                    except (C.PermissionDenied, C.WorkflowError) as exc:
                        st.error(str(exc))
