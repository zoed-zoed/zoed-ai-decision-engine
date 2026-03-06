\
import streamlit as st
import pandas as pd
from datetime import datetime
from pathlib import Path

from models import (
    EmotionState, ValueProfile, suggest_weights_from_values,
    eisenhower, weighted_scoring, minimax_regret, reversibility_model, expected_value,
    premortem_template, recommend_from_rank, top_sensitivity
)
from exporter import export_docx, export_pdf
from storage import save_decision, search_decisions, load_decision

ROOT = Path(__file__).resolve().parent
(ROOT/"decisions").mkdir(exist_ok=True)

st.set_page_config(page_title="Zoed Decision Engine v3.1", layout="wide")
st.title("Zoed Decision Engine v3.1")
st.caption("v1 的清爽流程 + v3 的决策助手能力（卡片式，不打扰主线）")

# ---------- Sidebar (kept simple) ----------
with st.sidebar:
    st.header("情绪状态（Assistant）")
    emo = EmotionState(
        st.slider("压力", 1, 10, 5),
        st.slider("精力", 1, 10, 6),
        st.slider("心情", 1, 10, 6),
        st.slider("信心", 1, 10, 5),
        st.slider("时间压力", 1, 10, 5),
    ).clamp()
    st.write(f"情绪负荷指数：**{emo.load_index():.2f}**")

    with st.expander("Assistant 建议（可折叠）", expanded=False):
        for t in emo.assistant_cards():
            st.write("• " + t)

    st.divider()
    st.header("价值观（建议权重）")
    values = ValueProfile(
        st.slider("健康优先", 0, 10, 7),
        st.slider("自由优先", 0, 10, 7),
        st.slider("成长优先", 0, 10, 7),
        st.slider("收入优先", 0, 10, 5),
    ).clamp()

mode = st.radio("场景入口", ["学习安排", "职业路径", "日常选择"], horizontal=True)

tabs = st.tabs(["输入", "模型选择", "输出 & 导出", "历史记录"])
tab_in, tab_model, tab_out, tab_hist = tabs

# ---------- Input tab ----------
with tab_in:
    st.subheader("输入")
    if mode == "学习安排":
        decision_type = st.radio("输入方式", ["任务优先级（四象限）", "选项决策（A/B/C…）"], horizontal=True)
    elif mode == "职业路径":
        decision_type = st.radio("输入方式", ["选项决策（A/B/C…）", "任务优先级（四象限）"], horizontal=True)
    else:
        decision_type = st.radio("输入方式", ["任务优先级（四象限）", "选项决策（A/B/C…）"], horizontal=True)
    st.session_state["decision_type"] = decision_type

    if decision_type == "任务优先级（四象限）":
        task = st.text_input("任务名称", value="")
        c1, c2 = st.columns(2)
        importance = c1.slider("重要性（1-10）", 1, 10, 6)
        urgency = c2.slider("紧急性（1-10）", 1, 10, 6)
        quadrant, advice = eisenhower(importance, urgency)
        st.info(f"结果：**{quadrant}** — {advice}")
        st.session_state["task_payload"] = dict(mode=mode, task=task, importance=importance, urgency=urgency, quadrant=quadrant, advice=advice)
    else:
        title = st.text_input("决策标题", value=f"{mode} - ")
        options = [x.strip() for x in st.text_area("选项（每行一个）", "Option A\nOption B\nOption C").splitlines() if x.strip()]

        if mode == "学习安排":
            default_criteria = "Long-term upside\nShort-term cost\nTime fit\nRisk\nInterest alignment\nHealth impact\nReversibility"
        elif mode == "职业路径":
            default_criteria = "Long-term upside\nSkill growth\nIncome potential\nRisk\nFreedom/autonomy\nHealth impact\nNetwork/resources\nReversibility"
        else:
            default_criteria = "Benefit\nCost\nRisk\nTime/effort\nStress impact\nReversibility"
        criteria = [x.strip() for x in st.text_area("评价维度（每行一个）", default_criteria).splitlines() if x.strip()]

        suggested = suggest_weights_from_values(criteria, values)

        st.subheader("权重（可改）")
        weights = {}
        cols = st.columns(min(3, len(criteria)) if criteria else 1)
        for i, c in enumerate(criteria):
            with cols[i % len(cols)]:
                weights[c] = st.number_input(f"Weight: {c}", min_value=0.0, value=float(suggested.get(c, 1.0)), step=0.5)

        st.subheader("打分（0-10）")
        score_table = pd.DataFrame(index=options, columns=criteria)
        for o in options:
            st.markdown(f"**{o}**")
            row_cols = st.columns(min(3, len(criteria)) if criteria else 1)
            for j, c in enumerate(criteria):
                with row_cols[j % len(row_cols)]:
                    score_table.loc[o, c] = st.slider(f"{c}", 0, 10, 5, key=f"s_{mode}_{o}_{c}")

        st.subheader("可逆性（试错）")
        reversible, cost_to_reverse = {}, {}
        for o in options:
            r1, r2 = st.columns([1,1])
            reversible[o] = r1.checkbox(f"{o} 可逆？", value=True, key=f"rev_{mode}_{o}")
            cost_to_reverse[o] = r2.number_input(f"{o} 反悔成本（0-100）", 0.0, 100.0, 10.0, 5.0, key=f"cost_{mode}_{o}")

        st.session_state["choice_payload"] = dict(
            mode=mode, title=title, options=options, criteria=criteria,
            weights=weights, score_table=score_table,
            reversible=reversible, cost_to_reverse=cost_to_reverse
        )

# ---------- Model tab ----------
with tab_model:
    st.subheader("模型选择")
    decision_type = st.session_state.get("decision_type", "任务优先级（四象限）")
    if decision_type == "任务优先级（四象限）":
        st.success("任务模式只用四象限；如果要多模型比较，切到“选项决策”。")
    else:
        high_load = emo.load_index() >= 0.65
        st.caption("提示：情绪负荷高时，优先勾选【可逆性】和【最小后悔】。")
        use_mcda = st.checkbox("加权评分（MCDA）", value=True)
        use_regret = st.checkbox("最小后悔（Minimax Regret）", value=True)
        use_rev = st.checkbox("可逆性（Reversibility）", value=True)
        use_ev = st.checkbox("期望值（EV）", value=False)
        use_premortem = st.checkbox("反思区：Premortem（可折叠）", value=True if high_load else True)

        st.session_state["model_flags"] = dict(mcda=use_mcda, regret=use_regret, rev=use_rev, ev=use_ev, premortem=use_premortem)

        payload = st.session_state.get("choice_payload", {})
        criteria = payload.get("criteria", [])

        if use_regret and criteria:
            st.markdown("### Regret：哪些维度越低越好？")
            direction = {}
            for c in criteria:
                direction[c] = st.selectbox(f"{c} 方向", ["max（越高越好）", "min（越低越好）"], index=0, key=f"dir_{mode}_{c}")
            st.session_state["direction"] = {k: ("min" if v.startswith("min") else "max") for k, v in direction.items()}

        if use_ev:
            st.markdown("### EV：场景和概率（会自动归一化）")
            outcomes = [x.strip() for x in st.text_area("场景（每行一个）", "Best case\nBase case\nWorst case").splitlines() if x.strip()]
            probs = {}
            cols = st.columns(min(3, len(outcomes)) if outcomes else 1)
            for i, o in enumerate(outcomes):
                with cols[i % len(cols)]:
                    probs[o] = st.number_input(f"Probability: {o}", min_value=0.0, value=1.0, step=0.1, key=f"p_{mode}_{o}")
            st.session_state["outcomes"] = outcomes
            st.session_state["probs"] = probs

            st.markdown("#### 每个选项在每个场景下收益（0-100）")
            options = payload.get("options", [])
            payoff = {}
            for opt in options:
                payoff[opt] = {}
                for outc in outcomes:
                    payoff[opt][outc] = st.number_input(f"{opt} — {outc}", value=50.0, step=5.0, key=f"pay_{mode}_{opt}_{outc}")
            st.session_state["payoff"] = payoff

# ---------- Output tab ----------
with tab_out:
    st.subheader("输出 & 导出")
    decision_type = st.session_state.get("decision_type", "任务优先级（四象限）")

    sections = []
    sections.append(("Snapshot", [
        f"Mode: {mode}",
        f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Emotion load index: {emo.load_index():.2f}",
        f"Values: health={values.health}, freedom={values.freedom}, growth={values.growth}, income={values.income}",
    ]))

    # Assistant cards in output (optional, folded)
    with st.expander("Assistant 解释（可折叠）", expanded=False):
        for t in emo.assistant_cards():
            st.write("• " + t)

    if decision_type == "任务优先级（四象限）":
        tp = st.session_state.get("task_payload", {})
        title = f"Task - {tp.get('task','')}".strip() or "Task Report"
        recommendation = f"{tp.get('quadrant','')} — {tp.get('advice','')}"
        next_actions = ["把任务拆成 25 分钟块", "写下完成定义", "若Schedule：立刻定开始时间"]
        exit_triggers = ["如果阻力持续>2天：拆更小/降标准/换策略"]
        sections += [("Recommendation", [recommendation]), ("Next action (24–72h)", next_actions), ("Exit triggers", exit_triggers)]

        st.success(recommendation)
        c1, c2 = st.columns(2)
        c1.download_button("下载 DOCX（WPS可编辑）", data=export_docx(title, sections), file_name="decision_report.docx")
        c2.download_button("下载 PDF", data=export_pdf(title, sections), file_name="decision_report.pdf")

    else:
        payload = st.session_state.get("choice_payload", {})
        flags = st.session_state.get("model_flags", {})
        direction = st.session_state.get("direction", {c:"max" for c in payload.get("criteria", [])})

        title = payload.get("title", "Decision Report")
        options = payload.get("options", [])
        criteria = payload.get("criteria", [])
        weights = payload.get("weights", {})
        score_table = payload.get("score_table", pd.DataFrame())

        # nested score dict
        scores = {}
        if isinstance(score_table, pd.DataFrame) and (not score_table.empty):
            for o in options:
                scores[o] = {}
                for c in criteria:
                    scores[o][c] = float(score_table.loc[o, c])

        results = []
        winners = []

        if flags.get("mcda"):
            mcda = weighted_scoring(options, criteria, weights, scores)
            best, rank = recommend_from_rank(mcda, True)
            winners.append(best); results.append(("MCDA", "高→低", rank, best))
        if flags.get("regret"):
            reg = minimax_regret(options, criteria, direction, scores)
            best, rank = recommend_from_rank(reg, False)
            winners.append(best); results.append(("Minimax Regret", "低→高", rank, best))
        if flags.get("rev"):
            rev = reversibility_model(options, payload.get("reversible", {}), payload.get("cost_to_reverse", {}), emo)
            best, rank = recommend_from_rank(rev, True)
            winners.append(best); results.append(("Reversibility", "高→低", rank, best))
        if flags.get("ev"):
            ev = expected_value(options, st.session_state.get("outcomes", []), st.session_state.get("probs", {}), st.session_state.get("payoff", {}))
            best, rank = recommend_from_rank(ev, True)
            winners.append(best); results.append(("Expected Value", "高→低", rank, best))

        # Synthesis
        if winners:
            top = max(set(winners), key=winners.count)
            if winners.count(top) >= max(2, len(winners)):
                recommendation = f"多个模型一致指向：{top}"
            else:
                recommendation = f"模型分歧：{', '.join(winners)}（建议：可逆+最小后悔 + 24–72h 小实验）"
        else:
            recommendation = "请先在“模型选择”页勾选模型。"

        # Next actions / triggers (assistant-style)
        next_actions = [
            "做一个 24–72h 小实验（最小投入获取最大信息）",
            "写下 3 个衡量指标：什么算变好/变差/没变化",
            "需要外部意见就约一个 15 分钟咨询（老师/同学/前辈）",
        ]
        exit_triggers = [
            "72h 后关键指标无改善 → 切换备选",
            "压力/精力显著恶化 → 暂停大决定，先恢复状态再评估",
        ]

        rationale = ["一致→推进；冲突→保守+试错（尤其在情绪负荷高时）。"]
        if results:
            _, _, rank0, best0 = results[0]
            runner = rank0[1][0] if len(rank0) > 1 else ""
            sens = top_sensitivity(criteria, weights, scores, best0, runner)
            if sens:
                rationale.append("对结果最敏感的维度：" + "；".join(sens))

        sections += [
            ("Input", [f"Title: {title}", f"Options: {', '.join(options)}", f"Criteria: {', '.join(criteria)}"]),
            ("Recommendation", [recommendation]),
            ("Rationale", rationale),
            ("Next action (24–72h)", next_actions),
            ("Exit triggers", exit_triggers),
        ]

        st.success(recommendation)

        st.markdown("### 模型输出（可折叠）")
        for name, order, rank, best in results:
            with st.expander(f"{name}（{order}）", expanded=True):
                st.write("• 推荐：", best)
                st.write("• 排名： " + " | ".join([f"{o}:{v:.2f}" for o, v in rank]))

        if flags.get("premortem"):
            with st.expander("Reflection / Premortem（可折叠）", expanded=False):
                for q in premortem_template():
                    st.write("• " + q)
            sections.append(("Premortem", premortem_template()))

        if isinstance(score_table, pd.DataFrame) and not score_table.empty:
            st.markdown("### 评分表")
            st.dataframe(score_table)

        st.divider()
        c1, c2 = st.columns([1,1])
        with c1:
            if st.button("保存到决策日志", type="primary"):
                path = save_decision(ROOT, dict(
                    title=title, mode=mode, decision_type=decision_type,
                    emotion=emo, values=values, input=payload, output_sections=sections
                ))
                st.success(f"已保存：{path.name}（去“历史记录”查看）")
        with c2:
            st.caption("导出在右侧按钮（DOCX/PDF）。")

        d1, d2 = st.columns(2)
        d1.download_button("下载 DOCX（WPS可编辑）", data=export_docx(title, sections), file_name="decision_report.docx")
        d2.download_button("下载 PDF", data=export_pdf(title, sections), file_name="decision_report.pdf")

# ---------- History tab ----------
with tab_hist:
    st.subheader("历史记录")
    q = st.text_input("搜索关键词", value="")
    files = search_decisions(ROOT, q)
    st.caption(f"共 {len(files)} 条（decisions/）")

    if files:
        sel = st.selectbox("选择一条打开", [p.name for p in files])
        data = load_decision(ROOT / "decisions" / sel)
        st.markdown(f"### {data.get('title','(no title)')}")
        st.caption(f"Saved at: {data.get('_saved_at','')} | Mode: {data.get('mode','')}")
        if st.button("显示报告内容"):
            for heading, lines in data.get("output_sections", []):
                with st.expander(heading, expanded=False):
                    for line in lines:
                        st.write("• " + str(line))
    else:
        st.info("还没有日志。去“输出 & 导出”页保存一次即可。")
