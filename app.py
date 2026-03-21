import streamlit as st
import pandas as pd
from datetime import datetime
from pathlib import Path

from models import (
    EmotionState,
    ValueProfile,
    suggest_weights_from_values,
    eisenhower,
    weighted_scoring,
    minimax_regret,
    reversibility_model,
    expected_value,
    premortem_template,
    recommend_from_rank,
    top_sensitivity,
)
from exporter import export_docx, export_pdf
from storage import save_decision, search_decisions, load_decision

ROOT = Path(__file__).resolve().parent
(ROOT / "decisions").mkdir(exist_ok=True)

TASK_MODE = "\u4efb\u52a1\u4f18\u5148\u7ea7\uff08\u56db\u8c61\u9650\uff09"
CHOICE_MODE = "\u9009\u9879\u51b3\u7b56\uff08A/B/C\u2026\uff09"

st.set_page_config(page_title="Zoed Decision Engine v3.1", layout="wide")
st.title("Zoed Decision Engine v3.1")
st.caption("\u4e00\u4e2a\u7528\u4e8e\u4e2a\u4eba\u51b3\u7b56\u68b3\u7406\u3001\u6bd4\u8f83\u548c\u8bb0\u5f55\u7684\u8f7b\u91cf\u5de5\u5177\u3002")
st.info("\u4f7f\u7528\u987a\u5e8f\uff1a\u5148\u5728\u201c\u8f93\u5165\u201d\u9875\u586b\u5199\u4fe1\u606f\uff0c\u518d\u5230\u201c\u6a21\u578b\u9009\u62e9\u201d\u9875\u52fe\u9009\u6a21\u578b\uff0c\u6700\u540e\u5728\u201c\u8f93\u51fa\u4e0e\u5bfc\u51fa\u201d\u9875\u67e5\u770b\u7ed3\u679c\u5e76\u4fdd\u5b58\u3002")

with st.sidebar:
    st.header("\u60c5\u7eea\u72b6\u6001\uff08Assistant\uff09")
    emo = EmotionState(
        st.slider("\u538b\u529b", 1, 10, 5),
        st.slider("\u7cbe\u529b", 1, 10, 6),
        st.slider("\u5fc3\u60c5", 1, 10, 6),
        st.slider("\u4fe1\u5fc3", 1, 10, 5),
        st.slider("\u65f6\u95f4\u538b\u529b", 1, 10, 5),
    ).clamp()
    st.write(f"\u60c5\u7eea\u8d1f\u8377\u6307\u6570\uff1a**{emo.load_index():.2f}**")

    with st.expander("Assistant \u5efa\u8bae\uff08\u53ef\u6298\u53e0\uff09", expanded=False):
        for t in emo.assistant_cards():
            st.write("- " + t)

    st.divider()
    st.header("\u4ef7\u503c\u504f\u597d\uff08\u5efa\u8bae\u6743\u91cd\uff09")
    values = ValueProfile(
        st.slider("\u5065\u5eb7\u4f18\u5148", 0, 10, 7),
        st.slider("\u81ea\u7531\u4f18\u5148", 0, 10, 7),
        st.slider("\u6210\u957f\u4f18\u5148", 0, 10, 7),
        st.slider("\u6536\u5165\u4f18\u5148", 0, 10, 5),
    ).clamp()

mode = st.radio("\u573a\u666f\u5165\u53e3", ["\u5b66\u4e60\u5b89\u6392", "\u804c\u4e1a\u8def\u5f84", "\u65e5\u5e38\u9009\u62e9"], horizontal=True)

tabs = st.tabs(["\u8f93\u5165", "\u6a21\u578b\u9009\u62e9", "\u8f93\u51fa\u4e0e\u5bfc\u51fa", "\u5386\u53f2\u8bb0\u5f55"])
tab_in, tab_model, tab_out, tab_hist = tabs

with tab_in:
    st.subheader("\u8f93\u5165")
    if mode == "\u5b66\u4e60\u5b89\u6392":
        decision_type = st.radio("\u8f93\u5165\u65b9\u5f0f", [TASK_MODE, CHOICE_MODE], horizontal=True)
    elif mode == "\u804c\u4e1a\u8def\u5f84":
        decision_type = st.radio("\u8f93\u5165\u65b9\u5f0f", [CHOICE_MODE, TASK_MODE], horizontal=True)
    else:
        decision_type = st.radio("\u8f93\u5165\u65b9\u5f0f", [TASK_MODE, CHOICE_MODE], horizontal=True)
    st.session_state["decision_type"] = decision_type

    if decision_type == TASK_MODE:
        task = st.text_input("\u4efb\u52a1\u540d\u79f0", value="")
        c1, c2 = st.columns(2)
        importance = c1.slider("\u91cd\u8981\u6027\uff081-10\uff09", 1, 10, 6)
        urgency = c2.slider("\u7d27\u6025\u6027\uff081-10\uff09", 1, 10, 6)
        quadrant, advice = eisenhower(importance, urgency)
        st.info(f"\u7ed3\u679c\uff1a**{quadrant}** - {advice}")
        st.session_state["task_payload"] = dict(
            mode=mode,
            task=task,
            importance=importance,
            urgency=urgency,
            quadrant=quadrant,
            advice=advice,
        )
    else:
        title = st.text_input("\u51b3\u7b56\u6807\u9898", value=f"{mode} - ")
        options = [
            x.strip()
            for x in st.text_area("\u9009\u9879\uff08\u6bcf\u884c\u4e00\u4e2a\uff09", "Option A\nOption B\nOption C").splitlines()
            if x.strip()
        ]

        if mode == "\u5b66\u4e60\u5b89\u6392":
            default_criteria = (
                "Long-term upside\nShort-term cost\nTime fit\nRisk\nInterest alignment\n"
                "Health impact\nReversibility"
            )
        elif mode == "\u804c\u4e1a\u8def\u5f84":
            default_criteria = (
                "Long-term upside\nSkill growth\nIncome potential\nRisk\nFreedom/autonomy\n"
                "Health impact\nNetwork/resources\nReversibility"
            )
        else:
            default_criteria = "Benefit\nCost\nRisk\nTime/effort\nStress impact\nReversibility"
        criteria = [
            x.strip()
            for x in st.text_area("\u8bc4\u4f30\u7ef4\u5ea6\uff08\u6bcf\u884c\u4e00\u4e2a\uff09", default_criteria).splitlines()
            if x.strip()
        ]

        suggested = suggest_weights_from_values(criteria, values)

        st.subheader("\u6743\u91cd\uff08\u53ef\u8c03\u6574\uff09")
        weights = {}
        cols = st.columns(min(3, len(criteria)) if criteria else 1)
        for i, c in enumerate(criteria):
            with cols[i % len(cols)]:
                weights[c] = st.number_input(
                    f"Weight: {c}",
                    min_value=0.0,
                    value=float(suggested.get(c, 1.0)),
                    step=0.5,
                )

        st.subheader("\u6253\u5206\uff080-10\uff09")
        score_table = pd.DataFrame(index=options, columns=criteria)
        for o in options:
            st.markdown(f"**{o}**")
            row_cols = st.columns(min(3, len(criteria)) if criteria else 1)
            for j, c in enumerate(criteria):
                with row_cols[j % len(row_cols)]:
                    score_table.loc[o, c] = st.slider(f"{c}", 0, 10, 5, key=f"s_{mode}_{o}_{c}")

        st.subheader("\u53ef\u9006\u6027\uff08\u8bd5\u9519\uff09")
        reversible, cost_to_reverse = {}, {}
        for o in options:
            r1, r2 = st.columns([1, 1])
            reversible[o] = r1.checkbox(f"{o} \u53ef\u9006\uff1f", value=True, key=f"rev_{mode}_{o}")
            cost_to_reverse[o] = r2.number_input(
                f"{o} \u53cd\u6094\u6210\u672c\uff080-100\uff09",
                0.0,
                100.0,
                10.0,
                5.0,
                key=f"cost_{mode}_{o}",
            )

        st.session_state["choice_payload"] = dict(
            mode=mode,
            title=title,
            options=options,
            criteria=criteria,
            weights=weights,
            score_table=score_table,
            reversible=reversible,
            cost_to_reverse=cost_to_reverse,
        )

with tab_model:
    st.subheader("\u6a21\u578b\u9009\u62e9")
    decision_type = st.session_state.get("decision_type", TASK_MODE)
    if decision_type == TASK_MODE:
        st.success("\u4efb\u52a1\u6a21\u5f0f\u53ea\u4f7f\u7528\u56db\u8c61\u9650\uff1b\u5982\u679c\u8981\u591a\u6a21\u578b\u6bd4\u8f83\uff0c\u8bf7\u5207\u6362\u5230\u201c\u9009\u9879\u51b3\u7b56\u201d\u3002")
    else:
        high_load = emo.load_index() >= 0.65
        st.caption("\u63d0\u793a\uff1a\u60c5\u7eea\u8d1f\u8377\u8f83\u9ad8\u65f6\uff0c\u4f18\u5148\u52fe\u9009\u201c\u53ef\u9006\u6027\u201d\u548c\u201c\u6700\u5c0f\u540e\u6094\u201d\u3002")
        use_mcda = st.checkbox("\u52a0\u6743\u8bc4\u5206\uff08MCDA\uff09", value=True)
        use_regret = st.checkbox("\u6700\u5c0f\u540e\u6094\uff08Minimax Regret\uff09", value=True)
        use_rev = st.checkbox("\u53ef\u9006\u6027\uff08Reversibility\uff09", value=True)
        use_ev = st.checkbox("\u671f\u671b\u503c\uff08EV\uff09", value=False)
        use_premortem = st.checkbox("\u53cd\u601d\u533a\uff08Premortem\uff0c\u53ef\u6298\u53e0\uff09", value=True if high_load else True)

        st.session_state["model_flags"] = dict(
            mcda=use_mcda,
            regret=use_regret,
            rev=use_rev,
            ev=use_ev,
            premortem=use_premortem,
        )

        payload = st.session_state.get("choice_payload", {})
        criteria = payload.get("criteria", [])

        if use_regret and criteria:
            st.markdown("### Regret\uff1a\u54ea\u4e9b\u7ef4\u5ea6\u8d8a\u4f4e\u8d8a\u597d\uff1f")
            direction = {}
            for c in criteria:
                direction[c] = st.selectbox(
                    f"{c} \u65b9\u5411",
                    ["max\uff08\u8d8a\u9ad8\u8d8a\u597d\uff09", "min\uff08\u8d8a\u4f4e\u8d8a\u597d\uff09"],
                    index=0,
                    key=f"dir_{mode}_{c}",
                )
            st.session_state["direction"] = {
                k: ("min" if v.startswith("min") else "max") for k, v in direction.items()
            }

        if use_ev:
            st.markdown("### EV\uff1a\u573a\u666f\u548c\u6982\u7387\uff08\u4f1a\u81ea\u52a8\u5f52\u4e00\u5316\uff09")
            outcomes = [
                x.strip()
                for x in st.text_area("\u573a\u666f\uff08\u6bcf\u884c\u4e00\u4e2a\uff09", "Best case\nBase case\nWorst case").splitlines()
                if x.strip()
            ]
            probs = {}
            cols = st.columns(min(3, len(outcomes)) if outcomes else 1)
            for i, o in enumerate(outcomes):
                with cols[i % len(cols)]:
                    probs[o] = st.number_input(
                        f"Probability: {o}",
                        min_value=0.0,
                        value=1.0,
                        step=0.1,
                        key=f"p_{mode}_{o}",
                    )
            st.session_state["outcomes"] = outcomes
            st.session_state["probs"] = probs

            st.markdown("#### \u6bcf\u4e2a\u9009\u9879\u5728\u6bcf\u4e2a\u573a\u666f\u4e0b\u7684\u6536\u76ca\uff08-100 \u5230 100\uff09")
            options = payload.get("options", [])
            payoff = {}
            for opt in options:
                payoff[opt] = {}
                for outc in outcomes:
                    payoff[opt][outc] = st.number_input(
                        f"{opt} - {outc}",
                        value=50.0,
                        step=5.0,
                        key=f"pay_{mode}_{opt}_{outc}",
                    )
            st.session_state["payoff"] = payoff

with tab_out:
    st.subheader("\u8f93\u51fa\u4e0e\u5bfc\u51fa")
    decision_type = st.session_state.get("decision_type", TASK_MODE)

    sections = [(
        "Snapshot",
        [
            f"Mode: {mode}",
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"Emotion load index: {emo.load_index():.2f}",
            f"Values: health={values.health}, freedom={values.freedom}, growth={values.growth}, income={values.income}",
        ],
    )]

    with st.expander("Assistant \u89e3\u91ca\uff08\u53ef\u6298\u53e0\uff09", expanded=False):
        for t in emo.assistant_cards():
            st.write("- " + t)

    if decision_type == TASK_MODE:
        tp = st.session_state.get("task_payload", {})
        title = f"Task - {tp.get('task', '')}".strip() or "Task Report"
        recommendation = f"{tp.get('quadrant', '')} - {tp.get('advice', '')}"
        next_actions = [
            "\u628a\u4efb\u52a1\u62c6\u6210 25 \u5206\u949f\u7684\u5c0f\u5757\u3002",
            "\u5199\u4e0b\u5b8c\u6210\u5b9a\u4e49\u3002",
            "\u5982\u679c\u8981\u5b89\u6392\u6267\u884c\uff0c\u8bf7\u660e\u786e\u5f00\u59cb\u65f6\u95f4\u3002",
        ]
        exit_triggers = [
            "\u5982\u679c\u963b\u529b\u6301\u7eed\u8d85\u8fc7 2 \u5929\uff0c\u5c31\u7ee7\u7eed\u62c6\u5c0f\u3001\u964d\u6807\u51c6\uff0c\u6216\u66f4\u6362\u7b56\u7565\u3002",
        ]
        sections += [
            ("Recommendation", [recommendation]),
            ("Next action (24-72h)", next_actions),
            ("Exit triggers", exit_triggers),
        ]

        st.success(recommendation)
        c1, c2 = st.columns(2)
        c1.download_button("\u4e0b\u8f7d DOCX\uff08WPS \u53ef\u7f16\u8f91\uff09", data=export_docx(title, sections), file_name="decision_report.docx")
        c2.download_button("\u4e0b\u8f7d PDF", data=export_pdf(title, sections), file_name="decision_report.pdf")
    else:
        payload = st.session_state.get("choice_payload", {})
        flags = st.session_state.get("model_flags", {})
        direction = st.session_state.get("direction", {c: "max" for c in payload.get("criteria", [])})

        title = payload.get("title", "Decision Report")
        options = payload.get("options", [])
        criteria = payload.get("criteria", [])
        weights = payload.get("weights", {})
        score_table = payload.get("score_table", pd.DataFrame())

        scores = {}
        if isinstance(score_table, pd.DataFrame) and not score_table.empty:
            for o in options:
                scores[o] = {}
                for c in criteria:
                    scores[o][c] = float(score_table.loc[o, c])

        results = []
        winners = []

        if flags.get("mcda"):
            mcda = weighted_scoring(options, criteria, weights, scores)
            best, rank = recommend_from_rank(mcda, True)
            winners.append(best)
            results.append(("MCDA", "\u9ad8\u5206\u66f4\u4f18", rank, best))
        if flags.get("regret"):
            reg = minimax_regret(options, criteria, direction, scores)
            best, rank = recommend_from_rank(reg, False)
            winners.append(best)
            results.append(("Minimax Regret", "\u4f4e\u5206\u66f4\u4f18", rank, best))
        if flags.get("rev"):
            rev = reversibility_model(options, payload.get("reversible", {}), payload.get("cost_to_reverse", {}), emo)
            best, rank = recommend_from_rank(rev, True)
            winners.append(best)
            results.append(("Reversibility", "\u9ad8\u5206\u66f4\u4f18", rank, best))
        if flags.get("ev"):
            ev = expected_value(
                options,
                st.session_state.get("outcomes", []),
                st.session_state.get("probs", {}),
                st.session_state.get("payoff", {}),
            )
            best, rank = recommend_from_rank(ev, True)
            winners.append(best)
            results.append(("Expected Value", "\u9ad8\u5206\u66f4\u4f18", rank, best))

        if winners:
            top = max(set(winners), key=winners.count)
            if winners.count(top) >= max(2, len(winners)):
                recommendation = f"\u591a\u4e2a\u6a21\u578b\u4e00\u81f4\u6307\u5411\uff1a{top}"
            else:
                recommendation = f"\u6a21\u578b\u7ed3\u679c\u6709\u5206\u6b67\uff1a{', '.join(winners)}\u3002\u5efa\u8bae\u5148\u505a\u6700\u5c0f\u8bd5\u9a8c\uff0c\u518d\u51b3\u5b9a\u3002"
        else:
            recommendation = "\u8bf7\u5148\u5728\u201c\u6a21\u578b\u9009\u62e9\u201d\u9875\u52fe\u9009\u81f3\u5c11\u4e00\u4e2a\u6a21\u578b\u3002"

        next_actions = [
            "\u505a\u4e00\u4e2a 24-72 \u5c0f\u65f6\u7684\u5c0f\u5b9e\u9a8c\uff0c\u7528\u6700\u5c0f\u6295\u5165\u6362\u53d6\u6700\u5927\u4fe1\u606f\u3002",
            "\u5199\u4e0b 3 \u4e2a\u89c2\u5bdf\u6307\u6807\uff1a\u4ec0\u4e48\u7b97\u53d8\u597d\u3001\u53d8\u5dee\u3001\u6ca1\u53d8\u5316\u3002",
            "\u5982\u679c\u9700\u8981\u5916\u90e8\u610f\u89c1\uff0c\u627e\u4e00\u4f4d\u53ef\u4fe1\u7684\u4eba\u505a 15 \u5206\u949f\u4ea4\u6d41\u3002",
        ]
        exit_triggers = [
            "72 \u5c0f\u65f6\u540e\u5173\u952e\u6307\u6807\u6ca1\u6709\u6539\u5584\uff0c\u5c31\u5207\u6362\u5907\u9009\u65b9\u6848\u3002",
            "\u5982\u679c\u538b\u529b\u6216\u7cbe\u529b\u660e\u663e\u6076\u5316\uff0c\u5148\u6682\u505c\u5927\u51b3\u7b56\uff0c\u6062\u590d\u72b6\u6001\u540e\u518d\u8bc4\u4f30\u3002",
        ]

        rationale = ["\u4e00\u81f4\u65f6\u63a8\u8fdb\uff1b\u51b2\u7a81\u65f6\u4fdd\u5b88\u8bd5\u9519\uff0c\u5c24\u5176\u662f\u5728\u60c5\u7eea\u8d1f\u8377\u8f83\u9ad8\u65f6\u3002"]
        if results:
            _, _, rank0, best0 = results[0]
            runner = rank0[1][0] if len(rank0) > 1 else ""
            sens = top_sensitivity(criteria, weights, scores, best0, runner)
            if sens:
                rationale.append("\u5bf9\u7ed3\u679c\u6700\u654f\u611f\u7684\u7ef4\u5ea6\uff1a" + "\u3001".join(sens))

        sections += [
            ("Input", [f"Title: {title}", f"Options: {', '.join(options)}", f"Criteria: {', '.join(criteria)}"]),
            ("Recommendation", [recommendation]),
            ("Rationale", rationale),
            ("Next action (24-72h)", next_actions),
            ("Exit triggers", exit_triggers),
        ]

        st.success(recommendation)
        st.markdown("### \u6a21\u578b\u8f93\u51fa\uff08\u53ef\u6298\u53e0\uff09")
        for name, order, rank, best in results:
            with st.expander(f"{name}\uff08{order}\uff09", expanded=True):
                st.write("\u63a8\u8350\uff1a", best)
                st.write("\u6392\u540d\uff1a" + " | ".join([f"{o}:{v:.2f}" for o, v in rank]))

        if flags.get("premortem"):
            with st.expander("Reflection / Premortem\uff08\u53ef\u6298\u53e0\uff09", expanded=False):
                for q in premortem_template():
                    st.write("- " + q)
            sections.append(("Premortem", premortem_template()))

        if isinstance(score_table, pd.DataFrame) and not score_table.empty:
            st.markdown("### \u8bc4\u5206\u8868")
            st.dataframe(score_table)

        st.divider()
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("\u4fdd\u5b58\u5230\u51b3\u7b56\u65e5\u5fd7", type="primary"):
                path = save_decision(
                    ROOT,
                    dict(
                        title=title,
                        mode=mode,
                        decision_type=decision_type,
                        emotion=emo,
                        values=values,
                        input=payload,
                        output_sections=sections,
                    ),
                )
                st.success(f"\u5df2\u4fdd\u5b58\uff1a{path.name}\uff08\u53ef\u5728\u201c\u5386\u53f2\u8bb0\u5f55\u201d\u4e2d\u67e5\u770b\uff09")
        with c2:
            st.caption("\u5bfc\u51fa\u6309\u94ae\u5728\u4e0b\u65b9\u3002\u5386\u53f2\u8bb0\u5f55\u9ed8\u8ba4\u4fdd\u5b58\u5728\u672c\u5730 decisions \u6587\u4ef6\u5939\u3002")

        d1, d2 = st.columns(2)
        d1.download_button("\u4e0b\u8f7d DOCX\uff08WPS \u53ef\u7f16\u8f91\uff09", data=export_docx(title, sections), file_name="decision_report.docx")
        d2.download_button("\u4e0b\u8f7d PDF", data=export_pdf(title, sections), file_name="decision_report.pdf")

with tab_hist:
    st.subheader("\u5386\u53f2\u8bb0\u5f55")
    st.caption("\u8fd9\u91cc\u663e\u793a\u672c\u5730 decisions \u6587\u4ef6\u5939\u4e2d\u7684\u4fdd\u5b58\u8bb0\u5f55\u3002")
    q = st.text_input("\u641c\u7d22\u5173\u952e\u8bcd", value="")
    files = search_decisions(ROOT, q)
    st.caption(f"\u5171 {len(files)} \u6761\u8bb0\u5f55")

    if files:
        sel = st.selectbox("\u9009\u62e9\u4e00\u6761\u6253\u5f00", [p.name for p in files])
        data = load_decision(ROOT / "decisions" / sel)
        st.markdown(f"### {data.get('title', '(no title)')}")
        st.caption(f"Saved at: {data.get('_saved_at', '')} | Mode: {data.get('mode', '')}")
        if st.button("\u663e\u793a\u62a5\u544a\u5185\u5bb9"):
            for heading, lines in data.get("output_sections", []):
                with st.expander(heading, expanded=False):
                    for line in lines:
                        st.write("- " + str(line))
    else:
        st.info("\u8fd8\u6ca1\u6709\u65e5\u5fd7\u3002\u53bb\u201c\u8f93\u51fa\u4e0e\u5bfc\u51fa\u201d\u9875\u4fdd\u5b58\u4e00\u6b21\u5373\u53ef\u3002")
