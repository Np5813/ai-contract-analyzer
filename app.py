from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st
from pathlib import Path

from dotenv import load_dotenv

from src.dataset_loader import dataset_stats
from src.llm_agent import analyze_contract, provider_status
from src.ocr_engine import TextExtractionError, clean_text, extract_text_from_upload
from src.vector_store import vector_db_stats


# โหลดค่า API key และ model name จากไฟล์ .env เช่น OPENAI_API_KEY หรือ GEMINI_API_KEY
load_dotenv(Path(__file__).resolve().parent / ".env")


# ตั้งค่าหน้าเว็บ Streamlit หลัก
st.set_page_config(
    page_title="AI Contract Risk Analyzer",
    layout="wide",
)


# สีที่ใช้แสดงระดับความเสี่ยงในหน้าเว็บ
RISK_COLORS = {
    "High": "#dc2626",
    "Medium": "#d97706",
    "Low": "#16a34a",
}

RISK_ORDER = ["High", "Medium", "Low"]
RISK_WEIGHT = {"High": 3, "Medium": 2, "Low": 1}
CATEGORY_COLORS = [
    "#2563eb",
    "#7c3aed",
    "#0891b2",
    "#4f46e5",
    "#9333ea",
    "#0f766e",
    "#be123c",
    "#64748b",
]


def risk_badge(level: str) -> str:
    """สร้าง badge สีสำหรับแสดงระดับ Low / Medium / High."""
    color = RISK_COLORS.get(level, "#475569")
    return (
        f"<span style='background:{color};color:white;padding:0.25rem 0.55rem;"
        f"border-radius:0.4rem;font-weight:700'>{level}</span>"
    )


def render_finding(index: int, finding) -> None:
    """แสดงผล clause ที่เสี่ยงหนึ่งรายการ พร้อมคำอธิบายและข้อเสนอแนะ."""
    with st.container(border=True):
        left, right = st.columns([0.72, 0.28])
        with left:
            st.markdown(f"#### {index}. {finding.category}")
            st.markdown(risk_badge(finding.risk_level), unsafe_allow_html=True)
            st.write(finding.explanation)
            st.info(f"ข้อเสนอแนะ: {finding.suggestion}")
        with right:
            st.metric("Confidence", f"{finding.confidence:.0%}")
        st.caption("Clause ที่พบ")
        st.write(finding.clause)


def findings_to_dataframe(findings) -> pd.DataFrame:
    """แปลง findings เป็นตารางสำหรับ dashboard และ visualization."""
    rows = [
        {
            "Risk": finding.risk_level,
            "Category": finding.category,
            "Confidence": finding.confidence,
            "Suggestion": finding.suggestion,
            "Clause": finding.clause,
        }
        for finding in findings
    ]
    return pd.DataFrame(rows)


def calculate_risk_score(findings) -> int:
    """คำนวณคะแนนความเสี่ยง 0-100 จากจำนวนและระดับของ findings."""
    if not findings:
        return 0
    score = sum(RISK_WEIGHT.get(finding.risk_level, 1) for finding in findings)
    max_score = len(findings) * max(RISK_WEIGHT.values())
    return round((score / max_score) * 100)


def decision_message(overall_risk: str, high_count: int, medium_count: int) -> tuple[str, str]:
    """สร้างคำแนะนำสั้น ๆ เพื่อช่วยผู้ใช้ตัดสินใจหลังเห็น dashboard."""
    if overall_risk == "High" or high_count:
        return (
            "ควรตรวจละเอียดก่อนลงนาม",
            "พบประเด็นระดับ High ควรให้ผู้เชี่ยวชาญกฎหมายหรือผู้เกี่ยวข้องตรวจ clause เหล่านี้ก่อนตัดสินใจ",
        )
    if overall_risk == "Medium" or medium_count:
        return (
            "ควรทบทวนเงื่อนไขสำคัญ",
            "ยังไม่มีสัญญาณเสี่ยงสูงเด่นชัด แต่ควรตรวจหมวดที่พบ Medium และต่อรองถ้อยคำหากจำเป็น",
        )
    return (
        "ความเสี่ยงเบื้องต้นต่ำ",
        "ไม่พบ clause เสี่ยงเด่นจาก taxonomy ปัจจุบัน แต่ยังควรอ่านสัญญาทั้งฉบับก่อนลงนาม",
    )


def render_dashboard(result) -> None:
    """แสดง dashboard สรุปภาพรวมเพื่อให้ผู้ใช้เข้าใจและตัดสินใจเร็วขึ้น."""
    df = findings_to_dataframe(result.findings)
    risk_counts = {level: 0 for level in RISK_ORDER}
    if not df.empty:
        risk_counts.update(df["Risk"].value_counts().to_dict())

    high_count = risk_counts["High"]
    medium_count = risk_counts["Medium"]
    low_count = risk_counts["Low"]
    risk_score = calculate_risk_score(result.findings)
    decision_title, decision_detail = decision_message(result.overall_risk, high_count, medium_count)

    st.subheader("Decision Dashboard")
    st.info(f"**{decision_title}**  \n{decision_detail}")

    overview_cols = st.columns(4)
    overview_cols[0].metric("Overall Risk", result.overall_risk)
    overview_cols[1].metric("Risk Score", f"{risk_score}/100")
    overview_cols[2].metric("Risk Findings", len(result.findings))
    overview_cols[3].metric("Clauses Checked", result.total_clauses)

    risk_cols = st.columns(3)
    risk_cols[0].metric("High", high_count)
    risk_cols[1].metric("Medium", medium_count)
    risk_cols[2].metric("Low", low_count)

    st.progress(risk_score / 100, text=f"Risk score: {risk_score}/100")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown("#### Risk Level Distribution")
        risk_df = pd.DataFrame(
            {"Risk Level": list(risk_counts.keys()), "Count": list(risk_counts.values())}
        )
        risk_chart = (
            alt.Chart(risk_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Risk Level:N", sort=RISK_ORDER, title="Risk Level"),
                y=alt.Y("Count:Q", title="Count"),
                color=alt.Color(
                    "Risk Level:N",
                    scale=alt.Scale(
                        domain=RISK_ORDER,
                        range=[RISK_COLORS["High"], RISK_COLORS["Medium"], RISK_COLORS["Low"]],
                    ),
                    legend=alt.Legend(title="Risk Level"),
                ),
                tooltip=["Risk Level", "Count"],
            )
            .properties(height=300)
        )
        st.altair_chart(risk_chart, use_container_width=True)

    with chart_right:
        st.markdown("#### Risk Categories")
        if df.empty:
            st.success("No risky categories detected.")
        else:
            category_df = df["Category"].value_counts().rename_axis("Category").reset_index(name="Count")
            category_chart = (
                alt.Chart(category_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Category:N", sort="-y", title="Category", axis=alt.Axis(labelAngle=-35)),
                    y=alt.Y("Count:Q", title="Count"),
                    color=alt.Color(
                        "Category:N",
                        scale=alt.Scale(range=CATEGORY_COLORS),
                        legend=alt.Legend(title="Category"),
                    ),
                    tooltip=["Category", "Count"],
                )
                .properties(height=300)
            )
            st.altair_chart(category_chart, use_container_width=True)

    st.markdown("#### Priority Review List")
    if df.empty:
        st.success("ยังไม่พบรายการเสี่ยงที่ต้องจัดลำดับความสำคัญ")
        return

    priority_df = df.copy()
    priority_df["Priority"] = priority_df["Risk"].map({"High": 1, "Medium": 2, "Low": 3}).fillna(4)
    priority_df = priority_df.sort_values(["Priority", "Confidence"], ascending=[True, False])
    priority_df["Confidence"] = (priority_df["Confidence"] * 100).round(0).astype(int).astype(str) + "%"
    priority_df["Clause"] = priority_df["Clause"].str.slice(0, 180)
    st.dataframe(
        priority_df[["Risk", "Category", "Confidence", "Suggestion", "Clause"]],
        hide_index=True,
        use_container_width=True,
    )


st.title("AI Contract Risk Analyzer")
st.caption("ระบบวิเคราะห์ความเสี่ยงในสัญญาด้วย OCR, RAG taxonomy และ AI Engine")

# Sidebar ใช้เลือก engine และแสดงสถานะ dataset ที่โหลดมาใช้ทำ RAG
with st.sidebar:
    st.header("Settings")
    engine = st.selectbox("AI Engine", ["Auto", "OpenAI", "Gemini", "Rule-based"], index=0)
    st.caption("Auto จะใช้ OpenAI/Gemini เมื่อมี API key และ fallback เป็น rule-based analyzer")

    st.header("API Status")
    providers = provider_status()
    for provider_name, status in providers.items():
        status_text = "Configured" if status["configured"] else "Missing"
        st.caption(
            f"{provider_name}: {status_text} | model: {status['model']} | calls: {status['calls_this_session']}"
        )

    stats = dataset_stats()
    if stats["total_clauses"]:
        st.header("Kaggle Dataset")
        st.metric("Loaded clauses", f"{stats['total_clauses']:,}")
        st.caption("ใช้เป็นตัวอย่าง clause สำหรับ RAG และช่วยปรับ risk fallback")

    vector_stats = vector_db_stats()
    if vector_stats["record_count"]:
        st.header("Vector DB")
        st.metric("Indexed clauses", f"{vector_stats['record_count']:,}")
        st.caption("ค้นหา clause ที่คล้ายกันจาก data/vector_db ก่อน fallback ไป CSV")
    else:
        st.warning("Vector DB ยังไม่ได้ build: run scripts/build_vector_db.py")

    st.header("Workflow")
    st.write("1. Upload contract")
    st.write("2. OCR / extract text")
    st.write("3. Analyze risky clauses")
    st.write("4. Review summary and export JSON")


# ผู้ใช้สามารถอัปโหลดไฟล์ PDF/รูปภาพ หรือวางข้อความสัญญาเพื่อทดสอบได้
uploaded_file = st.file_uploader(
    "Upload contract PDF or image",
    type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tiff"],
)

sample_text = st.text_area(
    "หรือวางข้อความสัญญาเพื่อทดสอบ",
    height=170,
    placeholder="Paste contract text here...",
)

text = ""
if uploaded_file:
    try:
        # แปลงไฟล์ upload เป็นข้อความก่อนส่งไปวิเคราะห์
        text = extract_text_from_upload(uploaded_file, uploaded_file.name)
        st.success(f"อ่านข้อความจาก {uploaded_file.name} สำเร็จ")
    except TextExtractionError as exc:
        st.error(str(exc))

if sample_text.strip():
    text = clean_text(sample_text)

analyze_clicked = st.button("Analyze Contract", type="primary", disabled=not bool(text))

if text:
    with st.expander("Preview extracted text", expanded=False):
        st.text_area("Extracted text", text, height=260)

if analyze_clicked and text:
    # ถ้าเลือก Rule-based จะไม่เรียก API ภายนอก แต่ใช้ taxonomy + Kaggle examples แทน
    selected_engine = "Auto" if engine == "Rule-based" else engine
    if engine == "Rule-based":
        selected_engine = "Rules"

    with st.spinner("Analyzing contract risks..."):
        # จุดเริ่มต้นของการวิเคราะห์สัญญา: เรียก OpenAI/Gemini ถ้ามี key หรือ fallback เป็น rules
        result = analyze_contract(text, preferred_engine=selected_engine)

    dashboard_tab, findings_tab, text_tab = st.tabs(
        ["Dashboard", "Risk Findings", "Extracted Text"]
    )

    with dashboard_tab:
        render_dashboard(result)
        st.subheader("Plain-language Summary")
        st.write(result.summary)
        st.caption(f"Engine: {result.engine}")
        if engine in {"OpenAI", "Gemini", "Auto"} and result.engine == "Rule-based RAG fallback":
            st.warning(
                "AI provider ใช้งานไม่ได้หรือไม่มี key ที่ถูกต้อง ระบบจึง fallback เป็น Rule-based RAG"
            )
            for provider_name, status in provider_status().items():
                if status["last_error"]:
                    st.error(f"{provider_name}: {status['last_error']}")

    with findings_tab:
        st.subheader("Risk Findings")
        if result.findings:
            for idx, finding in enumerate(result.findings, start=1):
                render_finding(idx, finding)
        else:
            st.success("ยังไม่พบ clause เสี่ยงเด่นจาก taxonomy ปัจจุบัน")

    with text_tab:
        st.subheader("Extracted Contract Text")
        st.text_area("Text used for analysis", text, height=420)

    st.download_button(
        "Download analysis JSON",
        data=json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        file_name="contract_risk_analysis.json",
        mime="application/json",
    )
