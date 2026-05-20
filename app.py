from __future__ import annotations

import json

import streamlit as st
from dotenv import load_dotenv

from src.dataset_loader import dataset_stats
from src.llm_agent import analyze_contract
from src.ocr_engine import TextExtractionError, clean_text, extract_text_from_upload


# โหลดค่า API key และ model name จากไฟล์ .env เช่น OPENAI_API_KEY หรือ GEMINI_API_KEY
load_dotenv()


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


st.title("AI Contract Risk Analyzer")
st.caption("ระบบวิเคราะห์ความเสี่ยงในสัญญาด้วย OCR, RAG taxonomy และ AI Engine")

# Sidebar ใช้เลือก engine และแสดงสถานะ dataset ที่โหลดมาใช้ทำ RAG
with st.sidebar:
    st.header("Settings")
    engine = st.selectbox("AI Engine", ["Auto", "OpenAI", "Gemini", "Rule-based"], index=0)
    st.caption("Auto จะใช้ OpenAI/Gemini เมื่อมี API key และ fallback เป็น rule-based analyzer")

    stats = dataset_stats()
    if stats["total_clauses"]:
        st.header("Kaggle Dataset")
        st.metric("Loaded clauses", f"{stats['total_clauses']:,}")
        st.caption("ใช้เป็นตัวอย่าง clause สำหรับ RAG และช่วยปรับ risk fallback")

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

    top_left, top_mid, top_right = st.columns(3)
    with top_left:
        st.metric("Overall risk", result.overall_risk)
    with top_mid:
        st.metric("Risk findings", len(result.findings))
    with top_right:
        st.metric("Clauses checked", result.total_clauses)

    st.subheader("Plain-language Summary")
    st.write(result.summary)
    st.caption(f"Engine: {result.engine}")

    st.subheader("Risk Findings")
    if result.findings:
        for idx, finding in enumerate(result.findings, start=1):
            render_finding(idx, finding)
    else:
        st.success("ยังไม่พบ clause เสี่ยงเด่นจาก taxonomy ปัจจุบัน")

    st.download_button(
        "Download analysis JSON",
        data=json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        file_name="contract_risk_analysis.json",
        mime="application/json",
    )
