# AI Contract Risk Analyzer

ระบบวิเคราะห์ความเสี่ยงในสัญญาด้วย AI ตาม proposal วิชา CS460 ผู้ใช้สามารถอัปโหลด PDF/รูปภาพ หรือวางข้อความสัญญา จากนั้นระบบจะแปลงเป็นข้อความ วิเคราะห์ clause ที่มีความเสี่ยง จัดระดับ Low/Medium/High และสรุปผลผ่าน Streamlit Web Application

## สถานะโปรเจค

พร้อมรัน demo แล้ว โดยรองรับ 2 โหมด:

- มี API key: ใช้ OpenAI หรือ Gemini วิเคราะห์ด้วย LLM พร้อม RAG context จาก dataset
- ไม่มี API key: ใช้ Rule-based RAG fallback จาก taxonomy + Kaggle/CUAD dataset

## Features

- Upload PDF หรือ image contract
- Extract PDF text ด้วย `pypdf`
- OCR image ด้วย Tesseract ผ่าน `pytesseract`
- Clean/preprocess ข้อความก่อนวิเคราะห์
- Split contract เป็น clause
- RAG-style legal risk taxonomy เช่น Termination, Liability, Penalty, Confidentiality, Payment, Jurisdiction
- ใช้ Kaggle/CUAD dataset จาก `data/kaggle_datasets/processed_contracts.csv` เป็นตัวอย่าง clause จริง
- ใช้ local vector DB ที่ `data/vector_db` เพื่อค้นหา clause ที่มีความหมายคล้ายกัน
- ใช้ OpenAI หรือ Gemini API ได้เมื่อใส่ key
- มี rule-based fallback analyzer สำหรับ demo โดยไม่ต้องใช้ API key
- Export ผลวิเคราะห์เป็น JSON
- Dashboard สรุปความเสี่ยงด้วย metrics, chart และ priority review table

## Library ที่ต้องติดตั้ง

ติดตั้งทั้งหมดจาก `requirements.txt`

```powershell
pip install -r requirements.txt
```

รายการ library หลัก:

- `streamlit`: สร้าง Web Application
- `pandas`: จัดรูปข้อมูล findings และทำ dashboard/table
- `pypdf`: อ่านข้อความจาก PDF
- `pillow`: เปิดไฟล์รูปภาพ
- `pytesseract`: เชื่อมกับ Tesseract OCR เพื่ออ่านข้อความจากรูปภาพ
- `python-dotenv`: โหลด API key จากไฟล์ `.env`
- `openai`: เรียก OpenAI API
- `google-generativeai`: เรียก Gemini API

ถ้าต้อง OCR รูปภาพ ต้องติดตั้งโปรแกรม Tesseract OCR เพิ่มในเครื่อง และทำให้คำสั่ง `tesseract` อยู่ใน PATH

## Setup

ถ้าเครื่องมี Python อยู่แล้ว:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

ถ้าใช้ virtual environment ที่สร้างไว้แล้วในโปรเจคนี้:

```powershell
.\.venv\Scripts\Activate.ps1
```

## ใส่ API Key ตรงไหน

ให้ copy ไฟล์ `.env.example` เป็น `.env`

```powershell
Copy-Item .env.example .env
```

จากนั้นเปิดไฟล์ `.env` แล้วใส่ key จริง

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-pro
```

เลือกใส่แค่ provider เดียวก็ได้ เช่น ใส่เฉพาะ `OPENAI_API_KEY` หรือเฉพาะ `GEMINI_API_KEY`

ถ้าไม่ใส่ API key ระบบยังใช้งานได้ โดยเลือก `Rule-based` หรือ `Auto` แล้วระบบจะ fallback เอง

## Dataset

ตอนนี้ระบบใช้ dataset ที่ path นี้:

```text
data/kaggle_datasets/processed_contracts.csv
```

ไฟล์นี้ควรมี column:

- `clause_text`
- `clause_type`
- `risk_level`
- `cleaned_text`
- `source_doc`

จากการตรวจล่าสุด dataset โหลดได้ `12,679` clauses และใช้เป็นตัวอย่างสำหรับ RAG แล้ว

## Vector DB

ระบบมี local vector DB อยู่ที่:

```text
data/vector_db
```

ใช้สำหรับเก็บ index ของ clause จาก Kaggle/CUAD dataset เพื่อให้ระบบค้นหา clause ที่มีความหมายคล้ายกับสัญญาที่ผู้ใช้อัปโหลดได้เร็วและเป็นระบบกว่าเดิม

Build หรือ rebuild vector DB ด้วยคำสั่ง:

```powershell
.\.venv\Scripts\python.exe scripts\build_vector_db.py --force
```

ไฟล์ที่ถูกสร้าง:

```text
data/vector_db/clauses.jsonl    vector + metadata ของ clause ทั้งหมด
data/vector_db/manifest.json    รายละเอียด index เช่นจำนวน records และ vector dimensions
```

สถานะล่าสุด:

- Indexed clauses: `12,679`
- Vector dimensions: `512`
- Embedding method: local sparse feature hashing

เมื่อ vector DB มีข้อมูลแล้ว `src/rag_pipeline.py` จะค้นจาก `data/vector_db` ก่อน ถ้าไม่พบ index จึง fallback ไปค้นจาก CSV โดยตรง

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

จากนั้นเปิด URL ที่ Streamlit แสดง เช่น:

```text
http://localhost:8501
```

## Project Structure

```text
app.py                  Streamlit UI และ workflow หลักของผู้ใช้
src/ocr_engine.py       อ่าน PDF/image แล้วแปลงเป็นข้อความ
src/dataset_loader.py   โหลด Kaggle/CUAD processed dataset
src/vector_store.py     build/load/search local vector DB
src/rag_pipeline.py     แบ่ง clause, taxonomy, retrieve context จาก dataset
src/llm_agent.py        วิเคราะห์ด้วย OpenAI/Gemini หรือ rule-based fallback
scripts/build_vector_db.py สร้าง vector DB จาก Kaggle/CUAD clauses
requirements.txt        รายการ Python libraries
.env.example            ตัวอย่างตำแหน่งใส่ API key
```

## สิ่งที่ดีขึ้นหลังเพิ่ม Vector DB

- RAG สมบูรณ์ขึ้น: จากเดิม scan CSV ทุกครั้ง ตอนนี้มี persistent index ใน `data/vector_db`
- ค้นหาใกล้เคียงเชิงความหมายมากขึ้น: ข้อความใหม่ถูกแปลงเป็น vector แล้วเทียบกับ clause ใน dataset
- Demo น่าเชื่อถือขึ้น: แสดงได้ว่าระบบใช้ Kaggle dataset เป็น knowledge base จริง ไม่ใช่แค่ keyword rules
- ขยายต่อได้ง่าย: ถ้าต้องการใช้ FAISS/ChromaDB หรือ embedding model จริงในอนาคต สามารถเปลี่ยนเฉพาะ `src/vector_store.py`
- ทำงานได้แม้ไม่มี API key: Rule-based fallback ยังใช้ vector DB ช่วยหา examples เพื่อปรับ risk level

## Rule-based Analyzer Improvements

Rule-based fallback รุ่นปัจจุบันไม่ได้ใช้ keyword อย่างเดียว แต่รวมหลายสัญญาณเพื่อให้แม่นขึ้น:

- Weighted keyword scoring: แยก high-risk และ medium-risk patterns
- Mitigating terms: ลดระดับความเสี่ยงเมื่อพบถ้อยคำอย่าง `prior written notice`, `cure period`, `shall not exceed`, `capped`
- Vector DB signal: ใช้ clause ที่คล้ายกันจาก Kaggle/CUAD เพื่อดู label จริงของตัวอย่างใกล้เคียง
- Dataset-trained classifier: ใช้ Naive Bayes model ที่ train จาก `processed_contracts.csv`
- Similarity threshold: ไม่ให้ dataset label override ผลลัพธ์ถ้าความคล้ายไม่พอ
- Better filtering: clause ทั่วไป เช่น document date/parties จะไม่ถูกจับเป็น risk ง่ายเกินไป

ประเมิน rule-based analyzer แบบเร็วได้ด้วย:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_rule_based.py --limit 300
```

## Evaluation Ideas

- Accuracy: เทียบผลตรวจจับ clause เสี่ยงกับ label จาก dataset
- Time saved: วัดเวลาที่ใช้ก่อน/หลังใช้ระบบ
- User satisfaction: แบบสอบถามหลังทดลองใช้งาน

## หมายเหตุ

ผลวิเคราะห์เป็นตัวช่วยเบื้องต้น ไม่ใช่คำปรึกษาทางกฎหมายอย่างเป็นทางการ ควรให้ผู้เชี่ยวชาญตรวจสัญญาสำคัญก่อนลงนาม
