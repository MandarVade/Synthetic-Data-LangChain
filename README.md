# ⛽ Petrol Pump Refuelling Prediction — LangChain Data Generator

> **Real problem:** A petrol pump needs refuelling ~2 days/week but can't predict *which* days,
> so the tanker sits idle all 7 days. Predict refill days → rent the tanker for the other 5 = extra income.
>
> This repo generates **~5000 days** of realistic training data using **LangChain + LLMs**.

---

## 🎯 Purpose of This Repo

This script was run **once locally** to generate the ML training dataset.
The generated CSV is what feeds the prediction model.

The code is published here to show the data generation methodology — not intended to be re-run by others.

---

## 💰 Cost (One-Time Local Run)

| Model | Cost for ~5000 rows |
|---|---|
| GPT-4o-mini ⭐ | ~$0.05 |
| Claude Haiku | ~$0.03 |
| GPT-4o | ~$0.40 |
| Claude Sonnet | ~$0.50 |

You run this once. It takes ~10 minutes. Done forever.

---

## 📁 Project Structure

```
petrol-pump-langchain/
│
├── src/
│   ├── generate_data.py      ← Main script — generates ~5000 rows via LangChain
│   ├── demo_generate.py      ← Test script — generates 14 rows to verify setup
│   ├── validate_data.py      ← Checks generated data quality for ML readiness
│   └── merge_datasets.py     ← Merges LangChain data + NumPy data into final CSV
│
├── data/
│   └── petrol_pump_data_2024_2026.xlsx   ← Base NumPy-generated dataset (put here)
│
├── output/                   ← Auto-created. All output files land here.
│   ├── demo_output.csv
│   ├── langchain_petrol_data.csv
│   ├── langchain_petrol_data.xlsx
│   └── final_merged_dataset.csv
│
├── .env.example              ← Template. Copy to .env and add your key.
├── .env                      ← YOUR keys (gitignored — never committed)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone and enter the project

```bash
git clone https://github.com/YOUR_USERNAME/petrol-pump-langchain.git
cd petrol-pump-langchain
```

### 2. Create a virtual environment

```bash
# Mac / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

You'll see `(venv)` in your terminal. Always activate before running scripts.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API key

```bash
cp .env.example .env
```

Open `.env` in any editor and fill in your key:

**Using OpenAI (GPT-4o-mini — recommended):**
```
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxxxxxxxxxxxxx
LLM_PROVIDER=openai
```

**Using Anthropic (Claude Haiku — cheapest):**
```
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxxxxxxxxxx
LLM_PROVIDER=anthropic
```

**Where to get keys:**
- OpenAI → https://platform.openai.com/api-keys
- Anthropic → https://console.anthropic.com/

> ✅ `.env` is in `.gitignore` — your key will NEVER be pushed to GitHub.

---

## ▶️ Running

### Step 1 — Test your setup (14 rows, takes 10 seconds)

```bash
python src/demo_generate.py
```

Expected output:
```
🤖 Using: OpenAI GPT-4o-mini

🧪 Demo: generating 14 rows (2 × 7-day batches)

  Batch: 01-06-2024 ... ✅ 7 records | closing: 4320L
  Batch: 08-06-2024 ... ✅ 7 records | closing: 1580L

✅ Saved: output/demo_output.csv
✅ Setup works! Now run the full generator:
   python src/generate_data.py
```

If this works → you're ready. See Troubleshooting if not.

---

### Step 2 — Generate full dataset (~5000 rows, ~10 minutes)

```bash
python src/generate_data.py
```

Output:
```
📅  Range      : 01-01-2011 → 16-03-2025
📊  Total rows : ~5188
🔁  API calls  : ~742
⏱   Est. time  : ~10 minutes

Generating: 100%|██████████████| 5188/5188 [10:14<00:00]

✅  Done!
    CSV   : output/langchain_petrol_data.csv
    Excel : output/langchain_petrol_data.xlsx
    Rows  : 5188
    Refill days : 1891 (36.5%)
    Avg sold    : 4608 L/day
```

> 💡 A `.ckpt` checkpoint file is saved every 200 rows.
> If the script crashes, just re-run — it won't re-call already-processed batches
> (delete the checkpoint if you want to start fresh).

---

### Step 3 — Validate the data

```bash
python src/validate_data.py output/langchain_petrol_data.csv
```

Checks: arithmetic correctness, refill logic, stock ranges, column completeness.
Gives a quality score out of 100.

---

### Step 4 — Merge with base dataset (optional)

```bash
# Put petrol_pump_data_2024_2026.xlsx in the data/ folder first, then:
python src/merge_datasets.py
```

---

## 📊 Dataset Columns

| Column | Description | Example |
|---|---|---|
| Date | DD-MM-YYYY | 15-06-2022 |
| Day | Day of week | Saturday |
| Opening_Stock | Litres at day start (max 12000) | 12000 |
| MS_Sold | Motor Spirit (petrol) sold | 520 |
| HSD1_Sold | Diesel Tank 1 sold | 1680 |
| HSD2_Sold | Diesel Tank 2 sold | 1450 |
| HSD3_Sold | Diesel Tank 3 sold | 980 |
| Total_Sold | All fuel sold (sum) | 4630 |
| Closing_Stock | Litres at day end | 7370 |
| Cash | Cash received (INR) | 54000 |
| Online | UPI/Paytm (INR) | 32000 |
| Card | Card payment (INR) | 21000 |
| Dip | Tank level % (1–100) | 74 |
| **Refill_Required** | **ML Target: Yes / No** | **No** |

---

## 🧠 Why LangChain for Data Generation?

LangChain provides:
- **Structured output** via Pydantic schemas — the LLM is forced to return exact column types
- **Provider-agnostic** — swap OpenAI ↔ Claude with one config change
- **Chain syntax** (`prompt | llm | parser`) — clean, readable pipeline
- **Retry logic** built into the chain

The LLM adds value over pure NumPy random generation because it understands:
- Indian seasonal patterns (monsoon, Diwali, summer)
- Realistic weekly patterns
- Gradual year-over-year growth
- Natural variation in tank splits and payment modes

---

## 🐛 Troubleshooting

**`ModuleNotFoundError`** → run `pip install -r requirements.txt` with venv active

**`AuthenticationError`** → check your API key in `.env` has no spaces, is correct

**`RateLimitError`** → increase `DELAY_SECONDS = 0.8` to `2.0` in `generate_data.py`

**Empty batches / skipped rows** → reduce `BATCH_SIZE = 7` to `3` in `generate_data.py`

---

## 🔮 Using the Generated Data for ML

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv('output/langchain_petrol_data.csv')
df['Day_num']    = pd.Categorical(df['Day']).codes
df['Month']      = pd.to_datetime(df['Date'], format='%d-%m-%Y').dt.month
df['Is_Weekend'] = df['Day'].isin(['Saturday','Sunday']).astype(int)
df['Target']     = (df['Refill_Required'] == 'Yes').astype(int)

X = df[['Opening_Stock','Total_Sold','Closing_Stock','Day_num','Month','Is_Weekend','Dip']]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print(f"Accuracy: {model.score(X_test, y_test):.2%}")
```

---

## 📜 License

MIT
