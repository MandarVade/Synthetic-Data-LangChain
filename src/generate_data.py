"""
Petrol Pump Synthetic Data Generator
LangChain + GitHub Models (FREE) or OpenAI

Usage:
    python src/generate_data.py                    # uses LLM_PROVIDER from .env
    python src/generate_data.py --provider github  # GitHub Models (free)
    python src/generate_data.py --provider openai  # OpenAI (~$0.05)
"""

import os, sys, time, argparse
import pandas as pd
from datetime import date, timedelta
from tqdm import tqdm
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# ── Config ──────────────────────────────────────────────────────
START_DATE       = "01-01-2011"
END_DATE         = "16-03-2025"
BATCH_SIZE       = 7
TANK_CAPACITY    = 12000
REFILL_THRESHOLD = 2000
OUTPUT_CSV       = "output/langchain_petrol_data.csv"
OUTPUT_XLSX      = "output/langchain_petrol_data.xlsx"
DELAY_SECONDS    = 1.0

# ── Pydantic schema ─────────────────────────────────────────────
class PetrolRecord(BaseModel):
    Date: str            = Field(description="DD-MM-YYYY")
    Day: str             = Field(description="e.g. Monday")
    Opening_Stock: int   = Field(description="litres, max 12000")
    MS_Sold: int         = Field(description="Motor Spirit litres")
    HSD1_Sold: int       = Field(description="Diesel Tank1 litres")
    HSD2_Sold: int       = Field(description="Diesel Tank2 litres")
    HSD3_Sold: int       = Field(description="Diesel Tank3 litres")
    Total_Sold: int      = Field(description="MS+HSD1+HSD2+HSD3")
    Closing_Stock: int   = Field(description="Opening-Total, min 0")
    Cash: int            = Field(description="Cash payment INR")
    Online: int          = Field(description="UPI/Paytm INR")
    Card: int            = Field(description="Card payment INR")
    Dip: int             = Field(description="Tank level %% 1-100")
    Refill_Required: str = Field(description="Yes if Closing<2000 else No")

class Batch(BaseModel):
    records: List[PetrolRecord]

# ── Prompt ───────────────────────────────────────────────────────
# IMPORTANT: {{ and }} are escaped curly braces in LangChain prompts.
# They appear as { } in the actual message sent to the LLM.
SYSTEM = """
You are a data generator for an Indian petrol pump. Generate realistic daily
operational records for ML model training.

EXACT RULES:
STOCK:
  - Opening_Stock max = 12000 litres
  - If prev_closing < 2000, next Opening_Stock = 12000 (tanker refilled)
  - Closing_Stock = Opening_Stock - Total_Sold (never negative)
  - Refill_Required = Yes if Closing_Stock < 2000, else No
  - Dip = round(Closing_Stock / 12000 x 100), integer, min 1

DAILY SALES:
  - Mon-Thu   : 3800-5200 L
  - Friday    : 4500-5800 L
  - Sat-Sun   : 5000-6500 L
  - Jun/Jul/Aug: multiply by 0.88 (monsoon)
  - Oct/Nov   : multiply by 1.15 (Diwali season)
  - Mar/Apr/May: multiply by 1.08 (summer)
  - +2%% growth per year from 2011 to 2025

TANK SPLIT (must sum exactly to Total_Sold):
  - MS_Sold   = 10-14%% of Total_Sold
  - HSD1_Sold = 35-41%% of Total_Sold
  - HSD2_Sold = 27-33%% of Total_Sold
  - HSD3_Sold = Total_Sold - MS - HSD1 - HSD2

PAYMENTS:
  - Cash   = Total_Sold x 40-46
  - Online = Total_Sold x 28-35
  - Card   = Total_Sold x 18-25

Return ONLY valid JSON in exactly this format:
{{"records": [{{"Date": "DD-MM-YYYY", "Day": "Monday", "Opening_Stock": 12000, "MS_Sold": 500, "HSD1_Sold": 1800, "HSD2_Sold": 1400, "HSD3_Sold": 800, "Total_Sold": 4500, "Closing_Stock": 7500, "Cash": 180000, "Online": 130000, "Card": 85000, "Dip": 63, "Refill_Required": "No"}}]}}

No markdown. No explanation. Pure JSON only.
"""

HUMAN = "Generate exactly {n} records starting from {start}. Previous closing stock: {prev} litres. JSON only."

# ── Load LLM ────────────────────────────────────────────────────
def load_llm(provider: str):
    if provider == "github":
        from langchain_openai import ChatOpenAI
        token = os.getenv("GITHUB_TOKEN", "")
        if not token or "your_token" in token:
            print("\n❌  GITHUB_TOKEN missing in .env")
            print("    1. Go to https://github.com/settings/tokens")
            print("    2. Generate new token (fine-grained)")
            print("    3. Permissions > Account Permissions > Models = Read-only")
            print("    4. Paste token in .env as GITHUB_TOKEN=github_pat_...\n")
            sys.exit(1)
        print("🤖  Provider : GitHub Models gpt-4o-mini — FREE ✅")
        print("📍  Endpoint : models.inference.ai.azure.com\n")
        return ChatOpenAI(
            model       = "gpt-4o-mini",
            api_key     = token,
            base_url    = "https://models.inference.ai.azure.com",
            max_tokens  = 4096,
            temperature = 0.7
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        key = os.getenv("OPENAI_API_KEY", "")
        if not key or "your_key" in key:
            print("\n❌  OPENAI_API_KEY missing in .env")
            print("    Get it at: https://platform.openai.com/api-keys\n")
            sys.exit(1)
        print("🤖  Provider : OpenAI gpt-4o-mini")
        print("💰  Est. cost: ~$0.05 for 5000 rows\n")
        return ChatOpenAI(
            model       = "gpt-4o-mini",
            api_key     = key,
            max_tokens  = 4096,
            temperature = 0.7
        )
    else:
        print(f"❌  Unknown provider '{provider}'. Use: github | openai")
        sys.exit(1)

# ── Auto-fix arithmetic ──────────────────────────────────────────
def fix(rec: dict, prev_closing: int) -> dict:
    rec['Total_Sold']      = rec['MS_Sold'] + rec['HSD1_Sold'] + rec['HSD2_Sold'] + rec['HSD3_Sold']
    rec['Opening_Stock']   = TANK_CAPACITY if prev_closing < REFILL_THRESHOLD else prev_closing
    rec['Closing_Stock']   = max(0, rec['Opening_Stock'] - rec['Total_Sold'])
    rec['Refill_Required'] = 'Yes' if rec['Closing_Stock'] < REFILL_THRESHOLD else 'No'
    rec['Dip']             = max(1, min(100, round(rec['Closing_Stock'] / TANK_CAPACITY * 100)))
    return rec

# ── Main ────────────────────────────────────────────────────────
def generate(provider: str):
    llm    = load_llm(provider)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
    parser = JsonOutputParser(pydantic_object=Batch)
    chain  = prompt | llm | parser

    def parse_date(s):
        d, m, y = s.split('-')
        return date(int(y), int(m), int(d))

    start       = parse_date(START_DATE)
    end         = parse_date(END_DATE)
    total_days  = (end - start).days + 1
    total_calls = (total_days + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"📅  Range      : {START_DATE} to {END_DATE}")
    print(f"📊  Total rows : ~{total_days}")
    print(f"🔁  API calls  : ~{total_calls}")
    print(f"⏱   Est. time  : ~{round(total_calls * DELAY_SECONDS / 60, 0):.0f} minutes")
    if provider == "github":
        print(f"⚠️   GitHub free limit: 150 req/day — auto-pauses if limit hit\n")

    os.makedirs("output", exist_ok=True)
    all_records  = []
    prev_closing = TANK_CAPACITY
    current      = start
    pbar         = tqdm(total=total_days, unit="days", desc="Generating")

    while current <= end:
        batch_start = current.strftime("%d-%m-%Y")
        days_left   = (end - current).days + 1
        n           = min(BATCH_SIZE, days_left)

        for attempt in range(3):
            try:
                result  = chain.invoke({"n": n, "start": batch_start, "prev": prev_closing})
                records = result.get("records", [])
                if not records:
                    raise ValueError("LLM returned empty records")

                pc = prev_closing
                for rec in records:
                    r = fix(dict(rec) if not isinstance(rec, dict) else rec, pc)
                    all_records.append(r)
                    pc = r['Closing_Stock']
                prev_closing = pc
                pbar.update(len(records))
                break

            except Exception as e:
                err = str(e).lower()
                if "rate" in err or "429" in err or "limit" in err:
                    tqdm.write(f"\n⏸️  Rate limit — waiting 60 seconds...")
                    time.sleep(60)
                elif attempt < 2:
                    time.sleep((attempt + 1) * 3)
                else:
                    tqdm.write(f"  ⚠️  Skipping {batch_start}: {e}")

        # Checkpoint every 200 rows
        if len(all_records) > 0 and len(all_records) % 200 < BATCH_SIZE:
            pd.DataFrame(all_records).to_csv(OUTPUT_CSV + ".ckpt", index=False)
            tqdm.write(f"  💾 Checkpoint: {len(all_records)} rows saved")

        current += timedelta(days=n)
        time.sleep(DELAY_SECONDS)

    pbar.close()

    if not all_records:
        print("\n❌  No data generated. Check your token/key in .env")
        return

    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_CSV, index=False)
    save_excel(df, OUTPUT_XLSX)

    ckpt = OUTPUT_CSV + ".ckpt"
    if os.path.exists(ckpt):
        os.remove(ckpt)

    refill = (df['Refill_Required'] == 'Yes').sum()
    print(f"\n{'='*50}")
    print(f"✅  Done!")
    print(f"    CSV   : {OUTPUT_CSV}")
    print(f"    Excel : {OUTPUT_XLSX}")
    print(f"    Rows  : {len(df)}")
    print(f"    Refill days : {refill} ({refill/len(df)*100:.1f}%%)")
    print(f"    Avg sold    : {df['Total_Sold'].mean():.0f} L/day")
    print(f"    Date range  : {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")
    print(f"{'='*50}\n")
    return df

# ── Excel export ─────────────────────────────────────────────────
def save_excel(df, path):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook(); ws = wb.active; ws.title = "LangChain Data"
    thin   = Side(style='thin', color='BFBFBF')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    headers = list(df.columns)
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font      = Font(bold=True, color='FFFFFF', name='Arial', size=10)
        cell.fill      = PatternFill('solid', start_color='1F4E79')
        cell.alignment = Alignment(horizontal='center')
        cell.border    = border

    alt = PatternFill('solid', start_color='D9E1F2')
    for ri, row in df.iterrows():
        er = ri + 2
        for ci, val in enumerate(row, 1):
            cell = ws.cell(row=er, column=ci, value=val)
            cell.font      = Font(name='Arial', size=10)
            cell.alignment = Alignment(horizontal='center')
            cell.border    = border
            if ri % 2 == 0: cell.fill = alt
            if ci == len(headers):
                if val == 'Yes':
                    cell.fill = PatternFill('solid', start_color='FFC7CE')
                    cell.font = Font(color='9C0006', bold=True, name='Arial', size=10)
                else:
                    cell.font = Font(color='375623', name='Arial', size=10)

    for i, w in enumerate([13,12,15,10,11,11,11,12,15,12,12,10,6,16], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = 'A2'
    ws.row_dimensions[1].height = 20
    wb.save(path)

# ── Entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider",
                   default=os.getenv("LLM_PROVIDER", "github"),
                   choices=["github", "openai"])
    generate(p.parse_args().provider)
