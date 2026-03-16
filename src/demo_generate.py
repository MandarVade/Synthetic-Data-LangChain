"""
Quick demo — generates 14 rows to confirm your setup works.
Run this BEFORE the full 5000-row generation.

Usage:
    python src/demo_generate.py
    python src/demo_generate.py --provider openai
"""

import os, sys, argparse
import pandas as pd
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

class PetrolRecord(BaseModel):
    Date: str; Day: str
    Opening_Stock: int; MS_Sold: int; HSD1_Sold: int
    HSD2_Sold: int; HSD3_Sold: int; Total_Sold: int
    Closing_Stock: int; Cash: int; Online: int; Card: int
    Dip: int; Refill_Required: str

class Batch(BaseModel):
    records: List[PetrolRecord]

# NOTE: curly braces in prompt must be doubled {{ }} to avoid
# LangChain treating them as template variables
SYSTEM = """
Generate realistic Indian petrol pump daily records for ML training.
Rules:
- Opening max 12000L
- If prev_closing < 2000 then Opening = 12000
- Weekday sales 3800-5200L, Weekend 5000-6500L
- MS = 10-14%%, HSD1 = 35-41%%, HSD2 = 27-33%%, HSD3 = remainder of Total
- Closing = Opening - Total (min 0)
- Refill = Yes if Closing < 2000 else No
- Cash = Total x 40-46, Online = Total x 28-35, Card = Total x 18-25
- Dip = (Closing/12000) x 100 as integer

Return ONLY valid JSON in this exact format:
{{"records": [
  {{"Date": "DD-MM-YYYY", "Day": "Monday", "Opening_Stock": 12000, "MS_Sold": 500, "HSD1_Sold": 1700, "HSD2_Sold": 1400, "HSD3_Sold": 900, "Total_Sold": 4500, "Closing_Stock": 7500, "Cash": 180000, "Online": 135000, "Card": 90000, "Dip": 63, "Refill_Required": "No"}}
]}}

No markdown. No explanation. Pure JSON only.
"""

HUMAN = "Generate {n} records starting from {start}. Previous closing stock: {prev} litres. Return JSON only."

def run(provider):
    from langchain_openai import ChatOpenAI

    if provider == "github":
        token = os.getenv("GITHUB_TOKEN", "")
        if not token or "your_token" in token:
            print("❌ GITHUB_TOKEN missing in .env")
            print("   Get free token: https://github.com/settings/tokens")
            print("   Permissions > Account Permissions > Models = Read-only")
            sys.exit(1)
        llm = ChatOpenAI(
            model       = "gpt-4o-mini",
            api_key     = token,
            base_url    = "https://models.inference.ai.azure.com",
            max_tokens  = 4096,
            temperature = 0.7
        )
        print("🤖 Using: GitHub Models gpt-4o-mini (FREE)")

    else:
        key = os.getenv("OPENAI_API_KEY", "")
        if not key or "your_key" in key:
            print("❌ OPENAI_API_KEY missing in .env")
            sys.exit(1)
        llm = ChatOpenAI(
            model       = "gpt-4o-mini",
            api_key     = key,
            max_tokens  = 4096,
            temperature = 0.7
        )
        print("🤖 Using: OpenAI gpt-4o-mini")

    chain = (
        ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
        | llm
        | JsonOutputParser(pydantic_object=Batch)
    )

    print("\n🧪 Demo: generating 14 rows (2 x 7-day batches)\n")
    all_recs, prev = [], 12000

    for start in ["01-06-2024", "08-06-2024"]:
        print(f"  Batch {start} ...", end=" ", flush=True)
        try:
            res  = chain.invoke({"n": 7, "start": start, "prev": prev})
            recs = res.get("records", [])
            pc   = prev
            for r in recs:
                r = dict(r) if not isinstance(r, dict) else r
                r['Total_Sold']      = r['MS_Sold'] + r['HSD1_Sold'] + r['HSD2_Sold'] + r['HSD3_Sold']
                r['Opening_Stock']   = 12000 if pc < 2000 else pc
                r['Closing_Stock']   = max(0, r['Opening_Stock'] - r['Total_Sold'])
                r['Refill_Required'] = 'Yes' if r['Closing_Stock'] < 2000 else 'No'
                r['Dip']             = max(1, min(100, round(r['Closing_Stock'] / 12000 * 100)))
                all_recs.append(r)
                pc = r['Closing_Stock']
            prev = pc
            print(f"✅ {len(recs)} records | closing: {prev}L")
        except Exception as e:
            print(f"❌ {e}")

    if all_recs:
        os.makedirs("output", exist_ok=True)
        df = pd.DataFrame(all_recs)
        df.to_csv("output/demo_output.csv", index=False)
        print(f"\n✅ Saved: output/demo_output.csv")
        print(f"\n{df.to_string(index=False)}")
        print(f"\n✅ Setup works! Now run full generator:")
        print(f"   python src/generate_data.py")
    else:
        print("\n❌ No data — check your token/key in .env")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider",
                   default=os.getenv("LLM_PROVIDER", "github"),
                   choices=["github", "openai"])
    run(p.parse_args().provider)
