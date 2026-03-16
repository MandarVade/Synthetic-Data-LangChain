"""
Data Validator — checks that LangChain-generated data is correct.
Run this after generating data to catch any LLM mistakes.

Usage:
    python src/validate_data.py output/langchain_petrol_data.csv
"""

import sys
import pandas as pd


def validate(path: str):
    print(f"\n🔍 Validating: {path}\n")
    df = pd.read_csv(path)
    errors = []
    warnings = []

    # ── 1. Required columns ──────────────────────────────
    required = ['Date','Day','Opening_Stock','MS_Sold','HSD1_Sold','HSD2_Sold',
                'HSD3_Sold','Total_Sold','Closing_Stock','Cash','Online','Card',
                'Dip','Refill_Required']
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {missing}")

    # ── 2. Total_Sold = sum of tanks ─────────────────────
    df['_calc_total'] = df['MS_Sold'] + df['HSD1_Sold'] + df['HSD2_Sold'] + df['HSD3_Sold']
    mismatch = df[df['Total_Sold'] != df['_calc_total']]
    if len(mismatch):
        warnings.append(f"Total_Sold mismatch on {len(mismatch)} rows (LLM rounding)")

    # ── 3. Closing = Opening - Total ─────────────────────
    df['_calc_closing'] = df['Opening_Stock'] - df['Total_Sold']
    close_err = df[abs(df['Closing_Stock'] - df['_calc_closing']) > 50]
    if len(close_err):
        warnings.append(f"Closing_Stock mismatch on {len(close_err)} rows")

    # ── 4. No negative closing ───────────────────────────
    neg = df[df['Closing_Stock'] < 0]
    if len(neg):
        errors.append(f"Negative Closing_Stock on {len(neg)} rows!")

    # ── 5. Refill logic ──────────────────────────────────
    should_yes = df['Closing_Stock'] < 2000
    actual_yes = df['Refill_Required'] == 'Yes'
    refill_err = df[should_yes != actual_yes]
    if len(refill_err):
        warnings.append(f"Refill_Required inconsistency on {len(refill_err)} rows")

    # ── 6. Opening stock range ───────────────────────────
    over = df[df['Opening_Stock'] > 12000]
    if len(over):
        errors.append(f"Opening_Stock > 12000 on {len(over)} rows!")

    # ── 7. Valid days ────────────────────────────────────
    valid_days = {'Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'}
    bad_days = df[~df['Day'].isin(valid_days)]
    if len(bad_days):
        errors.append(f"Invalid Day values on {len(bad_days)} rows")

    # ── 8. Dip range ─────────────────────────────────────
    bad_dip = df[(df['Dip'] < 1) | (df['Dip'] > 100)]
    if len(bad_dip):
        warnings.append(f"Dip out of range (1-100) on {len(bad_dip)} rows")

    # ── 9. Sales range sanity ────────────────────────────
    low_sales = df[df['Total_Sold'] < 1500]
    high_sales = df[df['Total_Sold'] > 8000]
    if len(low_sales):
        warnings.append(f"Very low Total_Sold (<1500) on {len(low_sales)} rows")
    if len(high_sales):
        warnings.append(f"Very high Total_Sold (>8000) on {len(high_sales)} rows")

    # ── Print results ────────────────────────────────────
    print(f"📊 Dataset Stats:")
    print(f"   Rows           : {len(df)}")
    print(f"   Date range     : {df['Date'].iloc[0]} → {df['Date'].iloc[-1]}")
    print(f"   Refill days    : {(df['Refill_Required']=='Yes').sum()} ({(df['Refill_Required']=='Yes').mean()*100:.1f}%)")
    print(f"   Avg Total_Sold : {df['Total_Sold'].mean():.0f} L/day")
    print(f"   Min Closing    : {df['Closing_Stock'].min()} L")
    print(f"   Max Closing    : {df['Closing_Stock'].max()} L")

    print(f"\n{'─'*40}")
    if errors:
        print(f"❌ ERRORS ({len(errors)}):")
        for e in errors:
            print(f"   • {e}")
    else:
        print("✅ No critical errors found!")

    if warnings:
        print(f"\n⚠️  WARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"   • {w}")
    else:
        print("✅ No warnings!")

    quality_score = max(0, 100 - len(errors)*20 - len(warnings)*5)
    print(f"\n🎯 Data Quality Score: {quality_score}/100")

    if quality_score >= 90:
        print("   → Ready for ML training! ✅")
    elif quality_score >= 70:
        print("   → Acceptable but review warnings ⚠️")
    else:
        print("   → Needs fixing before ML training ❌")

    return quality_score


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "output/langchain_petrol_data.csv"
    validate(path)
