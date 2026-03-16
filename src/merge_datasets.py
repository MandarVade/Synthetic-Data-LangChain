"""
Data Merger — combines the base synthetic dataset (from generate_data.py)
with the LangChain-generated dataset into one final ML-ready CSV + Excel.

Usage:
    python src/merge_datasets.py
"""

import os
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


def merge(
    base_path: str = "data/petrol_pump_data_2024_2026.xlsx",
    langchain_path: str = "output/langchain_petrol_data.csv",
    out_csv: str = "output/final_merged_dataset.csv",
    out_xlsx: str = "output/final_merged_dataset.xlsx"
):
    print("\n🔗 Merging datasets...\n")

    dfs = []

    if os.path.exists(base_path):
        df_base = pd.read_excel(base_path)
        df_base['Source'] = 'NumPy_Synthetic'
        dfs.append(df_base)
        print(f"  ✅ Base dataset   : {len(df_base)} rows ({base_path})")
    else:
        print(f"  ⚠️  Base dataset not found: {base_path}")

    if os.path.exists(langchain_path):
        df_lc = pd.read_csv(langchain_path)
        df_lc['Source'] = 'LangChain_LLM'
        dfs.append(df_lc)
        print(f"  ✅ LangChain data : {len(df_lc)} rows ({langchain_path})")
    else:
        print(f"  ⚠️  LangChain data not found: {langchain_path}")

    if not dfs:
        print("❌ No data found to merge. Generate data first.")
        return

    df = pd.concat(dfs, ignore_index=True)

    # Drop duplicate dates, keep LangChain version (richer/more varied)
    df['_date_parsed'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    df = df.sort_values(['_date_parsed', 'Source'])
    df = df.drop_duplicates(subset='Date', keep='last')
    df = df.sort_values('_date_parsed').drop(columns='_date_parsed')
    df = df.reset_index(drop=True)

    os.makedirs("output", exist_ok=True)
    df.to_csv(out_csv, index=False)

    # Save styled Excel
    save_excel(df, out_xlsx)

    print(f"\n✅ Merged CSV  : {out_csv}")
    print(f"✅ Merged XLSX : {out_xlsx}")
    print(f"\n📊 Final dataset: {len(df)} rows")
    print(f"   LangChain rows : {(df.get('Source','') == 'LangChain_LLM').sum()}")
    print(f"   Synthetic rows : {(df.get('Source','') == 'NumPy_Synthetic').sum()}")
    print(f"   Refill days    : {(df['Refill_Required'] == 'Yes').sum()}")


def save_excel(df: pd.DataFrame, path: str):
    wb = Workbook()
    ws = wb.active
    ws.title = "Final ML Dataset"

    header_fill = PatternFill('solid', start_color='1F4E79')
    header_font = Font(bold=True, color='FFFFFF', name='Arial', size=10)
    alt_fill    = PatternFill('solid', start_color='D9E1F2')
    yes_fill    = PatternFill('solid', start_color='FFC7CE')
    yes_font    = Font(color='9C0006', bold=True, name='Arial', size=10)
    lc_fill     = PatternFill('solid', start_color='E2EFDA')  # green tint for LangChain rows
    thin        = Side(style='thin', color='BFBFBF')
    border      = Border(left=thin, right=thin, top=thin, bottom=thin)

    headers = list(df.columns)
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal='center', vertical='center')
        cell.border = border

    refill_col = headers.index('Refill_Required') + 1
    source_col = headers.index('Source') + 1 if 'Source' in headers else None

    for r_idx, row in df.iterrows():
        excel_row = r_idx + 2
        is_lc = str(row.get('Source', '')) == 'LangChain_LLM'
        fill = lc_fill if is_lc else (alt_fill if r_idx % 2 == 0 else None)

        for c_idx, val in enumerate(row, 1):
            cell = ws.cell(row=excel_row, column=c_idx, value=val)
            cell.font = Font(name='Arial', size=10)
            cell.alignment = Alignment(horizontal='center')
            cell.border = border
            if fill:
                cell.fill = fill
            if c_idx == refill_col and val == 'Yes':
                cell.fill = PatternFill('solid', start_color='FFC7CE')
                cell.font = Font(color='9C0006', bold=True, name='Arial', size=10)

    for i in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(i)].width = 15
    ws.row_dimensions[1].height = 20
    ws.freeze_panes = 'A2'
    wb.save(path)


if __name__ == "__main__":
    merge()
