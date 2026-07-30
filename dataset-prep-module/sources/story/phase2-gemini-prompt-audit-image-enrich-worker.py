import csv
import difflib
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google.ai.generativelanguage_v1 import GenerateContentResponse
from google.genai import types
from pydantic import BaseModel, Field
from google import genai
from sqlalchemy import create_engine

from db.common_db_utils import CommonDBUtils

load_dotenv()

class PromptAudit(BaseModel):
    has_ambiguity: bool = Field(
        description="True if the prompt contains unanchored props, vague spatial directions, or multi-character depth confusion.")
    has_unanchored_objects: bool = Field(
        description="Are there objects (like a toothbrush or cup) mentioned without explicitly stating which hand or surface is holding/touching them?")
    has_ambiguous_spatial_relations: bool = Field(
        description="Are relative positions vague (e.g., 'near', 'close to') instead of absolute ('resting on the top right of')?")
    audit_critique: str = Field(description="Specific feedback on what needs to be locked down.")
    corrected_prompt: str = Field(description="The rewritten prompt with explicit binding constraints applied, preserving the original intent.")

class PromptAuditor:
    @staticmethod
    def force_trigger_to_front(raw_prompt: str, trigger_word: str) -> str:
        """
        Surgically cuts any accidental internal instances of the trigger word
        from a raw prompt string and prepends it strictly to index position zero.
        """
        if not raw_prompt or not trigger_word:
            return raw_prompt

        clean_trigger = trigger_word.strip()
        escaped_trigger = re.escape(clean_trigger)

        # 1. Remove all existing whole-word occurrences of the trigger word from the body
        # \b ensures we only match the exact token, not a partial string match
        cleaned_body = re.sub(rf"\b{escaped_trigger}\b", "", raw_prompt, flags=re.IGNORECASE)

        # 2. Clean up any resulting punctuation orphans (e.g., leading commas or double spaces)
        cleaned_body = re.sub(r"^[,.\s]+|[,.\s]+$", "", cleaned_body)
        cleaned_body = re.sub(r"\s+", " ", cleaned_body)

        # 3. Force the clean trigger word to absolute index position zero
        return f"{clean_trigger}, {cleaned_body}"

    @staticmethod
    def audit_and_fix_prompt(raw_action: str, client: genai.Client) -> GenerateContentResponse:
        """
        Sends the drafted prompt to Gemini in 'auditor mode' to catch and fix
        spatial ambiguity before rendering.
        """
        audit_instructions = """
        You are an AI Prompt Safety Auditor specializing in structural diffusion consistency.
        Analyze the provided prompt for semantic ambiguity, specifically looking for:
        1. Unanchored objects (objects floating without explicit hand/surface contact).
        2. Missing depth layering in multi-character scenes.
        3. Action-consequence separation failures.
        If ambiguities exist, rewrite the prompt to explicitly lock the bindings without altering the therapeutic intent. If it is already clean, return the original text.
        """

        response: GenerateContentResponse = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=f"Audit this prompt: {raw_action}",
            config=types.GenerateContentConfig(
                system_instruction=audit_instructions,
                response_mime_type="application/json",
                response_schema=PromptAudit,
                temperature = 0.2  # Low temperature for analytical consistency
            )
        )
        return response


    @staticmethod
    def audit_prompts_in_csv(csv_filepath: Path, trigger_word: str, prompt_column_name: str = "Enriched FLUX Keyframe Image Prompt"):
        """
        Reads a CSV file, passes each row's prompt through a Gemini Auditor Agent,
        and prints the before-and-after transformations to the console.
        """
        if not os.getenv("GEMINI_API_KEY"):
            raise ValueError("❌ Missing GEMINI_API_KEY in environment configurations.")

        if not os.path.exists(csv_filepath):
            raise FileNotFoundError(f"❌ Target CSV not found at: {csv_filepath}")

        client = genai.Client()
        print(f"📄 Reading source CSV: {csv_filepath}...")

        rows = []
        with open(csv_filepath, mode='r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            for row in reader:
                rows.append(row)

        # Ensure the new column exists in the fieldnames list
        target_column = "Audited Prompt"
        if target_column not in fieldnames:
            fieldnames.append(target_column)

        print(f"🔍 Auditing {len(rows)} prompts for semantic and spatial ambiguity...\n")
        print("=" * 80)

        audited_count = 0
        for idx, row in enumerate(rows, start=1):
            raw_prompt = row.get(prompt_column_name, "").strip()

            if not raw_prompt:
                row[target_column] = ""
                continue
            if row['Audited'].lower() == "true" :
                continue


            print(f"[{idx}] Evaluating row...")

            try:
                # Send prompt to Gemini in Auditor Mode with structured Pydantic schema
                response: GenerateContentResponse = PromptAuditor.audit_and_fix_prompt(raw_prompt, client)
                if response.text is not None:
                    PromptAuditor.force_trigger_to_front(response.text, trigger_word)
                else:
                    PromptAuditor.force_trigger_to_front(raw_prompt, trigger_word)

                # Parse structured response
                import json
                audit_result = json.loads(str(response.text))

                is_ambiguous = audit_result.get("has_ambiguity", False)
                critique = audit_result.get("audit_critique", "No critique provided.")
                corrected = audit_result.get("corrected_prompt", raw_prompt)

                # If no change was made or no ambiguity found, ensure the original prompt is mapped
                if not is_ambiguous or not corrected:
                    row[target_column] = raw_prompt
                    print(f"   ✨ Status: Clean (No change required)")
                    print(f"   📌 PROMPT: {raw_prompt}")
                else:
                    audited_count += 1
                    row[target_column] = corrected
                    print(f"   ⚠️ AMBIGUITY DETECTED: {critique}")
                    print(f"   🔴 BEFORE: {raw_prompt}")
                    print(f"   🟢 AFTER:  {corrected}")
                row['Audited'] = True
            except Exception as e:
                print(f"   ❌ Error processing row {idx}: {e}. Falling back to original prompt.")
                row[target_column] = raw_prompt

            print("-" * 80)

        # Write all updated rows back to the exact same source file path
        print(f"💾 Overwriting source CSV in-place: {csv_filepath}...")
        with open(csv_filepath, mode='w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"\n🎉 Audit complete! Evaluated {len(rows)} rows. Flagged and corrected {audited_count} ambiguous prompts.")

def audited_prompt_comparison_csv_to_db(csv_path: Path):
    # 1. Initialize SQLAlchemy Engine for Pandas SQL integration
    db_uri = CommonDBUtils().get_db_uri()

    # Force SQLAlchemy to use the modern psycopg (v3) driver instead of psycopg2
    if db_uri.startswith("postgres://"):
        db_uri = db_uri.replace("postgres://", "postgresql+psycopg://", 1)
    elif db_uri.startswith("postgresql://") and "+psycopg" not in db_uri:
        db_uri = db_uri.replace("postgresql://", "postgresql+psycopg://", 1)

    engine = create_engine(db_uri)

    # 2. Load the PostgreSQL columns into a DataFrame with strict ID sorting
    print("🗄️ Querying PostgreSQL database for audited prompts ordered by ID...")
    query = "SELECT id, audited_prompt FROM claro3l.keyframes ORDER BY id ASC;"
    df_db = pd.read_sql(query, con=engine)

    # 3. Load your local CSV file
    print(f"📄 Loading local CSV: {csv_path}...")
    df_csv = pd.read_csv(csv_path)

    # Ensure the CSV has an 'id' column or map index as id if missing
    if 'id' not in df_csv.columns:
        df_csv['id'] = range(1, len(df_csv) + 1)

    if 'id' not in df_csv.columns:
        df_csv['id'] = range(1, len(df_csv) + 1)

    # Outer join to capture modifications and brand-new CSV additions
    merged_df = pd.merge(df_csv, df_db, on='id', how='outer', suffixes=('_csv', '_db'))

    def get_word_diff_html(csv_text: str, db_text: str) -> tuple[str, str]:
        if pd.isna(csv_text): csv_text = ""
        if pd.isna(db_text): db_text = ""

        csv_words = str(csv_text).split()
        db_words = str(db_text).split()

        diff = list(difflib.ndiff(db_words, csv_words))

        csv_html_parts = []
        db_html_parts = []

        for token in diff:
            code = token[:2]
            word = token[2:]

            if code == '  ':
                csv_html_parts.append(word)
                db_html_parts.append(word)
            elif code == '+ ':
                csv_html_parts.append(
                    f'<span style="background-color: #d4edda; color: #155724; font-weight: bold; padding: 2px 4px; border-radius: 4px;">{word}</span>')
            elif code == '- ':
                db_html_parts.append(
                    f'<span style="background-color: #f8d7da; color: #721c24; font-weight: bold; padding: 2px 4px; border-radius: 4px;">{word}</span>')

        return " ".join(csv_html_parts), " ".join(db_html_parts)

    # Dynamically generate table rows
    table_rows_html = []

    for _, row in merged_df.iterrows():
        row_id: str | None = row.get('id')
        c_prompt = row.get('Audited Prompt', '')
        d_prompt = row.get('audited_prompt', pd.NA)

        is_new_insertion = bool(pd.isna(d_prompt)) or str(d_prompt).strip() == ""

        if is_new_insertion:
            # Generate new insertion row template layout
            routine_name = row.get('Story Name', '--No Story Name Found--')
            row_html = f"""
            <tr class="hover:bg-slate-700/50 transition-colors bg-emerald-950/20">
                <td class="py-4 px-6 font-mono text-emerald-400 font-bold">NEW ({row_id})</td>
                <td class="py-4 px-6 leading-relaxed text-emerald-200" colspan="2">
                    <div class="flex items-center justify-between">
                        <span><strong>Routine: {routine_name}</strong> — {c_prompt}</span>
                        <span class="bg-emerald-600/30 text-emerald-300 text-xs px-2.5 py-1 rounded-full font-mono">NEW INSERTION</span>
                    </div>
                </td>
            </tr>
            """
        else:
            # Generate standard diff comparison row template layout
            csv_marked, db_marked = get_word_diff_html(c_prompt, d_prompt)
            row_html = f"""
            <tr class="hover:bg-slate-700/50 transition-colors">
                <td class="py-4 px-6 font-mono text-slate-400">{row_id}</td>
                <td class="py-4 px-6 leading-relaxed">
                    {csv_marked}
                </td>
                <td class="py-4 px-6 leading-relaxed text-slate-300">
                    {db_marked}
                </td>
            </tr>
            """
        table_rows_html.append(row_html)

    # Combine into full HTML document using your Tailwind template
    complete_html = f"""<!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Claro Prompt Discrepancy & Change Viewer</title>
        <script src="https://cdn.tailwindcss.com"></script>
    </head>
    <body class="bg-slate-900 text-slate-100 min-h-screen p-8">

        <div class="max-w-7xl mx-auto space-y-8">
            <header class="border-b border-slate-800 pb-6 flex justify-between items-center">
                <div>
                    <h1 class="text-3xl font-bold tracking-tight">Prompt Discrepancy & Change Viewer</h1>
                    <p class="text-slate-400 mt-1">Comparing local CSV modifications against PostgreSQL production records.</p>
                </div>
                <div class="flex gap-4 text-xs font-semibold">
                    <span class="bg-emerald-950 text-emerald-400 border border-emerald-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
                        <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span> Additions in CSV (Green)
                    </span>
                    <span class="bg-rose-950 text-rose-400 border border-rose-800 px-3 py-1.5 rounded-lg flex items-center gap-2">
                        <span class="w-2 h-2 rounded-full bg-rose-400 animate-pulse"></span> Deletions in DB (Red)
                    </span>
                </div>
            </header>

            <div class="bg-slate-800 border border-slate-700 rounded-xl overflow-hidden shadow-2xl">
                <div class="overflow-x-auto">
                    <table class="w-full text-left border-collapse">
                        <thead>
                            <tr class="bg-slate-900/80 text-slate-400 uppercase text-xs tracking-wider border-b border-slate-700">
                                <th class="py-4 px-6 font-semibold w-16">ID</th>
                                <th class="py-4 px-6 font-semibold">CSV Source Prompt (Modified)</th>
                                <th class="py-4 px-6 font-semibold">Database Production Prompt (Original)</th>
                            </tr>
                        </thead>
                        <tbody id="diffTableBody" class="divide-y divide-slate-700 text-sm">
                            {''.join(table_rows_html)}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

    </body>
    </html>
    """

    report_path = "prompt_diff_viewer.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(complete_html)

    print(f"✅ Dynamic Tailwind diff viewer successfully generated and saved to '{report_path}'.")

if __name__ == "__main__":
    module_dir = Path(os.getcwd()).resolve().parent.parent
    # Point this to your target CSV file path
    TARGET_CSV: Path = module_dir / "csv" / "claro_therapeutic_enriched_story_prompts_v2.csv"

    # Run the audit script
    PromptAuditor.audit_prompts_in_csv(TARGET_CSV, 'chrm1L0')
    audited_prompt_comparison_csv_to_db(TARGET_CSV)