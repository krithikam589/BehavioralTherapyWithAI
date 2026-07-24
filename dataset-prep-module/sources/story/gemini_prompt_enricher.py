import csv
import os
import re
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv
from google.ai.generativelanguage_v1 import GenerateContentResponse
from google.genai import types
from pydantic import BaseModel, Field
from google import genai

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


if __name__ == "__main__":
    module_dir = Path(os.getcwd()).resolve().parent.parent
    # Point this to your target CSV file path
    TARGET_CSV: Path = module_dir / "csv" / "claro_therapeutic_enriched_story_prompts.csv"

    # Run the audit script
    PromptAuditor.audit_prompts_in_csv(TARGET_CSV, 'chrm1L0')