import difflib
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, render_template_string, request, jsonify
from pandas import DataFrame
from sqlalchemy import create_engine, text

from db.common_db_utils import CommonDBUtils

load_dotenv()
app = Flask(__name__)


def compute_token_diff(db_text: str, csv_text: str) -> Tuple[str, str]:
    """[Certain] Word-level diff formatting for scannable comparison."""
    db_words = str(db_text).split() if pd.notna(db_text) else []
    csv_words = str(csv_text).split() if pd.notna(csv_text) else []

    diff = list(difflib.ndiff(db_words, csv_words))
    csv_html, db_html = [], []

    for token in diff:
        code, word = token[:2], token[2:]
        if code == '  ':
            csv_html.append(word)
            db_html.append(word)
        elif code == '+ ':
            csv_html.append(
                f'<span class="bg-emerald-900/80 text-emerald-300 font-bold px-1 py-0.5 rounded">{word}</span>'
            )
        elif code == '- ':
            db_html.append(
                f'<span class="bg-rose-900/80 text-rose-300 font-bold px-1 py-0.5 rounded">{word}</span>'
            )

    return " ".join(csv_html), " ".join(db_html)


def get_diff_data() -> List[Dict[str, Any]]:
    """Loads CSV and DB records with stories and video motion prompt details."""
    query = """
        SELECT k.id, s.id AS story_id, s.story_name, s.routine_category, s.description AS story_description, 
               k.filename_slug, k.audited_image_a_prompt, k.audited_image_b_prompt,
               v.motion_prompt AS db_video_motion_prompt
        FROM claro3l.keyframes k
        JOIN claro3l.stories s ON k.story_id = s.id
        LEFT JOIN claro3l.videos v ON v.keyframe_id = k.id
        ORDER BY k.id ASC;
    """
    df_db = pd.read_sql(query, con=engine)

    if not Path(CSV_PATH).exists():
        df_csv = pd.DataFrame()
    else:
        df_csv = pd.read_csv(CSV_PATH)

    # Standardize Column Names from CSV
    column_mapping = {
        'Story Name': 'story_name',
        'Routine Category': 'routine_category',
        'Story Description': 'story_description',
        'Filename Slug': 'filename_slug',
        'Audited Image A Prompt': 'csv_image_a_prompt',
        'Audited Image B Prompt': 'csv_image_b_prompt',
        'Video Motion Prompt': 'csv_video_motion_prompt'
    }

    # Ensure missing columns exist with defaults
    for csv_col in column_mapping.keys():
        if csv_col not in df_csv.columns:
            df_csv[csv_col] = ''

    df_csv = df_csv.rename(columns=column_mapping)
    df_db = df_db.rename(columns={
        'audited_image_a_prompt': 'db_image_a_prompt',
        'audited_image_b_prompt': 'db_image_b_prompt'
    })

    # Normalize composite key components
    for col in ['story_name', 'routine_category', 'filename_slug']:
        df_csv[col] = df_csv[col].astype(str).str.strip().str.lower()
        df_db[col] = df_db[col].astype(str).str.strip().str.lower()

    merged_df = pd.merge(df_csv, df_db, on=['story_name', 'routine_category', 'filename_slug'], how='outer',
                         suffixes=('_csv', '_db'))

    rows = []
    for _, row in merged_df.iterrows():
        story = row.get('story_name', 'unknown_story')
        routine = row.get('routine_category', 'unknown_routine')
        slug = row.get('filename_slug', 'unknown_slug')

        # Pull Story Description and Motion Prompts
        csv_story_desc = str(row.get('story_description_csv', '')).strip() if pd.notna(
            row.get('story_description_csv')) else ''
        db_story_desc = str(row.get('story_description_db', '')).strip() if pd.notna(
            row.get('story_description_db')) else ''
        story_desc = csv_story_desc or db_story_desc

        csv_motion = str(row.get('csv_video_motion_prompt', '')).strip() if pd.notna(
            row.get('csv_video_motion_prompt')) else ''
        db_motion = str(row.get('db_video_motion_prompt', '')).strip() if pd.notna(
            row.get('db_video_motion_prompt')) else ''

        db_id: Any = row.get('id', None)
        db_id = int(db_id) if pd.notna(db_id) else None

        c_a = str(row.get('csv_image_a_prompt', '')).strip() if pd.notna(row.get('csv_image_a_prompt')) else ''
        d_a = str(row.get('db_image_a_prompt', '')).strip() if pd.notna(row.get('db_image_a_prompt')) else ''
        c_b = str(row.get('csv_image_b_prompt', '')).strip() if pd.notna(row.get('csv_image_b_prompt')) else ''
        d_b = str(row.get('db_image_b_prompt', '')).strip() if pd.notna(row.get('db_image_b_prompt')) else ''

        # State evaluations
        state_a = 'new' if not d_a and c_a else 'deleted' if d_a and not c_a else 'identical' if d_a == c_a else 'diff'
        state_b = 'new' if not d_b and c_b else 'deleted' if d_b and not c_b else 'identical' if d_b == c_b else 'diff'
        state_motion = 'diff' if csv_motion != db_motion else 'synced'

        csv_html_a, db_html_a = compute_token_diff(d_a, c_a)
        csv_html_b, db_html_b = compute_token_diff(d_b, c_b)
        csv_html_m, db_html_m = compute_token_diff(db_motion, csv_motion)

        rows.append({
            'key': f"{story}|{routine}|{slug}",
            'db_id': db_id,
            'story': story,
            'routine': routine,
            'story_description': story_desc,
            'slug': slug,
            'state_a': state_a,
            'state_b': state_b,
            'state_motion': state_motion,
            'csv_prompt_a': csv_html_a if state_a != 'deleted' else '<span class="text-rose-400 italic">[Deleted in CSV]</span>',
            'db_prompt_a': db_html_a if state_a != 'new' else '<span class="text-emerald-400 italic">[Missing in DB]</span>',
            'csv_prompt_b': csv_html_b if state_b != 'deleted' else '<span class="text-rose-400 italic">[Deleted in CSV]</span>',
            'db_prompt_b': db_html_b if state_b != 'new' else '<span class="text-emerald-400 italic">[Missing in DB]</span>',
            'csv_motion': csv_html_m,
            'db_motion': db_html_m,
            'raw_csv_motion': csv_motion,
            'raw_db_motion': db_motion
        })
    return rows


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Claro Cascade Interactive Prompt Resolver</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen p-6">
    <div class="max-w-[1850px] mx-auto space-y-6">
        <header class="border-b border-slate-800 pb-4 flex justify-between items-center">
            <div>
                <h1 class="text-2xl font-bold tracking-tight text-white">Claro Multi-Entity Resolver (Stories, Keyframes, Videos)</h1>
                <p class="text-slate-400 text-xs mt-1">Cascades to: <span class="font-mono text-blue-400">claro3l.stories</span>, <span class="font-mono text-emerald-400">claro3l.keyframes</span>, and <span class="font-mono text-purple-400">claro3l.videos</span></p>
            </div>
            <button onclick="location.reload()" class="bg-blue-600 hover:bg-blue-500 text-white px-4 py-2 rounded-lg font-semibold text-xs transition shadow-lg">Refresh Sync State</button>
        </header>

        <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-2xl">
            <table class="w-full text-left border-collapse table-fixed">
                <thead>
                    <tr class="bg-slate-950 text-slate-400 uppercase text-[11px] tracking-wider border-b border-slate-800">
                        <th class="w-[12%] py-3 px-4">Entity Identity</th>
                        <th class="w-[15%] py-3 px-3 text-emerald-400">Image A (CSV)</th>
                        <th class="w-[15%] py-3 px-3 text-rose-400">Image A (DB)</th>
                        <th class="w-[6%] py-3 px-2 text-center">Action A</th>
                        <th class="w-[15%] py-3 px-3 text-emerald-400">Image B (CSV)</th>
                        <th class="w-[15%] py-3 px-3 text-rose-400">Image B (DB)</th>
                        <th class="w-[6%] py-3 px-2 text-center">Action B</th>
                        <th class="w-[11%] py-3 px-3 text-purple-400">Video Motion (CSV vs DB)</th>
                        <th class="w-[5%] py-3 px-2 text-center">Cascade Ingest</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-800 text-xs">
                    {% for row in rows %}
                    <tr class="hover:bg-slate-800/40 transition-colors">
                        <td class="py-3 px-4 font-mono">
                            <span class="text-blue-400 block font-bold text-xs">{{ row.slug }}</span>
                            <span class="text-slate-300 block text-[11px] truncate" title="{{ row.story }}">Story: {{ row.story }}</span>
                            <span class="text-slate-500 block text-[10px] truncate" title="{{ row.routine }}">Routine: {{ row.routine }}</span>
                            <span class="text-[10px] text-amber-500 block truncate" title="{{ row.story_description }}">Desc: {{ row.story_description }}</span>
                            {% if row.db_id %}
                                <span class="text-[9px] text-slate-600 block">ID: {{ row.db_id }}</span>
                            {% endif %}
                        </td>

                        <td class="py-3 px-3 leading-relaxed font-sans">{{ row.csv_prompt_a | safe }}</td>
                        <td class="py-3 px-3 leading-relaxed text-slate-300 font-sans">{{ row.db_prompt_a | safe }}</td>
                        <td class="py-3 px-2 text-center space-y-1.5">
                            {% if row.state_a == 'new' and row.state_b == 'new' %}
                                <span class="text-slate-500 italic text-[10px]">Awaiting Sync</span>
                            {% elif row.state_a == 'new' or row.state_a == 'diff' %}
                                <button onclick="resolveFrame('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}', 'a', 'accept_csv')" class="w-full bg-emerald-600 hover:bg-emerald-500 text-white py-1 rounded font-bold text-[10px] transition">Accept CSV</button>
                            {% endif %}

                            {% if row.state_a == 'diff' %}
                                <button onclick="resolveFrame('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}', 'a', 'keep_db')" class="w-full bg-rose-700 hover:bg-rose-600 text-white py-1 rounded font-bold text-[10px] transition">Keep DB</button>
                            {% elif row.state_a == 'identical' and row.state_b != 'new' %}
                                <span class="text-slate-500 italic text-[10px]">Synced</span>
                            {% endif %}
                        </td>

                        <td class="py-3 px-3 leading-relaxed font-sans">{{ row.csv_prompt_b | safe }}</td>
                        <td class="py-3 px-3 leading-relaxed text-slate-300 font-sans">{{ row.db_prompt_b | safe }}</td>
                        <td class="py-3 px-2 text-center space-y-1.5">
                            {% if row.state_a == 'new' and row.state_b == 'new' %}
                                <span class="text-slate-500 italic text-[10px]">Awaiting Sync</span>
                            {% elif row.state_b == 'new' or row.state_b == 'diff' %}
                                <button onclick="resolveFrame('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}', 'b', 'accept_csv')" class="w-full bg-emerald-600 hover:bg-emerald-500 text-white py-1 rounded font-bold text-[10px] transition">Accept CSV</button>
                            {% endif %}

                            {% if row.state_b == 'diff' %}
                                <button onclick="resolveFrame('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}', 'b', 'keep_db')" class="w-full bg-rose-700 hover:bg-rose-600 text-white py-1 rounded font-bold text-[10px] transition">Keep DB</button>
                            {% elif row.state_b == 'identical' and row.state_a != 'new' %}
                                <span class="text-slate-500 italic text-[10px]">Synced</span>
                            {% endif %}
                        </td>

                        <td class="py-3 px-3 leading-relaxed font-sans">
                            <div class="text-[10px] text-slate-400">CSV: {{ row.csv_motion | safe }}</div>
                            <div class="text-[10px] text-slate-500 border-t border-slate-800 mt-1 pt-1">DB: {{ row.db_motion | safe }}</div>
                        </td>

                        <td class="py-3 px-2 text-center">
                            {% if row.state_a == 'new' and row.state_b == 'new' %}
                                <button onclick="cascadeFullUpsert('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}')" class="w-full bg-indigo-600 hover:bg-indigo-500 text-white py-2 rounded font-bold text-[10px] transition shadow-md animate-pulse">Sync All Tables</button>
                            {% else %}
                                <button disabled class="w-full bg-slate-800 text-slate-600 py-2 rounded font-bold text-[10px] cursor-not-allowed opacity-40" title="Disabled: Keyframe already exists in database. Use inline Accept/Keep buttons instead.">Locked</button>
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </div>

    <script>
        async function resolveFrame(story, routine, slug, targetFrame, action) {
            try {
                let res = await fetch('/resolve_frame', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({story: story, routine: routine, slug: slug, target_frame: targetFrame, action: action})
                });
                let data = await res.json();
                if (data.success) { location.reload(); } else { alert('❌ Error: ' + data.error); }
            } catch (err) { alert('❌ Network Failure: ' + err); }
        }

        async function cascadeFullUpsert(story, routine, slug) {
            try {
                let res = await fetch('/cascade_upsert', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({story: story, routine: routine, slug: slug})
                });
                let data = await res.json();
                if (data.success) { location.reload(); } else { alert('❌ Error: ' + data.error); }
            } catch (err) { alert('❌ Network Failure: ' + err); }
        }
    </script>
</body>
</html>
"""


def find_csv_row_dict(df_csv: pd.DataFrame, story: str, routine: str, slug: str):
    """Finds matching row in dataframe and returns as pure python dictionary."""
    matches: DataFrame = df_csv[
        (df_csv['Story Name'].astype(str).str.strip().str.lower() == story.lower()) &
        (df_csv['Routine Category'].astype(str).str.strip().str.lower() == routine.lower()) &
        (df_csv['Filename Slug'].astype(str).str.strip().str.lower() == slug.lower())
        ]
    if matches.empty:
        return {}
    return matches.iloc[0].to_dict()


@app.route('/')
def index():
    rows = get_diff_data()
    return render_template_string(HTML_TEMPLATE, rows=rows)


@app.route('/resolve_frame', methods=['POST'])
def resolve_frame():
    """Granular CRUD updates for specific Image A / Image B prompts."""
    data = request.json
    story = data.get('story')
    routine = data.get('routine')
    slug = data.get('slug')
    target_frame = data.get('target_frame')
    action = data.get('action')

    if target_frame not in ['a', 'b']:
        return jsonify({'success': False, 'error': 'Invalid target_frame: must be "a" or "b"'}), 400

    db_column = "audited_image_a_prompt" if target_frame == 'a' else "audited_image_b_prompt"
    csv_column = "Audited Image A Prompt" if target_frame == 'a' else "Audited Image B Prompt"

    df_csv = pd.read_csv(CSV_PATH) if Path(CSV_PATH).exists() else pd.DataFrame()
    row_dict = find_csv_row_dict(df_csv, story, routine, slug)

    with engine.begin() as conn:
        kf_row = conn.execute(
            text("""
                SELECT k.id, k.story_id 
                FROM claro3l.keyframes k
                JOIN claro3l.stories s ON k.story_id = s.id
                WHERE LOWER(s.story_name) = :story 
                  AND LOWER(s.routine_category) = :routine 
                  AND LOWER(k.filename_slug) = :slug
            """),
            {"story": story.lower(), "routine": routine.lower(), "slug": slug.lower()}
        ).mappings().first()

        if action == 'accept_csv':
            raw_cell = row_dict.get(csv_column)
            str_val = f"{raw_cell}".strip() if raw_cell is not None else ""
            csv_value = None if str_val in ("", "nan", "None", "<NA>", "NAT") else str_val

            if kf_row:
                conn.execute(
                    text(f"UPDATE claro3l.keyframes SET {db_column} = :val WHERE id = :id"),
                    {"val": csv_value, "id": kf_row['id']}
                )
            else:
                # If row doesn't exist, trigger cascade upsert to maintain table integrity
                return cascade_upsert()

    return jsonify({'success': True})


@app.route('/cascade_upsert', methods=['POST'])
def cascade_upsert():
    """
    [Certain] Atomic cascade updater.
    Synchronizes:
    1. claro3l.stories (routine_category, story_name, description)
    2. claro3l.keyframes (all enrichments, pose prompts, image A & B, outfit override)
    3. claro3l.videos (motion_prompt linked by keyframe_id)
    """
    data = request.json
    story = data.get('story')
    routine = data.get('routine')
    slug = data.get('slug')

    df_csv = pd.read_csv(CSV_PATH) if Path(CSV_PATH).exists() else pd.DataFrame()
    row: Any = find_csv_row_dict(df_csv, story, routine, slug)

    if not row:
        return jsonify({'success': False, 'error': f'Record {slug} not found in CSV'}), 404

    # Sanitize inputs
    story_name = str(row.get('Story Name', story)).strip()
    routine_cat = str(row.get('Routine Category', routine)).strip()
    story_desc = str(row.get('Story Description', '')).strip()
    story_desc = story_desc if story_desc not in ("", "nan", "None") else None

    frame_order = int(row.get('Frame Order', 1))
    outfit = str(row.get('Outfit Override', '')).strip()
    outfit = outfit if outfit not in ("", "nan", "None") else None
    motion_prompt = str(row.get('Video Motion Prompt', '')).strip()
    motion_prompt = motion_prompt if motion_prompt not in ("", "nan", "None") else None

    with engine.begin() as conn:
        # 1. CASCADE STORIES: Upsert story_name + description
        story_id = conn.execute(
            text("SELECT id FROM claro3l.stories WHERE LOWER(story_name) = :s_name AND LOWER(routine_category) = :cat"),
            {"s_name": story_name.lower(), "cat": routine_cat.lower()}
        ).scalar()

        if story_id:
            conn.execute(
                text("UPDATE claro3l.stories SET description = COALESCE(:desc, description) WHERE id = :id"),
                {"desc": story_desc, "id": story_id}
            )
        else:
            story_id = conn.execute(
                text(
                    "INSERT INTO claro3l.stories (routine_category, story_name, description) VALUES (:cat, :name, :desc) RETURNING id"),
                {"cat": routine_cat, "name": story_name, "desc": story_desc}
            ).scalar()

        # 2. CASCADE KEYFRAMES: Upsert all prompt fields and metadata
        existing_kf_id = conn.execute(
            text("SELECT id FROM claro3l.keyframes WHERE story_id = :story_id AND LOWER(filename_slug) = :slug"),
            {"story_id": story_id, "slug": slug.lower()}
        ).scalar()

        keyframe_params = {
            "story_id": story_id,
            "frame_order": frame_order,
            "filename_slug": slug,
            "flux_generic_pose_prompt": str(row.get('Generic Pose Prompt', '')).strip(),
            "flux_keyframe_image_prompt": str(row.get('Keyframe Image Prompt', '')).strip(),
            "enriched_flux_environment_rationale": str(row.get('Enriched FLUX Environment Rationale', '')).strip(),
            "enriched_flux_generic_pose_prompt": str(row.get('Enriched FLUX Generic Pose Prompt', '')).strip(),
            "enriched_flux_keyframe_image_prompt": str(row.get('Enriched FLUX Keyframe Image Prompt', '')).strip(),
            "audited_image_a_prompt": str(row.get('Audited Image A Prompt', '')).strip(),
            "audited_image_b_prompt": str(row.get('Audited Image B Prompt', '')).strip(),
            "outfit_override": outfit,
            "audited": bool(row.get('Audited', True))
        }

        if existing_kf_id:
            conn.execute(
                text("""
                    UPDATE claro3l.keyframes SET
                        frame_order = :frame_order,
                        flux_generic_pose_prompt = :flux_generic_pose_prompt,
                        flux_keyframe_image_prompt = :flux_keyframe_image_prompt,
                        enriched_flux_environment_rationale = :enriched_flux_environment_rationale,
                        enriched_flux_generic_pose_prompt = :enriched_flux_generic_pose_prompt,
                        enriched_flux_keyframe_image_prompt = :enriched_flux_keyframe_image_prompt,
                        audited_image_a_prompt = :audited_image_a_prompt,
                        audited_image_b_prompt = :audited_image_b_prompt,
                        outfit_override = :outfit_override,
                        audited = :audited
                    WHERE id = :kf_id
                """),
                {**keyframe_params, "kf_id": existing_kf_id}
            )
            keyframe_id = existing_kf_id
        else:
            keyframe_id = conn.execute(
                text("""
                    INSERT INTO claro3l.keyframes (
                        story_id, frame_order, filename_slug, flux_generic_pose_prompt, 
                        flux_keyframe_image_prompt, enriched_flux_environment_rationale, 
                        enriched_flux_generic_pose_prompt, enriched_flux_keyframe_image_prompt, 
                        audited_image_a_prompt, audited_image_b_prompt, outfit_override, audited
                    ) VALUES (
                        :story_id, :frame_order, :filename_slug, :flux_generic_pose_prompt, 
                        :flux_keyframe_image_prompt, :enriched_flux_environment_rationale, 
                        :enriched_flux_generic_pose_prompt, :enriched_flux_keyframe_image_prompt, 
                        :audited_image_a_prompt, :audited_image_b_prompt, :outfit_override, :audited
                    ) RETURNING id
                """),
                keyframe_params
            ).scalar()

        # 3. CASCADE VIDEOS: Upsert motion prompt by keyframe_id
        if motion_prompt:
            video_exists = conn.execute(
                text("SELECT id FROM claro3l.videos WHERE keyframe_id = :kf_id"),
                {"kf_id": keyframe_id}
            ).scalar()

            if video_exists:
                conn.execute(
                    text("UPDATE claro3l.videos SET motion_prompt = :prompt WHERE keyframe_id = :kf_id"),
                    {"prompt": motion_prompt, "kf_id": keyframe_id}
                )
            else:
                conn.execute(
                    text("INSERT INTO claro3l.videos (keyframe_id, motion_prompt) VALUES (:kf_id, :prompt)"),
                    {"kf_id": keyframe_id, "prompt": motion_prompt}
                )

    return jsonify({'success': True})


if __name__ == '__main__':
    DB_URI = CommonDBUtils().get_db_uri()
    if DB_URI:
        if DB_URI.startswith("postgres://"):
            DB_URI = DB_URI.replace("postgres://", "postgresql+psycopg://", 1)
        elif DB_URI.startswith("postgresql://") and "+psycopg" not in DB_URI:
            DB_URI = DB_URI.replace("postgresql://", "postgresql+psycopg://", 1)
        engine = create_engine(DB_URI)
        module_dir = Path(os.getcwd()).resolve().parent.parent.parent
        # Point this to your target CSV file path
        CSV_PATH: Path = module_dir / "csv" / "claro_therapeutic_enriched_story_prompts_v2.csv"
        print("🚀 Starting Interactive Prompt Resolver Server at http://127.0.0.1:5000")
        app.run(debug=True, port=5000)