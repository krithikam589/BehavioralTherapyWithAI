import os
import difflib
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, render_template_string, request, jsonify
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

from db.common_db_utils import CommonDBUtils

load_dotenv()
app = Flask(__name__)

def get_diff_data():
    """Loads CSV and DB records, computes word diffs, and returns row states."""
    query = "SELECT id, audited_prompt FROM claro3l.keyframes ORDER BY id ASC;"
    df_db = pd.read_sql(query, con=engine)
    df_csv = pd.read_csv(CSV_PATH)

    if 'id' not in df_csv.columns:
        df_csv['id'] = range(1, len(df_csv) + 1)

    merged_df = pd.merge(df_csv, df_db, on='id', how='outer', suffixes=('_csv', '_db'))

    rows = []
    for _, row in merged_df.iterrows():
        raw_id: Any = row.get('id')
        # Defensively sanitize row_id to prevent float conversion (.0) or NaN corruption from outer joins
        if pd.isna(raw_id):
            row_id = len(rows) + 1
        else:
            try:
                row_id = int(raw_id)
            except (ValueError, TypeError):
                row_id = raw_id

        c_prompt = row.get('Audited Prompt', '')
        d_prompt = row.get('audited_prompt', pd.NA)

        is_new = bool(
            pd.isna(d_prompt) or not str(d_prompt).strip() or str(d_prompt).strip().lower() in ("nan", "none", "nat"))

        # Safely construct filename slug
        default_slug = f'frame_{row_id}'
        slug_val: Any = row.get('Filename Slug')
        if pd.isna(slug_val) or not str(slug_val).strip():
            slug = default_slug
        else:
            slug = str(slug_val).strip()

        if is_new:
            rows.append({
                'id': row_id,
                'type': 'new',
                'csv_prompt': c_prompt,
                'db_prompt': '[None - New Insertion]',
                'status': 'Pending Ingestion',
                'routine': row.get('Routine Category', 'Uncategorized'),
                'story': row.get('Story Name', 'New Story'),
                'slug': slug
            })
        else:
            diff = list(difflib.ndiff(str(d_prompt).split(), str(c_prompt).split()))
            csv_html, db_html = [], []
            for token in diff:
                code, word = token[:2], token[2:]
                if code == '  ':
                    csv_html.append(word)
                    db_html.append(word)
                elif code == '+ ':
                    csv_html.append(
                        f'<span style="background-color: #064e3b; color: #34d399; font-weight: bold; padding: 2px 4px; border-radius: 4px;">{word}</span>')
                elif code == '- ':
                    db_html.append(
                        f'<span style="background-color: #4c0519; color: #fb7185; font-weight: bold; padding: 2px 4px; border-radius: 4px;">{word}</span>')

            rows.append({
                'id': row_id,
                'type': 'diff' if str(c_prompt) != str(d_prompt) else 'identical',
                'csv_prompt': " ".join(csv_html),
                'db_prompt': " ".join(db_html),
                'raw_csv': c_prompt,
                'raw_db': d_prompt,
                'status': 'Synced' if str(c_prompt) == str(d_prompt) else 'Modified'
            })
    return rows


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Claro Interactive Prompt Resolver</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-900 text-slate-100 min-h-screen p-8">
    <div class="max-w-7xl mx-auto space-y-8">
        <header class="border-b border-slate-800 pb-6 flex justify-between items-center">
            <div>
                <h1 class="text-3xl font-bold tracking-tight">Interactive Prompt Conflict Resolver</h1>
                <p class="text-slate-400 mt-1">Cherry-pick differences or ingest new CSV rows into relational tables.</p>
            </div>
            <button onclick="location.reload()" class="bg-blue-600 hover:bg-blue-500 text-white px-4 py-2 rounded-lg font-semibold text-sm transition">Refresh State</button>
        </header>

        <div class="bg-slate-800 border border-slate-700 rounded-xl overflow-hidden shadow-2xl">
            <table class="w-full text-left border-collapse">
                <thead>
                    <tr class="bg-slate-900/80 text-slate-400 uppercase text-xs tracking-wider border-b border-slate-700">
                        <th class="py-4 px-6">ID</th>
                        <th class="py-4 px-6">CSV Version (Modified / New)</th>
                        <th class="py-4 px-6">Database Version (Original)</th>
                        <th class="py-4 px-6 text-center">Resolution Action</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-700 text-sm">
                    {% for row in rows %}
                    <tr class="hover:bg-slate-700/50 transition-colors {% if row.type == 'new' %}bg-emerald-950/20{% endif %}">
                        <td class="py-4 px-6 font-mono text-slate-400">
                            {{ row.id }} {% if row.type == 'new' %}<span class="text-xs text-emerald-400 block font-bold">NEW</span>{% endif %}
                        </td>
                        <td class="py-4 px-6 leading-relaxed">{{ row.csv_prompt | safe }}</td>
                        <td class="py-4 px-6 leading-relaxed text-slate-300">{{ row.db_prompt | safe }}</td>
                        <td class="py-4 px-6 text-center space-x-2">
                            {% if row.type == 'new' %}
                            <button onclick="addNewKeyframe({{ row.id }})" class="bg-emerald-600 hover:bg-emerald-500 text-white px-3 py-1.5 rounded text-xs font-bold transition">Insert to DB</button>
                            {% elif row.type != 'identical' %}
                            <button onclick="resolve({{ row.id }}, 'accept_csv')" class="bg-emerald-600 hover:bg-emerald-500 text-white px-3 py-1.5 rounded text-xs font-bold transition">Accept CSV</button>
                            <button onclick="resolve({{ row.id }}, 'keep_db')" class="bg-rose-600 hover:bg-rose-500 text-white px-3 py-1.5 rounded text-xs font-bold transition">Keep DB</button>
                            {% else %}
                            <span class="text-xs text-slate-500 italic">No Changes</span>
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </div>
    <script>
        async function resolve(id, action) {
            let res = await fetch('/resolve', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({id: id, action: action})
            });
            let data = await res.json();
            if(data.success) {
                alert('✅ Resolution applied successfully!');
                location.reload();
            } else {
                alert('❌ Error: ' + data.error);
            }
        }

        async function addNewKeyframe(id) {
            let res = await fetch('/add_keyframe', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({id: id})
            });
            let data = await res.json();
            if(data.success) {
                alert('✅ New keyframe inserted into stories, keyframes, and videos successfully!');
                location.reload();
            } else {
                alert('❌ Error: ' + data.error);
            }
        }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    rows = get_diff_data()
    return render_template_string(HTML_TEMPLATE, rows=rows)


@app.route('/resolve', methods=['POST'])
def resolve_conflict():
    data = request.json
    row_id = data.get('id')
    action = data.get('action')  # 'accept_csv' or 'keep_db'

    df_csv = pd.read_csv(CSV_PATH)
    if 'id' not in df_csv.columns:
        df_csv['id'] = range(1, len(df_csv) + 1)

    row_match = df_csv[df_csv['id'] == row_id]
    if row_match.empty:
        return jsonify({'success': False, 'error': 'Row ID not found in CSV'})

    csv_text = row_match.iloc[0]['Audited Prompt']

    with engine.begin() as conn:
        if action == 'accept_csv':
            # Overwrite DB with CSV version
            conn.execute(
                text("UPDATE claro3l.keyframes SET audited_prompt = :prompt WHERE id = :id"),
                {"prompt": csv_text, "id": row_id}
            )
        elif action == 'keep_db':
            # Overwrite CSV row with DB version so they sync up
            res = conn.execute(text("SELECT audited_prompt FROM claro3l.keyframes WHERE id = :id"),
                               {"id": row_id}).fetchone()
            if res and res[0]:
                db_text = res[0]
                df_csv.loc[df_csv['id'] == row_id, 'Audited Prompt'] = db_text
                df_csv.to_csv(CSV_PATH, index=False, encoding='utf-8-sig')

    return jsonify({'success': True})


@app.route('/add_keyframe', methods=['POST'])
def add_new_keyframe():
    data = request.json
    row_id = data.get('id')

    df_csv = pd.read_csv(CSV_PATH)
    if 'id' not in df_csv.columns:
        df_csv['id'] = range(1, len(df_csv) + 1)

    row_match = df_csv[df_csv['id'] == row_id]
    if row_match.empty:
        return jsonify({'success': False, 'error': 'Row ID not found in CSV'})

    row = row_match.iloc[0]
    routine_cat = row.get('Routine Category', 'Uncategorized')
    story_name = row.get('Story Name', 'New Story')
    story_desc = row.get('Story Description', '')
    filename_slug = row.get('Filename Slug', f'frame_{row_id}')
    outfit = row.get('Outfit Override', '')
    motion_prompt = row.get('Video Motion Prompt', '')

    with engine.begin() as conn:

        # 1. Check if keyframe already exists by filename_slug
        existing_kf = conn.execute(
            text("SELECT s.routine_category, s.story_name, kf.filename_slug "
                 "FROM claro3l.stories as s JOIN claro3l.keyframes as kf ON s.id = kf.story_id "
                 "WHERE filename_slug = :slug and routine_category= :routine_cat and story_name = :story_name"),
            {"slug": filename_slug, "routine_cat": routine_cat, "story_name": story_name}
        ).scalar()

        if existing_kf:
            return jsonify(
                {'success': False, 'error': 'This keyframe already exists in the database.'})

        # 2. Resolve Parent Story (Insert if missing, else grab ID)
        story_id = conn.execute(
            text("SELECT id FROM claro3l.stories WHERE story_name = :s_name"),
            {"s_name": story_name}
        ).scalar()

        if not story_id:
            story_id = conn.execute(
                text(
                    "INSERT INTO claro3l.stories (routine_category, story_name, description) VALUES (:cat, :name, :desc) RETURNING id"),
                {"cat": routine_cat, "name": story_name, "desc": story_desc if pd.notna(story_desc) else None}
            ).scalar()

        # 3. Insert into Keyframes table

        keyframe_id = conn.execute(
            text("""
                INSERT INTO claro3l.keyframes (story_id, frame_order, filename_slug, flux_generic_pose_prompt, flux_keyframe_image_prompt,
                                               enriched_flux_environment_rationale, enriched_flux_generic_pose_prompt,
                                               enriched_flux_keyframe_image_prompt,audited_prompt, outfit_override, audited)
                                               VALUES (:story_id, :frame_order, :filename_slug, :flux_generic_pose_prompt, :flux_keyframe_image_prompt,
                                                       :enriched_flux_environment_rationale, :enriched_flux_generic_pose_prompt,
                                                       :enriched_flux_keyframe_image_prompt, :audited_prompt, :outfit_override, :audited)
                                        RETURNING id;
                """),
            {
                "story_id": story_id,
                "frame_order": int(row['Frame Order']),
                "filename_slug": row['Filename Slug'].strip(),
                "flux_generic_pose_prompt":row['Generic Pose Prompt'].strip(),
                "flux_keyframe_image_prompt":row['Keyframe Image Prompt'].strip(),
                "enriched_flux_environment_rationale":row['Enriched FLUX Environment Rationale'].strip(),
                "enriched_flux_generic_pose_prompt":row['Enriched FLUX Generic Pose Prompt'].strip(),
                "enriched_flux_keyframe_image_prompt":row['Enriched FLUX Keyframe Image Prompt'].strip(),
                "audited_prompt":row['Audited Prompt'].strip(),
                "outfit_override": outfit if pd.notna(outfit) and str(outfit).strip() != "" else None,
                "audited": row['Audited']
            }
        ).scalar()

        # 4. Insert into Videos table if motion prompt exists
        if pd.notna(motion_prompt) and str(motion_prompt).strip() != "":
            conn.execute(
                text("""
                    INSERT INTO claro3l.videos (keyframe_id, motion_prompt)
                    VALUES (:kf_id, :m_prompt);
                """),
                {"kf_id": keyframe_id, "m_prompt": str(motion_prompt).strip()}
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
        module_dir = Path(os.getcwd()).resolve().parent.parent
        # Point this to your target CSV file path
        CSV_PATH: Path = module_dir / "csv" / "claro_therapeutic_enriched_story_prompts_v2.csv"
        print("🚀 Starting Interactive Prompt Resolver Server at http://127.0.0.1:5000")
        app.run(debug=True, port=5000)