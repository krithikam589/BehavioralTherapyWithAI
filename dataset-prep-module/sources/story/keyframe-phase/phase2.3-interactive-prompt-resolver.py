import os
import difflib
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request, jsonify
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

from db.common_db_utils import CommonDBUtils

load_dotenv()
app = Flask(__name__)

def get_diff_data():
    """Loads CSV and DB records, computes word diffs, and returns row states matched by composite unique key."""
    # Query database including parent story information to construct the composite key
    query = """
        SELECT k.id, s.story_name, s.routine_category, k.filename_slug, k.audited_prompt 
        FROM claro3l.keyframes k
        JOIN claro3l.stories s ON k.story_id = s.id
        ORDER BY k.id ASC;
    """
    df_db = pd.read_sql(query, con=engine)
    df_csv = pd.read_csv(CSV_PATH)

    # Ensure mandatory columns exist in CSV
    for col in ['Story Name', 'Routine Category', 'Filename Slug', 'Audited Prompt']:
        if col not in df_csv.columns:
            if col == 'Filename Slug':
                df_csv['Filename Slug'] = [f"frame_{i + 1}" for i in range(len(df_csv))]
            else:
                df_csv[col] = 'Uncategorized'

    # Rename for merge alignment
    df_csv = df_csv.rename(columns={
        'Story Name': 'story_name',
        'Routine Category': 'routine_category',
        'Filename Slug': 'filename_slug',
        'Audited Prompt': 'csv_prompt'
    })
    df_db = df_db.rename(columns={'audited_prompt': 'db_prompt'})

    # Normalize composite key components (lowercase & strip)
    for col in ['story_name', 'routine_category', 'filename_slug']:
        df_csv[col] = df_csv[col].astype(str).str.strip().str.lower()
        df_db[col] = df_db[col].astype(str).str.strip().str.lower()

    # Merge strictly on the composite unique key
    merge_keys = ['story_name', 'routine_category', 'filename_slug']
    merged_df = pd.merge(df_csv, df_db, on=merge_keys, how='outer', suffixes=('_csv', '_db'))

    rows = []
    for _, row in merged_df.iterrows():
        story = row.get('story_name', 'unknown_story')
        routine = row.get('routine_category', 'unknown_routine')
        slug = row.get('filename_slug', 'unknown_slug')
        db_id = row.get('id', None)
        c_prompt = row.get('csv_prompt', '')
        d_prompt = row.get('db_prompt', pd.NA)

        is_new = bool(
            pd.isna(d_prompt) or not str(d_prompt).strip() or str(d_prompt).strip().lower() in ("nan", "none", "nat"))
        is_deleted_in_csv = pd.isna(c_prompt) or not str(c_prompt).strip()

        # Create a unique compound identifier for frontend routing actions
        composite_key = f"{story}|{routine}|{slug}"

        if is_new:
            rows.append({
                'key': composite_key,
                'id': f"NEW",
                'db_id': None,
                'story': story,
                'routine': routine,
                'slug': slug,
                'type': 'new',
                'csv_prompt': c_prompt,
                'db_prompt': '[None - Missing in Database]',
                'status': 'Pending Ingestion'
            })
        elif is_deleted_in_csv:
            rows.append({
                'key': composite_key,
                'id': db_id,
                'db_id': db_id,
                'story': story,
                'routine': routine,
                'slug': slug,
                'type': 'deleted',
                'csv_prompt': '[None - Deleted from CSV]',
                'db_prompt': d_prompt,
                'status': 'Orphaned in DB'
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
                'key': composite_key,
                'id': db_id,
                'db_id': db_id,
                'story': story,
                'routine': routine,
                'slug': slug,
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
                <p class="text-slate-400 mt-1">Composite Key Matched (Story Name + Routine Category + Filename Slug).</p>
            </div>
            <button onclick="location.reload()" class="bg-blue-600 hover:bg-blue-500 text-white px-4 py-2 rounded-lg font-semibold text-sm transition">Refresh State</button>
        </header>

        <div class="bg-slate-800 border border-slate-700 rounded-xl overflow-hidden shadow-2xl">
            <table class="w-full text-left border-collapse">
                <thead>
                    <tr class="bg-slate-900/80 text-slate-400 uppercase text-xs tracking-wider border-b border-slate-700">
                        <th class="py-4 px-6">Composite Identity</th>
                        <th class="py-4 px-6">CSV Version (Modified / New)</th>
                        <th class="py-4 px-6">Database Version (Original)</th>
                        <th class="py-4 px-6 text-center">Resolution Action</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-700 text-sm">
                    {% for row in rows %}
                    <tr class="hover:bg-slate-700/50 transition-colors {% if row.type == 'new' %}bg-emerald-950/20{% elif row.type == 'deleted' %}bg-rose-950/20{% endif %}">
                        <td class="py-4 px-6 font-mono text-slate-400">
                            <span class="text-xs text-blue-400 block font-bold">Slug: {{ row.slug }}</span>
                            <span class="text-[11px] text-slate-300 block">Story: {{ row.story }}</span>
                            <span class="text-[10px] text-slate-500 block">Routine: {{ row.routine }}</span>
                        </td>
                        <td class="py-4 px-6 leading-relaxed">{{ row.csv_prompt | safe }}</td>
                        <td class="py-4 px-6 leading-relaxed text-slate-300">{{ row.db_prompt | safe }}</td>
                        <td class="py-4 px-6 text-center space-x-2">
                            {% if row.type == 'new' %}
                            <button onclick="addNewKeyframe('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}')" class="bg-emerald-600 hover:bg-emerald-500 text-white px-3 py-1.5 rounded text-xs font-bold transition">Insert to DB</button>
                            {% elif row.type == 'deleted' %}
                            <button onclick="deleteFromDb('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}', {{ row.db_id }})" class="bg-rose-600 hover:bg-rose-500 text-white px-3 py-1.5 rounded text-xs font-bold transition">Remove from DB</button>
                            {% elif row.type != 'identical' %}
                            <button onclick="resolve('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}', 'accept_csv')" class="bg-emerald-600 hover:bg-emerald-500 text-white px-3 py-1.5 rounded text-xs font-bold transition">Accept CSV</button>
                            <button onclick="resolve('{{ row.story }}', '{{ row.routine }}', '{{ row.slug }}', 'keep_db')" class="bg-rose-600 hover:bg-rose-500 text-white px-3 py-1.5 rounded text-xs font-bold transition">Keep DB</button>
                            {% else %}
                            <span class="text-xs text-slate-500 italic">Synced</span>
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </div>
    <script>
        async function resolve(story, routine, slug, action) {
            let res = await fetch('/resolve', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({story: story, routine: routine, slug: slug, action: action})
            });
            let data = await res.json();
            if(data.success) { location.reload(); } else { alert('❌ Error: ' + data.error); }
        }

        async function addNewKeyframe(story, routine, slug) {
            let res = await fetch('/add_keyframe', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({story: story, routine: routine, slug: slug})
            });
            let data = await res.json();
            if(data.success) { location.reload(); } else { alert('❌ Error: ' + data.error); }
        }

        async function deleteFromDb(story, routine, slug, dbId) {
            let res = await fetch('/delete_db', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({story: story, routine: routine, slug: slug, id: dbId})
            });
            let data = await res.json();
            if(data.success) { location.reload(); } else { alert('❌ Error: ' + data.error); }
        }
    </script>
</body>
</html>
"""


def find_csv_row(df_csv, story, routine, slug):
    match = df_csv[
        (df_csv['Story Name'].astype(str).str.strip().str.lower() == story) &
        (df_csv['Routine Category'].astype(str).str.strip().str.lower() == routine) &
        (df_csv['Filename Slug'].astype(str).str.strip().str.lower() == slug)
        ]
    return match


@app.route('/')
def index():
    rows = get_diff_data()
    return render_template_string(HTML_TEMPLATE, rows=rows)


@app.route('/resolve', methods=['POST'])
def resolve_conflict():
    data = request.json
    story = data.get('story')
    routine = data.get('routine')
    slug = data.get('slug')
    action = data.get('action')

    df_csv = pd.read_csv(CSV_PATH)
    row_match = find_csv_row(df_csv, story, routine, slug)
    if row_match.empty:
        return jsonify({'success': False, 'error': 'Row not found in CSV'})

    csv_text = row_match.iloc[0]['Prompt Text']

    with engine.begin() as conn:
        # Locate exact keyframe using the composite key join
        kf_id_query = text("""
            SELECT k.id FROM claro3l.keyframes k
            JOIN claro3l.stories s ON k.story_id = s.id
            WHERE LOWER(s.story_name) = :story 
              AND LOWER(s.routine_category) = :routine 
              AND LOWER(k.filename_slug) = :slug
        """)
        kf_id = conn.execute(kf_id_query, {"story": story, "routine": routine, "slug": slug}).scalar()

        if action == 'accept_csv' and kf_id:
            conn.execute(
                text("UPDATE claro3l.keyframes SET image_prompt = :prompt WHERE id = :id"),
                {"prompt": csv_text, "id": kf_id}
            )
        elif action == 'keep_db' and kf_id:
            db_text = conn.execute(text("SELECT image_prompt FROM claro3l.keyframes WHERE id = :id"),
                                   {"id": kf_id}).scalar()
            if db_text:
                idx = row_match.index[0]
                df_csv.loc[idx, 'Prompt Text'] = db_text
                df_csv.to_csv(CSV_PATH, index=False, encoding='utf-8-sig')

    return jsonify({'success': True})


@app.route('/add_keyframe', methods=['POST'])
def add_new_keyframe():
    data = request.json
    story = data.get('story')
    routine = data.get('routine')
    slug = data.get('slug')

    df_csv = pd.read_csv(CSV_PATH)
    row_match = find_csv_row(df_csv, story, routine, slug)
    if row_match.empty:
        return jsonify({'success': False, 'error': 'Row not found in CSV'})

    row = row_match.iloc[0]
    routine_cat = row.get('Routine Category', routine)
    story_name = row.get('Story Name', story)
    story_desc = row.get('Story Description', '')
    outfit = row.get('Outfit Override', '')
    motion_prompt = row.get('Video Motion Prompt', '')

    with engine.begin() as conn:
        # Check if composite keyframe already exists
        existing_kf = conn.execute(
            text("""
                SELECT k.id FROM claro3l.keyframes k
                JOIN claro3l.stories s ON k.story_id = s.id
                WHERE LOWER(s.story_name) = :story 
                  AND LOWER(s.routine_category) = :routine 
                  AND LOWER(k.filename_slug) = :slug
            """),
            {"story": story, "routine": routine, "slug": slug}
        ).scalar()

        if existing_kf:
            return jsonify(
                {'success': False, 'error': 'Keyframe with this composite identity already exists in the database.'})

        # Resolve parent story by name and routine
        story_id = conn.execute(
            text("SELECT id FROM claro3l.stories WHERE LOWER(story_name) = :s_name AND LOWER(routine_category) = :cat"),
            {"s_name": story, "cat": routine}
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
                                                       :enriched_flux_keyframe_image_prompt, :audited_image_a_prompt, :audited_image_b_prompt, :outfit_override, :audited)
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
                "audited_image_a_prompt":row['Audited Image A Prompt'].strip(),
                "audited_image_b_prompt": row['Audited Image B Prompt'].strip(),
                "outfit_override": outfit if pd.notna(outfit) and str(outfit).strip() != "" else None,
                "audited": row['Audited']
            }
        ).scalar()

        # 4. Insert into Videos table if motion prompt exists
        if pd.notna(motion_prompt) and str(motion_prompt).strip() != "":
            conn.execute(
                text("INSERT INTO claro3l.videos (keyframe_id, motion_prompt) VALUES (:kf_id, :m_prompt);"),
                {"kf_id": keyframe_id, "m_prompt": str(motion_prompt).strip()}
            )

    return jsonify({'success': True})


@app.route('/delete_db', methods=['POST'])
def delete_from_db():
    data = request.json
    db_id = data.get('id')
    story = data.get('story')
    routine = data.get('routine')
    slug = data.get('slug')

    with engine.begin() as conn:
        if db_id:
            conn.execute(text("DELETE FROM claro3l.keyframes WHERE id = :id"), {"id": db_id})
        else:
            conn.execute(
                text("""
                    DELETE FROM claro3l.keyframes k
                    USING claro3l.stories s
                    WHERE k.story_id = s.id
                      AND LOWER(s.story_name) = :story 
                      AND LOWER(s.routine_category) = :routine 
                      AND LOWER(k.filename_slug) = :slug
                """),
                {"story": story, "routine": routine, "slug": slug}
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