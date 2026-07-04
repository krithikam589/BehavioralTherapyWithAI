import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List

# Configuration
DB_PATH = Path("db/educational_app_persistence.db")
MIGRATIONS_DIR = Path("migrations")
BACKUP_DIR = Path("db_backups")


def ensure_environment():
    """Guarantees that directories and tracking tables exist."""
    MIGRATIONS_DIR.mkdir(exist_ok=True)
    BACKUP_DIR.mkdir(exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Initialize tracking table inside SQLite
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            filename TEXT NOT NULL,
            applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def create_database_backup() -> Path:
    """Takes a snapshot of the database before altering schema definitions."""
    if not DB_PATH.exists():
        # Nothing to back up yet
        return Path()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"{DB_PATH.stem}_pre_migration_{timestamp}.db"
    shutil.copy2(DB_PATH, backup_path)
    print(f"📦 Secure backup created at: {backup_path}")
    return backup_path


def get_applied_versions() -> set:
    """Queries applied versions from the tracking table."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT version FROM schema_migrations")
    applied = {row[0] for row in cursor.fetchall()}
    conn.close()
    return applied


def find_migration_scripts() -> List[tuple]:
    """
    Scans the migrations folder for .sql scripts.
    Expects files to be formatted as: 0001_description.sql, 0002_description.sql
    """
    scripts = []
    for file in MIGRATIONS_DIR.glob("*.sql"):
        match = re.match(r"^(\d+)_", file.name)
        if match:
            version = int(match.group(1))
            scripts.append((version, file))

    # Strictly sort numerically to preserve chronological execution
    scripts.sort(key=lambda x: x[0])
    return scripts


def apply_migrations():
    """Executes unapplied migrations in chronological order inside transactional blocks."""
    ensure_environment()

    scripts = find_migration_scripts()
    if not scripts:
        print("💡 No SQL migration scripts found in the 'migrations/' directory.")
        return

    applied_versions = get_applied_versions()
    unapplied_scripts = [(ver, path) for ver, path in scripts if ver not in applied_versions]

    if not unapplied_scripts:
        print("✨ Database schema is up-to-date. No migrations needed.")
        return

    # Create backup prior to executing modifications
    backup_file = create_database_backup()

    conn = sqlite3.connect(DB_PATH)
    # Turn off autocommit to ensure strict transaction isolation
    conn.isolation_level = None
    cursor = conn.cursor()

    try:
        for version, path in unapplied_scripts:
            print(f"🚀 Applying Migration [{version:04d}]: {path.name}...")

            with open(path, "r", encoding="utf-8") as f:
                sql_content = f.read()

            # Begin manual transaction
            cursor.execute("BEGIN TRANSACTION;")

            # Execute script statements
            cursor.executescript(sql_content)

            # Log successful execution in tracking metadata
            cursor.execute(
                "INSERT INTO schema_migrations (version, filename) VALUES (?, ?)",
                (version, path.name)
            )

            # Commit changes for this migration script block
            cursor.execute("COMMIT;")
            print(f"✅ Migration [{version:04d}] applied successfully.")

    except Exception as e:
        print(f"\n❌ Fatal Error during migration processing: {e}")
        try:
            print("🔄 Attempting transaction rollback...")
            cursor.execute("ROLLBACK;")
        except sqlite3.OperationalError:
            pass  # Transaction was not open or already closed

        conn.close()

        # Execute recovery sequence if backup exists
        if backup_file.exists():
            print(f"⚠️ Restoring database to safe state from: {backup_file.name}")
            shutil.copy2(backup_file, DB_PATH)
            print("🔄 Recovery complete. Schema unaltered.")
        return

    conn.close()
    print("\n🎉 Schema synchronization completed successfully.")


if __name__ == "__main__":
    import re

    apply_migrations()