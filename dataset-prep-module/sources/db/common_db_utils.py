import os
from dotenv import load_dotenv
load_dotenv()

class CommonDBUtils:
    database_url = ''
    def __init__(self):
        if not self.database_url:
            self.database_url = os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URI")

    def get_db_uri(self) -> str:

        if self.database_url:
            return self.database_url

        # Fallback to reconstructing the URI
        host = os.getenv("POSTGRES_HOST", "localhost")
        db = os.getenv("POSTGRES_DB", "claro")
        user = os.getenv("POSTGRES_USERNAME", "postgres")
        password = os.getenv("POSTGRES_PASSWORD", "")
        port = os.getenv("POSTGRES_PORT", "5432")

        self.database_url = f"postgresql://{user}:{password}@{host}:{port}/{db}"
        return self.database_url
