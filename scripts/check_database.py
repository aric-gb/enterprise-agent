from sqlalchemy import text

from app.db.session import SessionLocal


def main() -> None:
    with SessionLocal() as db:
        database_name = db.execute(text("SELECT current_database()")).scalar_one()

        port = db.execute(text("SHOW port")).scalar_one()
        server_version = db.execute(text("SHOW server_version")).scalar_one()

        vector_version = db.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()

        print(f"database={database_name}")
        print(f"port={port}")
        print(f"server_version={server_version}")
        print(f"vector_version={vector_version}")


if __name__ == "__main__":
    main()
