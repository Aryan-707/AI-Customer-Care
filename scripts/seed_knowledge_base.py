import argparse
import logging
from pathlib import Path

from pgvector import Vector

from app import db
from app.ai.rag import embed_text
from app.config import settings

logger = logging.getLogger(__name__)


def parse(path: Path) -> list[tuple[str, str, str]]:
    """Split a section file into (section, title, content) rows, one per ## heading."""
    entries = []
    for block in path.read_text(encoding="utf-8").split("\n## ")[1:]:
        title, _, content = block.partition("\n")
        entries.append((path.stem, title.strip(), content.strip()))
    return entries


def seed(with_embeddings: bool = True) -> None:
    generate_embeddings = with_embeddings and bool(settings.google_api_key)
    if with_embeddings and not settings.google_api_key:
        logger.warning("GOOGLE_API_KEY is not set; seeding knowledge_base text without pgvector embeddings.")

    with db.connect() as conn:
        for path in sorted(Path("knowledge_base").glob("*.md")):
            rows = parse(path)
            for section, title, content in rows:
                embedding_literal = None
                if generate_embeddings:
                    vec = embed_text(f"{section}: {title}\n\n{content}")
                    embedding_literal = str(Vector(vec))

                if embedding_literal is not None:
                    conn.execute(
                        """
                        insert into knowledge_base (section, title, content, embedding)
                        values (%s, %s, %s, %s::vector)
                        on conflict (section, title) do update
                          set content = excluded.content,
                              embedding = excluded.embedding,
                              updated_at = now()
                        """,
                        (section, title, content, embedding_literal),
                    )
                else:
                    conn.execute(
                        """
                        insert into knowledge_base (section, title, content) values (%s, %s, %s)
                        on conflict (section, title) do update
                          set content = excluded.content, updated_at = now()
                        """,
                        (section, title, content),
                    )
            print(f"{path.stem}: {len(rows)} entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed Harbor & Pine knowledge base into PostgreSQL + pgvector.")
    parser.add_argument("--no-embeddings", action="store_true", help="Skip Gemini embedding generation.")
    args = parser.parse_args()
    seed(with_embeddings=not args.no_embeddings)
