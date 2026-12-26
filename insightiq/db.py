"""Run history. SQLite locally; set DATABASE_URL for PostgreSQL."""
import os
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Session

class Base(DeclarativeBase): pass

class Run(Base):
    __tablename__ = "runs"
    id = Column(Integer, primary_key=True)
    source = Column(String(200))
    rows = Column(Integer)
    created = Column(DateTime, default=lambda: datetime.now(timezone.utc))

def engine():
    e = create_engine(os.getenv("DATABASE_URL", "sqlite:///insightiq.db"))
    Base.metadata.create_all(e)
    return e

def log(source, rows):
    with Session(engine()) as s:
        s.add(Run(source=source[:200], rows=rows)); s.commit()

def history(limit=20):
    with Session(engine()) as s:
        q = select(Run).order_by(Run.id.desc()).limit(limit)
        return [{"source": r.source, "rows": r.rows, "created": r.created.isoformat()} for r in s.scalars(q)]
