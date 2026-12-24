"""Metadata-only audit trail. No request/response bodies or model explanations."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from .common import now

class Audit:
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, mode TEXT NOT NULL,
                decision TEXT NOT NULL, reason TEXT NOT NULL, latency_ms REAL NOT NULL,
                model_called INTEGER NOT NULL)""")
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()
    def record(self,result):
        with self.connect() as db:
            db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)",(
                result["request_id"],now(),result["mode"],result["decision"],
                result["reason"],result["latency_ms"],int(result["model_called"])))
    def summary(self):
        with self.connect() as db:
            db.row_factory=sqlite3.Row
            counts={"ALLOW":0,"REDACT":0,"REVIEW":0,"BLOCK":0,"ERROR":0}
            counts.update({r[0]:r[1] for r in db.execute(
                "SELECT decision,COUNT(*) FROM events GROUP BY decision")})
            avg=db.execute("SELECT AVG(latency_ms) FROM events").fetchone()[0]
            recent=[dict(r) for r in db.execute(
                "SELECT * FROM events ORDER BY created_at DESC LIMIT 30")]
        return {"total":sum(counts.values()),"decisions":counts,
                "average_latency_ms":round(avg,2) if avg is not None else None,"recent":recent}
