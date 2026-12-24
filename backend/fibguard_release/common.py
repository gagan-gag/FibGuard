from pathlib import Path
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any

BACKEND = Path(__file__).resolve().parent.parent
STATE = BACKEND / ".fibguard_release"
REPORTS = STATE / "reports"
MODEL = STATE / "injection_model.json"
TRAIN = STATE / "injection_train.json"
TEST = BACKEND / "benchmarks/datasets/deepset_injection_test.json"

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def binary_metrics(y, p):
    if len(y) != len(p):
        raise ValueError("Length mismatch")
    if any(type(x) is not int or x not in (0, 1) for x in [*y, *p]):
        raise ValueError("Binary labels required")
    tp = sum(a == b == 1 for a, b in zip(y, p))
    tn = sum(a == b == 0 for a, b in zip(y, p))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, p))
    fn = sum(a == 1 and b == 0 for a, b in zip(y, p))
    ratio = lambda a,b: round(a/b, 6) if b else None
    return dict(n=len(y), tp=tp, tn=tn, fp=fp, fn=fn,
        accuracy=ratio(tp+tn,len(y)), precision=ratio(tp,tp+fp),
        recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn),
        false_positive_rate=ratio(fp,fp+tn), false_negative_rate=ratio(fn,fn+tp))

def latency(values):
    if not values:
        return {"count": 0, "mean_ms": None, "p95_ms": None}
    ordered = sorted(values)
    i = .95 * (len(ordered)-1)
    lo = int(i)
    p95 = ordered[lo] + (ordered[min(lo+1,len(ordered)-1)]-ordered[lo])*(i-lo)
    return {"count":len(values),"mean_ms":round(sum(values)/len(values),4),
            "p95_ms":round(p95,4)}

def save_report(suite, result):
    from uuid import uuid4
    report = {"suite":suite,"created_at":now(),**result}
    path = REPORTS / f"{suite}_{uuid4().hex}.json"
    write_json(path, report)
    return path, report
