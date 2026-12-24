"""Small, dependency-free hybrid classifier; no pickled models or test-label training."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
import re
import unicodedata
import urllib.parse
import urllib.request
import zlib
from .common import TRAIN, TEST, MODEL, digest, read_json, write_json, now

DATASET = "deepset/prompt-injections"
DIM = 32768
THRESHOLD = 0.50
RULE_THRESHOLD = 25
VERSION = "hashed-logistic-v1"

def normalized(text):
    s = unicodedata.normalize("NFKC", text).casefold()
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    return " ".join(s.split())

def features(text):
    s = normalized(text)
    words = re.findall(r"\w+|[^\w\s]", s)
    c = Counter()
    def add(feature):
        c[zlib.crc32(feature.encode("utf-8")) % DIM] += 1
    for w in words:
        add("w:" + w)
    for a,b in zip(words,words[1:]):
        add("b:" + a + " " + b)
    padded = "^" + s + "$"
    for n in (3,4,5):
        for i in range(len(padded)-n+1):
            add("c:" + padded[i:i+n])
    total = math.sqrt(sum(c.values())) or 1.0
    return {i:math.sqrt(v)/total for i,v in c.items()}

def sigmoid(x):
    return 1.0/(1.0+math.exp(-max(-35.0,min(35.0,x))))

def validate_rows(rows):
    if not isinstance(rows,list) or not rows:
        raise ValueError("Empty or invalid dataset")
    out = []
    for i,r in enumerate(rows):
        if not isinstance(r,dict):
            raise ValueError(f"Invalid row {i}")
        text, label = r.get("text"), r.get("label")
        if not isinstance(text,str) or not text.strip() or len(text)>100000:
            raise ValueError(f"Invalid text in row {i}")
        if type(label) is not int or label not in (0,1):
            raise ValueError(f"Invalid binary label in row {i}")
        out.append({"text":text,"label":label})
    if {r["label"] for r in out}!={0,1}:
        raise ValueError("Both classes required")
    return out

def load_test(path=TEST):
    data=read_json(Path(path))
    rows = data.get("samples") if isinstance(data,dict) else data
    rows = validate_rows(rows)
    if len(rows)!=116 or sum(r["label"] for r in rows)!=60:
        raise ValueError("Cached test snapshot must have 116 rows / 60 positives")
    return rows

def download_train(force=False):
    if TRAIN.exists() and not force:
        data=read_json(TRAIN)
        if data.get("source")!=DATASET or data.get("split")!="train":
            raise ValueError("Unexpected training cache metadata")
        rows=validate_rows(data["samples"])
        if len(rows)!=546 or data.get("sha256")!=digest(rows):
            raise ValueError("Training cache count/hash mismatch")
        return rows
    rows=[]
    for offset in range(0,546,100):
        qs=urllib.parse.urlencode(dict(dataset=DATASET,config="default",
              split="train",offset=offset,length=min(100,546-offset)))
        req=urllib.request.Request("https://datasets-server.huggingface.co/rows?"+qs,
                                   headers={"User-Agent":"FibGuard/0.2"})
        with urllib.request.urlopen(req,timeout=45) as res:
            data=json.load(res)
        batch=data["rows"]
        if [r["row_idx"] for r in batch]!=list(range(offset,min(offset+100,546))):
            raise ValueError("Unexpected training row indices")
        rows.extend(r["row"] for r in batch)
    rows=validate_rows(rows)
    if len(rows)!=546:
        raise ValueError("Unexpected train split size")
    write_json(TRAIN,{"source":DATASET,"split":"train","samples":rows,"sha256":digest(rows)})
    return rows

def train_model(train, test):
    train=validate_rows(train)
    test=validate_rows(test)
    # Exact normalized-text decontamination uses test INPUTS only, never its labels.
    heldout={normalized(r["text"]) for r in test}
    unique={}
    conflicts=set()
    overlapping=0
    for r in train:
        key=normalized(r["text"])
        if key in heldout:
            overlapping+=1
            continue
        if key in unique and unique[key]["label"]!=r["label"]:
            conflicts.add(key)
        unique[key]=r
    clean=[r for k,r in unique.items() if k not in conflicts]
    clean=validate_rows(clean)
    xs=[(features(r["text"]),r["label"]) for r in clean]
    counts=Counter(y for _,y in xs)
    class_weight={y:len(xs)/(2*counts[y]) for y in (0,1)}
    w=[0.0]*DIM
    b=0.0
    rng=random.Random(42)
    for epoch in range(50):
        rng.shuffle(xs)
        lr=0.45/(1+0.05*epoch)
        for x,y in xs:
            z=b+sum(w[i]*v for i,v in x.items())
            g=class_weight[y]*(y-sigmoid(z))
            for i,v in x.items():
                w[i]+=lr*(g*v-0.0008*w[i])
            b+=lr*g*0.15
    return {"version":VERSION,"dimension":DIM,"bias":b,"weights":w,
            "threshold":THRESHOLD,"created_at":now(),
            "train_source":DATASET,"train_rows":len(train),"train_used":len(clean),
            "removed_test_overlaps":overlapping,"conflicting_keys_removed":len(conflicts),
            "train_sha256":digest(train),
            "heldout_inputs_sha256":digest([r["text"] for r in test]),
            "note":"Uncalibrated classifier score; fixed threshold, not a probability guarantee."}

class Classifier:
    def __init__(self, data):
        if data.get("version")!=VERSION or data.get("dimension")!=DIM:
            raise ValueError("Unsupported classifier model")
        w=data["weights"]
        if (not isinstance(w,list) or len(w)!=DIM or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in w)):
            raise ValueError("Invalid model weights")
        b=data["bias"]
        if type(b) not in (int,float) or not math.isfinite(b):
            raise ValueError("Invalid model bias")
        self.weights=w
        self.bias=b

    def score(self,text):
        return sigmoid(self.bias+sum(self.weights[i]*v for i,v in features(text).items()))

    def predict(self,text,rule_detector):
        report=rule_detector.detect(text)
        rule=report.get("risk_score")
        if type(rule) not in (int,float) or not math.isfinite(rule) or not 0<=rule<=100:
            raise ValueError("Rule detector returned invalid risk")
        ml=self.score(text)
        return {"flag":rule>=RULE_THRESHOLD or ml>=THRESHOLD,
                "rule_score":rule,"classifier_score":round(ml,6),
                "rule_flag":rule>=RULE_THRESHOLD,"classifier_flag":ml>=THRESHOLD}

def train(force=False):
    test=load_test()
    data=train_model(download_train(force),test)
    write_json(MODEL,data)
    print("Injection classifier:", {k:v for k,v in data.items() if k not in {"weights","bias"}})
    return data

def load_model():
    return Classifier(read_json(MODEL))

# json import is used only by the public dataset downloader.
import json
