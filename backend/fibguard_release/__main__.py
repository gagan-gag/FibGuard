import argparse
import asyncio
import json
import os
import secrets
from .common import STATE, MODEL
from .injection import train
from . import benchmarks

def ensure_key():
    STATE.mkdir(parents=True,exist_ok=True)
    path=STATE/"api_key.txt"
    if not path.exists():
        try:
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,"w",encoding="utf-8") as f:f.write(secrets.token_urlsafe(32)+"\n")
        except FileExistsError:pass
    return path

def run():
    parser=argparse.ArgumentParser(description="FibGuard release tooling")
    sub=parser.add_subparsers(dest="command",required=True)
    tr=sub.add_parser("train"); tr.add_argument("--refresh",action="store_true")
    be=sub.add_parser("benchmark");be.add_argument("--suite",choices=["all","injection","pii","toxicity","facts"],default="all")
    be.add_argument("--include-facts",action="store_true")
    be.add_argument("--model",default="qwen2.5:3b")
    se=sub.add_parser("serve");se.add_argument("--port",type=int,default=8010)
    sub.add_parser("key")
    args=parser.parse_args()
    if args.command=="train":
        train(args.refresh)
    elif args.command=="benchmark":
        jobs={"injection":benchmarks.run_injection,"pii":benchmarks.run_pii,
              "toxicity":benchmarks.run_toxicity,"facts":lambda:asyncio.run(benchmarks.run_facts(args.model))}
        names=(["injection","pii","toxicity"]+(["facts"] if args.include_facts else [])) if args.suite=="all" else [args.suite]
        for name in names:
            path,report=jobs[name]()
            print("\n====",name.upper(),"====")
            print(json.dumps({k:v for k,v in report.items() if k not in {"errors","mismatches"}},indent=2))
            print("Errors:",len(report["errors"]),"; report:",path)
    elif args.command=="key":
        print(ensure_key().read_text(encoding="utf-8").strip())
    elif args.command=="serve":
        ensure_key()
        if not MODEL.exists():
            parser.error("Train injection classifier first: python -m fibguard_release train")
        print(f"FibGuard dashboard: http://127.0.0.1:{args.port}")
        print("Get your API key in another terminal: python -m fibguard_release key")
        from .api import build_app
        import uvicorn
        uvicorn.run(build_app(),host="127.0.0.1",port=args.port,log_level="info")

if __name__=="__main__":
    run()
