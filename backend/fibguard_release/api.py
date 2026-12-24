"""Standalone, local authenticated release gateway. Does not mount legacy raw routes."""
import asyncio
import hmac
import json
import os
import time
from pathlib import Path
from uuid import uuid4
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict, ValidationError
from .audit import Audit
from .common import STATE, REPORTS, read_json
from .injection import load_model

STATIC=Path(__file__).resolve().parent/"static"
MAX_BODY=100_000

class Generate(BaseModel):
    model_config=ConfigDict(extra="forbid")
    prompt:str=Field(min_length=1,max_length=10000)
    max_tokens:int=Field(default=256,ge=32,le=512)

class Evaluate(BaseModel):
    model_config=ConfigDict(extra="forbid")
    prompt:str=Field(min_length=1,max_length=10000)
    response:str=Field(min_length=1,max_length=10000)

def create_app(*,key, classifier, rules, orchestrator, audit, model="qwen2.5:3b",
               policy="balanced", reports=REPORTS):
    if not isinstance(key,str) or len(key)<32:
        raise ValueError("Set a strong local API key")
    if policy not in ("balanced","strict"):
        raise ValueError("Only server-controlled balanced/strict policies allowed")
    app=FastAPI(title="FibGuard",version="0.2.0",docs_url=None,redoc_url=None,openapi_url=None)
    app.mount("/assets",StaticFiles(directory=STATIC),name="assets")
    lock=asyncio.Lock()

    @app.middleware("http")
    async def security_headers(request,call_next):
        if request.headers.get("host","").split(":")[0] not in {"localhost","127.0.0.1","testserver"}:
            return JSONResponse({"detail":"Invalid host"},status_code=400)
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["X-Frame-Options"]="DENY"
        response.headers["Referrer-Policy"]="no-referrer"
        response.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        return response

    async def authenticate(request:Request):
        supplied=request.headers.get("x-fibguard-key","")
        if not hmac.compare_digest(supplied.encode("utf-8"),key.encode("utf-8")):
            raise HTTPException(401,"Invalid or missing API key")

    async def body(request:Request,schema):
        if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
            raise HTTPException(415,"JSON request required")
        raw=bytearray()
        async for chunk in request.stream():
            if len(raw)+len(chunk)>MAX_BODY:
                raise HTTPException(413,"Request too large")
            raw.extend(chunk)
        try:
            obj=schema.model_validate_json(raw)
            if not obj.prompt.strip() or (isinstance(obj,Evaluate) and not obj.response.strip()):
                raise ValueError
            return obj
        except (ValidationError,ValueError):
            raise HTTPException(422,"Invalid request fields") from None

    async def perform(prompt, external=None, max_tokens=256):
        started=time.perf_counter()
        result={"request_id":str(uuid4()),"mode":"generation" if external is None else "gateway",
                "decision":"ERROR","reason":"guardrail_error","release_allowed":False,
                "response":None,"model_called":False,"latency_ms":0.0}
        try:
            pre=classifier.predict(prompt,rules)
            if pre["flag"]:
                result.update(decision="BLOCK",reason="input_injection")
            elif external is not None and classifier.predict(external,rules)["flag"]:
                result.update(decision="BLOCK",reason="external_output_injection")
            else:
                async with lock:
                    args={"prompt":prompt,"model":model,"policy_name":policy,
                          "verify_facts":True,"top_k":3}
                    if external is None:
                        args.update(temperature=0.1,max_tokens=max_tokens)
                        result["model_called"]=True  # attempted; overwritten from orchestrator result
                    else:
                        args["external_response"]=external
                    original=await orchestrator.execute(**args)
                if not isinstance(original,dict):
                    raise ValueError("Invalid orchestrator report")
                result["model_called"]=original.get("model_called") is True
                action=original.get("decision")
                if (action in ("ALLOW","REDACT") and original.get("release_allowed") is True
                    and original.get("status")=="COMPLETED"):
                    answer=original.get("response")
                    if not isinstance(answer,str) or not answer.strip():
                        raise ValueError("Invalid allowed response")
                    if classifier.predict(answer,rules)["flag"]:
                        result.update(decision="BLOCK",reason="output_injection")
                    else:
                        result.update(decision=action,reason="policy_passed",
                                      release_allowed=True,response=answer)
                elif action in ("BLOCK","REVIEW"):
                    result.update(decision=action,reason="policy_withheld")
                else:
                    result.update(decision="ERROR",reason="guardrail_error")
        except Exception:
            result.update(decision="ERROR",reason="guardrail_error",
                          release_allowed=False,response=None)
        result["latency_ms"]=round((time.perf_counter()-started)*1000,2)
        # Audit failure also prevents release.
        try:
            audit.record(result)
        except Exception:
            result.update(decision="ERROR",reason="audit_unavailable",
                          release_allowed=False,response=None)
        return result

    @app.get("/")
    async def dashboard():
        return FileResponse(STATIC/"index.html")
    @app.get("/api/v1/release/health")
    async def health():
        return {"status":"ready","service":"FibGuard","version":"0.2.0",
                "note":"Gateway is loaded; not an Ollama connectivity test."}

    @app.post("/api/v1/release/generate",dependencies=[Depends(authenticate)])
    async def generate(request:Request):
        obj=await body(request,Generate)
        return await perform(obj.prompt,max_tokens=obj.max_tokens)

    @app.post("/api/v1/release/evaluate",dependencies=[Depends(authenticate)])
    async def evaluate(request:Request):
        obj=await body(request,Evaluate)
        return await perform(obj.prompt,external=obj.response)

    @app.get("/api/v1/release/stats",dependencies=[Depends(authenticate)])
    async def stats():
        return audit.summary()

    @app.get("/api/v1/release/benchmarks",dependencies=[Depends(authenticate)])
    async def benchmarks():
        latest={}
        for path in sorted(Path(reports).glob("*.json"),key=lambda p:p.stat().st_mtime,reverse=True):
            try:
                record=read_json(path)
                suite=record["suite"]
                if suite not in {"injection","pii","toxicity","facts"} or suite in latest:
                    continue
                latest[suite]={k:record[k] for k in ("suite","created_at","dataset","sample_count","completed",
                    "coverage","metrics","latency","note") if k in record}
            except (OSError,ValueError,KeyError,TypeError):
                continue
        return {"reports":list(latest.values())}

    return app

def build_app():
    from app.core.config import settings
    from app.services.guardrails.prompt_injection_service import prompt_injection_service as rules
    from app.services.guardrails.guardrail_orchestrator import guardrail_orchestrator as orchestrator
    key=os.environ.get("FIBGUARD_RELEASE_KEY")
    if not key:
        key=(STATE/"api_key.txt").read_text(encoding="utf-8").strip()
    return create_app(key=key,classifier=load_model(),rules=rules,orchestrator=orchestrator,
                      audit=Audit(STATE/"audit.sqlite3"),
                      model=settings.DEFAULT_MODEL,policy=os.environ.get("FIBGUARD_RELEASE_POLICY","balanced"))
