"""Tiny agent integration using only Python's standard library."""
import json
import urllib.request
from typing import Optional

class FibGuardClient:
    def __init__(self,key:str,base_url:str="http://127.0.0.1:8010"):
        self.key=key;self.base_url=base_url.rstrip("/")
    def _post(self,endpoint,data):
        req=urllib.request.Request(self.base_url+"/api/v1/release/"+endpoint,
            data=json.dumps(data).encode("utf-8"),method="POST",
            headers={"Content-Type":"application/json","X-FibGuard-Key":self.key})
        with urllib.request.urlopen(req,timeout=600) as response:
            result=json.load(response)
        if result.get("release_allowed") is not True or result.get("decision") not in ("ALLOW","REDACT"):
            result["response"]=None
        return result
    def evaluate(self,prompt:str,response:str):
        return self._post("evaluate",{"prompt":prompt,"response":response})
    def generate(self,prompt:str,max_tokens:int=256):
        return self._post("generate",{"prompt":prompt,"max_tokens":max_tokens})
