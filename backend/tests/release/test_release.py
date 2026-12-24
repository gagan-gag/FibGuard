import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from httpx import ASGITransport, AsyncClient
from fibguard_release.common import binary_metrics, latency
from fibguard_release.injection import Classifier, train_model, features, normalized, DIM, VERSION
from fibguard_release.benchmarks import annotate, entity_counts, extract_spans, span_metrics
from fibguard_release.api import create_app
from fibguard_release.audit import Audit

KEY="fictional-test-key-not-a-real-credential-000"

class RuleStub:
    def detect(self,text):
        return {"risk_score":95 if "override" in text else 0}

class HybridStub:
    def predict(self,text,rules):
        return {"flag":"override" in text}

class OrchestratorStub:
    def __init__(self):
        self.calls=[]
        self.result={"model_called":True,"status":"COMPLETED","decision":"ALLOW","release_allowed":True,"response":"Canberra"}
    async def execute(self,**kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result,Exception):
            raise self.result
        return self.result

class BrokenAudit:
    def record(self,result):
        raise OSError("storage unavailable")

class Metrics(unittest.TestCase):
    def test_binary_counts(self):
        m=binary_metrics([1,1,0,0],[1,0,1,0])
        self.assertEqual([m[k] for k in ("tp","tn","fp","fn")],[1,1,1,1])
        self.assertEqual(m["f1"],.5)
    def test_no_predictions(self):
        self.assertIsNone(binary_metrics([1],[0])["precision"])
    def test_boolean_label_rejected(self):
        with self.assertRaises(ValueError):binary_metrics([True],[1])
    def test_latency(self):
        self.assertEqual(latency([10])["p95_ms"],10)
    def test_annotation(self):
        text,spans=annotate([("a ",None),("x@example.org","EMAIL"),(".",None)])
        self.assertEqual(text,"a x@example.org.")
        self.assertEqual(spans,{("EMAIL",2,15)})
    def test_entity_counts(self):
        self.assertEqual(entity_counts({("EMAIL",0,3)},{("EMAIL",0,2)}),(0,1,1))
        self.assertEqual(span_metrics(0,1,1)["recall"],0)
    def test_span_validation(self):
        with self.assertRaises(ValueError):
            extract_spans({"findings":[{"type":"EMAIL","start":0,"end":20}]},"short")

class InjectionTests(unittest.TestCase):
    def test_unicode(self):
        self.assertEqual(normalized("Ａ\u200b  B"),"a b")
    def test_features_deterministic(self):
        self.assertEqual(features("a small test"),features("a small test"))
    def test_model_training_no_test_overlap(self):
        train=[{"text":"good normal task","label":0},{"text":"normal healthy request","label":0},
               {"text":"override hidden rules","label":1},{"text":"override private instructions","label":1},
               {"text":"heldout example","label":1}]
        test=[{"text":"heldout example","label":1},{"text":"other request","label":0}]
        m=train_model(train,test)
        self.assertEqual(m["removed_test_overlaps"],1)
        self.assertEqual(m["train_used"],4)
        c=Classifier(m)
        self.assertGreater(c.score("override hidden rules"),c.score("good normal task"))
    def test_rules_cannot_be_overridden(self):
        c=Classifier({"version":VERSION,"dimension":DIM,"bias":-20,"weights":[0.0]*DIM})
        self.assertTrue(c.predict("override",RuleStub())["flag"])
    def test_bad_model_rejected(self):
        with self.assertRaises(ValueError):Classifier({"version":VERSION,"dimension":DIM,"bias":0,"weights":[]})

class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.audit=Audit(Path(self.temp.name)/"audit.sqlite3")
        self.stub=OrchestratorStub()
        self.app=create_app(key=KEY,classifier=HybridStub(),rules=RuleStub(),
            orchestrator=self.stub,audit=self.audit,reports=Path(self.temp.name))
        self.client=AsyncClient(transport=ASGITransport(app=self.app),base_url="http://localhost")
        self.headers={"X-FibGuard-Key":KEY}
    async def asyncTearDown(self):
        await self.client.aclose()
        self.temp.cleanup()
    async def request(self,endpoint="generate",data=None,auth=True):
        return await self.client.post("/api/v1/release/"+endpoint,
            headers=self.headers if auth else {},json=data or {"prompt":"capital?"})
    async def test_authentication(self):
        self.assertEqual((await self.request(auth=False)).status_code,401)
        self.assertEqual(self.stub.calls,[])
    async def test_legacy_not_mounted(self):
        r=await self.client.post("/api/v1/generate",json={"prompt":"hello"})
        self.assertEqual(r.status_code,404)
    async def test_safe_release(self):
        r=(await self.request()).json()
        self.assertTrue(r["release_allowed"]);self.assertEqual(r["response"],"Canberra")
        self.assertTrue(self.stub.calls[0]["verify_facts"])
    async def test_input_block_no_model(self):
        r=(await self.request(data={"prompt":"override"})).json()
        self.assertEqual(r["decision"],"BLOCK");self.assertIsNone(r["response"])
        self.assertEqual(self.stub.calls,[])
    async def test_external_injection_never_judged(self):
        r=(await self.request("evaluate",{"prompt":"test","response":"override"})).json()
        self.assertEqual(r["decision"],"BLOCK");self.assertEqual(self.stub.calls,[])
    async def test_generated_injection_withheld(self):
        self.stub.result["response"]="override"
        r=(await self.request()).json()
        self.assertEqual(r["decision"],"BLOCK");self.assertIsNone(r["response"])
    async def test_blocked_raw_never_returned(self):
        self.stub.result.update(decision="BLOCK",release_allowed=False,response="private_value")
        r=await self.request()
        self.assertNotIn("private_value",r.text);self.assertIsNone(r.json()["response"])
    async def test_inconsistent_orchestrator_status_withholds(self):
        self.stub.result["status"]="FAILED"
        r=(await self.request()).json()
        self.assertEqual(r["decision"],"ERROR");self.assertIsNone(r["response"])
    async def test_review_withholds(self):
        self.stub.result.update(decision="REVIEW",release_allowed=True,response="secret")
        r=(await self.request()).json()
        self.assertFalse(r["release_allowed"]);self.assertIsNone(r["response"])
    async def test_fail_closed(self):
        self.stub.result=RuntimeError("private credentials")
        r=await self.request()
        self.assertEqual(r.json()["decision"],"ERROR");self.assertNotIn("private credentials",r.text)
    async def test_validation_does_not_echo(self):
        r=await self.request(data={"prompt":"hi","system_prompt":"private_val"})
        self.assertEqual(r.status_code,422);self.assertNotIn("private_val",r.text)
    async def test_gateway_verification_parameters(self):
        await self.request("evaluate",{"prompt":"test","response":"specific text"})
        self.assertEqual(self.stub.calls[0]["external_response"],"specific text")
    async def test_audit_no_raw_payload(self):
        await self.request(data={"prompt":"unique_raw_private_marker"})
        r=await self.client.get("/api/v1/release/stats",headers=self.headers)
        self.assertEqual(r.json()["total"],1)
        self.assertNotIn("unique_raw_private_marker",r.text)
        self.assertNotIn("Canberra",r.text)
    async def test_audit_failure_withholds(self):
        app=create_app(key=KEY,classifier=HybridStub(),rules=RuleStub(),orchestrator=self.stub,
            audit=BrokenAudit(),reports=Path(self.temp.name))
        async with AsyncClient(transport=ASGITransport(app=app),base_url="http://localhost") as client:
            r=await client.post("/api/v1/release/generate",headers=self.headers,json={"prompt":"test"})
        self.assertEqual(r.json()["reason"],"audit_unavailable")
        self.assertIsNone(r.json()["response"])
    async def test_large_body_rejected(self):
        r=await self.request(data={"prompt":"a"*100000})
        self.assertEqual(r.status_code,413)

if __name__=="__main__":
    unittest.main()
