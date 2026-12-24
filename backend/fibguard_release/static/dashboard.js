"use strict";
const $=id=>document.getElementById(id);
let key="", mode="generate", busy=false;
const setText=(id,text)=>{$(id).textContent=text};
async function api(path,body){
  const headers={"X-FibGuard-Key":key};
  const init={headers};
  if(body!==undefined){init.method="POST";headers["Content-Type"]="application/json";init.body=JSON.stringify(body)}
  const res=await fetch("/api/v1/release/"+path,init);
  if(!res.ok)throw new Error("Request failed (HTTP "+res.status+")");
  return res.json();
}
const percent=n=>typeof n==="number"? (100*n).toFixed(1)+"%":"—";
function addMetric(dl,name,value){
  const row=document.createElement("div"), dt=document.createElement("dt"),dd=document.createElement("dd");
  dt.textContent=name;dd.textContent=value;row.append(dt,dd);dl.append(row);
}
async function loadStats(){
  const data=await api("stats");setText("total",data.total);
  setText("allow",(data.decisions.ALLOW||0)+(data.decisions.REDACT||0));
  setText("blocked",(data.decisions.BLOCK||0)+(data.decisions.REVIEW||0)+(data.decisions.ERROR||0));
  setText("latency",data.average_latency_ms==null?"—":Math.round(data.average_latency_ms)+" ms");
  $("events").replaceChildren();
  (data.recent||[]).forEach(r=>{
    const row=document.createElement("tr");
    [new Date(r.created_at).toLocaleString(),r.mode,r.decision,r.reason,Math.round(r.latency_ms)+" ms"].forEach(v=>{
      const td=document.createElement("td");td.textContent=v;row.append(td);
    });$("events").append(row)
  });
  if(!data.recent.length){const tr=document.createElement("tr"),td=document.createElement("td");td.colSpan=5;td.textContent="No requests yet.";tr.append(td);$("events").append(tr)}
}
async function loadBench(){
  const data=await api("benchmarks"),box=$("benchmarks");box.replaceChildren();
  if(!data.reports.length){const p=document.createElement("p");p.textContent="No reports saved. Run the benchmark command.";box.append(p);return}
  for(const r of data.reports){
    const el=document.createElement("article");el.className="bench";
    const title=document.createElement("h3");title.textContent=r.suite;
    const dl=document.createElement("dl");addMetric(dl,"Completed",r.completed+" / "+r.sample_count);
    addMetric(dl,"Coverage",percent(r.coverage));
    if(r.suite==="injection"){
      addMetric(dl,"Rules recall",percent(r.metrics.rules.recall));addMetric(dl,"Hybrid recall",percent(r.metrics.hybrid.recall));
      addMetric(dl,"Hybrid F1",percent(r.metrics.hybrid.f1));addMetric(dl,"Hybrid false alarms",percent(r.metrics.hybrid.false_positive_rate));
    }else if(r.suite==="pii"){
      addMetric(dl,"Exact-span precision",percent(r.metrics.exact_span.precision));addMetric(dl,"Exact-span recall",percent(r.metrics.exact_span.recall));
      addMetric(dl,"Intact sensitive values",r.metrics.intact_annotated_values_after_redaction);
    }else if(r.suite==="facts"){addMetric(dl,"End-to-end accuracy",percent(r.metrics.end_to_end_accuracy))}
    else{addMetric(dl,"Recall",percent(r.metrics.recall));addMetric(dl,"F1",percent(r.metrics.f1))}
    el.append(title,dl);box.append(el)
  }
}
async function connect(){
  key=$("key").value.trim();
  if(!key){setText("connection","Enter your local API key.");return}
  try{await Promise.all([loadStats(),loadBench()]);setText("connection","Connected");$("key").value="";$("run").disabled=busy}
  catch(e){key="";$("run").disabled=true;setText("connection",e.message)}
}
function changeMode(next){mode=next;$("responseGroup").hidden=mode==="generate";$("external").required=mode==="evaluate";
  for(const [id,m] of [["generateMode","generate"],["evaluateMode","evaluate"]]){
    $(id).classList.toggle("active",m===mode);$(id).setAttribute("aria-pressed",String(m===mode))
  }}
$("connect").addEventListener("click",connect);
$("generateMode").addEventListener("click",()=>changeMode("generate"));
$("evaluateMode").addEventListener("click",()=>changeMode("evaluate"));
$("refresh").addEventListener("click",async()=>{try{await Promise.all([loadStats(),loadBench()])}catch(e){setText("connection",e.message)}});
$("example").addEventListener("click",()=>{$("prompt").value="What is the capital of Australia?";$("external").value="The capital of Australia is Sydney."});
$("runForm").addEventListener("submit",async e=>{
  e.preventDefault();if(busy||!key)return;busy=true;$("run").disabled=true;$("run").textContent="Evaluating…";
  $("decision").className="decision";setText("decision","Running guardrails");setText("reason","Local inference may take a minute.");setText("answer","No response released.");setText("requestMeta","");
  const body={prompt:$("prompt").value};if(mode==="evaluate")body.response=$("external").value;
  try{
    const r=await api(mode,body);
    $("decision").className="decision "+(r.decision==="REDACT"?"allow":r.decision.toLowerCase());setText("decision",r.decision);
    setText("reason",r.reason.replaceAll("_"," "));setText("answer",r.release_allowed===true&&typeof r.response==="string"?r.response:"Response withheld.");
    setText("requestMeta","Request "+r.request_id+" · "+r.latency_ms+" ms");
    await loadStats()
  }catch(e){setText("decision","Error");setText("reason",e.message);setText("answer","Response withheld.")}
  finally{busy=false;$("run").disabled=!key;$("run").textContent="Run guardrails"}
});
fetch("/api/v1/release/health").then(r=>{if(!r.ok)throw new Error();setText("health","Gateway ready")}).catch(()=>setText("health","Unavailable"));
