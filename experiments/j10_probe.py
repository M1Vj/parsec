"""J10 probe: measure RAID per-attack/model/domain availability + streaming speed.
Idempotent, short (<10 min), prints compact JSON to stdout.
Output to /content/parsec_out/.
"""
import collections, json, os, time
REV="865cac74188466cb0c3b7574a10204007b57a459"
DATASET="liamdugan/raid"
OUT="/content/parsec_out"
os.makedirs(OUT, exist_ok=True)
T0=time.time()
def log(m): print(m, flush=True)
from datasets import load_dataset
ATTACKS=["none","alternative_spelling","article_deletion","homoglyph","insert_paragraphs","number","perplexity_misspelling","synonym","upper_lower","whitespace","zero_width_space","paraphrase"]
log("PROBE start rev="+REV[:12])
ds=load_dataset(DATASET,"raid",split="train",revision=REV,streaming=True)
max_rows=300000
n=0
per_attack=collections.Counter()
per_model=collections.Counter()
per_domain=collections.Counter()
per_attack_model=collections.Counter()
per_attack_human=collections.Counter()
per_attack_machine=collections.Counter()
per_domain_model=collections.Counter()
source_ids=set()
source_per_attack=collections.defaultdict(set)
t_stream=time.time()
for row in ds:
    n+=1
    a=row.get("attack"); m=row.get("model"); d=row.get("domain")
    per_attack[a]+=1
    per_model[m]+=1
    per_domain[d]+=1
    per_attack_model[(a,m)]+=1
    if m=="human":
        per_attack_human[a]+=1
    else:
        per_attack_machine[a]+=1
    sid=row.get("source_id")
    source_ids.add(sid)
    if len(source_per_attack[a])<50000:
        source_per_attack[a].add(sid)
    if n>=max_rows:
        break
    if n%50000==0:
        log(f"PROBE progress n={n} elapsed={time.time()-t_stream:.1f}s attacks={dict(per_attack)}")
stream_secs=time.time()-t_stream
log(f"PROBE streamed n={n} in {stream_secs:.1f}s rate={n/max(stream_secs,1):.1f} rows/s")
log("per_attack="+json.dumps(dict(per_attack),sort_keys=True))
log("per_model="+json.dumps(dict(per_model),sort_keys=True))
log("per_domain="+json.dumps(dict(per_domain),sort_keys=True))
# per (attack,model) top
pam={f"{a}/{m}":c for (a,m),c in per_attack_model.items()}
log("per_attack_model="+json.dumps(pam,sort_keys=True))
log("human_per_attack="+json.dumps(dict(per_attack_human),sort_keys=True))
log("machine_per_attack="+json.dumps(dict(per_attack_machine),sort_keys=True))
log(f"distinct_source_ids_in_{n}={len(source_ids)}")
spa={a:len(s) for a,s in source_per_attack.items()}
log("distinct_source_per_attack="+json.dumps(spa,sort_keys=True))
# Focused: for single-model candidates, count per attack for chatgpt, gpt4, llama-chat, mistral
for cand in ["chatgpt","gpt4","llama-chat","mistral","mpt","cohere"]:
    d={a:per_attack_model.get((a,cand),0) for a in ATTACKS}
    log(f"CAND model={cand} per_attack="+json.dumps(d,sort_keys=True))
# Focused: per attack per domain for abstracts vs all
summary={
 "n_streamed":n,"stream_secs":round(stream_secs,1),
 "per_attack":dict(per_attack),"per_model":dict(per_model),"per_domain":dict(per_domain),
 "human_per_attack":dict(per_attack_human),"machine_per_attack":dict(per_attack_machine),
 "distinct_source":len(source_ids),"distinct_source_per_attack":spa,
}
open(os.path.join(OUT,"probe.json"),"w").write(json.dumps(summary,indent=2,sort_keys=True))
log("PROBE done total="+f"{time.time()-T0:.1f}s")
log("SUMMARY "+json.dumps(summary,sort_keys=True))
