"""J10 probe3: find domain boundary + zero_width_space + per-domain source counts.
Streams up to 900k rows (about 3 min at 5k/s). Prints progress every 100k.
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
ds=load_dataset(DATASET,"raid",split="train",revision=REV,streaming=True)
n=0
per_domain=collections.Counter()
per_attack=collections.Counter()
zw_first=None
domain_first_seen={}
sources_per_domain=collections.defaultdict(set)
llama_per_da=collections.Counter()
human_per_da=collections.Counter()
for row in ds:
    n+=1
    a=row.get("attack"); m=row.get("model"); d=row.get("domain")
    per_domain[d]+=1; per_attack[a]+=1
    if d not in domain_first_seen:
        domain_first_seen[d]=n
        log(f"NEW DOMAIN {d} at n={n} attacks_so_far={dict(per_attack)}")
    if a=="zero_width_space" and zw_first is None:
        zw_first=n
        log(f"ZERO_WIDTH_SPACE first at n={n} domain={d} model={m}")
    if m=="llama-chat":
        llama_per_da[(d,a)]+=1
    if m=="human":
        human_per_da[(d,a)]+=1
    s=sources_per_domain[d]
    if len(s)<60000:
        s.add(row.get("source_id"))
    if n%100000==0:
        spd={k:len(v) for k,v in sources_per_domain.items()}
        log(f"PROBE3 n={n} elapsed={time.time()-T0:.1f}s domains={dict(per_domain)} attacks={dict(per_attack)} src_per_domain={spd}")
    if n>=900000:
        break
log(f"PROBE3 done n={n} elapsed={time.time()-T0:.1f}s")
log("per_domain="+json.dumps(dict(per_domain),sort_keys=True))
log("per_attack="+json.dumps(dict(per_attack),sort_keys=True))
log("domain_first_seen="+json.dumps(domain_first_seen,sort_keys=True))
log(f"zw_first={zw_first}")
spd={k:len(v) for k,v in sources_per_domain.items()}
log("sources_per_domain="+json.dumps(spd,sort_keys=True))
# llama/human per (domain,attack)
for d in sorted(per_domain):
    lh={a:{"h":human_per_da.get((d,a),0),"l":llama_per_da.get((d,a),0)} for a in ATTACKS}
    log(f"D {d} "+json.dumps(lh,sort_keys=True))
summary={"n":n,"per_domain":dict(per_domain),"per_attack":dict(per_attack),
 "domain_first_seen":domain_first_seen,"zw_first":zw_first,"sources_per_domain":spd,
 "llama_per_da":{f"{k[0]}/{k[1]}":v for k,v in llama_per_da.items()},
 "human_per_da":{f"{k[0]}/{k[1]}":v for k,v in human_per_da.items()}}
open(os.path.join(OUT,"probe3.json"),"w").write(json.dumps(summary,indent=2,sort_keys=True))
log("SAVED probe3.json")
