"""J10 probe2: full-train census for single-model sizing.
Streams entire raid/train (2.27M) counting per domain/attack/model + distinct sources.
Prints progress; writes /content/parsec_out/probe2.json.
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
log("PROBE2 start")
ds=load_dataset(DATASET,"raid",split="train",revision=REV,streaming=True)
n=0
per_domain=collections.Counter()
per_attack=collections.Counter()
per_model=collections.Counter()
# per domain: distinct sources, per (domain,attack) counts, per (domain,attack,model=human/llama-chat)
sources_per_domain=collections.defaultdict(set)
# cap sets at 100k to avoid RAM blowup (domains have <50k sources likely)
counts_da=collections.Counter()
counts_dam=collections.Counter()
t0=time.time()
for row in ds:
    n+=1
    a=row.get("attack"); m=row.get("model"); d=row.get("domain")
    per_domain[d]+=1; per_attack[a]+=1; per_model[m]+=1
    counts_da[(d,a)]+=1
    if m in ("human","llama-chat","mistral","gpt2"):
        counts_dam[(d,a,m)]+=1
    s=sources_per_domain[d]
    if len(s)<120000:
        s.add(row.get("source_id"))
    if n%200000==0:
        log(f"PROBE2 n={n} elapsed={time.time()-t0:.1f}s domains={dict(per_domain)} attacks={dict(per_attack)}")
log(f"PROBE2 streamed n={n} in {time.time()-t0:.1f}s")
log("per_domain="+json.dumps(dict(per_domain),sort_keys=True))
log("per_attack="+json.dumps(dict(per_attack),sort_keys=True))
log("per_model="+json.dumps(dict(per_model),sort_keys=True))
spd={d:len(s) for d,s in sources_per_domain.items()}
log("distinct_sources_per_domain="+json.dumps(spd,sort_keys=True)+f" total_domains={len(spd)}")
# per (domain,attack) for llama-chat+human sizing
# show for each domain: human per attack (should equal distinct sources if one human row per source/attack) and llama-chat per attack
for d in sorted(per_domain):
    row={a:{"human":counts_dam.get((d,a,"human"),0),"llama":counts_dam.get((d,a,"llama-chat"),0),"n":counts_da.get((d,a),0)} for a in ATTACKS}
    log(f"DOMAIN {d} "+json.dumps(row,sort_keys=True))
summary={"n":n,"per_domain":dict(per_domain),"per_attack":dict(per_attack),"per_model":dict(per_model),
 "distinct_sources_per_domain":spd,
 "counts_da":{f"{k[0]}/{k[1]}":v for k,v in counts_da.items()},
 "counts_dam":{f"{k[0]}/{k[1]}/{k[2]}":v for k,v in counts_dam.items()}}
open(os.path.join(OUT,"probe2.json"),"w").write(json.dumps(summary,indent=2,sort_keys=True))
log("PROBE2 done total="+f"{time.time()-T0:.1f}s")
