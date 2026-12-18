"""Data prep for json-extractor-en-0.5b: schema-guided JSON extraction.
Sources: LiquidAI/structured-extraction (language=en) + paraloq/json_data_extraction. Writes data_regen/en/.
NOTE: split with seed 42; the exact test set that was evaluated is committed in data/en/test_full.jsonl."""
import json, random, collections, os
from datasets import load_dataset
from transformers import AutoTokenizer

random.seed(42)
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_EN = os.path.join(ROOT, "data_regen", "en")
os.makedirs(OUT_EN, exist_ok=True)
MAXLEN = 2048


def dump(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(path, len(rows))


def compact(x):
    if isinstance(x, str):
        try: x = json.loads(x)
        except Exception: return x
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------ EN
EN_SYS = ("You are a precise information-extraction engine. Read the document and output ONE JSON object "
          "that conforms to the given JSON schema. Copy values as written in the document, use null for "
          "information that is absent, never invent values. Output JSON only.")


def en_msgs(schema, doc):
    return [{"role": "system", "content": EN_SYS},
            {"role": "user", "content": f"Schema:\n{compact(schema)}\n\nDocument:\n{doc}"}]


tok_en = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def en_len(m, ans):
    return len(tok_en.apply_chat_template(m + [{"role": "assistant", "content": ans}], tokenize=True))


liq = load_dataset("LiquidAI/structured-extraction")
par = load_dataset("paraloq/json_data_extraction")["train"]

train, valid, test = [], [], []
liq_tr = [r for r in liq["train"] if r["language"] == "en"]
random.shuffle(liq_tr)
for i, r in enumerate(liq_tr):
    m = en_msgs(r["schema"], r["document"]); a = compact(r["extraction"])
    if en_len(m, a) > MAXLEN: continue
    row = {"messages": m + [{"role": "assistant", "content": a}]}
    (valid if i < 150 else train).append(row)
par_rows = list(par); random.shuffle(par_rows)
for i, r in enumerate(par_rows):
    m = en_msgs(r["schema"], r["text"]); a = compact(r["item"])
    try: n = en_len(m, a)
    except Exception: continue
    if n > MAXLEN: continue
    if i < 50:
        test.append({"src": "paraloq_heldout", "messages": m, "gold": a})
    else:
        train.append({"messages": m + [{"role": "assistant", "content": a}]})
for split, name in (("test", "liquid_test"), ("test_unseen", "liquid_test_unseen")):
    for r in liq[split]:
        if r["language"] != "en": continue
        m = en_msgs(r["schema"], r["document"])
        test.append({"src": name, "messages": m, "gold": compact(r["extraction"])})
random.shuffle(train)
dump(f"{OUT_EN}/train.jsonl", train); dump(f"{OUT_EN}/valid.jsonl", valid)
dump(f"{OUT_EN}/test_full.jsonl", test)
print("EN test by src:", collections.Counter(t["src"] for t in test))

