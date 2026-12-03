# Master in Data Analytics - University of Roma Tre (Italy)
# Course: Semantic Search and RAG architectures - final project
# StrongGravityBot evaluation on the golden set (data/golden_set.json)
#
#   python evaluate.py            # calibrate on the tuning split, then evaluate the test split
#   python evaluate.py --quick 3  # smoke test: 3 questions per split
#
# Tuning split -> choose the similarity threshold and the temperature.
# Test split   -> final numbers only (never used to make choices).

import os
import re
import json
import time
import argparse

import numpy as np
import pandas as pd
import sacrebleu
from rouge_score import rouge_scorer

import strong_gravity_rag as sgr

GOLDEN = os.path.join(sgr.DATA_DIR, "golden_set.json")
OUT = sgr.RESULTS_DIR
TEMPERATURES = [0.0, 0.5]
ROUGE = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)


# ----------------------------------------------------------------------------
# Retrieval metrics
# ----------------------------------------------------------------------------
def shingles(text, n=5):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def is_hit(chunk, row):
    """The chunk contains the golden evidence: same PDF and at least half of the
    quote's 5-word sequences (the quote can be cut at a chunk boundary)."""
    if chunk["meta"]["pdf_id"] != row["pdf"]:
        return False
    q = shingles(row["citazione_fonte"])
    return len(q & shingles(chunk["text"])) / len(q) >= 0.5


def retrieval_pass(gs, col):
    rows = []
    for _, r in gs.iterrows():
        chunks = sgr.retrieve(r["domanda"], col=col)
        hits = [is_hit(c, r) for c in chunks] if r["blocco"] != "Negative" else [False] * len(chunks)
        rank = hits.index(True) + 1 if any(hits) else None
        rows.append({"id": r["id"], "set": r["set"], "blocco": r["blocco"],
                     "best_sim": chunks[0]["sim"] if chunks else 0.0,
                     "hit@1": bool(hits and hits[0]), f"hit@{sgr.TOP_K}": any(hits),
                     "rr": 1 / rank if rank else 0.0,
                     "retrieved": "; ".join(f"{c['meta']['pdf_id']} p{c['meta']['page']}" for c in chunks)})
    return pd.DataFrame(rows)


def calibrate_threshold(ret):
    """Threshold that best separates answerable from negative tuning questions
    (balanced accuracy); ties -> the lowest threshold, to avoid false refusals."""
    t = ret[ret.set == "tuning"]
    pos, neg = t[t.blocco != "Negative"].best_sim.values, t[t.blocco == "Negative"].best_sim.values
    best, best_score = 0.0, -1
    for thr in sorted(set(np.round(np.r_[pos, neg, 0.0], 4))):
        score = ((pos >= thr).mean() + (neg < thr).mean()) / 2
        if score > best_score:
            best, best_score = float(thr), score
    return best, best_score


CAPS = [2, 3, 5]   # max chunks per PDF; 5 = no cap (TOP_K = 5)


def cap_grid(gs, col, min_chunks=200):
    """Retrieval with different per-PDF caps. Long PDFs = PDFs with more than min_chunks chunks."""
    counts = pd.Series([m["pdf_id"] for m in col.get(include=["metadatas"])["metadatas"]]).value_counts()
    long_pdfs = sorted(counts[counts > min_chunks].index)
    pos = gs[gs.blocco != "Negative"]
    res = {}
    for cap in CAPS:
        share, h1, hk, rr, n_pdfs = [], [], [], [], []
        for _, r in pos.iterrows():
            chunks = sgr.retrieve(r["domanda"], max_per_pdf=cap, col=col)
            ids = [c["meta"]["pdf_id"] for c in chunks]
            hits = [is_hit(c, r) for c in chunks]
            share.append(np.mean([i in long_pdfs for i in ids]))
            n_pdfs.append(len(set(ids)))
            h1.append(bool(hits and hits[0])); hk.append(any(hits))
            rr.append(1 / (hits.index(True) + 1) if any(hits) else 0.0)
        res[cap] = {"hit@1": float(np.mean(h1)), f"hit@{sgr.TOP_K}": float(np.mean(hk)),
                    "MRR": float(np.mean(rr)), "distinct_pdfs_in_top_k": float(np.mean(n_pdfs)),
                    "share_of_chunks_from_long_pdfs": float(np.mean(share))}
    return res, {p: int(counts[p]) for p in long_pdfs}


def choose_cap(grid):
    """Best Hit@k on the tuning split; ties -> higher MRR, then the smaller cap (more variety)."""
    return max(CAPS, key=lambda c: (round(grid[c][f"hit@{sgr.TOP_K}"], 3), round(grid[c]["MRR"], 3), -c))


# ----------------------------------------------------------------------------
# Answer metrics
# ----------------------------------------------------------------------------
def strip_citations(text):
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text).strip()


def cosine(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def answer_pass(gs, col, temperature, final_check=True):
    rows = []
    for i, (_, r) in enumerate(gs.iterrows(), 1):
        t0 = time.time()
        out = sgr.answer_question(r["domanda"], temperature=temperature, col=col,
                                  final_check=final_check)
        latency = time.time() - t0
        ans = strip_citations(out["answer"])
        refused = sgr.is_refusal(ans)
        row = {"id": r["id"], "set": r["set"], "blocco": r["blocco"], "domanda": r["domanda"],
               "answer": out["answer"], "refused": refused, "trace": " > ".join(out["trace"]),
               "rounds": out["rounds"], "best_sim": out["best_sim"], "latency_s": latency}
        if r["blocco"] == "Negative":
            row["correct_refusal"] = refused
        else:
            refs = list(r["refs"])
            if refused:   # a refusal on an answerable question scores zero
                row.update(bleu=0.0, rouge1=0.0, rougeL=0.0, semantic=0.0)
            else:
                sc = [ROUGE.score(ref, ans) for ref in refs]
                vecs = sgr.embed([ans] + refs)
                row.update(bleu=sacrebleu.sentence_bleu(ans, refs).score / 100,
                           rouge1=max(s["rouge1"].fmeasure for s in sc),
                           rougeL=max(s["rougeL"].fmeasure for s in sc),
                           semantic=max(cosine(vecs[0], v) for v in vecs[1:]))
            row["final_check_passed"] = out["checked"] is True
        rows.append(row)
        print(f"\r  T={temperature}: {i}/{len(gs)} questions", end="")
    print()
    return pd.DataFrame(rows)


def summarize(ans, ret):
    pos = ans[ans.blocco != "Negative"].merge(ret[["id", "hit@1", f"hit@{sgr.TOP_K}", "rr"]], on="id")
    neg = ans[ans.blocco == "Negative"]
    return {
        "n_answerable": len(pos), "n_negative": len(neg),
        "hit@1": pos["hit@1"].mean(), f"hit@{sgr.TOP_K}": pos[f"hit@{sgr.TOP_K}"].mean(),
        "MRR": pos["rr"].mean(),
        "answer_rate": 1 - pos["refused"].mean(),
        "final_check_pass_rate": pos["final_check_passed"].mean(),
        "BLEU": pos["bleu"].mean(), "ROUGE-1": pos["rouge1"].mean(), "ROUGE-L": pos["rougeL"].mean(),
        "semantic_similarity": pos["semantic"].mean(),
        "negatives_correctly_refused": neg["correct_refusal"].mean() if len(neg) else np.nan,
        "latency_p50_s": ans["latency_s"].quantile(0.5),
        "latency_p95_s": ans["latency_s"].quantile(0.95),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", type=int, default=0, help="only N questions per split (smoke test)")
    ap.add_argument("--no-ablation", action="store_true", help="skip the run without final check")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="only retrieval metrics on all questions (fast, no LLM)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    gs = pd.read_json(GOLDEN)
    if args.quick:
        gs = pd.concat([g.head(args.quick) for _, g in gs.groupby(["set", gs.blocco == "Negative"])])
    col = sgr.get_collection()
    print(f"Golden set: {len(gs)} questions, index: {col.count()} chunks")

    # 1. retrieval (cheap: embeddings only). The per-PDF cap is chosen on the tuning split.
    print("1/3 Retrieval")
    grid_tuning, long_pdfs = cap_grid(gs[gs.set == "tuning"], col)
    cap = choose_cap(grid_tuning)
    sgr.MAX_PER_PDF = cap
    grid_test, _ = cap_grid(gs[gs.set == "test"], col)
    capcmp = {"chosen_max_per_pdf": cap, "long_pdfs": long_pdfs,
              "tuning": {str(c): v for c, v in grid_tuning.items()},
              "test": {str(c): v for c, v in grid_test.items()}}
    with open(os.path.join(OUT, "retrieval_cap_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(capcmp, f, indent=2)
    print(f"   per-PDF cap chosen on tuning: {cap}")
    ret = retrieval_pass(gs, col)
    ret.to_csv(os.path.join(OUT, "retrieval.csv"), index=False)
    if args.retrieval_only:
        p = ret[ret.blocco != "Negative"]
        print(p.groupby("blocco")[["hit@1", f"hit@{sgr.TOP_K}", "rr"]].mean().round(2))
        print(f"ALL  hit@1 {p['hit@1'].mean():.2f}  hit@{sgr.TOP_K} {p[f'hit@{sgr.TOP_K}'].mean():.2f}  "
              f"MRR {p['rr'].mean():.2f}")
        neg = ret[ret.blocco == "Negative"]
        print(f"best similarity: answerable min {p.best_sim.min():.3f} / median {p.best_sim.median():.3f}; "
              f"negatives max {neg.best_sim.max():.3f} / median {neg.best_sim.median():.3f}")
        for split in ("tuning", "test"):
            for c, v in capcmp[split].items():
                print(f"  {split:6s} cap {c}:", {m: round(x, 3) for m, x in v.items()})
        print("Missed (not in top-k):", list(p[~p[f"hit@{sgr.TOP_K}"]].id))
        return

    # 2. calibration on the tuning split
    thr, bal = calibrate_threshold(ret)
    sgr.SIM_THRESHOLD = thr
    print(f"2/3 Tuning: threshold {thr:.3f} (balanced accuracy {bal:.2f}); comparing temperatures")
    tun = gs[gs.set == "tuning"]
    tuning_scores = {}
    for T in TEMPERATURES:
        a = answer_pass(tun, col, T)
        a.to_csv(os.path.join(OUT, f"tuning_answers_T{T}.csv"), index=False)
        tuning_scores[T] = summarize(a, ret)
    best_T = max(TEMPERATURES, key=lambda T: (round(tuning_scores[T]["semantic_similarity"], 3), -T))
    cal = {"sim_threshold": thr, "threshold_balanced_accuracy": bal, "temperature": best_T,
           "max_per_pdf": cap,
           "tuning_scores": {str(T): s for T, s in tuning_scores.items()}}
    with open(sgr.CALIBRATION_JSON, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2, default=float)
    print(f"   chosen temperature: {best_T}")

    # 3. final evaluation on the test split
    print("3/3 Test")
    test = answer_pass(gs[gs.set == "test"], col, best_T)
    test.to_csv(os.path.join(OUT, "test_answers.csv"), index=False)
    summary = summarize(test, ret)
    by_block = pd.DataFrame({b: summarize(g, ret) for b, g in test.groupby("blocco") if b != "Negative"}).T
    by_block.to_csv(os.path.join(OUT, "test_metrics_by_block.csv"))
    with open(os.path.join(OUT, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    ablation = None
    if not args.no_ablation:
        print("Ablation: test split again WITHOUT the final check")
        abl = answer_pass(gs[gs.set == "test"], col, best_T, final_check=False)
        abl.to_csv(os.path.join(OUT, "test_answers_no_final_check.csv"), index=False)
        ablation = summarize(abl, ret)
        with open(os.path.join(OUT, "test_metrics_no_final_check.json"), "w", encoding="utf-8") as f:
            json.dump(ablation, f, indent=2, default=float)

    print("\nTEST RESULTS")
    for k, v in summary.items():
        print(f"  {k:30s} {v:.3f}" if isinstance(v, float) else f"  {k:30s} {v}")
    print("\nBy block:")
    print(by_block[["hit@1", f"hit@{sgr.TOP_K}", "ROUGE-L", "semantic_similarity", "answer_rate"]].round(2))
    print(f"\nPer-PDF cap (chosen on tuning: {cap}); test split:")
    for c, v in capcmp["test"].items():
        print(f"  cap {c}:", {m: round(x, 3) for m, x in v.items()})
    if ablation:
        print("\nWith vs without final check (test split):")
        for m in ("answer_rate", "BLEU", "ROUGE-L", "semantic_similarity", "negatives_correctly_refused", "latency_p50_s"):
            print(f"  {m:30s} {summary[m]:.3f}  vs  {ablation[m]:.3f}")


if __name__ == "__main__":
    main()
