"""
shap_prediction.py  (version 2: works for any policy, not just Bank of India)

Explains, with SHAP, the security-evidence classifier from lime_prediction.py on the most
confident security sentence found in a policy PDF. Run it from the project folder, venv active
(needs: pip install shap lime scikit-learn).

  python shap_prediction.py                         # documents/Privacy Policy.pdf (Bank of India, as before)
  python shap_prediction.py --pdf documents/IOB-02.pdf
  python shap_prediction.py --all                   # every documents/<Policy ID>.pdf, e.g. IOB-02.pdf

Outputs (folder shap_output/):
  SHAP_<Policy ID>.html     the highlighted sentence for that policy
  shap_summary.csv          one row per policy: sentence, page, top words and their SHAP values

How the sentence is chosen: among the security-evidence sentences found in the PDF, the one the
classifier is most confident is PRESENT (ties go to the first in the document; sentences over
400 characters are skipped). State this in the paper, because it decides what is explained.

Not tested against your own lime_prediction.py. If it errors, send the message.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import shap

from lime_prediction import extract_security_evidence, predict_probabilities

OUT_DIR = Path("shap_output")
ID_RE = re.compile(r"^[A-Za-z]+-\d+$")
MAX_LEN = 400
CSV_HEAD = ["Policy ID", "Page", "P(PRESENT)", "Sentence", "Top words (SHAP value)"]


def prob_present(texts):
    """SHAP sends batches of partly-masked sentences; return P(PRESENT) (class index 1, as in LIME)."""
    arr = np.array(predict_probabilities(list(texts)))
    return arr[:, 1] if arr.ndim == 2 else arr


def pick_sentence(evidence):
    candidates = [e for e in evidence if len(e["sentence"]) <= MAX_LEN] or evidence
    probs = prob_present([e["sentence"] for e in candidates])
    best = int(np.argmax(probs))  # first maximum = earliest in the document
    return candidates[best], float(probs[best])


def explain(text):
    explainer = shap.Explainer(prob_present, shap.maskers.Text(r"\W+"))
    shap_values = explainer([text])
    pairs = [(str(w).strip(), float(v)) for w, v in zip(shap_values.data[0], shap_values.values[0])
             if str(w).strip()]
    top = sorted(pairs, key=lambda t: -abs(t[1]))[:10]
    return shap_values, top


def run_one(pdf, policy_id):
    print(f"\n=== {policy_id}  ({pdf}) ===")
    evidence = extract_security_evidence(str(pdf))
    if not evidence:
        print("No security evidence found: classifier prediction is UNCLEAR, nothing to explain.")
        return [policy_id, "", "", "", "no security evidence found (UNCLEAR)"]
    item, p = pick_sentence(evidence)
    text = item["sentence"]
    print(f"Page {item['page']}, P(PRESENT) = {p:.3f}\nSentence: {text}\n")
    shap_values, top = explain(text)
    print("SHAP word contributions (positive = towards PRESENT):")
    for w, v in top:
        print(f"  {w:<20}{v:+.4f}")
    OUT_DIR.mkdir(exist_ok=True)
    try:
        html = shap.plots.text(shap_values[0], display=False)
        (OUT_DIR / f"SHAP_{policy_id}.html").write_text(html, encoding="utf-8")
        print(f"Saved {OUT_DIR / ('SHAP_' + policy_id + '.html')}")
    except Exception as e:
        print("Could not save the HTML plot:", e)
    return [policy_id, item["page"], f"{p:.3f}", text, "; ".join(f"{w} ({v:+.3f})" for w, v in top)]


def update_csv(rows):
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "shap_summary.csv"
    existing = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in list(csv.reader(f))[1:]:
                if r:
                    existing[r[0]] = r
    for r in rows:
        existing[str(r[0])] = [str(x) for x in r]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEAD)
        w.writerows(existing[k] for k in sorted(existing))
    print(f"\nSummary saved to {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", help="one policy PDF, e.g. documents/IOB-02.pdf")
    ap.add_argument("--all", action="store_true", help="every documents/<Policy ID>.pdf")
    ap.add_argument("--docs", default="documents")
    args = ap.parse_args()

    jobs = []
    if args.all:
        for pdf in sorted(Path(args.docs).glob("*.pdf")):
            if ID_RE.match(pdf.stem):
                jobs.append((pdf, pdf.stem))
            else:
                print(f"Skipping {pdf.name}: file name is not a Policy ID")
    elif args.pdf:
        jobs.append((Path(args.pdf), Path(args.pdf).stem))
    else:
        jobs.append((Path(args.docs) / "Privacy Policy.pdf", "BOI-01"))

    rows = []
    for pdf, pid in jobs:
        if not pdf.exists():
            print(f"\n{pid}: file not found ({pdf})")
            continue
        rows.append(run_one(pdf, pid))
    if rows:
        update_csv(rows)


if __name__ == "__main__":
    main()