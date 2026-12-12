import time
import statistics
from concurrent.futures import ThreadPoolExecutor
import pymupdf
import ollama
import numpy as np
from lime.lime_text import LimeTextExplainer

MODEL = "gemma:2b"
PDF_FILES = [r"C:\Users\Betsy Grace\OneDrive\Desktop\AI-Privacy-Compliance-Checker\documents\IOB-02.pdf"]

# ---------- 1. PDF extraction ----------
def extract_text(path):
    doc = pymupdf.open(path)
    return " ".join(page.get_text() for page in doc)

# ---------- 2. LLM check per sentence ----------
def check_sentence(sentence):
    prompt = f"Does this sentence contain DPDP-relevant terms? Answer strictly yes or no.\n{sentence}"
    r = ollama.generate(
        model=MODEL,
        prompt=prompt,
        options={"num_predict": 3, "temperature": 0.0},
        keep_alive="10m"
    )
    return "yes" in r["response"].lower()

# ---------- 3. LIME ----------
def predict_proba(texts):
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(check_sentence, texts))
    return np.array([[0.0, 1.0] if res else [1.0, 0.0] for res in results])

explainer = LimeTextExplainer(class_names=["non-compliant", "compliant"])

# ---------- Benchmark ----------
extract_times, llm_times, lime_times, total_times = [], [], [], []

for pdf in PDF_FILES:
    t_total = time.perf_counter()

    t = time.perf_counter()
    text = extract_text(pdf)
    extract_times.append(time.perf_counter() - t)

    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20][:10]

    for s in sentences:
        t = time.perf_counter()
        check_sentence(s)
        llm_times.append(time.perf_counter() - t)

    t = time.perf_counter()
    explainer.explain_instance(sentences[0], predict_proba, num_features=5, num_samples=25)
    lime_times.append(time.perf_counter() - t)

    total_times.append(time.perf_counter() - t_total)

def report(name, data):
    print(f"{name}: avg {statistics.mean(data):.2f}s | min {min(data):.2f}s | max {max(data):.2f}s")

report("PDF extraction", extract_times)
report("LLM per sentence", llm_times)
report("LIME per prediction", lime_times)
report("Total per document", total_times)
