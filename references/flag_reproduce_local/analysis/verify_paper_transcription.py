"""Re-check research/reported_results.csv against the FLAG paper PDF (Tables 3, 4 and 5).

The paper (KDD 2025, doi 10.1145/3711896.3737220) is the file "6. 200.pdf" at the repo root on GitHub master.
Every mean and std in the CSV is re-read from the PDF and compared exactly (both are printed with 2 decimals).

Needs PyMuPDF (`pip install pymupdf`), which is not part of the FLAG environment:
    python analysis/verify_paper_transcription.py "<path to 6. 200.pdf>" [--out results/verification/<date>]

Table 3 and Table 4 are read from the page text in reading order. Table 5's SS / LLM / SG check marks carry no
text order, so the script reads them by their x position under the column headers.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import pymupdf

REPO = Path(__file__).resolve().parents[1]
PAIR = re.compile(r"^(\d+\.\d{2})(\d+\.\d{2})$")      # Tables 4 and 5 print mean and std run together: 45.460.01
NUM = re.compile(r"^\d+\.\d{2}$")
T4_MODELS = {"GCN": "gcn", "GAT": "gat", "GeniePath": "geniepath", "CARE-GNN": "care_gnn", "BWGNN": "bwgnn",
             "DGA-GNN": "dga_gnn", "PMP": "pmp"}
T5_MODELS = {"GCN": "gcn", "GAT": "gat", "GeniePath": "geniepath", "CAREGNN": "care_gnn", "BWGNN": "bwgnn"}
T4_VARIANTS = {"baseline": "baseline", "+text": "text", "+FLAG": "flag", "+FLAG*": "flag_finetuned"}
COLUMNS = [("reddit", "f1_macro"), ("reddit", "auc"), ("instagram", "f1_macro"), ("instagram", "auc")]


def page_tokens(doc, start: str, stop: str) -> list[str]:
    text = "\n".join(page.get_text() for page in doc)
    return text[text.index(start):text.index(stop, text.index(start))].split()


def table3(doc) -> dict:
    tokens = page_tokens(doc, "Table 3: The performance of FLAG on the industrial", "4.2")
    names = {"GCN†": "gcn", "GAT†": "gat", "Geniepath†": "geniepath", "CARE-GNN†": "care_gnn", "BWGNN†": "bwgnn",
             "DGA-GNN†": "dga_gnn", "PMP†": "pmp", "FLAG": "flag", "FLAG∗": "flag_star"}
    out = {}
    for i, tok in enumerate(tokens):
        if tok in names and i + 3 < len(tokens) and all(NUM.match(t) for t in tokens[i + 1:i + 4]):
            for metric, value in zip(("ks", "f1_macro", "auc"), tokens[i + 1:i + 4]):   # header order: KS, F1-macro, AUC
                out[(names[tok], metric)] = (value, "")
    return out


def table4(doc) -> dict:
    tokens = page_tokens(doc, "Table 4: The performance of FLAG with different backbones", "• In the zero-shot")
    out, model = {}, None
    for i, tok in enumerate(tokens):
        if tok in T4_MODELS:
            model = T4_MODELS[tok]
        elif tok in T4_VARIANTS and model:
            cells = tokens[i + 1:i + 5]
            if len(cells) == 4 and all(PAIR.match(c) for c in cells):
                for (dataset, metric), cell in zip(COLUMNS, cells):
                    mean, std = PAIR.match(cell).groups()
                    out[(dataset, model, T4_VARIANTS[tok], metric)] = (mean, std)
    return out


def table5(doc) -> dict:
    page = next(p for p in doc if "Table 5: Ablation studies" in p.get_text())
    words = page.get_text("words")
    caption_y = next(w[1] for w in words if w[4] == "Ablation")
    header = {w[4]: (w[0] + w[2]) / 2 for w in words if w[4] in ("SS", "LLM", "SG") and caption_y < w[1] < caption_y + 60}
    if len(header) != 3:
        sys.exit(f"Table 5 header not found: {header}")
    left = [w for w in words if caption_y < w[1] < caption_y + 200 and w[0] < 300]     # the table is in the left column
    rows: dict[float, list] = {}                     # words grouped into lines: a new line starts after a >3 pt gap
    for w in sorted(left, key=lambda w: (w[1] + w[3]) / 2):
        mid = (w[1] + w[3]) / 2
        line_y = next((y for y in rows if abs(y - mid) <= 3), None)
        rows.setdefault(mid if line_y is None else line_y, []).append(w)
    # Each backbone name is centred on the middle of its three rows, so a row takes the nearest name by y.
    labels = [((w[1] + w[3]) / 2, T5_MODELS[w[4]]) for w in left if w[4] in T5_MODELS]
    out = {}
    for y in sorted(rows):
        line = sorted(rows[y], key=lambda w: w[0])
        cells = [w[4] for w in line if PAIR.match(w[4])]
        if len(cells) != 4:
            continue
        model = min(labels, key=lambda lab: abs(lab[0] - y))[1]
        # A check mark may sit a few points off the numbers' baseline, so look in a small band around the row.
        marks = [w for yy in rows if abs(yy - y) <= 4 for w in rows[yy] if w[4] == "✓"]
        flags = tuple(int(any(abs((m[0] + m[2]) / 2 - header[col]) < 6 for m in marks)) for col in ("SS", "LLM", "SG"))
        for (dataset, metric), cell in zip(COLUMNS, cells):
            mean, std = PAIR.match(cell).groups()
            out[(dataset, model, flags, metric)] = (mean, std)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf")
    ap.add_argument("--csv", default=str(REPO / "research" / "reported_results.csv"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    doc = pymupdf.open(args.pdf)
    t3, t4, t5 = table3(doc), table4(doc), table5(doc)
    print(f"read from PDF: Table 3 {len(t3)}, Table 4 {len(t4)}, Table 5 {len(t5)} cells")

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    results, seen = [], set()
    for r in rows:
        table = r["source_table"]
        if table == "Table 3":
            key = (r["model"], r["metric"])
            paper = t3.get(key)
        elif table == "Table 4":
            key = (r["dataset"], r["model"], r["variant"], r["metric"])
            paper = t4.get(key)
        else:
            flags = tuple(int(r[c] or 0) for c in ("ablation_ss", "ablation_llm", "ablation_sg"))
            key = (r["dataset"], r["model"], flags, r["metric"])
            paper = t5.get(key)
        seen.add((table, key))
        if paper is None:
            status = "NOT_IN_PDF"
        elif (r["mean"], r["std"]) == paper:
            status = "MATCH"
        else:
            status = "DIFF"
        results.append({"table": table, "key": "/".join(map(str, key)), "csv_mean": r["mean"], "csv_std": r["std"],
                        "pdf_mean": paper[0] if paper else "", "pdf_std": paper[1] if paper else "", "status": status})
    pdf_keys = {("Table 3", k) for k in t3} | {("Table 4", k) for k in t4} | {("Table 5", k) for k in t5}
    missing = sorted(map(str, pdf_keys - seen))
    counts = {s: sum(x["status"] == s for x in results) for s in ("MATCH", "DIFF", "NOT_IN_PDF")}
    print(f"CSV rows {len(rows)}: {counts}; PDF cells not in the CSV: {len(missing)}")
    for x in results:
        if x["status"] != "MATCH":
            print(f"  {x['status']}: {x['table']} {x['key']} csv {x['csv_mean']}±{x['csv_std']} "
                  f"pdf {x['pdf_mean']}±{x['pdf_std']}")
    for k in missing:
        print(f"  PDF cell missing from CSV: {k}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "paper_check.json").write_text(json.dumps({"pdf_cells": {"table3": len(t3), "table4": len(t4),
                                                                        "table5": len(t5)},
                                                          "counts": counts, "pdf_cells_missing_from_csv": missing,
                                                          "rows": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
