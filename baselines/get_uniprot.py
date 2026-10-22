"""
get_uniprot.py -- Map each Track A protein (RefSeq NP id) -> UniProt accession via UniProt's
ID-mapping API, so we can look up AlphaMissense (which is keyed by UniProt). We keep the mapping
only where the UniProt sequence equals our sequence (so positions line up); mismatches are flagged.
"""

import time
import requests
import pandas as pd

API = "https://rest.uniprot.org"


def main():
    prot = pd.read_csv("variants/tracka_proteins.csv")
    seqmap = dict(zip(prot["protein_id"], prot["sequence"]))
    ids = list(prot["protein_id"])

    run = requests.post(f"{API}/idmapping/run",
                        data={"from": "RefSeq_Protein", "to": "UniProtKB", "ids": ",".join(ids)})
    run.raise_for_status()
    job = run.json()["jobId"]
    print("job:", job)

    for _ in range(60):
        j = requests.get(f"{API}/idmapping/status/{job}").json()
        if j.get("jobStatus") == "FINISHED" or "results" in j or "failedIds" in j:
            break
        print("  ...", j.get("jobStatus")); time.sleep(3)

    url = (f"{API}/idmapping/uniprotkb/results/{job}"
           "?format=tsv&fields=accession,sequence,reviewed&size=500")
    txt = requests.get(url).text
    lines = txt.strip().splitlines()
    print("header:", lines[0])

    best = {}
    for line in lines[1:]:
        p = line.split("\t")
        np_id, acc, useq = p[0], p[1], p[2]
        reviewed = p[3] if len(p) > 3 else ""
        score = (useq == seqmap.get(np_id, ""), reviewed.lower().startswith("reviewed"))
        if np_id not in best or score > best[np_id][0]:
            best[np_id] = (score, acc, score[0])

    out = pd.DataFrame([{"protein_id": n, "uniprot": v[1], "seq_match": v[2]} for n, v in best.items()])
    out.to_csv("outputs/tracka_uniprot.csv", index=False)
    missing = [i for i in ids if i not in best]
    print(f"\nmapped {len(out)}/{len(ids)} proteins; exact seq_match for {int(out['seq_match'].sum())}")
    if missing:
        print("no mapping for:", missing)


if __name__ == "__main__":
    main()