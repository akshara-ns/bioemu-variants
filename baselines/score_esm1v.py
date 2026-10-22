"""
score_esm1v.py -- ESM-1v zero-shot sequence baseline (for Track A).

Score = log P(mutant) - log P(wild-type) at the mutated position, from the ESM-1v protein
language model (wt-marginals: one forward pass per protein on the WT sequence). More negative
= more likely deleterious. Usage:
    python score_esm1v.py variants/tracka_proteins.csv variants/tracka_variants_ready.csv outputs/tracka_esm1v.csv
"""

import sys
import pandas as pd
import torch
import esm


def main():
    proteins_csv, variants_csv, out_csv = sys.argv[1:4]
    seqmap = dict(zip(*[pd.read_csv(proteins_csv)[c] for c in ("protein_id", "sequence")]))
    var = pd.read_csv(variants_csv)

    model, alphabet = esm.pretrained.esm1v_t33_650M_UR90S_1()   # downloads once to TORCH_HOME
    model.eval()
    batch = alphabet.get_batch_converter()

    scores = []
    for pid, g in var.groupby("protein_id"):
        _, _, toks = batch([("wt", seqmap[pid])])
        with torch.no_grad():
            logp = torch.log_softmax(model(toks)["logits"][0], dim=-1)   # (len+2, vocab)
        for _, r in g.iterrows():
            idx = int(r["pos"])                       # BOS sits at 0, so residue `pos` is at index `pos`
            s = (logp[idx, alphabet.get_idx(r["mutation"])]
                 - logp[idx, alphabet.get_idx(r["wild_type"])]).item()
            scores.append((r["variant_id"], round(s, 4)))
        print(f"  {pid}: scored {len(g)}")

    out = var.merge(pd.DataFrame(scores, columns=["variant_id", "esm1v_score"]), on="variant_id")
    out.to_csv(out_csv, index=False)
    print(f"\nwrote {len(out)} rows -> {out_csv}; esm1v_score range "
          f"[{out['esm1v_score'].min():.2f}, {out['esm1v_score'].max():.2f}]")


if __name__ == "__main__":
    main()