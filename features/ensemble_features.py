"""
Track A feature extraction: interpretable quantities derived from ensembles.

Where the Phase 0 distances answer "did the ensemble move", these answer
"how did it move" — which is what turns a score into a mechanism.

Four families, each defined relative to the wild type of the same protein:

  NATIVE CONTACTS   Fraction of the wild-type contact map retained, per frame
                    and per residue. The basic measure of how folded a
                    conformation is.
  LOCAL UNFOLDING   The same quantity restricted to one secondary-structure
                    element, plus the fraction of frames in which that element
                    has come apart. This is the feature behind statements like
                    "the mutation unfolds the second helix".
  SITE OPENING      Burial of the mutated site across the ensemble, and how
                    often it opens relative to wild type. A proxy for cryptic
                    pocket formation that needs no pocket detection.
  STATE POPULATIONS Mixture components fitted ONCE on pooled wild-type frames
                    in the shared subspace, then used to score mutant frames.
                    Reports how the population balance shifts.

Two invariants carry over from the distance work, for the same reasons:

  SHARED DEFINITIONS. Contact map, segments, subspace and mixture components
  are all defined from wild type and applied unchanged to mutants. A feature
  defined separately per ensemble is not comparable between ensembles.

  EQUAL SAMPLE SIZE. Frame-fraction features are biased by sample count. All
  ensembles of a protein are subsampled to a common n first.
"""

from __future__ import annotations

import numpy as np

from ensemble_distance import Ensemble, ProteinProjector

CONTACT_CUTOFF_NM = 0.8      # CA-CA contact definition
CONTACT_SEQ_SEP = 3          # ignore pairs closer than this in sequence
NATIVE_FRACTION = 0.9        # a contact is "native" if present in this
                             # fraction of wild-type frames
UNFOLDED_Q = 0.6             # a segment is "unfolded" below this q
SEG_NULL_SIGMA = 2.0         # a segment must exceed this many wild-type
                             # repeat sigmas before it is named as affected
N_STATES = 3                 # mixture components for the population feature

__all__ = [
    "contact_map",
    "native_contacts",
    "q_per_frame",
    "q_per_residue",
    "segment_features",
    "site_opening",
    "StateModel",
    "WildTypeReference",
    "variant_features",
]


# --------------------------------------------------------------------------
# contacts
# --------------------------------------------------------------------------

def contact_map(ens: Ensemble, cutoff: float = CONTACT_CUTOFF_NM) -> np.ndarray:
    """(n_frames, n_res, n_res) boolean CA-CA contact maps."""
    ca = ens.xyz[:, ens.ca_indices, :]
    d = np.linalg.norm(ca[:, :, None, :] - ca[:, None, :, :], axis=-1)
    n = d.shape[1]
    idx = np.arange(n)
    far = np.abs(idx[:, None] - idx[None, :]) >= CONTACT_SEQ_SEP
    return (d < cutoff) & far[None]


def native_contacts(
    wt_ensembles: list[Ensemble], fraction: float = NATIVE_FRACTION
) -> np.ndarray:
    """
    The reference contact map: pairs present in at least `fraction` of pooled
    wild-type frames. Defined once per protein and reused for every mutant.
    """
    freq = None
    total = 0
    for ens in wt_ensembles:
        cm = contact_map(ens)
        s = cm.sum(axis=0).astype(np.float64)
        freq = s if freq is None else freq + s
        total += cm.shape[0]
    return (freq / total) >= fraction


def q_per_frame(
    ens: Ensemble, native: np.ndarray, cm: np.ndarray | None = None
) -> np.ndarray:
    """Fraction of native contacts present, one value per frame."""
    n_native = native.sum()
    if n_native == 0:
        return np.zeros(ens.n_frames)
    cm = contact_map(ens) if cm is None else cm
    return (cm & native[None]).sum(axis=(1, 2)) / n_native


def q_per_residue(
    ens: Ensemble, native: np.ndarray, cm: np.ndarray | None = None
) -> np.ndarray:
    """
    (n_frames, n_res) fraction of each residue's native contacts retained.
    Residues with no native contacts are reported as 1.0, meaning nothing to
    lose, rather than 0.0, which would read as fully unfolded.
    """
    per_res_native = native.sum(axis=1)
    cm = contact_map(ens) if cm is None else cm
    kept = (cm & native[None]).sum(axis=2)
    out = np.ones_like(kept, dtype=np.float64)
    nz = per_res_native > 0
    out[:, nz] = kept[:, nz] / per_res_native[nz]
    return out


# --------------------------------------------------------------------------
# segments
# --------------------------------------------------------------------------

def sliding_segments(n_res: int, width: int = 8, step: int = 4) -> list[tuple]:
    """Fallback segmentation when no secondary structure is supplied."""
    return [
        (f"w{start}_{min(start + width, n_res)}", start, min(start + width, n_res))
        for start in range(0, max(1, n_res - width + 1), step)
    ]


def segments_from_dssp(ss: str, offset: int = 0) -> list[tuple]:
    """
    Contiguous runs of H or E become segments, named by type and order, e.g.
    H1, H2, E1. `offset` converts structure numbering to ensemble indexing.

    Pass the DSSP string from the experimental structure (static_baseline.py
    produces it per residue). Using the crystal structure's elements rather
    than re-deriving them per ensemble keeps segment identity fixed across
    wild type and every mutant.
    """
    segs = []
    counts = {"H": 0, "E": 0}
    i = 0
    while i < len(ss):
        if ss[i] in "HE":
            j = i
            while j + 1 < len(ss) and ss[j + 1] == ss[i]:
                j += 1
            if j - i + 1 >= 3:
                counts[ss[i]] += 1
                segs.append((f"{ss[i]}{counts[ss[i]]}", i + offset, j + 1 + offset))
            i = j + 1
        else:
            i += 1
    return segs


def segment_features(
    ens: Ensemble, native: np.ndarray, segments: list[tuple],
    cm: np.ndarray | None = None,
) -> dict:
    """
    Per-segment mean q and the fraction of frames in which the segment is
    unfolded. The frame fraction is the quantity that detects a mutation
    opening a region part of the time, which a mean over frames hides.
    """
    qres = q_per_residue(ens, native, cm)
    out = {}
    n_res = qres.shape[1]
    for name, start, end in segments:
        s, e = max(0, start), min(n_res, end)
        if e <= s:
            continue
        q_seg = qres[:, s:e].mean(axis=1)
        out[name] = {
            "q_mean": float(q_seg.mean()),
            "unfolded_frac": float((q_seg < UNFOLDED_Q).mean()),
        }
    return out


# --------------------------------------------------------------------------
# site burial
# --------------------------------------------------------------------------

def site_opening(
    ens: Ensemble, site_index: int, wt_contact_mean: float | None = None,
    cm: np.ndarray | None = None,
) -> dict:
    """
    Burial of one residue across the ensemble: mean contact number, its
    spread, and — given the wild-type mean — how often the site is markedly
    more open than wild type.

    `site_index` is 0-based into the chain.
    """
    cm = contact_map(ens) if cm is None else cm
    n_res = cm.shape[1]
    if not 0 <= site_index < n_res:
        return {"contacts_mean": float("nan"), "contacts_sd": float("nan"),
                "open_frac": float("nan")}
    counts = cm[:, site_index, :].sum(axis=1).astype(float)
    out = {
        "contacts_mean": float(counts.mean()),
        "contacts_sd": float(counts.std(ddof=1)) if len(counts) > 1 else 0.0,
    }
    if wt_contact_mean is not None:
        # "open" = at least a quarter of the wild-type contacts lost
        out["open_frac"] = float((counts < 0.75 * wt_contact_mean).mean())
    return out


# --------------------------------------------------------------------------
# conformational states
# --------------------------------------------------------------------------

class StateModel:
    """
    A mixture model fitted once on pooled wild-type frames in the protein's
    shared subspace. Mutant frames are assigned to those fixed components, so
    "state 2 grew" means the same thing for every variant of the protein.
    """

    def __init__(self, n_states: int = N_STATES, seed: int = 0):
        self.n_states = n_states
        self.seed = seed
        self.model = None

    def fit(self, projector: ProteinProjector, wt_ensembles: list[Ensemble]):
        from sklearn.mixture import GaussianMixture

        z = np.concatenate([projector.transform(e) for e in wt_ensembles], axis=0)
        k = min(self.n_states, max(1, len(z) // 50))
        self.model = GaussianMixture(
            n_components=k, covariance_type="full", random_state=self.seed
        ).fit(z)
        self.n_states = k
        return self

    def populations(self, projector: ProteinProjector, ens: Ensemble) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("StateModel must be fitted first")
        labels = self.model.predict(projector.transform(ens))
        return np.bincount(labels, minlength=self.n_states) / len(labels)


def population_shift(p_mut: np.ndarray, p_wt: np.ndarray) -> float:
    """
    Jensen-Shannon divergence in bits between two population vectors. One
    number summarizing how the balance between states moved.
    """
    p = np.asarray(p_mut, dtype=float) + 1e-12
    q = np.asarray(p_wt, dtype=float) + 1e-12
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))  # noqa: E731
    return float(np.clip(0.5 * (kl(p, m) + kl(q, m)), 0.0, 1.0))


# --------------------------------------------------------------------------
# per-variant assembly
# --------------------------------------------------------------------------


class WildTypeReference:
    """
    Everything derived from the wild-type repeats, computed once per protein.

    Without this the wild-type contact maps are rebuilt inside every call to
    variant_features: five repeats x three uses x twelve mutants is over two
    hundred reconstructions of the same arrays per protein, each one a
    (n_frames, n_res, n_res) boolean. Computing them once is the difference
    between minutes and hours on the longer chains.
    """

    def __init__(self, wt_ensembles, native, segments):
        self.native = native
        self.segments = segments
        self.n_repeats = len(wt_ensembles)
        q_parts, seg_parts, site_parts = [], [], []
        for e in wt_ensembles:
            cm = contact_map(e)
            q_parts.append(q_per_frame(e, native, cm))
            seg_parts.append(segment_features(e, native, segments, cm))
            # mean contact count per residue, so any mutated site can be
            # looked up later without touching the contact map again
            site_parts.append(cm.sum(axis=2).mean(axis=0))
        self.q = np.concatenate(q_parts)
        self.seg = seg_parts
        self.site_contacts = np.mean(site_parts, axis=0)

    def site_mean(self, index: int) -> float:
        if not 0 <= index < len(self.site_contacts):
            return float("nan")
        return float(self.site_contacts[index])


def variant_features(
    mutant: Ensemble,
    wt_ref: "WildTypeReference",
    projector: ProteinProjector,
    states: StateModel,
    wt_populations: np.ndarray,
    site_index: int | None = None,
) -> dict:
    """
    One feature row for one mutant, every quantity expressed relative to the
    wild type of the same protein.

    `wt_ref` carries the wild-type side, computed once per protein, and
    `wt_populations` the wild-type state populations, for the same reason.
    """
    native, segments = wt_ref.native, wt_ref.segments
    cm_mut = contact_map(mutant)
    q_mut = q_per_frame(mutant, native, cm_mut)
    q_wt = wt_ref.q

    feats = {
        "q_mean": float(q_mut.mean()),
        "q_sd": float(q_mut.std(ddof=1)),
        "delta_q": float(q_mut.mean() - q_wt.mean()),
        "unfolded_frac": float((q_mut < UNFOLDED_Q).mean()),
        "delta_unfolded_frac": float(
            (q_mut < UNFOLDED_Q).mean() - (q_wt < UNFOLDED_Q).mean()
        ),
    }

    seg_mut = segment_features(mutant, native, segments, cm_mut)
    seg_wt = wt_ref.seg
    worst_unf, worst_unf_val = None, 0.0
    worst_dq, worst_dq_val = None, 0.0
    for name, vals in seg_mut.items():
        per_repeat = [s[name]["q_mean"] for s in seg_wt if name in s]
        wt_q = float(np.mean(per_repeat))
        wt_u = float(np.mean([s[name]["unfolded_frac"] for s in seg_wt if name in s]))
        dq = vals["q_mean"] - wt_q
        dunf = vals["unfolded_frac"] - wt_u
        feats[f"seg_{name}_dq"] = dq
        feats[f"seg_{name}_dunf"] = dunf

        # Noise gate, same principle as the Phase 0 null: the spread of this
        # segment's q across wild-type repeats is what "no change" looks like.
        # Without it, the most negative dq always names some segment, and at
        # zero perturbation that is a mechanism claim invented from a wobble
        # of a thousandth.
        sd = float(np.std(per_repeat, ddof=1)) if len(per_repeat) > 1 else 0.0
        # Floor the spread at the sampling resolution. Two reasons, both of
        # which bit during validation:
        #   A segment fully native in every wild-type frame has sd exactly 0.
        #   Treating that as "no noise estimate, cannot be significant" silently
        #   excludes the most rigid segments, which are precisely the ones where
        #   a mutation's effect is least ambiguous.
        #   With only a handful of repeats, an sd far below 1/n_frames is not a
        #   measurement, and dividing by it turns a trivial change into a
        #   many-sigma event.
        sd = max(sd, 1.0 / max(1, mutant.n_frames))
        feats[f"seg_{name}_dq_z"] = dq / sd
        significant = abs(dq) > SEG_NULL_SIGMA * sd

        if dunf > worst_unf_val:
            worst_unf, worst_unf_val = name, dunf
        # rank by z, not by raw dq: the gate admits segments on a
        # noise-normalized scale, so the pick has to use the same scale or a
        # naturally rigid segment with a tiny shift outranks a floppy one
        # with a large shift
        z = feats[f"seg_{name}_dq_z"]
        if significant and z < worst_dq_val:
            worst_dq, worst_dq_val = name, z

    # The element a mechanism claim would cite. unfolded_frac is a threshold
    # count, so it stays at exactly zero until a segment actually crosses
    # UNFOLDED_Q and then jumps; mean q degrades smoothly from the first
    # perturbation. Prefer the threshold measure when it has fired, since
    # "unfolded in 36% of frames" is the stronger statement, and fall back to
    # the graded one so that a real but sub-threshold effect still localizes.
    if worst_unf is not None:
        feats["worst_segment"] = worst_unf
        feats["worst_segment_criterion"] = "unfolded_frac"
    elif worst_dq is not None:
        feats["worst_segment"] = worst_dq
        feats["worst_segment_criterion"] = "mean_q"
    else:
        feats["worst_segment"] = ""
        feats["worst_segment_criterion"] = ""
    feats["worst_segment_dunf"] = worst_unf_val
    feats["worst_segment_dq_z"] = worst_dq_val

    if site_index is not None:
        wt_site = wt_ref.site_mean(site_index)
        s = site_opening(mutant, site_index, wt_contact_mean=wt_site, cm=cm_mut)
        feats["site_contacts_mean"] = s["contacts_mean"]
        feats["site_contacts_wt"] = wt_site
        feats["site_delta_contacts"] = s["contacts_mean"] - wt_site
        feats["site_open_frac"] = s.get("open_frac", float("nan"))

    p_mut = states.populations(projector, mutant)
    p_wt = wt_populations
    feats["state_shift_jsd"] = population_shift(p_mut, p_wt)
    for i, (a, b) in enumerate(zip(p_mut, p_wt)):
        feats[f"state{i}_mut"] = float(a)
        feats[f"state{i}_wt"] = float(b)
        feats[f"state{i}_delta"] = float(a - b)

    return feats
